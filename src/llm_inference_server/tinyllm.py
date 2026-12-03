"""A real model behind the scheduler: checkpoints trained by tiny-llm.

Everything else in this package runs against ``SimulatedRuntime``, whose cost per step
is two made-up numbers. This runtime is a real decoder-only transformer on a CPU, so
the same schedulers can be measured against real forward passes, and the two numbers
can be measured instead of assumed (``examples/measure_step_cost.py``).

One step is one forward pass over the whole batch. Sequences of different lengths are
padded on the right to the longest and each answer is read at its own last real
position. That is exact, not approximate: attention is causal, so a position never sees
the padding after it, and a sequence gets the same next token in a batch as alone. The
tests check exactly that, because a batching runtime that changed answers would make
every throughput figure meaningless.

Sequences longer than the model's context keep their most recent ``context`` tokens.

torch and tiny-llm (https://github.com/mohammadazam7/tiny-llm) are needed only here and
are imported when the runtime is built, so the rest of the package installs without
them.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from llm_inference_server.runtime import Tokens


class TinyLLMRuntime:
    """Greedy next-token decoding from a tiny-llm model.

    Build it with :meth:`load` from a ``checkpoint.pt``, or pass a model directly.
    ``threads`` limits torch's CPU threads; ``None`` leaves torch's setting alone.
    """

    def __init__(self, model: Any, *, threads: int | None = None) -> None:
        import torch

        if threads is not None:
            if threads < 1:
                raise ValueError("threads must be at least 1")
            torch.set_num_threads(threads)
        self._torch = torch
        self._model = model.eval()
        self.vocab_size: int = int(model.config.vocab_size)
        self.context: int = int(model.config.context)
        self.batch_sizes: list[int] = []

    @classmethod
    def load(cls, checkpoint: Path, *, threads: int | None = None) -> TinyLLMRuntime:
        from tiny_llm.train import load_model

        return cls(load_model(checkpoint), threads=threads)

    def quantized(self, bits: int = 8, *, per_channel: bool = True) -> TinyLLMRuntime:
        """A copy of this runtime whose weight matrices hold the values integer weights
        of ``bits`` bits would stand for. The original is left untouched.

        Every matrix is rounded with :func:`llm_inference_server.quantize.quantize` and
        put back as floats, so the copy computes exactly what an integer runtime would,
        without the speed of one. Biases and normalisation weights stay as they are.
        """
        import copy

        from llm_inference_server.quantize import quantize

        torch = self._torch
        model = copy.deepcopy(self._model)
        with torch.no_grad():
            for parameter in model.parameters():
                if parameter.ndim == 2:
                    rounded = quantize(parameter.numpy(), per_channel=per_channel, bits=bits)
                    parameter.copy_(torch.from_numpy(rounded.dequantize()))
        return TinyLLMRuntime(model)

    def _last_logits(self, batch: Sequence[Tokens]) -> Any:
        """The logits at each sequence's own last position, one row per sequence."""
        if not batch:
            raise ValueError("a step needs at least one sequence")
        torch = self._torch
        windows = [list(sequence)[-self.context :] for sequence in batch]
        for window in windows:
            if not window:
                raise ValueError("a sequence needs at least one token")
            if min(window) < 0 or max(window) >= self.vocab_size:
                raise ValueError(f"token IDs must be between 0 and {self.vocab_size - 1}")
        longest = max(len(window) for window in windows)
        tokens = torch.zeros((len(windows), longest), dtype=torch.long)
        for row, window in enumerate(windows):
            tokens[row, : len(window)] = torch.tensor(window, dtype=torch.long)
        with torch.no_grad():
            logits = self._model(tokens)
        last = torch.tensor([len(window) - 1 for window in windows])
        return logits[torch.arange(len(windows)), last]

    def step(self, batch: Sequence[Tokens]) -> list[int]:
        chosen = self._last_logits(batch).argmax(dim=-1)
        self.batch_sizes.append(len(batch))
        return [int(token) for token in chosen]

    def margins(self, batch: Sequence[Tokens]) -> list[float]:
        """How far ahead the chosen token is: the gap in log-probability between the
        most likely next token and the runner-up, for each sequence. A small margin is
        a near-tie, where any small change to the weights can change the choice."""
        log_probabilities = self._torch.log_softmax(self._last_logits(batch), dim=-1)
        top = log_probabilities.topk(2, dim=-1).values
        return [float(gap) for gap in top[:, 0] - top[:, 1]]
