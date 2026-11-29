"""What do integer weights cost a real model? Measured on a tiny-llm checkpoint.

Usage: python examples/quantize_tiny_llm.py RUN_DIR TOKEN_DIR

``RUN_DIR`` holds ``checkpoint.pt`` from ``tiny-llm train`` and ``TOKEN_DIR`` the shards
from ``tiny-llm prepare``. Needs torch and tiny-llm
(https://github.com/mohammadazam7/tiny-llm) installed next to this package.

Every weight matrix is rounded to integers and put back as floats, so the model computes
with exactly the values an integer runtime would hold, and the validation loss is
measured on the same batches each time. Biases and normalisation weights stay in float:
they are a fraction of a percent of the parameters. This measures accuracy and storage;
it says nothing about speed.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from tiny_llm.data import read_tokens
from tiny_llm.train import TrainConfig, as_tensor, evaluate, load_model

from llm_inference_server.quantize import quantize


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("tokens", type=Path)
    parser.add_argument("--batches", type=int, default=100)
    args = parser.parse_args()

    validation = as_tensor(read_tokens(args.tokens / "validation.bin"))
    config = TrainConfig(eval_batches=args.batches)
    model = load_model(args.run / "checkpoint.pt")
    # named_parameters lists a tied matrix once, which is how it is stored.
    original = {name: value.detach().clone() for name, value in model.named_parameters()}
    matrices = [name for name, value in original.items() if value.ndim == 2]
    in_matrices = sum(original[name].numel() for name in matrices)
    everything = sum(value.numel() for value in original.values())
    rest_bytes = 4 * (everything - in_matrices)
    float_bytes = 4 * everything
    baseline = evaluate(model, validation, config)

    print(
        f"{everything:,} stored values, {in_matrices / everything:.1%} of them in "
        f"{len(matrices)} weight matrices; validation loss on {args.batches} batches"
    )
    print("| Weights | Scale | Bytes | Share of float32 | Validation loss | Change |")
    print("|---|---|---|---|---|---|")
    print(f"| float32 | | {float_bytes:,} | 100% | {baseline:.4f} | |")
    for bits in (8, 6, 4):
        for per_channel in (False, True):
            stored = rest_bytes
            with torch.no_grad():
                for name, value in model.named_parameters():
                    if name in matrices:
                        q = quantize(original[name].numpy(), per_channel=per_channel, bits=bits)
                        value.copy_(torch.from_numpy(q.dequantize()))
                        stored += q.nbytes
            loss = evaluate(model, validation, config)
            scale = "per row" if per_channel else "per matrix"
            print(
                f"| {bits}-bit | {scale} | {stored:,} | {stored / float_bytes:.1%} "
                f"| {loss:.4f} | {loss - baseline:+.4f} |"
            )


if __name__ == "__main__":
    main()
