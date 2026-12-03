"""Do integer weights change what the model says? Token agreement with the float model.

Usage: python examples/quantized_agreement.py CHECKPOINT TOKEN_DIR [--contexts 2000]

The loss table in the README says how much probability a quantized model loses. This
asks the question a user of the model would: given the same text so far, does it pick
the same next token? For each setting, greedy next tokens are compared with the float
model's on contexts cut from held-out text. The second column continues each context
for 20 tokens on its own output and counts continuations that match the float model's
in every token, which is stricter: one different token changes everything after it.

Needs torch and tiny-llm.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from tiny_llm.data import read_tokens

from llm_inference_server.tinyllm import TinyLLMRuntime


def continuations(
    runtime: TinyLLMRuntime, contexts: list[list[int]], steps: int
) -> list[tuple[int, ...]]:
    grown = [list(context) for context in contexts]
    for _ in range(steps):
        for start in range(0, len(grown), 64):
            chunk = grown[start : start + 64]
            for sequence, token in zip(chunk, runtime.step(chunk), strict=True):
                sequence.append(token)
    return [tuple(g[len(c) :]) for g, c in zip(grown, contexts, strict=True)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("tokens", type=Path)
    parser.add_argument("--contexts", type=int, default=2000)
    parser.add_argument("--length", type=int, default=64)
    parser.add_argument("--steps", type=int, default=20)
    args = parser.parse_args()

    runtime = TinyLLMRuntime.load(args.checkpoint, threads=2)
    text = list(read_tokens(args.tokens / "validation.bin"))
    rng = np.random.default_rng(0)
    starts = rng.integers(0, len(text) - args.length, size=args.contexts)
    contexts = [text[s : s + args.length] for s in starts]
    reference = continuations(runtime, contexts, args.steps)

    print(f"{args.contexts} contexts of {args.length} held-out tokens, greedy decoding")
    print(f"| Weights | Scale | Same next token | Same {args.steps} tokens |")
    print("|---|---|---|---|")
    for bits in (8, 6, 4):
        for per_channel in (False, True):
            got = continuations(
                runtime.quantized(bits, per_channel=per_channel), contexts, args.steps
            )
            first = sum(a[0] == b[0] for a, b in zip(reference, got, strict=True)) / len(got)
            whole = sum(a == b for a, b in zip(reference, got, strict=True)) / len(got)
            scale = "per row" if per_channel else "per matrix"
            print(f"| {bits}-bit | {scale} | {first:.1%} | {whole:.1%} |")

    # Where does the 8-bit model disagree? Compare how far ahead the float model's choice
    # was in the contexts where the next token changed and in those where it did not.
    margins: list[float] = []
    for start in range(0, len(contexts), 64):
        margins += runtime.margins(contexts[start : start + 64])
    eight = continuations(runtime.quantized(8, per_channel=False), contexts, 1)
    changed = [m for m, a, b in zip(margins, reference, eight, strict=True) if a[0] != b[0]]
    kept = [m for m, a, b in zip(margins, reference, eight, strict=True) if a[0] == b[0]]
    print(
        f"\n8-bit per matrix changed the next token in {len(changed)} contexts. The float "
        f"model's lead over its second choice there: median {np.median(changed):.3f} nats, "
        f"largest {max(changed):.3f}. Where the token did not change: median "
        f"{np.median(kept):.3f} nats."
    )


if __name__ == "__main__":
    main()
