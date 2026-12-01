"""Measure what the simulated runtime assumes: the cost of one step against batch size.

Usage: python examples/measure_step_cost.py CHECKPOINT [--length 64] [--threads 2]

``SimulatedRuntime`` charges ``step_cost + per_sequence_cost * batch`` seconds for a
forward pass. This script times real forward passes of a tiny-llm checkpoint at several
batch sizes, takes the median of each, and fits that line by least squares. The fixed
part is what batching shares; when it is small next to the per-sequence part, batching
buys little, which is the usual situation on a CPU.

Needs torch and tiny-llm. Every sequence has the same length, so nothing is padding.
"""

from __future__ import annotations

import argparse
import statistics
import time
from pathlib import Path

import numpy as np

from llm_inference_server.tinyllm import TinyLLMRuntime


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--length", type=int, default=64, help="tokens in every sequence")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=40)
    args = parser.parse_args()

    runtime = TinyLLMRuntime.load(args.checkpoint, threads=args.threads)
    rng = np.random.default_rng(0)
    sizes = (1, 2, 4, 8, 16, 32)
    medians = []
    print(f"{args.length} tokens per sequence, {args.threads} threads, median of {args.repeats}")
    print("| Batch | Step ms | ms per sequence | Sequences per second | Against batch 1 |")
    print("|---|---|---|---|---|")
    for size in sizes:
        batch = rng.integers(0, runtime.vocab_size, size=(size, args.length)).tolist()
        for _ in range(5):
            runtime.step(batch)
        times = []
        for _ in range(args.repeats):
            started = time.perf_counter()
            runtime.step(batch)
            times.append(time.perf_counter() - started)
        medians.append(statistics.median(times))
        rate = size / medians[-1]
        print(
            f"| {size} | {medians[-1] * 1000:.2f} | {medians[-1] * 1000 / size:.2f} "
            f"| {rate:,.0f} | {rate / (1 / medians[0]):.1f}x |"
        )
    slope, fixed = np.polyfit(sizes, medians, 1)
    print(
        f"\nFitted: step = {fixed * 1000:.2f} ms + {slope * 1000:.2f} ms per sequence. "
        f"The fixed part equals the cost of {fixed / slope:.1f} sequences."
    )


if __name__ == "__main__":
    main()
