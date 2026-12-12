"""Replay a schedule of requests against a server and measure what clients experience.

A schedule is a seeded list of requests with arrival times, prompt lengths and output
lengths, so two servers can be compared on exactly the same traffic. The report gives
the numbers that matter to a client and to whoever pays for the hardware:

- time to first token (TTFT), from arrival, so waiting in the queue counts
- request latency, from arrival to the last token
- throughput, generated tokens per second of wall time from first arrival to last finish

Percentiles use the nearest-rank method, so a reported p95 is a latency some request
actually had.
"""

from __future__ import annotations

import argparse
import math
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import partial

from llm_inference_server.baseline import Completion, Request, serve_one_at_a_time
from llm_inference_server.clock import VirtualClock
from llm_inference_server.kvcache import PagedCache
from llm_inference_server.runtime import SimulatedRuntime
from llm_inference_server.scheduler import (
    POLICIES,
    ContinuousBatcher,
    serve_continuous,
    serve_static_batches,
)

Server = Callable[[SimulatedRuntime, Sequence[Request], VirtualClock], list[Completion]]


@dataclass(frozen=True)
class Traffic:
    """What the requests look like; arrival times come from the schedule functions."""

    prompt_tokens: tuple[int, int] = (16, 128)
    new_tokens: tuple[int, int] = (16, 256)
    vocab_size: int = 256


DEFAULT_TRAFFIC = Traffic()


def _requests(arrivals: Sequence[float], traffic: Traffic, rng: random.Random) -> list[Request]:
    requests = []
    for i, arrival in enumerate(arrivals):
        prompt = tuple(
            rng.randrange(traffic.vocab_size) for _ in range(rng.randint(*traffic.prompt_tokens))
        )
        requests.append(
            Request(f"r{i:05d}", prompt, rng.randint(*traffic.new_tokens), arrival=arrival)
        )
    return requests


def poisson(
    rate: float, count: int, seed: int = 0, traffic: Traffic = DEFAULT_TRAFFIC
) -> list[Request]:
    """``count`` requests arriving at random at ``rate`` per second on average."""
    if rate <= 0 or count <= 0:
        raise ValueError("rate and count must be positive")
    rng = random.Random(seed)
    now = 0.0
    arrivals = []
    for _ in range(count):
        now += rng.expovariate(rate)
        arrivals.append(now)
    return _requests(arrivals, traffic, rng)


def constant(
    rate: float, count: int, seed: int = 0, traffic: Traffic = DEFAULT_TRAFFIC
) -> list[Request]:
    """``count`` requests evenly spaced at ``rate`` per second."""
    if rate <= 0 or count <= 0:
        raise ValueError("rate and count must be positive")
    return _requests([i / rate for i in range(count)], traffic, random.Random(seed))


def burst(count: int, seed: int = 0, traffic: Traffic = DEFAULT_TRAFFIC) -> list[Request]:
    """``count`` requests all arriving at once, the worst case for a queue."""
    if count <= 0:
        raise ValueError("count must be positive")
    return _requests([0.0] * count, traffic, random.Random(seed))


def percentile(values: Sequence[float], q: float) -> float:
    """Nearest-rank percentile: the smallest value with at least q percent at or below it."""
    if not values:
        raise ValueError("no values")
    if not 0 < q <= 100:
        raise ValueError("q must be in (0, 100]")
    ordered = sorted(values)
    return ordered[max(0, math.ceil(q / 100 * len(ordered)) - 1)]


@dataclass(frozen=True)
class Report:
    requests: int
    tokens: int
    duration: float
    ttft_p50: float
    ttft_p95: float
    latency_p50: float
    latency_p95: float

    @property
    def tokens_per_second(self) -> float:
        return self.tokens / self.duration if self.duration > 0 else 0.0

    def table(self) -> str:
        rows = [
            ("requests", f"{self.requests}"),
            ("generated tokens", f"{self.tokens}"),
            ("throughput", f"{self.tokens_per_second:.1f} tokens/s"),
            ("TTFT p50 / p95", f"{self.ttft_p50:.3f} s / {self.ttft_p95:.3f} s"),
            ("latency p50 / p95", f"{self.latency_p50:.3f} s / {self.latency_p95:.3f} s"),
        ]
        width = max(len(name) for name, _ in rows)
        return "\n".join(f"{name:<{width}}  {value}" for name, value in rows)


def report(completions: Sequence[Completion]) -> Report:
    if not completions:
        raise ValueError("no completions to report on")
    start = min(c.arrival for c in completions)
    end = max(c.finished for c in completions)
    ttft = [c.time_to_first_token for c in completions]
    latency = [c.latency for c in completions]
    return Report(
        requests=len(completions),
        tokens=sum(len(c.tokens) for c in completions),
        duration=end - start,
        ttft_p50=percentile(ttft, 50),
        ttft_p95=percentile(ttft, 95),
        latency_p50=percentile(latency, 50),
        latency_p95=percentile(latency, 95),
    )


def run(
    server: Server,
    requests: Sequence[Request],
    *,
    step_cost: float = 0.010,
    per_sequence_cost: float = 0.002,
) -> Report:
    """Serve ``requests`` with a fresh simulated model and clock, and report."""
    clock = VirtualClock()
    runtime = SimulatedRuntime(clock, step_cost=step_cost, per_sequence_cost=per_sequence_cost)
    completions = server(runtime, requests, clock)
    if len(completions) != len(requests):
        raise RuntimeError(f"server returned {len(completions)} of {len(requests)} requests")
    return report(completions)


@dataclass
class MemoryLimited:
    """The continuous server with a paged cache of ``pool_blocks`` blocks. It keeps the
    batcher of its last run so the cache counters can be read afterwards."""

    pool_blocks: int
    block_tokens: int = 16
    policy: str = "reserve"
    max_batch: int = 8
    batcher: ContinuousBatcher | None = field(default=None, init=False)

    def __call__(
        self, runtime: SimulatedRuntime, requests: Sequence[Request], clock: VirtualClock
    ) -> list[Completion]:
        cache = PagedCache(self.pool_blocks, self.block_tokens)
        self.batcher = ContinuousBatcher(
            runtime, max_batch=self.max_batch, cache=cache, policy=self.policy
        )
        return serve_continuous(runtime, requests, clock, batcher=self.batcher)

    def memory_lines(self, generated_tokens: int) -> str:
        """What the cache did in the last run, in the layout of ``Report.table``."""
        batcher = self.batcher
        if batcher is None or batcher.cache is None:
            raise RuntimeError("no run to report on yet")
        share = batcher.recomputed_tokens / generated_tokens if generated_tokens else 0.0
        rows = [
            ("cache policy", self.policy),
            ("peak memory", f"{batcher.cache.peak_used_blocks} of {self.pool_blocks} blocks"),
            ("preemptions", f"{batcher.preemptions}"),
            ("recomputed tokens", f"{batcher.recomputed_tokens} ({share:.1%} of generated)"),
        ]
        width = max(len(name) for name, _ in rows)
        return "\n".join(f"{name:<{width}}  {value}" for name, value in rows)


SERVERS = ("one-at-a-time", "static-batch", "continuous")


def server(name: str, max_batch: int = 8) -> Server:
    """The server called ``name``; the batching ones hold at most ``max_batch`` sequences."""
    if name == "one-at-a-time":
        return serve_one_at_a_time
    if name == "static-batch":
        return partial(serve_static_batches, batch_size=max_batch)
    if name == "continuous":
        return partial(serve_continuous, max_batch=max_batch)
    raise ValueError(f"unknown server {name!r}; choose from {', '.join(SERVERS)}")


def comparison(results: dict[str, Report]) -> str:
    """One row per server, so the same traffic can be read across them."""
    header = ("server", "tokens/s", "TTFT p50", "TTFT p95", "latency p50", "latency p95")
    rows = [header] + [
        (
            name,
            f"{r.tokens_per_second:.1f}",
            f"{r.ttft_p50:.3f} s",
            f"{r.ttft_p95:.3f} s",
            f"{r.latency_p50:.3f} s",
            f"{r.latency_p95:.3f} s",
        )
        for name, r in results.items()
    ]
    widths = [max(len(row[i]) for row in rows) for i in range(len(header))]
    return "\n".join(
        "  ".join(
            cell.ljust(width) if i == 0 else cell.rjust(width)
            for i, (cell, width) in enumerate(zip(row, widths, strict=True))
        )
        for row in rows
    )


RATES = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 16.0, 20.0, 24.0, 32.0)


def capacity(
    server: Server,
    max_ttft_p95: float,
    *,
    rates: Sequence[float] = RATES,
    requests: int = 200,
    seed: int = 0,
    step_cost: float = 0.010,
    per_sequence_cost: float = 0.002,
) -> tuple[float | None, dict[float, Report]]:
    """The highest Poisson rate at which time to first token stays within a target.

    Rates are tried from the lowest up, each with the same seed, and the answer is the
    last rate before the first one whose TTFT p95 exceeds ``max_ttft_p95``; ``None``
    when even the lowest misses it. Stopping at the first miss means a lucky pass at a
    higher rate is never reported. Throughput says how much a server can do; this says
    how much it can take while still answering promptly.
    """
    if max_ttft_p95 <= 0:
        raise ValueError("the TTFT target must be positive")
    best: float | None = None
    tried: dict[float, Report] = {}
    for rate in sorted(rates):
        result = run(
            server,
            poisson(rate, requests, seed),
            step_cost=step_cost,
            per_sequence_cost=per_sequence_cost,
        )
        tried[rate] = result
        if result.ttft_p95 > max_ttft_p95:
            break
        best = rate
    return best, tried


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="llm-loadtest", description="Replay seeded traffic against a simulated server."
    )
    parser.add_argument("--server", choices=[*SERVERS, "all"], default="one-at-a-time")
    parser.add_argument("--max-batch", type=int, default=8, help="sequences per forward pass")
    parser.add_argument(
        "--pool-blocks",
        type=int,
        default=None,
        help="limit the continuous server to a paged cache of this many blocks",
    )
    parser.add_argument("--block-tokens", type=int, default=16, help="tokens per cache block")
    parser.add_argument("--cache-policy", choices=POLICIES, default="reserve")
    parser.add_argument("--schedule", choices=["poisson", "constant", "burst"], default="poisson")
    parser.add_argument("--rate", type=float, default=2.0, help="requests per second")
    parser.add_argument("--requests", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--step-cost", type=float, default=0.010, help="seconds per forward pass")
    parser.add_argument(
        "--per-sequence-cost", type=float, default=0.002, help="extra seconds per batched sequence"
    )
    parser.add_argument(
        "--max-ttft-p95",
        type=float,
        default=None,
        metavar="SECONDS",
        help="instead of one run, find the highest Poisson rate each server takes with "
        "TTFT p95 within this target",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        default=1,
        help="with --max-ttft-p95, repeat the search with this many seeds to show how "
        "much the answer depends on the arrival draw",
    )
    parser.add_argument(
        "--curve",
        action="store_true",
        help="with --max-ttft-p95, also print TTFT p95 at every rate tried, to show where "
        "each server's latency turns up",
    )
    args = parser.parse_args(argv)
    problem = (
        "--requests must be at least 1"
        if args.requests < 1
        else "--rate must be positive"
        if args.rate <= 0
        else "--max-batch must be at least 1"
        if args.max_batch < 1
        else None
    )
    if problem is not None:
        print(f"llm-loadtest: {problem}")
        return 2
    if args.max_ttft_p95 is not None:
        return _capacity(args)
    if args.schedule == "burst":
        requests = burst(args.requests, args.seed)
    elif args.schedule == "constant":
        requests = constant(args.rate, args.requests, args.seed)
    else:
        requests = poisson(args.rate, args.requests, args.seed)
    names = SERVERS if args.server == "all" else (args.server,)
    limited: MemoryLimited | None = None
    if args.pool_blocks is not None:
        limited = MemoryLimited(
            args.pool_blocks, args.block_tokens, args.cache_policy, args.max_batch
        )
    try:
        results = {
            name: run(
                limited if limited and name == "continuous" else server(name, args.max_batch),
                requests,
                step_cost=args.step_cost,
                per_sequence_cost=args.per_sequence_cost,
            )
            for name in names
        }
    except ValueError as error:  # a pool too small for one of the requests
        print(f"llm-loadtest: {error}")
        return 2
    print(f"{args.schedule} traffic, {args.requests} requests, seed {args.seed} (simulated time)")
    if args.server == "all":
        print(comparison(results))
    else:
        print(f"server {args.server}")
        print(results[args.server].table())
    if limited and "continuous" in results:
        print(limited.memory_lines(results["continuous"].tokens))
    return 0


def _capacity(args: argparse.Namespace) -> int:
    if args.max_ttft_p95 <= 0:
        print("llm-loadtest: --max-ttft-p95 must be positive")
        return 2
    if args.seeds < 1:
        print("llm-loadtest: --seeds must be at least 1")
        return 2
    names = SERVERS if args.server == "all" else (args.server,)
    print(
        f"poisson traffic, {args.requests} requests, seed {args.seed} (simulated time); "
        f"highest rate with TTFT p95 within {args.max_ttft_p95:.3f} s"
    )
    for name in names:
        best, tried = capacity(
            server(name, args.max_batch),
            args.max_ttft_p95,
            requests=args.requests,
            seed=args.seed,
            step_cost=args.step_cost,
            per_sequence_cost=args.per_sequence_cost,
        )
        if best is None:
            print(f"{name}: misses the target even at {min(RATES)} requests/s")
        else:
            at = tried[best]
            print(
                f"{name}: {best:g} requests/s "
                f"(TTFT p95 {at.ttft_p95:.3f} s, {at.tokens_per_second:.1f} tokens/s)"
            )
        if args.seeds > 1:
            answers = [best] + [
                capacity(
                    server(name, args.max_batch),
                    args.max_ttft_p95,
                    requests=args.requests,
                    seed=args.seed + i,
                    step_cost=args.step_cost,
                    per_sequence_cost=args.per_sequence_cost,
                )[0]
                for i in range(1, args.seeds)
            ]
            shown = ", ".join("misses" if a is None else f"{a:g}" for a in answers)
            print(f"  over {args.seeds} seeds: {shown} requests/s")
        if args.curve:
            for rate, result in sorted(tried.items()):
                mark = "" if result.ttft_p95 <= args.max_ttft_p95 else "  over the target"
                print(f"  {rate:>5g} req/s  TTFT p95 {result.ttft_p95:>7.3f} s{mark}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
