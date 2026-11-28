"""The batcher under a memory limit: both admission policies, and what never changes."""

from collections import Counter

import pytest

from llm_inference_server.baseline import Request, serve_one_at_a_time
from llm_inference_server.clock import VirtualClock
from llm_inference_server.kvcache import PagedCache
from llm_inference_server.loadtest import poisson
from llm_inference_server.runtime import SimulatedRuntime
from llm_inference_server.scheduler import ContinuousBatcher, serve_continuous


def fresh() -> tuple[SimulatedRuntime, VirtualClock]:
    clock = VirtualClock()
    return SimulatedRuntime(clock, step_cost=1.0, per_sequence_cost=0.0), clock


def request(name: str, prompt: int, new_tokens: int, arrival: float = 0.0) -> Request:
    return Request(name, tuple(range(1, prompt + 1)), new_tokens, arrival=arrival)


def traffic() -> list[Request]:
    requests = poisson(rate=30, count=50, seed=11)
    return [
        Request(
            r.request_id, r.prompt, r.max_new_tokens, r.arrival, stop_token=7 if i % 3 else None
        )
        for i, r in enumerate(requests)
    ]


def expected(requests: list[Request]) -> dict[str, tuple[int, ...]]:
    runtime, clock = fresh()
    return {c.request_id: c.tokens for c in serve_one_at_a_time(runtime, requests, clock)}


def drain(batcher: ContinuousBatcher, requests: list[Request]) -> dict[str, list[int]]:
    """Submit everything, step to the end, check the cache after every step."""
    got: dict[str, list[int]] = {r.request_id: [] for r in requests}
    for r in requests:
        batcher.submit(r)
    steps = 0
    while not batcher.idle:
        for event in batcher.step().events:
            if event.token is not None:
                got[event.request_id].append(event.token)
        if batcher.cache is not None:
            batcher.cache.check()
            assert batcher.cache.usage().sequences == len(batcher.active)
        steps += 1
        assert steps < 100_000, "the batcher stopped making progress"
    return got


@pytest.mark.parametrize("policy", ["reserve", "optimistic"])
@pytest.mark.parametrize("blocks", [50, 100, 400])
def test_a_memory_limit_never_changes_what_a_request_receives(policy: str, blocks: int) -> None:
    requests = traffic()
    runtime, _ = fresh()
    cache = PagedCache(blocks=blocks, block_tokens=8)
    batcher = ContinuousBatcher(runtime, max_batch=8, cache=cache, policy=policy)
    got = drain(batcher, requests)
    assert {k: tuple(v) for k, v in got.items()} == expected(requests)
    assert cache.free_blocks == blocks  # everything was given back
    assert cache.peak_used_blocks <= blocks


def test_reserving_never_preempts_and_optimism_does_under_pressure() -> None:
    requests = traffic()
    counters = {}
    for policy in ("reserve", "optimistic"):
        runtime, _ = fresh()
        batcher = ContinuousBatcher(
            runtime, max_batch=8, cache=PagedCache(blocks=50, block_tokens=8), policy=policy
        )
        drain(batcher, requests)
        counters[policy] = (batcher.preemptions, batcher.recomputed_tokens)
    assert counters["reserve"] == (0, 0)
    preemptions, recomputed = counters["optimistic"]
    assert preemptions > 0 and recomputed > 0


def test_with_plenty_of_memory_the_cache_changes_nothing() -> None:
    requests = traffic()
    plain_runtime, plain_clock = fresh()
    plain = serve_continuous(plain_runtime, requests, plain_clock)
    for policy in ("reserve", "optimistic"):
        runtime, clock = fresh()
        batcher = ContinuousBatcher(
            runtime, cache=PagedCache(blocks=10_000, block_tokens=8), policy=policy
        )
        assert serve_continuous(runtime, requests, clock, batcher=batcher) == plain
        assert batcher.preemptions == 0


def test_reserve_admits_only_what_can_finish_in_the_worst_case() -> None:
    # Each request can need 4 + 12 = 16 tokens, 2 blocks of 8. A pool of 5 holds two.
    runtime, _ = fresh()
    batcher = ContinuousBatcher(runtime, cache=PagedCache(blocks=5, block_tokens=8))
    for name in "abc":
        batcher.submit(request(name, prompt=4, new_tokens=12))
    first = batcher.step()
    assert first.admitted == ("a", "b") and batcher.waiting == ("c",)
    # Only 2 blocks are in use, but the other 2 are promised to a and b.
    assert batcher.cache is not None and batcher.cache.usage().used_blocks == 2
    for _ in range(11):
        assert batcher.step().admitted == ()
    assert batcher.active == ()  # a and b finished on step 12
    assert batcher.step().admitted == ("c",)  # and c takes their place on the next


def test_optimistic_admits_on_the_prompt_and_preempts_the_newest_when_full() -> None:
    runtime, _ = fresh()
    cache = PagedCache(blocks=5, block_tokens=8)
    batcher = ContinuousBatcher(runtime, cache=cache, policy="optimistic")
    requests = [request(name, prompt=4, new_tokens=12) for name in "abc"]
    got = drain(batcher, requests)
    assert {k: tuple(v) for k, v in got.items()} == expected(requests)
    # All three start at once in 3 blocks. When each needs a second block there are
    # only 2 left, so the newest, c, is preempted once and starts over later.
    assert batcher.preemptions == 1
    assert (
        batcher.recomputed_tokens == 4
    )  # c had produced 4 tokens (8 slots) when it lost its block
    assert all(Counter(tokens).total() == 12 for tokens in got.values())


def test_the_queue_is_not_jumped_by_a_request_that_would_fit() -> None:
    runtime, _ = fresh()
    batcher = ContinuousBatcher(runtime, cache=PagedCache(blocks=6, block_tokens=8))
    batcher.submit(request("running", prompt=8, new_tokens=24))  # reserves 4 of 6 blocks
    batcher.step()
    batcher.submit(request("large", prompt=8, new_tokens=24))  # needs 4, only 2 unpromised
    batcher.submit(request("small", prompt=1, new_tokens=1))  # would fit in 1
    result = batcher.step()
    assert result.admitted == () and batcher.waiting == ("large", "small")


def test_a_request_too_large_for_the_whole_pool_is_refused_at_the_door() -> None:
    runtime, _ = fresh()
    for policy in ("reserve", "optimistic"):
        batcher = ContinuousBatcher(
            runtime, cache=PagedCache(blocks=2, block_tokens=8), policy=policy
        )
        with pytest.raises(ValueError, match="can need 3 blocks, the pool has 2"):
            batcher.submit(request("huge", prompt=10, new_tokens=10))
        assert batcher.idle
    with pytest.raises(ValueError, match="policy must be one of reserve, optimistic"):
        ContinuousBatcher(runtime, policy="hopeful")


def test_cancelling_gives_the_memory_back_in_the_same_step() -> None:
    runtime, _ = fresh()
    cache = PagedCache(blocks=4, block_tokens=8)
    batcher = ContinuousBatcher(runtime, cache=cache)
    batcher.submit(request("a", prompt=8, new_tokens=24))  # reserves all 4 blocks
    batcher.submit(request("b", prompt=8, new_tokens=24))
    batcher.step()
    assert batcher.active == ("a",) and batcher.waiting == ("b",)
    batcher.cancel("a")
    result = batcher.step()
    assert result.admitted == ("b",) and "a" not in cache
    cache.check()


def test_a_preempted_request_reports_its_start_only_once_and_repeats_no_token() -> None:
    requests = [
        request(name, prompt=4, new_tokens=12, arrival=i * 0.01) for i, name in enumerate("abc")
    ]
    runtime, clock = fresh()
    batcher = ContinuousBatcher(
        runtime, cache=PagedCache(blocks=5, block_tokens=8), policy="optimistic"
    )
    done = {c.request_id: c for c in serve_continuous(runtime, requests, clock, batcher=batcher)}
    assert batcher.preemptions == 1
    assert {k: c.tokens for k, c in done.items()} == expected(requests)
    # c was admitted at the first step boundary after it arrived, and that stays its start.
    assert done["c"].started == done["b"].started
    assert done["c"].finished > done["a"].finished  # it paid for the preemption in time
