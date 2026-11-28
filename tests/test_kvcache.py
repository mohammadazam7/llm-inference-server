import random

import pytest

from llm_inference_server.kvcache import PagedCache, PoolExhausted


def test_a_sequence_takes_blocks_only_as_it_crosses_a_block_boundary() -> None:
    cache = PagedCache(blocks=8, block_tokens=4)
    cache.open("a", tokens=5)  # 5 tokens need 2 blocks
    assert len(cache.owned("a")) == 2 and cache.free_blocks == 6
    for expected_blocks in (2, 2, 2, 3):  # tokens 6, 7, 8 fit; token 9 opens a third block
        cache.append("a")
        assert len(cache.owned("a")) == expected_blocks
    assert cache.length("a") == 9
    cache.check()


def test_growing_never_moves_what_is_already_stored() -> None:
    cache = PagedCache(blocks=16, block_tokens=4)
    cache.open("a", tokens=6)
    cache.open("b", tokens=3)
    before = [cache.locate("a", p) for p in range(6)]
    for _ in range(20):
        cache.append("a")
        cache.append("b")
    assert [cache.locate("a", p) for p in range(6)] == before
    cache.check()


def test_every_token_has_its_own_slot() -> None:
    cache = PagedCache(blocks=10, block_tokens=3)
    cache.open("a", tokens=7)
    cache.open("b", tokens=8)
    slots = [cache.locate(s, p) for s in ("a", "b") for p in range(cache.length(s))]
    assert len(slots) == len(set(slots)) == 15
    assert all(0 <= offset < 3 for _, offset in slots)
    with pytest.raises(IndexError):
        cache.locate("a", 7)


def test_closing_a_sequence_frees_its_blocks_for_any_other() -> None:
    cache = PagedCache(blocks=4, block_tokens=4)
    cache.open("a", tokens=8)
    cache.open("b", tokens=8)
    assert cache.free_blocks == 0
    with pytest.raises(PoolExhausted, match="1 blocks needed for 'b', 0 free"):
        cache.append("b")
    assert cache.close("a") == 2
    cache.append("b")
    assert cache.length("b") == 9 and "a" not in cache and "b" in cache
    cache.check()


def test_a_request_that_does_not_fit_takes_nothing() -> None:
    cache = PagedCache(blocks=3, block_tokens=4)
    cache.open("a", tokens=4)
    with pytest.raises(PoolExhausted):
        cache.open("b", tokens=12)  # needs 3, only 2 free
    assert "b" not in cache and cache.free_blocks == 2
    cache.open("c", tokens=5)
    with pytest.raises(PoolExhausted):
        cache.append("c", tokens=4)  # would need a third block for c
    assert cache.length("c") == 5 and len(cache.owned("c")) == 2
    cache.check()


def test_usage_counts_the_unfilled_tails() -> None:
    cache = PagedCache(blocks=10, block_tokens=8)
    assert cache.usage().fill == 1.0  # nothing owned, nothing wasted
    cache.open("a", tokens=9)  # 2 blocks, 16 slots, 9 used
    cache.open("b", tokens=8)  # 1 block, full
    usage = cache.usage()
    assert (usage.used_blocks, usage.free_blocks, usage.tokens, usage.sequences) == (3, 7, 17, 2)
    assert usage.unused_slots == 7
    assert usage.fill == pytest.approx(17 / 24)
    assert cache.needed_to_grow("a", 7) == 0 and cache.needed_to_grow("a", 8) == 1
    assert cache.needed_to_grow("b") == 1


def test_the_peak_is_remembered_after_memory_is_freed() -> None:
    cache = PagedCache(blocks=10, block_tokens=2)
    cache.open("a", tokens=10)
    cache.open("b", tokens=4)
    cache.close("a")
    assert cache.usage().used_blocks == 2 and cache.peak_used_blocks == 7


def test_the_books_balance_through_a_long_random_workload() -> None:
    rng = random.Random(7)
    cache = PagedCache(blocks=40, block_tokens=5)
    live: dict[str, int] = {}
    refused = 0
    for step in range(3000):
        action = rng.random()
        try:
            if action < 0.25 or not live:
                name = f"s{step}"
                tokens = rng.randint(0, 30)
                cache.open(name, tokens)
                live[name] = tokens
            elif action < 0.85:
                name = rng.choice(sorted(live))
                more = rng.randint(1, 6)
                cache.append(name, more)
                live[name] += more
            else:
                name = rng.choice(sorted(live))
                cache.close(name)
                del live[name]
        except PoolExhausted:
            refused += 1
        cache.check()
        usage = cache.usage()
        assert usage.tokens == sum(live.values()) and usage.sequences == len(live)
        assert usage.used_blocks + usage.free_blocks == 40
    assert refused > 0  # the pool did fill up, so refusal was exercised
    for name in list(live):
        cache.close(name)
    assert cache.free_blocks == 40


def test_bad_calls_are_refused() -> None:
    with pytest.raises(ValueError, match="at least one block"):
        PagedCache(blocks=0)
    with pytest.raises(ValueError, match="at least one block"):
        PagedCache(blocks=4, block_tokens=0)
    cache = PagedCache(blocks=4)
    cache.open("a")
    with pytest.raises(ValueError, match="already in the cache"):
        cache.open("a")
    with pytest.raises(ValueError, match="negative"):
        cache.open("b", tokens=-1)
    with pytest.raises(ValueError, match="at least one token"):
        cache.append("a", tokens=0)
    with pytest.raises(KeyError):
        cache.close("nobody")
