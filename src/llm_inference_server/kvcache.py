"""A paged cache: who owns which block of a fixed pool.

A decoder keeps keys and values for every token it has processed, so that producing the
next token does not redo the whole sequence. One contiguous buffer per sequence is the
easy way to store them, and it has two costs: a sequence that outgrows its buffer has to
be copied to a bigger one, and buffers of mixed sizes leave holes nothing else fits in.

Here memory is one pool of equal blocks, each holding ``block_tokens`` tokens. A sequence
owns a list of blocks, in order. Growing takes a block from the free list, finishing
gives its blocks back, and nothing is ever copied or moved. Any free block fits any
sequence, so the only memory that can be wasted is the unused tail of each sequence's
last block.

This module is the bookkeeping: it decides ownership and never touches tensors, so the
scheduler can be tested against it without a model. A real runtime indexes its key and
value arrays with the (block, offset) pairs that ``locate`` returns.
"""

from __future__ import annotations

from dataclasses import dataclass


class PoolExhausted(RuntimeError):
    """There are not enough free blocks for what was asked."""


@dataclass(frozen=True)
class Usage:
    blocks: int  # in the pool
    used_blocks: int
    tokens: int  # stored across all sequences
    sequences: int
    block_tokens: int

    @property
    def free_blocks(self) -> int:
        return self.blocks - self.used_blocks

    @property
    def unused_slots(self) -> int:
        """Token slots in blocks that are owned but not filled yet: the tails."""
        return self.used_blocks * self.block_tokens - self.tokens

    @property
    def fill(self) -> float:
        """The share of owned slots that hold a token; 1.0 means no tail is wasted."""
        owned = self.used_blocks * self.block_tokens
        return self.tokens / owned if owned else 1.0


class PagedCache:
    def __init__(self, blocks: int, block_tokens: int = 16) -> None:
        if blocks < 1 or block_tokens < 1:
            raise ValueError("the pool needs at least one block of at least one token")
        self.blocks = blocks
        self.block_tokens = block_tokens
        # A stack: the block freed last is reused first, which keeps recently touched
        # memory in use.
        self._free = list(range(blocks - 1, -1, -1))
        self._owned: dict[str, list[int]] = {}
        self._length: dict[str, int] = {}
        self.peak_used_blocks = 0

    def blocks_for(self, tokens: int) -> int:
        """Blocks needed to hold ``tokens`` tokens."""
        return -(-tokens // self.block_tokens)

    @property
    def free_blocks(self) -> int:
        return len(self._free)

    def length(self, sequence: str) -> int:
        return self._length[sequence]

    def owned(self, sequence: str) -> tuple[int, ...]:
        return tuple(self._owned[sequence])

    def __contains__(self, sequence: str) -> bool:
        return sequence in self._owned

    def needed_to_grow(self, sequence: str, tokens: int = 1) -> int:
        """New blocks ``sequence`` would take to hold ``tokens`` more tokens."""
        target = self.blocks_for(self._length[sequence] + tokens)
        return max(0, target - len(self._owned[sequence]))

    def open(self, sequence: str, tokens: int = 0) -> None:
        """Start a sequence, with room for ``tokens`` tokens (its prompt) at once.

        Either the whole prompt fits or nothing is taken: a half-admitted sequence
        would hold blocks it cannot use.
        """
        if sequence in self._owned:
            raise ValueError(f"sequence {sequence!r} is already in the cache")
        if tokens < 0:
            raise ValueError("a sequence cannot have a negative number of tokens")
        need = self.blocks_for(tokens)
        if need > len(self._free):
            raise PoolExhausted(f"{need} blocks needed for {sequence!r}, {len(self._free)} free")
        self._owned[sequence] = [self._free.pop() for _ in range(need)]
        self._length[sequence] = tokens
        self._note_peak()

    def append(self, sequence: str, tokens: int = 1) -> None:
        """Record ``tokens`` more tokens for ``sequence``, taking blocks as needed.
        All or nothing, like ``open``."""
        if tokens < 1:
            raise ValueError("append at least one token")
        need = self.needed_to_grow(sequence, tokens)
        if need > len(self._free):
            raise PoolExhausted(f"{need} blocks needed for {sequence!r}, {len(self._free)} free")
        self._owned[sequence].extend(self._free.pop() for _ in range(need))
        self._length[sequence] += tokens
        self._note_peak()

    def close(self, sequence: str) -> int:
        """Give every block of ``sequence`` back. Returns how many were freed."""
        blocks = self._owned.pop(sequence)
        del self._length[sequence]
        self._free.extend(reversed(blocks))
        return len(blocks)

    def locate(self, sequence: str, position: int) -> tuple[int, int]:
        """The block and the offset inside it where token ``position`` is stored."""
        if not 0 <= position < self._length[sequence]:
            raise IndexError(f"{sequence!r} has no token {position}")
        return self._owned[sequence][position // self.block_tokens], position % self.block_tokens

    def usage(self) -> Usage:
        return Usage(
            blocks=self.blocks,
            used_blocks=self.blocks - len(self._free),
            tokens=sum(self._length.values()),
            sequences=len(self._owned),
            block_tokens=self.block_tokens,
        )

    def check(self) -> None:
        """Raise AssertionError if the bookkeeping is inconsistent. Cheap enough to call
        after every step in tests."""
        owned = [b for blocks in self._owned.values() for b in blocks]
        assert len(owned) == len(set(owned)), "a block is owned twice"
        assert not set(owned) & set(self._free), "a block is both owned and free"
        assert len(self._free) == len(set(self._free)), "a block is on the free list twice"
        assert sorted(owned + self._free) == list(range(self.blocks)), "a block was lost"
        for sequence, blocks in self._owned.items():
            assert len(blocks) == self.blocks_for(self._length[sequence]), sequence

    def _note_peak(self) -> None:
        self.peak_used_blocks = max(self.peak_used_blocks, self.blocks - len(self._free))
