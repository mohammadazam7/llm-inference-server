"""Weights as small integers: what it saves and what it costs.

A float32 weight takes four bytes. Stored as an 8-bit integer with one float scale it
takes one, and the model moves a quarter of the memory through the cache for every
token. The price is rounding error, and how large that is depends on a choice this
module makes explicit:

``per tensor``
    One scale for the whole matrix: ``scale = largest absolute weight / 127``. Simple,
    and wasteful when rows differ in size, because a row of small weights is rounded on
    a grid sized for the largest row.

``per channel``
    One scale for each output row. Every row uses the full integer range, at the cost
    of one more float per row.

Quantization here is symmetric (zero maps to zero, no offset), which keeps a matrix
product exact in integers up to the scale: ``x @ W.T == (x @ Q.T) * scale``.

Only storage and accuracy are covered. Whether integer arithmetic is also faster depends
on kernels this project does not have yet; numpy has no 8-bit matrix product, so no
speed is claimed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


class QuantizeError(ValueError):
    """The weights cannot be quantized as asked."""


@dataclass(frozen=True)
class Quantized:
    values: np.ndarray  # int8, the shape of the original weights
    scale: np.ndarray  # float32; one value, or one per row of ``values``
    bits: int

    @property
    def per_channel(self) -> bool:
        return self.scale.size > 1

    @property
    def nbytes(self) -> int:
        """Bytes to store the weights at ``bits`` each, rounded up, plus the scales.
        This is the size of what :func:`pack` writes after its small header; in memory
        ``values`` is one byte each whatever the bit width."""
        return (self.values.size * self.bits + 7) // 8 + int(self.scale.nbytes)

    def dequantize(self) -> np.ndarray:
        """The float32 weights these integers stand for."""
        scale = self.scale.reshape(-1, *([1] * (self.values.ndim - 1)))
        return np.asarray(self.values.astype(np.float32) * scale, dtype=np.float32)

    def linear(self, x: np.ndarray) -> np.ndarray:
        """``x @ W.T`` computed on the integers, with the scale applied once at the end."""
        if self.values.ndim != 2:
            raise QuantizeError("linear needs a matrix of weights")
        products = np.asarray(x, dtype=np.float32) @ self.values.astype(np.float32).T
        return np.asarray(products * self.scale.reshape(1, -1), dtype=np.float32)


MAGIC = b"QW01"


def pack(quantized: Quantized) -> bytes:
    """The quantized weights as bytes, at ``bits`` per weight.

    Layout: 4 bytes of magic, the bit width, the number of dimensions and the number of
    scales (one byte, one byte, four bytes), each dimension as four bytes, the float32
    scales, then the integers packed end to end, least significant bit first, each
    stored as ``value + 2**(bits - 1)`` so that it is non-negative. All little-endian.
    The payload after the header is exactly ``Quantized.nbytes`` long.
    """
    values, bits = quantized.values, quantized.bits
    header = MAGIC + bytes([bits, values.ndim]) + np.uint32(quantized.scale.size).tobytes()
    header += np.asarray(values.shape, dtype="<u4").tobytes()
    shifted = (values.astype(np.int16) + 2 ** (bits - 1)).astype(np.uint8).reshape(-1)
    # One row of bits per weight, lowest bit first, then all rows end to end.
    as_bits = (shifted[:, None] >> np.arange(bits, dtype=np.uint8)) & 1
    packed = np.packbits(as_bits.reshape(-1), bitorder="little")
    return header + quantized.scale.astype("<f4").tobytes() + packed.tobytes()


def unpack(data: bytes) -> Quantized:
    """The inverse of :func:`pack`. Refuses bytes that are not a packed tensor or whose
    length does not match their own header."""
    if len(data) < 10 or data[:4] != MAGIC:
        raise QuantizeError("these bytes are not packed weights")
    bits, ndim = data[4], data[5]
    scales = int(np.frombuffer(data, dtype="<u4", count=1, offset=6)[0])
    if not 2 <= bits <= 8 or ndim < 1:
        raise QuantizeError("the header of the packed weights is damaged")
    start = 10 + 4 * ndim
    if len(data) < start:
        raise QuantizeError("the packed weights are cut short")
    shape = tuple(int(n) for n in np.frombuffer(data, dtype="<u4", count=ndim, offset=10))
    count = int(np.prod(shape))
    body = (count * bits + 7) // 8
    if scales not in (1, shape[0]) or len(data) != start + 4 * scales + body:
        raise QuantizeError("the packed weights do not match their header")
    scale = np.frombuffer(data, dtype="<f4", count=scales, offset=start).astype(np.float32)
    raw = np.frombuffer(data, dtype=np.uint8, count=body, offset=start + 4 * scales)
    as_bits = np.unpackbits(raw, bitorder="little", count=count * bits).reshape(count, bits)
    shifted = (as_bits.astype(np.int16) << np.arange(bits, dtype=np.int16)).sum(axis=1)
    values = (shifted - 2 ** (bits - 1)).astype(np.int8).reshape(shape)
    return Quantized(values, scale, bits)


def quantize(weights: np.ndarray, *, per_channel: bool = False, bits: int = 8) -> Quantized:
    """Round ``weights`` to signed integers of ``bits`` bits (2 to 8), symmetric about zero.

    With ``per_channel`` each row (the first axis) gets its own scale. A row, or a tensor,
    that is all zeros gets a scale of 1 and stays all zeros.
    """
    values = np.asarray(weights, dtype=np.float32)
    if not 2 <= bits <= 8:
        raise QuantizeError("bits must be between 2 and 8")
    if values.ndim < 1 or values.size == 0:
        raise QuantizeError("weights must be a non-empty array")
    if not np.isfinite(values).all():
        raise QuantizeError("weights hold a value that is not finite")
    if per_channel and values.ndim < 2:
        raise QuantizeError("per-channel quantization needs at least two dimensions")
    top = 2 ** (bits - 1) - 1  # 127 for 8 bits; -128 is never used, so the range is symmetric
    if per_channel:
        largest = np.abs(values).reshape(len(values), -1).max(axis=1)
    else:
        largest = np.abs(values).max(keepdims=True).reshape(1)
    scale = np.where(largest > 0, largest / top, 1.0).astype(np.float32)
    shaped = scale.reshape(-1, *([1] * (values.ndim - 1)))
    integers = np.clip(np.rint(values / shaped), -top, top).astype(np.int8)
    return Quantized(integers, scale, bits)


def relative_error(weights: np.ndarray, quantized: Quantized) -> float:
    """Size of the rounding error relative to the weights: ``|W - W'| / |W|`` in the
    Frobenius norm. 0 for all-zero weights."""
    values = np.asarray(weights, dtype=np.float32)
    norm = float(np.linalg.norm(values))
    return float(np.linalg.norm(values - quantized.dequantize())) / norm if norm > 0 else 0.0


def worst_row_error(weights: np.ndarray, quantized: Quantized) -> float:
    """The largest relative error of any single row. This is where one scale for the
    whole matrix hurts: a small row can lose most of its content."""
    values = np.asarray(weights, dtype=np.float32).reshape(len(weights), -1)
    restored = quantized.dequantize().reshape(len(values), -1)
    norms = np.linalg.norm(values, axis=1)
    errors = np.linalg.norm(values - restored, axis=1)
    return float(np.max(np.where(norms > 0, errors / np.where(norms > 0, norms, 1.0), 0.0)))
