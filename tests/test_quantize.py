import numpy as np
import pytest

from llm_inference_server.quantize import (
    QuantizeError,
    quantize,
    relative_error,
    worst_row_error,
)


def weights(rows: int = 64, columns: int = 48, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).normal(scale=0.05, size=(rows, columns)).astype(np.float32)


def uneven(seed: int = 0) -> np.ndarray:
    """Rows whose sizes span three orders of magnitude, as layers after training often do."""
    w = weights(seed=seed)
    return w * np.logspace(-3, 0, len(w), dtype=np.float32)[:, None]


def test_integers_are_int8_within_the_symmetric_range_and_zero_stays_zero() -> None:
    w = weights()
    w[3, 4] = 0.0
    q = quantize(w)
    assert q.values.dtype == np.int8 and q.values.shape == w.shape
    assert q.values.min() >= -127 and int(np.abs(q.values).max()) == 127
    assert q.values[3, 4] == 0 and q.dequantize()[3, 4] == 0.0
    assert q.scale.shape == (1,) and not q.per_channel


def test_no_weight_moves_by_more_than_half_a_step() -> None:
    w = weights()
    for per_channel in (False, True):
        q = quantize(w, per_channel=per_channel)
        step = q.scale.reshape(-1, 1)
        assert np.all(np.abs(w - q.dequantize()) <= step / 2 + 1e-7)


def test_eight_bits_cost_about_one_percent_on_evenly_sized_weights() -> None:
    w = weights()
    error = relative_error(w, quantize(w))
    assert 0.002 < error < 0.02
    assert relative_error(w, quantize(w, bits=4)) > 10 * error  # each bit halves the step


def test_storage_is_a_quarter_of_float32_plus_the_scales() -> None:
    w = weights(64, 48)
    assert w.nbytes == 64 * 48 * 4
    assert quantize(w).nbytes == 64 * 48 + 4
    assert quantize(w, per_channel=True).nbytes == 64 * 48 + 64 * 4
    assert quantize(w, bits=4).nbytes == 64 * 48 // 2 + 4


def test_one_scale_per_row_rescues_the_small_rows() -> None:
    w = uneven()
    whole, rows = quantize(w), quantize(w, per_channel=True)
    assert rows.per_channel and rows.scale.shape == (64,)
    # Overall the two look alike, because the big rows dominate the norm...
    assert relative_error(w, rows) <= relative_error(w, whole)
    assert relative_error(w, whole) < 0.03
    # ...but the smallest rows are wiped out by a shared scale and kept by their own.
    assert worst_row_error(w, whole) > 0.9
    assert worst_row_error(w, rows) < 0.03
    assert np.all(np.abs(rows.values).max(axis=1) == 127)


def test_the_integer_product_matches_the_dequantized_weights() -> None:
    w = uneven(seed=2)
    x = np.random.default_rng(1).normal(size=(5, 48)).astype(np.float32)
    for per_channel in (False, True):
        q = quantize(w, per_channel=per_channel)
        np.testing.assert_allclose(q.linear(x), x @ q.dequantize().T, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(quantize(w, per_channel=True).linear(x), x @ w.T, atol=0.02)


def test_all_zero_weights_and_rows_survive() -> None:
    zeros = np.zeros((3, 4), dtype=np.float32)
    q = quantize(zeros, per_channel=True)
    assert not q.values.any() and np.all(q.scale == 1.0)
    assert relative_error(zeros, q) == 0.0 and worst_row_error(zeros, q) == 0.0
    w = weights(4, 4)
    w[2] = 0.0
    assert not quantize(w, per_channel=True).dequantize()[2].any()


def test_tensors_with_more_than_two_dimensions_keep_their_shape() -> None:
    w = np.random.default_rng(0).normal(size=(6, 3, 5)).astype(np.float32)
    q = quantize(w, per_channel=True)
    assert q.dequantize().shape == (6, 3, 5) and q.scale.shape == (6,)
    assert relative_error(w, q) < 0.02
    with pytest.raises(QuantizeError, match="matrix"):
        q.linear(np.ones((1, 5), dtype=np.float32))


def test_bad_requests_are_refused() -> None:
    w = weights(4, 4)
    for bits in (1, 9):
        with pytest.raises(QuantizeError, match="bits"):
            quantize(w, bits=bits)
    with pytest.raises(QuantizeError, match="non-empty"):
        quantize(np.zeros((0, 3), dtype=np.float32))
    with pytest.raises(QuantizeError, match="not finite"):
        quantize(np.array([[1.0, np.nan]], dtype=np.float32))
    with pytest.raises(QuantizeError, match="two dimensions"):
        quantize(np.ones(5, dtype=np.float32), per_channel=True)
    assert quantize(np.ones(5, dtype=np.float32)).values.tolist() == [127] * 5


def test_packing_round_trips_every_bit_width_and_scale_kind() -> None:
    from llm_inference_server.quantize import pack, unpack

    w = uneven(seed=3)
    for bits in range(2, 9):
        for per_channel in (False, True):
            q = quantize(w, per_channel=per_channel, bits=bits)
            back = unpack(pack(q))
            assert back.bits == bits and back.per_channel == per_channel
            np.testing.assert_array_equal(back.values, q.values)
            np.testing.assert_array_equal(back.scale, q.scale)
            assert back.values.dtype == np.int8 and back.scale.dtype == np.float32


def test_the_packed_size_is_the_size_that_was_claimed() -> None:
    from llm_inference_server.quantize import pack

    w = weights(64, 48)
    header = 4 + 2 + 4 + 2 * 4
    for bits, per_channel in ((8, False), (6, True), (4, False), (3, True)):
        q = quantize(w, per_channel=per_channel, bits=bits)
        assert len(pack(q)) == header + q.nbytes
    assert len(pack(quantize(w, bits=4))) < w.nbytes / 7.8  # an eighth, plus 22 bytes


def test_the_extreme_values_and_odd_sizes_survive_packing() -> None:
    from llm_inference_server.quantize import Quantized, pack, unpack

    values = np.array([[-7, 7, 0], [1, -1, 3]], dtype=np.int8)  # 6 weights of 4 bits: 3 bytes
    q = Quantized(values, np.array([0.5], dtype=np.float32), 4)
    np.testing.assert_array_equal(unpack(pack(q)).values, values)
    odd = Quantized(np.array([-3, 2, 3, -1, 0], dtype=np.int8), np.ones(1, dtype=np.float32), 3)
    assert len(pack(odd)) == 4 + 2 + 4 + 4 + 4 + 2  # 15 bits round up to 2 bytes
    np.testing.assert_array_equal(unpack(pack(odd)).values, odd.values)
    cube = quantize(np.random.default_rng(0).normal(size=(4, 3, 5)), per_channel=True, bits=5)
    assert unpack(pack(cube)).values.shape == (4, 3, 5)


def test_bytes_that_are_not_packed_weights_are_refused() -> None:
    from llm_inference_server.quantize import pack, unpack

    good = pack(quantize(weights(4, 4), bits=5))
    with pytest.raises(QuantizeError, match="not packed weights"):
        unpack(b"nope" + good[4:])
    with pytest.raises(QuantizeError, match="not packed weights"):
        unpack(b"QW")
    with pytest.raises(QuantizeError, match="do not match their header"):
        unpack(good[:-1])
    with pytest.raises(QuantizeError, match="do not match their header"):
        unpack(good + b"\x00")
    with pytest.raises(QuantizeError, match="header of the packed weights is damaged"):
        unpack(good[:4] + bytes([9]) + good[5:])
    with pytest.raises(QuantizeError, match="cut short"):
        unpack(good[:12])
