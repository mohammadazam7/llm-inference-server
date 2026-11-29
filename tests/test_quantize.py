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
