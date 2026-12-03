"""These tests need torch and tiny-llm, which this package does not depend on. They are
skipped where those are not installed, which includes this project's CI."""

import pytest

torch = pytest.importorskip("torch")
model_module = pytest.importorskip("tiny_llm.model")

from llm_inference_server.tinyllm import TinyLLMRuntime  # noqa: E402


@pytest.fixture(scope="module")
def runtime() -> TinyLLMRuntime:
    torch.manual_seed(0)
    config = model_module.ModelConfig(vocab_size=50, context=12, layers=2, heads=2, width=16)
    return TinyLLMRuntime(model_module.TinyLM(config), threads=1)


def sequences(count: int, seed: int = 0, longest: int = 12) -> list[list[int]]:
    generator = torch.Generator().manual_seed(seed)
    lengths = torch.randint(1, longest + 1, (count,), generator=generator)
    return [torch.randint(0, 50, (int(n),), generator=generator).tolist() for n in lengths]


def test_a_sequence_gets_the_same_token_in_a_batch_as_alone(runtime: TinyLLMRuntime) -> None:
    batch = sequences(16)
    assert len({len(s) for s in batch}) > 4  # the lengths really differ
    together = runtime.step(batch)
    alone = [runtime.step([sequence])[0] for sequence in batch]
    assert together == alone
    assert len(set(together)) > 1  # not a model that always says the same thing


def test_the_order_of_the_batch_does_not_change_any_answer(runtime: TinyLLMRuntime) -> None:
    batch = sequences(8, seed=1)
    forward = runtime.step(batch)
    assert runtime.step(batch[::-1]) == forward[::-1]


def test_the_answer_is_the_models_own_argmax(runtime: TinyLLMRuntime) -> None:
    sequence = sequences(1, seed=2, longest=8)[0]
    with torch.no_grad():
        logits = runtime._model(torch.tensor([sequence]))
    assert runtime.step([sequence]) == [int(logits[0, -1].argmax())]


def test_a_sequence_longer_than_the_context_keeps_its_last_tokens(runtime: TinyLLMRuntime) -> None:
    long = sequences(1, seed=3)[0] * 3
    assert len(long) > runtime.context
    assert runtime.step([long]) == runtime.step([long[-runtime.context :]])


def test_generation_through_the_runtime_is_deterministic(runtime: TinyLLMRuntime) -> None:
    def generate(prompt: list[int], steps: int) -> list[int]:
        out = list(prompt)
        for _ in range(steps):
            out.append(runtime.step([out])[0])
        return out

    assert generate([1, 2, 3], 20) == generate([1, 2, 3], 20)


def test_batch_sizes_are_recorded_and_bad_input_is_refused(runtime: TinyLLMRuntime) -> None:
    before = len(runtime.batch_sizes)
    runtime.step(sequences(3))
    assert runtime.batch_sizes[before:] == [3]
    assert (runtime.vocab_size, runtime.context) == (50, 12)
    with pytest.raises(ValueError, match="at least one sequence"):
        runtime.step([])
    with pytest.raises(ValueError, match="at least one token"):
        runtime.step([[]])
    with pytest.raises(ValueError, match="between 0 and 49"):
        runtime.step([[1, 50]])
    with pytest.raises(ValueError, match="threads"):
        TinyLLMRuntime(runtime._model, threads=0)


def test_the_continuous_batcher_returns_what_each_request_would_get_alone(
    runtime: TinyLLMRuntime,
) -> None:
    from llm_inference_server.baseline import Request
    from llm_inference_server.clock import VirtualClock
    from llm_inference_server.scheduler import serve_continuous

    prompts = sequences(7, seed=5, longest=6)
    requests = [
        Request(f"r{i}", tuple(prompt), max_new_tokens=3 + i % 4, arrival=0.01 * i)
        for i, prompt in enumerate(prompts)
    ]
    done = {
        c.request_id: c for c in serve_continuous(runtime, requests, VirtualClock(), max_batch=4)
    }
    assert max(runtime.batch_sizes) > 1  # requests really shared forward passes
    for request in requests:
        alone = list(request.prompt)
        for _ in range(request.max_new_tokens):
            alone.append(runtime.step([alone])[0])
        assert done[request.request_id].tokens == tuple(alone[len(request.prompt) :])


def test_a_quantized_copy_leaves_the_original_alone(runtime: TinyLLMRuntime) -> None:
    before = [p.detach().clone() for p in runtime._model.parameters()]
    low = runtime.quantized(2, per_channel=False)
    assert all(torch.equal(a, b) for a, b in zip(before, runtime._model.parameters(), strict=True))
    changed = [
        not torch.equal(a, b)
        for a, b in zip(before, low._model.parameters(), strict=True)
        if a.ndim == 2
    ]
    assert changed and all(changed)
    untouched = [
        torch.equal(a, b)
        for a, b in zip(before, low._model.parameters(), strict=True)
        if a.ndim != 2
    ]
    assert all(untouched)  # biases and normalisation weights are not rounded


def test_eight_bits_agree_with_float_far_more_often_than_two(runtime: TinyLLMRuntime) -> None:
    batch = sequences(200, seed=9)
    exact = runtime.step(batch)

    def agreement(other: TinyLLMRuntime) -> float:
        return sum(a == b for a, b in zip(exact, other.step(batch), strict=True)) / len(batch)

    eight, two = agreement(runtime.quantized(8)), agreement(runtime.quantized(2))
    assert eight >= 0.97
    assert two < eight
    # Quantized weights hold at most 2**bits - 1 distinct values per row.
    matrix = next(p for p in runtime.quantized(2)._model.parameters() if p.ndim == 2)
    assert all(len(torch.unique(row)) <= 3 for row in matrix)


def test_margins_are_the_gap_between_the_two_most_likely_tokens(runtime: TinyLLMRuntime) -> None:
    batch = sequences(12, seed=4)
    margins = runtime.margins(batch)
    assert len(margins) == 12 and all(margin >= 0 for margin in margins)
    with torch.no_grad():
        logits = runtime._model(torch.tensor([batch[0]]))[0, -1]
    best, second = torch.log_softmax(logits, dim=-1).topk(2).values
    assert margins[0] == pytest.approx(float(best - second), abs=1e-5)
    assert runtime.margins([batch[3]])[0] == pytest.approx(
        margins[3], abs=1e-5
    )  # batching is exact
    before = len(runtime.batch_sizes)
    runtime.margins(batch)
    assert len(runtime.batch_sizes) == before  # looking at margins is not a decoding step
