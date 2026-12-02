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
