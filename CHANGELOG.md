# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[semantic versioning](https://semver.org/).

## [Unreleased]

### Added
- `llm-loadtest --max-ttft-p95 S --seeds N`: repeat the capacity search over N arrival
  draws and list every answer.
- `llm-loadtest --max-ttft-p95 S --curve`: TTFT p95 at every rate tried.
- `llm-loadtest --max-ttft-p95 SECONDS` and `loadtest.capacity`: the highest Poisson
  rate each server takes with TTFT p95 within a target.
- README: the scheduler comparison rerun at the step cost measured on the tiny-llm
  checkpoint.
- `TinyLLMRuntime.margins`, and a measurement showing that the tokens 8-bit weights
  change are near-ties in the float model.
- `TinyLLMRuntime.quantized` and `examples/quantized_agreement.py`: how often
  quantized weights pick the same tokens as the float model.
- `TinyLLMRuntime`: serves checkpoints trained by tiny-llm through the `Runtime`
  interface, with exact batching of sequences of different lengths, and
  `examples/measure_step_cost.py`, which measures step cost against batch size.
- `quantize.pack` and `quantize.unpack`: quantized weights as bytes at their bit width,
  round-tripping exactly, so the reported sizes are sizes on disk.
- Weight quantization (`quantize`): symmetric integers of 2 to 8 bits with one scale
  per matrix or per row, an integer matrix product, error measures, and a script that
  measures the loss of a tiny-llm checkpoint at each setting.
- A paged cache: one pool of equal blocks with a free list, with invariants checked in
  tests after every operation.
- Memory-aware batching with two admission policies, `reserve` and `optimistic`
  (preemption and recomputation), and `--pool-blocks`, `--block-tokens` and
  `--cache-policy` on `llm-loadtest`.
- `ContinuousBatcher`, a step-level scheduler that admits waiting requests and retires
  finished or cancelled ones at every decoding step, and `serve_static_batches` as a
  second baseline. Both return exactly the tokens the one-at-a-time server returns.
- `llm-loadtest --server all` compares the three servers on the same traffic;
  `--max-batch` sets the batch limit.
- `POST /v1/generate` with token streaming over server-sent events, served one
  request at a time; a disconnected client frees the model at the next token.
  `llm-serve` runs it with the simulated model paced in real time.
- Project foundation: package layout, CI, contribution and security guides, design doc
  and roadmap.

### Fixed
- `llm-loadtest` stops with a message for `--requests 0` and a non-positive `--rate`
  instead of a traceback, and refuses `--max-batch 0`, which used to run silently.
