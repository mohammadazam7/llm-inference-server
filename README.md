# llm-inference-server

An inference server for small transformer language models that shows, with measurements,
what the standard serving techniques buy: continuous batching, a paged key-value cache,
INT8 quantization and token streaming. Every technique is compared against a naive
server that handles one request at a time, on the same hardware and the same load.

> **Status:** milestone 4 in progress. The baseline, the load-test harness, the streaming
> HTTP API, the batching schedulers, the paged cache and weight quantization are in
> place. Throughput and latency figures here were produced by the harness, in simulated
> time; the quantization table is measured on a real checkpoint.

## Why

Serving a language model is a scheduling problem as much as a modelling one. A request
needs many forward passes, requests arrive at different times and finish at different
lengths, and each one carries a growing cache. Handling them one at a time wastes most
of the hardware. The techniques that fix this are well known and usually met inside
large systems where they are hard to isolate. Here each one is a small, tested module
with a before-and-after number.

## How it will work

```mermaid
flowchart LR
    C[Clients] -->|HTTP, SSE| A[API<br/>completions, streaming,<br/>cancellation]
    A --> Q[Request queue]
    Q --> S[Continuous batching scheduler<br/>admit new requests each step,<br/>retire finished ones]
    S --> M[Model runtime<br/>float or INT8]
    K[(Paged KV cache<br/>fixed-size blocks,<br/>free list)] <--> M
    M -->|one token per sequence per step| S
    S -->|tokens as produced| A
    L[Load-test harness<br/>arrival patterns, TTFT,<br/>tokens per second, p50 and p95] --> A
```

| Part | What it does |
|---|---|
| Baseline | One request at a time, start to finish; the number everything else is compared with |
| Continuous batching | New requests join the running batch at the next decoding step instead of waiting for it to finish |
| Paged KV cache | Attention keys and values stored in fixed-size blocks from a shared pool, so sequences of different lengths share memory without copying |
| Quantization | INT8 weights with measured effect on speed, memory and output quality |
| Streaming | Server-sent events, one token at a time, with cancellation when the client disconnects |
| Load-test harness | Replays arrival patterns and reports time to first token, tokens per second and latency percentiles |

In its last milestones the server loads and serves checkpoints trained by
[tiny-llm](https://github.com/mohammadazam7/tiny-llm).

## The baseline, in simulated time

The first number to beat: one request at a time, on a simulated model where each forward
pass costs 10 ms plus 2 ms per sequence in the batch. 200 requests arrive at random
(Poisson), each with a 16 to 128 token prompt and 16 to 256 new tokens. Reproduce any row
with `llm-loadtest --rate <rate>`.

| Arrival rate | Throughput | TTFT p50 | TTFT p95 | Latency p95 |
|---|---|---|---|---|
| 0.25 req/s | 32.2 tokens/s | 0.012 s | 2.5 s | 4.4 s |
| 0.5 req/s | 62.8 tokens/s | 1.7 s | 7.8 s | 10.1 s |
| 0.6 req/s | 72.7 tokens/s | 4.2 s | 14.0 s | 15.6 s |
| 1 req/s | 83.1 tokens/s | 42.4 s | 98.4 s | 101.4 s |
| 2 req/s | 83.3 tokens/s | 100.6 s | 196.1 s | 199.1 s |

Throughput stops at 83.3 tokens/s, one token per 12 ms step, because the baseline only
ever runs a batch of one. A request needs about 1.6 s of model time on average, so above
roughly 0.6 requests per second the queue grows without limit and time to first token
is mostly waiting. That ceiling is what batching lifts.

## Batching, on the same traffic

Three servers, the same 200 requests and the same simulated model (10 ms per forward
pass plus 2 ms per sequence), at most 8 sequences per pass. Static batching fills a batch
and runs it until its longest sequence is done. Continuous batching decides who is in the
batch again at every step. Reproduce a rate with `llm-loadtest --server all --rate <rate>`.

| Arrival rate | Server | Throughput | TTFT p50 | TTFT p95 | Latency p95 |
|---|---|---|---|---|---|
| 1 req/s | one at a time | 83.1 tokens/s | 42.4 s | 98.4 s | 101.4 s |
| | static batches | 125.3 tokens/s | 1.3 s | 4.2 s | 7.6 s |
| | continuous | 127.3 tokens/s | 0.022 s | 0.031 s | 4.1 s |
| 2 req/s | one at a time | 83.3 tokens/s | 100.6 s | 196.1 s | 199.1 s |
| | static batches | 174.3 tokens/s | 17.4 s | 40.8 s | 45.3 s |
| | continuous | 243.4 tokens/s | 0.035 s | 2.2 s | 6.6 s |
| 4 req/s | one at a time | 83.3 tokens/s | 130.3 s | 245.4 s | 248.4 s |
| | static batches | 177.6 tokens/s | 44.2 s | 89.0 s | 92.4 s |
| | continuous | 302.0 tokens/s | 12.4 s | 29.3 s | 33.5 s |

At 2 requests per second the baseline is far behind and continuous batching
answers in 35 ms at the median. Its ceiling is 8 tokens per 26 ms step, about 308
tokens/s, and at 4 requests per second it reaches that and starts to queue too. Static
batching stops near 178 tokens/s: a sequence that finishes early keeps its slot until the
longest one in its batch is done, so much of each pass is spent on padding.

### When batching does not help

The gain above comes from the fixed 10 ms that a batch shares. On a model where a pass
costs nothing fixed and 12 ms per sequence (one CPU core, roughly), the same comparison
at 2 requests per second gives:

| Server | Throughput | TTFT p50 | Latency p95 |
|---|---|---|---|
| one at a time | 83.3 tokens/s | 100.6 s | 199.1 s |
| static batches | 49.1 tokens/s | 200.8 s | 417.1 s |
| continuous | 83.3 tokens/s | 94.5 s | 206.9 s |

Continuous batching buys no throughput here, and static batching is worse than no
batching at all because the padding is now paid for in full. At a light 0.5 requests per
second continuous batching still starts answering sooner (TTFT p50 0.047 s against
1.7 s) but finishes the slowest requests later (latency p95 15.9 s against 10.1 s),
because sequences that share a pass slow each other down. Whether batching pays depends
on the hardware, which is the open question the design doc set out to answer
(`--step-cost 0 --per-sequence-cost 0.012` reproduces these).

## When memory runs out

Every running sequence keeps keys and values for its tokens, so memory limits the batch
before the batch size does. The cache here is one pool of equal blocks with a free list
(16 tokens a block): a sequence takes a block when it crosses a block boundary and gives
them all back when it ends, and nothing stored is ever moved.

What to do when the pool is full is a policy, and there are two:

- **reserve** admits a request only when the blocks for its prompt and for every token
  it may generate are free and not promised to another request. Nothing admitted can run
  out. Requests that stop early leave reserved memory unused.
- **optimistic** admits on the prompt alone. When the pool runs dry, the most recently
  admitted sequence is preempted and later recomputes what it had produced, without
  sending any token twice.

The same 200 requests at 4 per second, where this workload peaks at 129 blocks when
memory is unlimited:

| Pool | Policy | Throughput | TTFT p50 | Latency p95 | Recomputed tokens |
|---|---|---|---|---|---|
| 129 blocks | reserve | 295.4 tokens/s | 13.1 s | 35.0 s | 0 |
| | optimistic | 302.0 tokens/s | 12.4 s | 33.5 s | 0 |
| 96 blocks | reserve | 262.4 tokens/s | 19.1 s | 45.0 s | 0 |
| | optimistic | 290.0 tokens/s | 13.2 s | 36.3 s | 3.5% |
| 64 blocks | reserve | 208.6 tokens/s | 32.8 s | 69.5 s | 0 |
| | optimistic | 221.6 tokens/s | 25.1 s | 62.2 s | 23.3% |
| 30 blocks | reserve | 104.6 tokens/s | 93.8 s | 183.8 s | 0 |
| | optimistic | 106.7 tokens/s | 83.3 s | 177.9 s | 62.3% |

Optimistic admission is ahead at every size, by a lot when memory is a little short and
by almost nothing when it is very short: at 30 blocks it redoes 62% of its tokens to gain
2% in throughput. Reserving never fills the pool (57 of 64 blocks at its peak) because
it holds memory for tokens that are never generated. Either way every request receives
exactly the tokens of the one-at-a-time server; the tests check that for both policies
and three pool sizes.

One caveat about the cost model: a recomputed token is charged a full decoding step
here. A real model would rebuild a preempted sequence's cache in one pass over its
tokens, which is cheaper, so these figures understate optimistic admission. Reproduce
with `llm-loadtest --server continuous --rate 4 --pool-blocks 64 --cache-policy optimistic`.

**Block size.** The only memory a paged cache can waste is the unfilled tail of each
sequence's last block. On this workload, peak memory in token slots compared with
storing exactly one slot per token:

| Tokens per block | 4 | 16 | 64 | 256 |
|---|---|---|---|---|
| Extra memory at the peak | 0.4% | 3.0% | 11.8% | 53.3% |

Small blocks waste little and mean more block lookups per sequence; 16 is the default.

These are simulated times from the cost model above, not measurements of real hardware.
Real numbers come when the server runs tiny-llm checkpoints.

## A real model behind the scheduler

`TinyLLMRuntime` loads a checkpoint trained by
[tiny-llm](https://github.com/mohammadazam7/tiny-llm) and serves it through the same
`Runtime` interface as the simulated model, so the schedulers above run unchanged
against real forward passes. Sequences of different lengths are padded on the right and
each answer is read at its own last position. Because attention is causal that is
exact: the tests check that a sequence gets the same next token in a batch of 16 as
alone, and that the continuous batcher returns for every request what it would have
produced on its own.

It also lets the simulation's main assumption be measured. `SimulatedRuntime` charges
`step_cost + per_sequence_cost * batch` for a step. Timing the 4 x 128 checkpoint
(940,800 parameters, 64 tokens per sequence, 2 threads of an Intel Xeon at 2.10GHz,
median of 40 steps):

| Batch | Step ms | ms per sequence | Sequences per second | Against batch 1 |
|---|---|---|---|---|
| 1 | 2.36 | 2.36 | 424 | 1.0x |
| 2 | 3.31 | 1.65 | 605 | 1.4x |
| 4 | 4.96 | 1.24 | 807 | 1.9x |
| 8 | 7.11 | 0.89 | 1,125 | 2.7x |
| 16 | 13.59 | 0.85 | 1,177 | 2.8x |
| 32 | 25.20 | 0.79 | 1,270 | 3.0x |

- **Batching is worth 3x here, and most of it arrives by batch 8.** The fitted line is
  1.72 ms + 0.73 ms per sequence, so the fixed part is worth about 2.3 sequences.
- **On one thread it is worth 1.8x**: 1.14 ms + 1.38 ms per sequence, a fixed part of
  0.8 sequences. Some of the gain on two threads is the second core, which a batch of
  one cannot keep busy.
- **The simulation's default is more generous than this CPU.** It assumes 10 ms + 2 ms
  per sequence, a fixed part worth 5 sequences, which is closer to a GPU. The simulated
  tables above stand as scheduler comparisons, not as predictions for this hardware.

`examples/measure_step_cost.py` reproduces the table. torch and tiny-llm are needed
only for this runtime and are not dependencies of the package; its tests are skipped
where they are not installed, which includes this project's CI.

### The schedulers at this CPU's measured cost

The batching tables above use the simulation's default cost, 10 ms per pass plus 2 ms per
sequence. Rerun with the cost fitted on the 4 x 128 checkpoint above (1.72 ms plus 0.73
ms per sequence, 2 threads), the same 200 requests and at most 8 sequences per pass:

| Arrival rate | Server | Throughput | TTFT p50 | TTFT p95 | Latency p95 |
|---|---|---|---|---|---|
| 4 req/s | one at a time | 401.7 tokens/s | 5.0 s | 11.9 s | 12.5 s |
| | static batches | 492.0 tokens/s | 0.44 s | 1.5 s | 2.6 s |
| | continuous | 509.5 tokens/s | 0.005 s | 0.009 s | 1.0 s |
| 8 req/s | one at a time | 407.9 tokens/s | 17.8 s | 35.6 s | 36.2 s |
| | static batches | 607.3 tokens/s | 6.9 s | 15.3 s | 16.6 s |
| | continuous | 943.4 tokens/s | 0.046 s | 0.92 s | 2.3 s |
| 16 req/s | one at a time | 408.2 tokens/s | 25.2 s | 47.8 s | 48.4 s |
| | static batches | 610.8 tokens/s | 13.5 s | 28.1 s | 28.6 s |
| | continuous | 1046.0 tokens/s | 4.8 s | 10.5 s | 11.7 s |

The ordering is the same as with the default cost and the gaps are smaller, as the
smaller fixed part predicts: continuous batching tops out near 1,058 tokens/s (8 tokens
per 7.6 ms step), 2.6 times one at a time, against 3.7 times with the default cost. The
cost was measured on full forward passes of 64-token sequences with no KV cache, so it
stands for this model on this CPU only, and every figure in the table is still
simulated time: `llm-loadtest --server all --step-cost 0.00172 --per-sequence-cost
0.00073 --rate <rate>` reproduces it.

### How much traffic each server takes while still answering promptly

Throughput says how much a server can do; a service is judged by how much it can take
before users wait. `llm-loadtest --server all --max-ttft-p95 0.5` tries Poisson rates
from 0.5 requests a second upwards, same 200 requests and seed each time, and reports the
last rate before the first one whose TTFT p95 goes over half a second:

| Server | Default cost | Measured cost (above) |
|---|---|---|
| one at a time | misses at 0.5 req/s | 1 req/s (TTFT p95 0.45 s) |
| static batches | misses at 0.5 req/s | 1.5 req/s (0.46 s) |
| continuous | 1.5 req/s (0.09 s) | 6 req/s (0.27 s, 749 tokens/s) |

At the measured cost continuous batching takes four times the traffic of static
batches and six times one at a time under the same target. The edge is sharp: at the
default cost the continuous server's TTFT p95 is 0.09 s at 1.5 requests a second and
2.2 s at 2, because 2 requests a second is close to what it can serve at all, so the
queue grows instead of draining. Rates are a fixed grid, so the true limit lies between
the reported rate and the next one up. This is still simulated time on one seed.

`--curve` prints TTFT p95 at every rate tried. At the measured cost the continuous
server stays between 5 and 11 ms up to 5 requests a second, reaches 270 ms at 6 and
915 ms at 8: the knee is between 5 and 6, so a target anywhere from 20 ms to 250 ms
gives the same answer of 5.

`--seeds N` repeats the search with N arrival draws. Seed 0 above turns out to be on
the lucky side for the two slower servers. Over 10 seeds of 1,000 requests at the
measured cost and a 0.5 s target, one at a time takes 0.5 requests/s in 8 of the 10
draws and 1 in the other 2, static batches take 1 or 1.5 (6 and 4 draws), and
continuous batching takes 5 or 6 (5 and 5). So the honest summary is that continuous
batching takes 5 to 6 requests/s, about four to five times static batches and ten
times one at a time, not the single numbers in the table.

## Integer weights

A float32 weight takes four bytes. `llm_inference_server.quantize` stores it as a signed
integer with a float scale, symmetric about zero so that a matrix product can be done on
the integers and scaled once at the end. The scale is either one per matrix or one per
output row.

Unlike the tables above, this one is measured on a real model: the 4-layer, 128-wide
[tiny-llm](https://github.com/mohammadazam7/tiny-llm) checkpoint trained on Tiny
Shakespeare (940,800 stored values, 99.3% of them in 18 weight matrices). Every matrix is
rounded and put back, and the validation loss is taken on the same 100 batches each time
(nats per token, lower is better):

| Weights | Scale | Bytes | Share of float32 | Validation loss | Change |
|---|---|---|---|---|---|
| float32 | | 3,763,200 | 100% | 3.4536 | |
| 8-bit | per matrix | 961,608 | 25.6% | 3.4541 | +0.0005 |
| 8-bit | per row | 984,576 | 26.2% | 3.4537 | +0.0001 |
| 6-bit | per matrix | 728,136 | 19.3% | 3.4729 | +0.0193 |
| 6-bit | per row | 751,104 | 20.0% | 3.4591 | +0.0055 |
| 4-bit | per matrix | 494,664 | 13.1% | 3.8848 | +0.4312 |
| 4-bit | per row | 517,632 | 13.8% | 3.5455 | +0.0919 |

- **8 bits are free here.** A quarter of the bytes for a loss change of 0.0005 or less,
  which is far inside the noise between two evaluation samples.
- **Below 8 bits the scale matters.** At 6 bits one scale per row costs 0.006 and one per
  matrix 0.019; at 4 bits it is 0.09 against 0.43. A row of small weights rounded on a
  grid sized for the largest row in the matrix loses most of its content, and the
  per-row scale costs about half a percentage point of extra storage to avoid that.
- **4 bits are not free** for a model this small even with per-row scales: 0.09 nats is
  more than the second half of training gained (0.06, from step 1,500 to step 3,000).

The byte counts are not estimates: `pack` writes a quantized matrix at its bit width
(a 4-bit matrix takes half a byte per weight on disk) and `unpack` reads it back
exactly, with a test that the packed size is the size reported above plus a header of
a few bytes.

Loss is not the whole story. `TinyLLMRuntime.quantized` serves the rounded weights, and
`examples/quantized_agreement.py` asks what a user of the model would: given the same
2,000 held-out contexts of 64 tokens, does it pick the same next token as the float
model, and does a 20-token greedy continuation come out the same?

| Weights | Scale | Same next token | Same 20 tokens |
|---|---|---|---|
| 8-bit | per matrix | 97.0% | 49.7% |
| 8-bit | per row | 98.4% | 70.9% |
| 6-bit | per matrix | 84.1% | 5.8% |
| 6-bit | per row | 92.8% | 25.4% |
| 4-bit | per matrix | 44.5% | 0.0% |
| 4-bit | per row | 70.2% | 0.2% |

8-bit weights cost 0.0005 nats or less and still change the next token for 2 to 3 in
100 contexts, and half of the 20-token continuations under one scale per matrix. Both
are true at once, and the reason is measured, not assumed. In the 61 contexts where
8-bit weights (one scale per matrix) changed the next token, the float model's first
choice led its second by a median of 0.049 nats, and never by more than 0.32. Where
the token did not change, the median lead was 0.70 nats. The changes are near-ties:
a tiny shift in the weights flips which of two almost equally likely tokens is picked,
costs almost nothing in probability, and sends a greedy continuation down a different
path. "No loss in quality" and "same output" are
different claims, and only the first holds at 8 bits. A different continuation is not
a worse one; this measures change, not quality.

This is rounding after training, with no calibration data and no retraining. It covers
storage and accuracy only. Speed is not claimed: numpy has no 8-bit matrix product, so
the integers are multiplied as floats here, and a real gain needs integer kernels.
`examples/quantize_tiny_llm.py` reproduces the table from a tiny-llm run directory.

## The HTTP API

`llm-serve` still runs the one-at-a-time baseline behind `POST /v1/generate` (the
batcher goes behind it in the next milestone), with the simulated model
sleeping for its step cost so the server takes real time like a real model would:

```bash
pip install -e ".[serve]"
llm-serve --port 8000
curl -N localhost:8000/v1/generate -H "content-type: application/json" \
  -d '{"prompt": [1, 2, 3], "max_new_tokens": 5, "stream": true}'
```

```text
event: token
data: {"index": 0, "token": 149}
...
event: done
data: {"tokens": 5, "finish_reason": "length"}
```

Without `"stream": true` the reply is one JSON body, `{"tokens": [...], "finish_reason":
"length"}`. Prompts are token ids for now; text goes in once tiny-llm's tokenizer is
wired up. Requests queue for the model in arrival order. If a client disconnects
mid-stream, the model is released at the next token it fails to deliver rather than
running to `max_new_tokens` for nobody; `GET /v1/stats` counts served and cancelled
requests.

## Honest limits

There is no GPU here. All measurements are on a CPU with small models, and each results
table states the hardware. The relative gains from batching and caching carry over to
larger systems; the absolute numbers do not.

## Documentation

- [Design doc](docs/design.md): goals, non-goals, design, alternatives, testing plan
- [Roadmap](docs/ROADMAP.md): milestones and dates

## Development

```bash
python -m venv .venv && source .venv/bin/activate
make install
make check
```

See [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md).

## License

MIT
