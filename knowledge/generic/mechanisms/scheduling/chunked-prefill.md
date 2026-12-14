---
id: mechanism.scheduling.chunked-prefill
type: mechanism
domain: scheduling
family: chunked-prefill
title: Chunked Prefill
aliases: [分块预填充, chunked prefill, prompt chunking]
frameworks: [vllm, sglang]
phases: [prefill, cross-phase]
bottlenecks: [compute, queueing, kernel-launch]
scope: [engine, gpu]
model_patterns: [dense, gqa, mla, moe, hybrid, multimodal]
priority: P0
verified_at: '2026-12-03'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: A long prompt produces one very large prefill step.
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# Chunked Prefill
## 1. Problem

A long prompt produces one very large prefill step. During that step, decoding
requests make no progress, so ITL and TPOT spike and the p99 gap is correlated
with prompt length, not with decode batch size. If the scheduler refuses to
split the prompt, a prompt longer than the token budget is rejected outright.
The operator sees a sawtooth: a long TTFT is paid once, then every live decode
request stalls for the duration of one huge prefill.
## 2. First Principles

Prefill attention costs roughly `O(L^2 * d)` per layer and the FFN/GEMM cost is
`O(L * d^2)`. Splitting a prompt of length `L` into chunks of size `c` reduces
the peak step work to `O(c^2 + c*prefix)` attention plus `O(c*d^2)` linear
work. The chunked path re-reads the prefix KV for each chunk, so too small a
chunk wastes HBM bandwidth and launch overhead. The correct chunk size is the
one that keeps one step's duration near the decode step time while keeping
prefill arithmetic intensity high:

```text
T_prefill_chunk(c) ~= c * d^2 / FLOPs + (c * prefix + c^2/2) * kv_bytes / BW
T_step ~= T_prefill_chunk(c) + T_decode(B)
```
## 3. Mechanism

Cap the number of tokens one iteration may issue (`max_num_batched_tokens` in
vLLM, `chunked_prefill_size` / `max_prefill_tokens` in SGLang). A prompt longer
than the remaining budget is computed partially; the request stores a frontier
(`num_computed_tokens` or `extend_end`) and continues next iteration. Decode
tokens may be placed in the same step, so a chunk can use compute left idle by
the weight-read-bound decode path.
## 4. Algorithm / Dataflow

vLLM computes an `input_budget` and a `token_budget` per step, schedules running
requests first, then admits waiting requests while budget remains. A waiting
request gets `min(remaining_prompt, request_budget)` and becomes a running
prefill chunk if not finished. SGLang keeps at most one continuing chunk
(`chunked_req`) outside the waiting queue: it is resumed first, given a chunk
limit, then ordinary waiting requests are admitted into the same prefill batch.
Both requeue the remainder; neither restarts the prompt.
## 5. Data Structures / Tensor Layout
- vLLM: `Request.num_computed_tokens` is the frontier, `is_prefill_chunk`
  marks an unfinished prompt, and `num_scheduled_tokens[req]` is the chunk
  length. `input_budget` is decremented by chunks and speculative draft slots.
- SGLang: `Req.prefix_len`, `extend_len`, `extend_end` describe the current
  chunk; `ScheduleBatch.extend_lens` carries per-row chunk sizes; the
  `PrefillAdder` owns `rem_input_tokens` / `rem_chunk_tokens`.

No extra KV layout is introduced: a chunk is an ordinary sequence prefix.
## 6. Cost Model
- **Compute**: chunk attention is quadratic in chunk length plus linear in the
  cached prefix; chunking lowers peak per-step FLOPs but repeats prefix reads.
- **Memory**: each chunk allocates KV for its new tokens; total KV is unchanged
  by chunking.
- **Communication**: smaller chunks mean more collectives per prompt and worse
  GEMM shapes; PP additionally pays per-chunk pipeline bubbles.
- **When it helps**: prompts much longer than the decode step, mixed
  prefill/decode traffic, and strict ITL SLOs.
- **When it does not**: all requests are short, the engine is prefill-only, or
  the attention backend cannot consume a partial prefix.
## 7. When It Helps / When It Does Not

Chunking is valuable when the prefill batch would otherwise be one request and
the deployment has live decodes. It is counterproductive when the chunk becomes
so small that weight reads and kernel launches dominate, or when the model's
attention path requires full-prompt metadata (encoder-decoder and some
multimodal/hybrid-state models). vLLM disables chunking for encoder-decoder
models and rejects an over-budget prompt when chunking is off
(`vllm/config/scheduler.py:403-411`, `vllm/config/scheduler.py:378-384`).
## 8. vLLM Implementation
- `enable_chunked_prefill` defaults to True and only controls whether a prompt
  may be split; the budget is `max_num_batched_tokens`
  (`vllm/config/scheduler.py:165-171`,
  `vllm/v1/core/sched/scheduler.py:761-770`). V1 support for the long-prefill
  cap was added in
  [082ab86](https://github.com/vllm-project/vllm/commit/082ab86f5ff5b36d138fb614cb72d1cf6b2c37fa).
- The running loop caps each request at the remaining budget and at
  `long_prefill_token_threshold` when enabled
  (`vllm/v1/core/sched/scheduler.py:845-862`). The waiting loop computes
  `request_token_budget = min(token_budget, input_budget - draft_slots)` and
  takes `min(remaining, request_token_budget)`
  (`vllm/v1/core/sched/scheduler.py:1369-1424`).
- The long-prefill cap is disabled when only one request is eligible, because
  there is no other request to starve (comment at
  `vllm/v1/core/sched/scheduler.py:797-804`); the adaptive form floors the cap
  at `max_num_batched_tokens / num_eligible_reqs`
  (`vllm/config/scheduler.py:104-116`,
  `vllm/v1/core/sched/scheduler.py:805-812`). Tuning commits:
  [c64b15c](https://github.com/vllm-project/vllm/commit/c64b15cde583c7dd3cbb906b30164131a030d6b4),
  [6697a7d](https://github.com/vllm-project/vllm/commit/6697a7dd30ceebbe69a9d37e4012d11d40f79685).
- A partially scheduled request is moved into `running`; when it finishes the
  prompt, `_update_after_schedule` flips `is_prefill_chunk` to False
  (`vllm/v1/core/sched/scheduler.py:1658-1670`,
  `vllm/v1/core/sched/scheduler.py:1941-1951`).
- When chunked prefill is disabled, a prompt larger than the budget stops the
  waiting scan rather than being split
  (`vllm/v1/core/sched/scheduler.py:1411-1418`); this is what makes the
  config validation at `vllm/config/scheduler.py:403-411` a hard failure.
  Encoder-decoder models disable chunking in `__post_init__`, and multimodal
  requests respect an explicitly disabled chunking path
  ([947bd30](https://github.com/vllm-project/vllm/commit/947bd30e0be185a6b5f7bc3d19db402475a219e8)).
- Prefix replay for a far chunk recomputes one row rather than a full replay
  (`vllm/models/deepseek_v41/nvidia/model_state.py:218-224,580-598`;
  [b389f03](https://github.com/vllm-project/vllm/commit/b389f03ff6f6aa02f3f1c15ca0893a5262b227d7)).
- `prefill_schedule_interval` can defer all prefill (including chunks) for N
  steps so decode runs alone; a long prompt then needs up to N times as many
  steps. It defaults to 1, so the cadence is an opt-in deployment choice
  (`vllm/config/scheduler.py:244-250`; cadence introduced in
  [d8d9599](https://github.com/vllm-project/vllm/commit/d8d95998dcb261229369eaae28c4413268ea803d)).
## 9. SGLang Implementation
- `init_chunked_prefill` resolves `chunked_prefill_size`; `-1`/`0` disables it,
  and the value is also disabled for Transformers-backend multimodal models
  (`python/sglang/srt/managers/scheduler.py:1471-1497`). The default is chosen
  from GPU memory: 2048 below 20 GB, 4096 below 60 GB, 8192 below 160 GB, and
  16384 at or above 160 GB, with 4096 when capacity is unknown
  (`python/sglang/srt/arg_groups/memory_hook.py:114-204`).
- The prefill pass caps `chunked_prefill_size` by the policy's token budget and
  constructs `PrefillAdder` with `max_prefill_tokens` and the chunk size
  (`python/sglang/srt/managers/scheduler.py:4861-4903`).
- The continuing chunk is resumed before new requests; `add_chunked_req`
  returns it while unfinished, and `chunked_req_waits` closes the pass if it
  cannot run (`python/sglang/srt/managers/scheduler.py:4908-4922`,
  `python/sglang/srt/managers/schedule_policy.py:1769-1785`).
- The chunk length is `min(remaining, rem_chunk_tokens)`, aligned to the Mamba
  grid when required and floored to avoid an empty chunk; the request's
  `extend_end` advances by the accepted length
  (`python/sglang/srt/managers/schedule_policy.py:1777-1870`); the alignment
  itself is `floor_chunked_tokens` and `grid_continuation_limit`
  (`python/sglang/srt/managers/schedule_policy.py:1376-1403`), applied through
  `fit_chunk(..., chunk_align=self.mamba_chunk_grid)`
  (`python/sglang/srt/managers/schedule_policy.py:1826-1833`).
- Only one chunked request is tracked; if it parks for lack of budget no other
  request is admitted ahead of it
  (`python/sglang/srt/managers/schedule_policy.py:1769-1785`,
  `python/sglang/srt/managers/scheduler.py:4952-4956`).
- `--enable-mixed-chunk` lets decode rows share the chunked prefill batch; it
  is off by default (`python/sglang/srt/managers/scheduler.py:1497`,
  `python/sglang/srt/arg_groups/fields/schedule.py:250-254`).
- Deterministic mode forbids mixed chunked prefill and rejects chunks shorter
  than the required alignment; violating either hangs the deterministic path
  ([fcf4398](https://github.com/sgl-project/sglang/commit/fcf43983d947ed7fbc1fd6d518c7a5c5c12b5f1d),
  [465253e](https://github.com/sgl-project/sglang/commit/465253ef5224a717bbdaccb48cefcd479f88e45b)).
- Pipeline-parallel chunk sizes can be fitted per stage by `DynamicChunkSizer`
  ([a522c8a](https://github.com/sgl-project/sglang/commit/a522c8a4b61bc110ff7c109e71164711be668bdd)).
- In DP attention, the coalescing prefill delayer owns the admit cadence and
  can hold chunks to align ranks
  ([d0dc5dd](https://github.com/sgl-project/sglang/commit/d0dc5dd17e24f42ea0b0b0136be3e4deaf3b6700)).
## 10. Comparison

| Aspect | vLLM | SGLang |
|---|---|---|
| Budget name | `max_num_batched_tokens` / `max_num_scheduled_tokens` | `chunked_prefill_size` and `max_prefill_tokens` |
| In-flight chunks | any number of partial prefills, held in `running` | one `chunked_req` |
| Cap on long prompts | `long_prefill_token_threshold` (+ adaptive) | chunk size, shortest-prefill budget, DP coalescer |
| Decode mixing | running-first, so decodes are naturally in the step | opt-in `--enable-mixed-chunk` |
| Disable switch | `--no-enable-chunked-prefill` | `--chunked-prefill-size -1` |

vLLM's design treats a partial prefill as an ordinary running request; SGLang's
single-chunk slot makes the continuation a scheduling object with its own
admission rules and a hard barrier against overtaking.
## 11. Configuration / Compatibility
- vLLM: `--max-num-batched-tokens`, `--long-prefill-token-threshold`,
  `--long-prefill-token-threshold-adaptive`, `--enable-chunked-prefill`
  (`vllm/config/scheduler.py:47`,
  `vllm/config/scheduler.py:104-116`,
  `vllm/config/scheduler.py:165`).
- SGLang: `--chunked-prefill-size`, `--max-prefill-tokens`,
  `--enable-mixed-chunk`, `--enable-dynamic-chunking`
  (`python/sglang/srt/arg_groups/fields/schedule.py:59-80`,
  `python/sglang/srt/arg_groups/fields/schedule.py:250`).
- Hybrid/Mamba models need block-aligned cuts; vLLM applies
  `_mamba_block_aligned_split` before encoder caps
  (`vllm/v1/core/sched/scheduler.py:864-872`), and SGLang aligns to
  `mamba_chunk_grid` in `fit_chunk`
  (`python/sglang/srt/managers/schedule_policy.py:1826-1833`).
## 12. Failure Modes / Diagnostics
- **ITL still spikes with chunking on** -> chunk is too large for the decode
  batch, or `long_prefill_token_threshold` is 0 and one request owns the
  budget. Compare prefill time per step against chunk size.
- **TTFT inflates after lowering chunk size** -> prefix KV re-reads and kernel
  launches dominate; raise the chunk or enable a budget floor.
- **Request rejected as longer than the budget** -> chunking disabled.
- **Multimodal prompt produces partial-image errors** -> chunking disabled for
  that backend or the request is forced to full prefill.
- **PP throughput drops** -> per-chunk pipeline bubbles; use dynamic chunking
  or a larger chunk.
## 13. Performance Evidence

No measured chunk-size sweep exists in either pinned repository; every
quantitative claim here is 待验证. The vLLM threshold-tuning commits
([c64b15c](https://github.com/vllm-project/vllm/commit/c64b15cde583c7dd3cbb906b30164131a030d6b4),
[6697a7d](https://github.com/vllm-project/vllm/commit/6697a7dd30ceebbe69a9d37e4012d11d40f79685))
and the SGLang shortest-prefill budget work
([b959096](https://github.com/sgl-project/sglang/commit/b959096ecfac779048a1926eeda2f6cd173becf3))
carry no gpu/dtype/shape measurement, so they are cited as behavior changes,
not as performance evidence.
## 14. Related Mechanisms
- `extends` [Continuous Batching](./continuous-batching.md) — chunking makes a
  long prompt schedulable inside one iteration.
- `uses` [Prefix Cache](../kv-cache-state/prefix-cache.md) — chunks may adopt a
  cached prefix and must respect its block boundary.
- `uses` [Paged KV Allocation](../kv-cache-state/paged-kv-allocation.md) — chunk
  tokens allocate pages incrementally.
- `conflicts_with` [Microbatch Overlap](./microbatch-overlap.md) in some paths:
  async scheduling and chunked prefill interact through placeholders.
- `measured_by` [End-to-end Metrics](../observability/end-to-end-metrics.md) —
  queue, prefill, and ITL histograms expose the chunk tradeoff.
- `failure_mode` [Preemption](./preemption.md) — a chunk that cannot allocate
  triggers retraction.
## 15. Sources
- vLLM: `vllm/v1/core/sched/scheduler.py`, `vllm/config/scheduler.py`,
  `vllm/models/deepseek_v41/nvidia/decoder_replay_cudagraph.py`.
- SGLang: `python/sglang/srt/managers/scheduler.py`,
  `python/sglang/srt/managers/schedule_policy.py`,
  `python/sglang/srt/arg_groups/fields/schedule.py`,
  `python/sglang/srt/arg_groups/memory_hook.py`.
- Commits: vLLM
  [082ab86](https://github.com/vllm-project/vllm/commit/082ab86f5ff5b36d138fb614cb72d1cf6b2c37fa),
  [c64b15c](https://github.com/vllm-project/vllm/commit/c64b15cde583c7dd3cbb906b30164131a030d6b4),
  [6697a7d](https://github.com/vllm-project/vllm/commit/6697a7dd30ceebbe69a9d37e4012d11d40f79685),
  [947bd30](https://github.com/vllm-project/vllm/commit/947bd30e0be185a6b5f7bc3d19db402475a219e8),
  [b389f03](https://github.com/vllm-project/vllm/commit/b389f03ff6f6aa02f3f1c15ca0893a5262b227d7);
  SGLang
  [465253e](https://github.com/sgl-project/sglang/commit/465253ef5224a717bbdaccb48cefcd479f88e45b),
  [a522c8a](https://github.com/sgl-project/sglang/commit/a522c8a4b61bc110ff7c109e71164711be668bdd),
  [fcf4398](https://github.com/sgl-project/sglang/commit/fcf43983d947ed7fbc1fd6d518c7a5c5c12b5f1d),
  [b959096](https://github.com/sgl-project/sglang/commit/b959096ecfac779048a1926eeda2f6cd173becf3),
  [d0dc5dd](https://github.com/sgl-project/sglang/commit/d0dc5dd17e24f42ea0b0b0136be3e4deaf3b6700).
