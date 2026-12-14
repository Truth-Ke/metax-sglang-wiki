---
id: mechanism.fundamentals.prefill-vs-decode
type: mechanism
domain: fundamentals
family: cost-model
title: Prefill vs Decode
aliases: [prompt phase vs generation phase, extend vs decode, compute-bound phase vs memory-bound phase]
frameworks: [vllm, sglang]
phases: [prefill, decode, cross-phase]
bottlenecks: [compute, hbm-bandwidth, hbm-capacity, queueing]
scope: [operator, layer, engine]
model_patterns: [dense, gqa, mla, moe, hybrid, multimodal]
priority: P0
verified_at: '2026-12-02'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: A serving system that reports good aggregate tokens/s can still deliver poor TTFT and TPOT because it mixes two workloads with different bottlenecks in one scheduling loop.
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# Prefill vs Decode

## 1. Problem

A serving system that reports good aggregate tokens/s can still deliver poor TTFT and TPOT because it mixes two workloads with different bottlenecks in one scheduling loop. Operators see it as: long prompts make decode latency spike (prefill interference), or short prompts leave the GPU compute-idle in decode, or chunked prefill reduces TTFT jitter but raises per-step overhead. The root distinction is that prefill is a large-M GEMM workload over the prompt, while decode is a small-M, weight-and-KV-bandwidth workload repeated once per token.

## 2. First Principles

For a dense transformer with `P` parameters, `L` layers, hidden size `d`, `T` prompt tokens, and `B` concurrent sequences:

- **Prefill** linear work: `FLOPs_prefill ~ 2 * P * T`. Attention adds `~ 4 * L * T^2 * d` for full attention. Weights are read once and reused across all `T` tokens, so arithmetic intensity grows with `T`.
- **Decode** per step: `FLOPs_decode ~ 2 * P * B` (one token per sequence), while bytes read are `W_bytes + KV_bytes`, where `KV_bytes ~ 2 * L * B * S * H_kv * d_head * bytes`. Arithmetic intensity is roughly `2P / (W_bytes + KV_bytes)` — near 1 FLOP per byte for bf16 weights, far below the GPU's ridge point.
- **Crossover**: a linear layer is compute-bound when `M > peak_flops * bytes_per_weight / (peak_bw * bytes_per_activation)`; for bf16 on a typical GPU this is a small M (tens of rows). Hence prefill is compute-bound and decode is memory-bound at realistic batch sizes.
- **Interference**: a prefill chunk inserted into a decode step raises that step's latency roughly by `T_chunk / T_decode` in compute terms, so TTFT and TPOT trade off through the batch token budget.

## 3. Mechanism

The invariant idea is to treat the two phases as different scheduling resources rather than one homogeneous batch:

- **Prefill** seeks large contiguous token blocks to amortize weight reads and saturate tensor cores. It can be split into chunks to bound per-step latency and to admit decodes between chunks.
- **Decode** seeks a large batch of sequences to amortize weight reads and hide KV-read latency. Its cost per step is nearly independent of context length until KV bandwidth dominates.

The mechanism that reconciles them is a **token budget per scheduler step**:
prefill consumes budget in chunks; decode consumes one token per running sequence; the scheduler decides how much of each enters a step. Mixed chunked prefill runs both in one forward, which improves GPU utilization but requires the attention kernel and metadata to handle a ragged batch with query lengths > 1 and == 1 in the same call.

## 4. Algorithm / Dataflow

1. Scheduler admits waiting requests up to a KV and request-count limit.
2. For each admitted request, compute `num_new_tokens` from the uncomputed prompt suffix; cap it by the remaining token budget and the chunk size.
3. If the request still has uncomputed prompt tokens after the chunk, mark it as a chunk continuation and keep it out of the running decode set.
4. Build the prefill batch: `input_ids` for the chunk, `seq_lens` = prefix + chunk, `prefix_lens`, `extend_lens`, and KV slot destinations.
5. Optionally merge running decode rows into the same batch (mixed chunk); their query length is 1 and their KV slot is one new position.
6. Run the forward; attention uses `max_query_len` to choose the kernel path (prefill kernel when > 1, decode kernel when all rows == 1).
7. Sample the last position of each prefill row; a completed prefill becomes a decode request in the next step.
8. Each decode step appends one KV slot per request and samples one token.

The synchronization points are the end of a prefill chunk (KV for the chunk must be visible before the next chunk), and the step boundary (sampled token becomes the next step's input).

## 5. Data Structures / Tensor Layout

- vLLM `SchedulerOutput.num_scheduled_tokens: dict[req_id, int]` is the per-step token budget allocation; `total_num_scheduled_tokens` is its sum. `vllm/v1/core/sched/output.py:255-260`
- vLLM model runner derives `num_scheduled_tokens` as an int32 array, `is_prefilling_np = num_computed_prefill_tokens < prefill_len`, and `max_query_len = max(num_scheduled_tokens)`. `vllm/v1/worker/gpu/model_runner.py:1418-1484`
- vLLM FlashAttention metadata carries `num_actual_tokens`, `max_query_len`, and `query_start_loc`, which are the ragged-batch layout the kernel reads. `vllm/v1/attention/backends/flash_attn.py:623-625`
- SGLang `ForwardMode` is the batch-type tag: `EXTEND`, `DECODE`, `MIXED`, `IDLE`, `TARGET_VERIFY`, `DRAFT_EXTEND_V2`, `PREBUILT`, `DLLM_EXTEND`. `python/sglang/srt/model_executor/forward_mode.py:20-55`
- SGLang prefill batch tensors: flattened `input_ids`, `seq_lens`, `prefix_lens`, `extend_lens`, `out_cache_loc`, plus per-request indices. `python/sglang/srt/managers/schedule_batch.py:814-880`
- SGLang decode batch: one new `out_cache_loc` per request and `seq_lens + 1`. `python/sglang/srt/managers/schedule_batch.py:1688-1725`

## 6. Cost Model

- Compute: prefill `2*P*T` dominates; decode `2*P*B` per step. Per output token, decode re-reads all weights, so total weight traffic is `n_out * P * bytes_w` per sequence.
- Memory: prefill needs activations proportional to `T_chunk`; decode needs KV capacity proportional to `B * S`. KV capacity, not compute, limits `B`.
- Communication: prefill pays TP all-reduce once per layer per chunk; decode pays it once per layer per step, which is why decode TP cost per token is high and overlap matters.
- When it helps to split: long prompts, strict TTFT/TPOT SLOs, and mixed workloads where head-of-line blocking is visible.
- When it does not: short prompts and small batch make chunking pure overhead; a single long request should consume the whole budget rather than be split.

## 7. When It Helps / When It Does Not

Chunked prefill helps when `max_num_batched_tokens` is much smaller than the prompt length, when several long prompts arrive together, and when decode SLOs must be protected. It hurts when chunks are so small that per-chunk attention and launch overhead dominate, and when prefix caching already removes most of the prompt. Mixed chunk helps GPU utilization when decode batch is small, but it is opt-in in SGLang (`--enable-mixed-chunk`, default off), complicates attention metadata, and is restricted for some models/backends. `python/sglang/srt/arg_groups/fields/schedule.py:250-252`

## 8. vLLM Implementation

- `SchedulerConfig.enable_chunked_prefill` defaults to `True`; encoder-decoder models force it off, and `max_num_batched_tokens < max_model_len` without it is rejected. `vllm/config/scheduler.py:165,378-410`
- `Scheduler.schedule` first fills the budget from running requests, then admits waiting prefills; `long_prefill_token_threshold` caps a long prompt only when other requests could be starved. `vllm/v1/core/sched/scheduler.py:794-850`
- A prefill is split by `num_new_tokens = min(num_new_tokens, request_token_budget)`; when chunked prefill is disabled and the prompt does not fit, scheduling stops instead of splitting. `vllm/v1/core/sched/scheduler.py:1400-1430`
- The scheduler marks in-progress prefills with `is_prefill_chunk`, and a request that has computed less than its prefill length is treated as prefill. `vllm/v1/core/sched/scheduler.py:1943-1950,2051-2078`
- The model runner unifies a one-token extend with decode (`prefill_runs_as_decode_np`), so a prefill tail does not force a separate kernel path when all rows have query length 1. `vllm/v1/worker/gpu/model_runner.py:1444-1478`
- FlashAttention (the Hopper default) captures a CUDA graph with `max_query_len=1` for decode and dispatches to the prefill kernel when `max_query_len > 1`. `vllm/v1/attention/backends/flash_attn.py:701-704,1001-1030` `vllm/platforms/cuda.py:154-176`
- The V1 engine introduced the per-step `num_scheduled_tokens` contract that both phases use. [6c5af09b](https://github.com/vllm-project/vllm/commit/6c5af09b3969721da2e3a32d612a0fdd5cb077d6)
- Chunked-prefill and prefix-caching defaults are derived once at config time from model-support predicates; manually overriding an unsupported model only warns. [f4b76056](https://github.com/vllm-project/vllm/commit/f4b76056ee5c3a3f917527da5be3786e1b8530c6)
- Model Runner V2 added the array-based `num_scheduled_tokens` batch state used by the current runner. [30b44a15](https://github.com/vllm-project/vllm/commit/30b44a1598ea62fd3dcfd0d72a799ca4685e829e)
- The `is_prefilling` batch state supports Qwen3.5/Mamba hybrid models. [7a08b34f](https://github.com/vllm-project/vllm/commit/7a08b34fbf17a491ccf1f7e2cff3b8184a9e4454)

## 9. SGLang Implementation

- `ForwardMode.EXTEND` is the prefill tag; `is_prefill()` also treats `MIXED`, `TARGET_VERIFY`, and `DLLM_EXTEND` as extend-like so model code has one predicate. `python/sglang/srt/model_executor/forward_mode.py:20-70`
- `init_chunked_prefill` reads `chunked_prefill_size`, disables it for multimodal models on the Transformers backend, and enables mixed chunk via `enable_mixed_chunk`. `python/sglang/srt/managers/scheduler.py:1471-1500`
- `get_next_batch_to_run` merges a finished prefill's requests into the running batch but keeps a chunk continuation out of it (it stashes the chunk). `python/sglang/srt/managers/scheduler.py:4492-4560`
- `get_new_batch_prefill` resolves the chunk size from the static value or a PP latency model, caps it by the prefill token budget, and adds `num_mixed_decode_tokens` when mixed chunk is on. `python/sglang/srt/managers/scheduler.py:4861-4900`
- `prepare_for_extend` sets `ForwardMode.EXTEND` and builds the ragged prefill tensors; `prepare_for_decode` sets `ForwardMode.DECODE` and allocates one slot per request. `python/sglang/srt/managers/schedule_batch.py:814,1688`
- Mixed-chunk support was extended to DP attention by converting decode rows to a 1-token extend so a heterogeneous DP step can replay the extend graphs. [ff5578eb](https://github.com/sgl-project/sglang/commit/ff5578eb4e1d68d842303e3ab9ce4c86038c1c26)
- Mixed chunk was extended to speculative decoding. [07d84ebd](https://github.com/sgl-project/sglang/commit/07d84ebd6dd2d8a4ced757f1cabfa9e2f96e1889)
- The scheduler was fixed to make chunked prefill actually fill the configured chunk instead of stopping early. [371b6c9e](https://github.com/sgl-project/sglang/commit/371b6c9ea0b4484147b12264035042e4808ec9c6)
- A chunk continuation that finds no chunk or KV budget is parked and resumed later instead of being dropped or mis-merged. [00752f26](https://github.com/sgl-project/sglang/commit/00752f2600b11b78e22aa3153507e0f772c2f27a)

## 10. Comparison

vLLM expresses the phase through `num_scheduled_tokens` + `is_prefill_chunk` and lets the runner decide kernel dispatch from `max_query_len`; SGLang makes the phase an explicit `ForwardMode` enum on `ScheduleBatch`/`ForwardBatch`. vLLM schedules running (decode) requests first and then waiting prefills in the same loop; SGLang builds a separate prefill batch and merges it into the running batch after the forward. Both cap a chunk by a token budget, but SGLang's budget is computed by a policy object and can include mixed decode rows; vLLM's budget is the scheduler's `token_budget`/`input_budget`. SGLang carries a `chunked_req` across steps; vLLM re-derives a chunk each step from `num_computed_tokens`.

## 11. Configuration / Compatibility

- vLLM: `enable_chunked_prefill`, `max_num_batched_tokens`, `long_prefill_token_threshold` (default 0, disabled), `max_num_seqs`; chunked prefill is default on and required for some models. `vllm/config/scheduler.py:104,165`
- SGLang: `chunked_prefill_size`, `enable_mixed_chunk` (default off), `max_prefill_tokens` (default 16384), `enable_dynamic_chunking` (PP only, default off). `python/sglang/srt/arg_groups/fields/schedule.py:59,74,78,250`
- Model constraints: encoder-decoder disables chunking in vLLM; multimodal Transformers backend disables it in SGLang; mixed chunk is restricted for beam search and some speculative paths (`python/sglang/srt/managers/scheduler.py:5207-5230`).

## 12. Failure Modes / Diagnostics

- **TTFT spikes when long prompts arrive** → decode is being starved by full prefills; check chunk size and budget. Discriminate by plotting per-step prefill tokens versus TPOT.
- **TPOT spikes but TTFT stable** → prefill chunks are sharing steps with decode; reduce mixed chunk or lower the chunk size.
- **Chunked prefill slower than full prefill** → chunk too small; check `num_new_tokens` per step against the attention kernel's efficient M range.
- **Wrong outputs after chunk switch** → KV slots for the chunk were not visible or the chunk was merged as a decode row; inspect chunk stash/merge.

## 13. Performance Evidence

No measured prefill/decode split was captured at these pins; absolute numbers are 待验证. Report at minimum `gpu`, `dtype`, prompt length, output length, `max_num_batched_tokens`, chunk size, and concurrency, with TTFT and TPOT separately. The cost model above is exact in its symbolic form; the constants (`peak_flops`, `peak_bw`) are hardware-specific and must be measured or taken from the vendor spec for the target GPU.

## 14. Related Mechanisms

- implements: [chunked-prefill](../mechanisms/scheduling/chunked-prefill.md)
- uses: [roofline-and-arithmetic-intensity](roofline-and-arithmetic-intensity.md)
- uses: [memory-hierarchy](memory-hierarchy.md)
- constrained_by: [attention-backend-dispatch](../mechanisms/attention/attention-backend-dispatch.md)
- measured_by: [latency-throughput-goodput](latency-throughput-goodput.md)
- failure_mode: [scheduling-policies](../mechanisms/scheduling/scheduling-policies.md)

## 15. Sources

- vLLM: `vllm/config/scheduler.py`, `vllm/v1/core/sched/scheduler.py`, `vllm/v1/core/sched/output.py`, `vllm/v1/worker/gpu/model_runner.py`, `vllm/v1/attention/backends/flash_attn.py`.
- SGLang: `python/sglang/srt/model_executor/forward_mode.py`, `python/sglang/srt/managers/scheduler.py`, `python/sglang/srt/managers/schedule_batch.py`.
- Commits are inline in sections 8 and 9; pins in frontmatter.
