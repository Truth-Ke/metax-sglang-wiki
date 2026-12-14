---
id: mechanism.weight-memory.planning
type: mechanism
domain: weight-memory
family: memory-planning
title: GPU Memory Planning
aliases: [memory budget, KV cache sizing, gpu memory utilization, extensible KV cache]
frameworks: [vllm, sglang]
phases: [cross-phase]
bottlenecks: [hbm-capacity]
scope: [gpu, engine, replica]
model_patterns: [dense, moe, hybrid, mla]
priority: P0
verified_at: '2026-12-03'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: An engine must divide one HBM budget among weights, KV cache, activation and workspace peaks, CUDA graph pools, allocator fragmentation, and runtime headroom.
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# GPU Memory Planning

## 1. Problem

An engine must divide one HBM budget among weights, KV cache, activation and
workspace peaks, CUDA graph pools, allocator fragmentation, and runtime
headroom. Split too aggressively toward weights or graphs and startup OOMs;
split too conservatively and the KV cache is too small, so requests preempt or
queue despite idle HBM. The operator symptom is `No available memory for the
cache blocks`, repeated preemptions at low reported concurrency, or a KV
capacity far below the arithmetic estimate.

## 2. First Principles

The memory ledger at steady state is:

```
B_total = B_weights + B_kv + B_act_peak + B_graph + B_workspace
        + B_frag + B_runtime_reserve
```

KV bytes per token, for standard attention:

```
bytes_per_token = Σ_layers num_kv_heads_l × (head_dim + head_dim_v) × dtype_bytes
```

MLA stores one latent vector per token instead of separate K/V. Capacity then
follows:

```
tokens_capacity  = floor(B_kv / bytes_per_token)
blocks_capacity  = floor(B_kv / bytes_per_block)
concurrency     ≈ tokens_capacity / average_sequence_length
```

`B_act_peak` is set by the largest batch the engine will schedule
(`max_num_batched_tokens`, chunked-prefill size, decode batch); `B_graph` is
set by capture sizes and grows with `max_num_seqs`. Measurement is required
because allocator behavior, temporary workspaces, and kernel autotuning make
the peak larger than the sum of parameter shapes.

## 3. Mechanism

Measure the non-KV footprint with a representative dummy forward, subtract it
from the memory the operator allows the engine to use, and give the remainder
to the KV pool in fixed-size pages. Measure before the pool exists, allocate
the pool once, then keep the split static for the life of the engine — or
re-size the pool after graph capture and warmup when the true non-KV peak is
known.

The invariant is that the KV pool is sized from a measured peak, not from a
parameter-count estimate, and that every rank agrees on the same block count
so collective kernels see identical shapes.

## 4. Algorithm / Dataflow

1. Read total device memory and the configured utilization/fraction.
2. Record free memory, then load weights and measure the pre-load baseline.
3. Run a dummy forward at the maximum batch/token shape to force activation,
   workspace, and kernel-autotuning peaks.
4. Optionally capture or estimate CUDA graph memory.
5. Compute `B_kv = requested_memory − measured_non_kv − graph_estimate`.
6. Derive `num_blocks = B_kv // bytes_per_block`; if `max_model_len` is auto,
   fit it to the available blocks; if several ranks disagree, use the minimum.
7. Allocate the KV pool and block tables; capture graphs; optionally re-size
   the pool after capture.
8. Expose the resulting token capacity and request limit to the scheduler.

## 5. Data Structures / Tensor Layout

- **KV cache group**: layers sharing one manager policy, block size, and DCP sharding.
- **Page/block**: `block_size` tokens; bytes = `num_heads × num_states × (head_dim + head_dim_v) × dtype_size`, padded for alignment.
- **Block pool**: fixed number of block IDs plus a null block; block tables map request positions to physical blocks.
- **KV cache tensor**: a byte region per group/layer with layer and block strides; groups may alias byte 0 in a block-compact layout.
- **SGLang pools**: K/V buffers, `req_to_token` table, sampling-params pool, optional Mamba/recurrent state pool, and unified-memory pools.
- **Graph pool**: captured CUDA graph allocations, sized by capture batch sizes.

## 6. Cost Model

- **Compute**: profiling adds one dummy forward plus optional graph capture at startup.
- **Memory**: `B_kv` is the residual; every MiB given to weights/graphs is a MiB removed from token capacity.
- **Communication**: none directly; a smaller per-rank pool can force more preemption and recompute traffic.
- **When it helps**: large models with tight HBM, long-context workloads where KV dominates, and multi-tenant deployments where concurrency is the SLO.
- **When it does not**: short-context workloads where activation/workspace dominates, or when weights already consume nearly all HBM and no split can create meaningful capacity.

## 7. When It Helps / When It Does Not

- **Long context** makes `bytes_per_token × context` dominant; KV sizing accuracy matters more than graph memory.
- **Large batch decode** makes activation/workspace and graph pools significant; under-reserving them causes post-startup OOM.
- **MoE with EP** changes per-rank weight bytes and all-to-all buffer needs; the reserve must include communication buffers.
- **Hybrid/recurrent models** add a second pool (Mamba state), so token capacity and request capacity are separately capped.
- **Multi-process GPUs** make profiling noisy: another process allocating between the free-memory snapshot and the dummy run invalidates the result.

## 8. vLLM Implementation

- `gpu_memory_utilization` is unset by default and resolves to 1.0 when the extensible KV cache is active (the default on CUDA/ROCm) or 0.92 otherwise; with the extensible cache, leave it unset unless something vLLM does not measure needs memory. `vllm/config/cache.py:220-271` `vllm/config/cache.py:230-238` `vllm/config/cache.py:493-500`
- `kv_cache_memory_bytes` is an explicit manual override that disables extensible sizing and ignores utilization; `num_gpu_blocks_override` is a testing knob for preemption, not a deployment sizing path. `vllm/config/cache.py:265-267` `vllm/config/cache.py:382-401`
- `determine_available_memory` snapshots free memory, runs `profile_run` under `memory_profiling`, estimates CUDA graph memory, and computes `available_kv_cache_memory_bytes = requested − non_kv − graph_estimate`. `vllm/v1/worker/gpu_worker.py:744-885`
- The estimate-based profiling path runs when the extensible cache is unavailable: CUDA graph memory is an explicit estimate (`VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS`) subtracted from the KV budget. Setting `kv_cache_memory_bytes` is not this path: the worker runs `profile_run` only to compile, then returns the configured byte count verbatim and logs that it ignores `gpu_memory_utilization`. With the default extensible KV cache the pool is sized from free memory after graph capture instead. `vllm/v1/worker/gpu_worker.py:759-781` `vllm/v1/worker/gpu_worker.py:813-818` `vllm/v1/worker/gpu_worker.py:847-851` `vllm/envs.py:352` `vllm/v1/core/kv_cache_planning.py:1634-1675` [ebb9cc5f2b](https://github.com/vllm-project/vllm/commit/ebb9cc5f2b26d73222c08e42b32fcf59e831386c)
- A measured profiling result can be persisted and reused across boots, making the split reproducible when the GPU and workload are unchanged. `vllm/v1/worker/gpu_worker.py:757` `vllm/v1/worker/startup_plan.py:142-185` [e97c3cb303](https://github.com/vllm-project/vllm/commit/e97c3cb303f9ba54ed1c73b14f880760cfdfd344)
- KV planning merges layer specs across workers, forms groups, computes bytes per block, and derives `num_blocks = available_memory // bytes_per_block`, reserving one null block. `vllm/v1/core/kv_cache_planning.py:1339-1475`
- If `max_model_len` is auto, auto-fit shortens it to what the available blocks can hold; the check raises a concrete "estimated maximum model length" when even one request does not fit. `vllm/v1/core/kv_cache_planning.py:1146` (auto-fit) and `:98-138` (error message)
- Per-page bytes come from `AttentionSpec`: `num_heads × num_states × (head_size + head_size_v) × dtype_size`, with optional padding and MLA's single latent state. `vllm/v1/kv_cache_interface.py:457-515`
- All ranks re-plan to the smallest block count so TP/PP collectives see identical pool shapes. `vllm/v1/core/kv_cache_planning.py:1452-1467`
- Activation/workspace is bounded by `max_num_batched_tokens`, and per-request buffers/graph capture by `max_num_seqs`; these are the shapes the profiler must exercise. `vllm/config/scheduler.py:47-76`
- Capture sizes and the maximum capture size determine graph-pool growth and are configurable. `vllm/config/compilation.py:893-905`
- With the extensible KV cache, the resolved default utilization is 1.0 and the pool takes all device memory left after the measured non-KV footprint. `vllm/config/cache.py:382-400` [860da3dafd](https://github.com/vllm-project/vllm/commit/860da3dafdbb1e24a6aef821b4ca7bceeb9b87d8)
- The KV planner implements grouping, placement, and shrink as one Core-owned path. `vllm/v1/core/kv_cache_planning.py:1339-1475` [dd08385536](https://github.com/vllm-project/vllm/commit/dd08385536adb5a750ab51b7b9406adbf4aec14d)

## 9. SGLang Implementation

- `mem_fraction_static` is defined as `(weights + KV pool) / GPU capacity`; the automatic value reserves activation (`chunked_prefill_size × 1.5`), graph memory, TP/PP slack, and DeepEP all-to-all buffers. `python/sglang/srt/arg_groups/memory_hook.py:76-100` `python/sglang/srt/arg_groups/memory_hook.py:315-377`
- `ModelRunner.alloc_memory_pool` hands the measured `pre_model_load_memory` to the KV configurator and stores the resulting token capacity, request limit, and pools. `python/sglang/srt/model_executor/model_runner.py:1085-1135`
- `_profile_available_bytes` computes `rest = free − pre_model_load_memory × (1 − mem_fraction_static) − multimodal reservation`, then subtracts Mamba/draft reserves; if weights leave nothing, it raises with the minimum viable `mem_fraction_static`. `python/sglang/srt/mem_cache/kv_cache_configurator.py:3379-3460`
- `KVCacheConfigurator` is the single owner of pool sizing; the runner delegates to it. `python/sglang/srt/mem_cache/kv_cache_configurator.py:589-670` [d6cf2908ce](https://github.com/sgl-project/sglang/commit/d6cf2908ce5bd4b24843c165194972257cc97dcc)
- Post-capture KV sizing can measure free memory after graph capture and warmup instead of reserving graphs up front. `python/sglang/srt/mem_cache/kv_cache_configurator.py:3412-3424` `python/sglang/srt/arg_groups/memory_hook.py:323-329`
- Resident weight memory is charged into KV sizing: `account_preloaded_weights` adds preloaded bytes to `pre_model_load_memory` (`python/sglang/srt/model_executor/model_runner.py:1059-1074`), speculative draft weights are charged to the same budget ([0c065671c9](https://github.com/sgl-project/sglang/commit/0c065671c94c17851f691da1551e3cab8bd99a13)), and the KV-sizing error names draft weights (`python/sglang/srt/mem_cache/kv_cache_configurator.py:3434-3450`). [08315c56df](https://github.com/sgl-project/sglang/commit/08315c56df3886d8d584f2766712018402c4f585)
- `resolve_max_num_reqs` estimates concurrency as `token_capacity / context_len × 512`, clamped to `[2048, 4096]`; without a user limit it takes `min(estimated, token_capacity // 2)`, and with `max_running_requests` it takes `min(user_limit // attn_dp_size, token_capacity // 2)`. A Mamba state pool can cap it further. `python/sglang/srt/mem_cache/kv_cache_configurator.py:3522-3565`
- KV pool bytes are the sum of K/V buffers (plus scales and dequant buffers), and per-token row bytes are `head_num × head_dim × dtype.itemsize`. `python/sglang/srt/mem_cache/memory_pool.py:248-260` `python/sglang/srt/mem_cache/memory_pool.py:3033-3055`
- CUDA graph ceilings are configurable (`python/sglang/srt/arg_groups/fields/exec_.py:762-780`), and the default decode ceiling is clamped to `max_running_requests // attn_dp_size` (`python/sglang/srt/arg_groups/memory_hook.py:210-213`).
- The prefill token budget is raised to at least the chunked-prefill size so activation sizing and scheduling agree. `python/sglang/srt/arg_groups/memory_hook.py:30-50`
- VLM sizing adds the multimodal runtime reservation before the KV split. `python/sglang/srt/mem_cache/kv_cache_configurator.py:3425-3432`

## 10. Comparison

vLLM plans from a dummy profiling run, or with the extensible KV cache from
free memory measured after graph capture and warmup; the KV pool is the
residual, and auto-fit can shorten `max_model_len`. SGLang plans from a
pre-weight-load free-memory baseline and a static fraction that explicitly
reserves activation and graph memory, or from post-capture free memory when
post-capture sizing is enabled; it derives both token capacity and a
request-count estimate, and separately caps hybrid Mamba pools. vLLM shrinks
all ranks to the smallest block count; SGLang all-reduces token capacity with
`MIN` across PP ranks. Their manual knobs are not co-equal deployment paths:
`kv_cache_memory_bytes` is an explicit override that disables extensible
sizing, `num_gpu_blocks_override` is a testing knob, and SGLang's
`max_total_tokens` is documented for development/debugging. vLLM's
extensible sizing is the default; SGLang's post-capture sizing is opt-in.
`vllm/config/cache.py:265-267` `vllm/config/cache.py:382-389`
`python/sglang/srt/arg_groups/fields/schedule.py:46-53`

## 11. Configuration / Compatibility

- vLLM: `--gpu-memory-utilization` (leave unset with the extensible cache), `--kv-cache-memory-bytes` (explicit override), `--num-gpu-blocks-override` (testing only), `--max-model-len`, `--max-num-batched-tokens`, `--max-num-seqs`, `--cudagraph-capture-sizes`/`--max-cudagraph-capture-size`. `vllm/config/cache.py:220-271` `vllm/config/scheduler.py:47-76` `vllm/config/compilation.py:893-905`
- SGLang: `--mem-fraction-static`, `--max-total-tokens` (development/debugging override), `--max-running-requests`, `--chunked-prefill-size`, `--max-prefill-tokens`, `--max-mamba-cache-size`, `--hicache-ratio`, `--enable-unified-memory`. `python/sglang/srt/arg_groups/fields/schedule.py:28-80` `python/sglang/srt/arg_groups/fields/schedule.py:258` `python/sglang/srt/arg_groups/fields/memory.py:89-130`
- Hardware constraints: hybrid models need a second pool; MLA changes bytes per token; EP all-to-all buffers consume memory outside the KV pool; unified-memory devices must use system memory accounting instead of `mem_get_info`.

## 12. Failure Modes / Diagnostics

- **Startup OOM before the pool exists** -> activation/workspace peak underestimated; lower `max_num_batched_tokens`/chunk size or reduce graph capture sizes. `gpu_memory_utilization` only scales the byte budget (`requested = total * util`) and cannot create headroom; when free memory is below the requested budget the worker raises at startup.
- **`No available memory for the cache blocks`** -> non-KV footprint exceeds the requested budget; the vLLM error prints the estimated maximum model length and a hint. `vllm/v1/core/kv_cache_planning.py:98-135`
- **KV capacity far below arithmetic** -> another process shared the GPU during profiling or allocator fragmentation pinned segments; isolate the GPU and re-measure. `vllm/v1/worker/gpu_worker.py:826-834`
- **Preemptions at low concurrency** -> request limit or per-request buffers, not token capacity, are binding; check `max_num_seqs`/`max_running_requests` and block-table overhead.
- **Hybrid model clamps concurrency** -> Mamba state slots are the cap; vLLM/SGLang both report the capping pool. `python/sglang/srt/mem_cache/kv_cache_configurator.py:3535-3560`
- **Post-capture resize mismatch** -> enabling post-capture sizing changes the reserve assumptions; verify that graph memory is not counted twice. `python/sglang/srt/mem_cache/kv_cache_configurator.py:3412-3424`

## 13. Performance Evidence

No measured numbers were produced; every value is `待验证`.

| gpu | dtype | shape | metric | value | source |
|---|---|---|---|---|---|
| any | BF16 | fixed HBM, varying utilization | concurrent requests | 待验证 | this protocol |
| any | FP8 | 32K context | KV tokens capacity | 待验证 | `kv_cache_planning.py` |
| any | BF16 | max batch profile | activation peak | 待验证 | `vllm/v1/worker/gpu_worker.py:744` |
| any | BF16 | graph capture sizes | graph pool bytes | 待验证 | `vllm/config/compilation.py:893` |

Protocol: hold model and HBM fixed, sweep the split, and record startup
success, KV tokens, concurrent requests at a fixed SLO, and preemption count.
Submit-message capacity numbers are `提交口径`.

## 14. Related Mechanisms

- `../weight-memory/weight-loading.md` — produces the weight bytes and transient load peak.
- `../weight-memory/weight-residency-offload.md` — changes the resident weight term.
- `../kv-cache-state/paged-kv-allocation.md` — consumes the block budget.
- `../scheduling/preemption.md` — the visible symptom of an undersized pool.
- `../graph-compile/cuda-graph.md` — the graph pool in the ledger.
- `../kv-cache-state/hybrid-state.md` — the second pool for recurrent state.

## 15. Sources

- vLLM: `vllm/config/cache.py`, `vllm/config/scheduler.py`, `vllm/config/compilation.py`, `vllm/v1/worker/gpu_worker.py`, `vllm/v1/core/kv_cache_planning.py`, `vllm/v1/kv_cache_interface.py`.
- SGLang: `python/sglang/srt/arg_groups/memory_hook.py`, `python/sglang/srt/model_executor/model_runner.py`, `python/sglang/srt/mem_cache/kv_cache_configurator.py`, `python/sglang/srt/mem_cache/memory_pool.py`.
- Pins: vLLM `df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3`; SGLang `49c9d75462ff8b7192c20f117bbd861d4dffd3ad`.
