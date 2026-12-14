---
id: mechanism.graph-compile.runtime-graph
type: mechanism
domain: graph-compile
family: graph-management
title: Runtime Graph Management
aliases: [graph cache, graph invalidation, graph recapture, capture size policy, graph persistence]
frameworks: [vllm, sglang]
phases: [prefill, decode, cross-phase]
bottlenecks: [kernel-launch, hbm-capacity, cpu]
scope: [engine, gpu]
model_patterns: [dense, mla, sparse, hybrid, moe]
priority: P1
verified_at: '2026-12-03'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: Capturing CUDA graphs costs startup time and HBM, and a captured graph is valid only for the exact execution skeleton it recorded.
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# Runtime Graph Management

## 1. Problem

Capturing CUDA graphs costs startup time and HBM, and a captured graph is valid only for the exact execution skeleton it recorded. Too few shapes → eager fallback on real traffic; too many → startup/memory taken from the KV cache; a parallelism, expert-placement, page-size, or weight-storage change without recapture → stale pointers. Operators see long startups with no throughput gain, an eager fallback only at production batch sizes, or corruption after a weight update or elastic scale event.

## 2. First Principles

A graph is valid for a batch iff all hold:

```
same kernel topology   (backend, dtype, quantization, LoRA on/off)
same tensor addresses  (weights, KV cache, workspace, inputs)
same launch geometry   (grid/block from captured shape)
same metadata layout   (attention metadata, block table, seq lens)
```

World-size, expert-map, page-size, weight-storage, hidden-mode, or backend changes violate one. The management problem:

```
choose S to maximize  Σ_traffic P(shape)·saved_launch(shape)
subject to            startup(S) ≤ budget, graph_memory(S) ≤ HBM_budget
```

`P(shape)` is real traffic, not theoretical max batch. Invalidation is correctness, not optimization: replaying an invalid graph is undefined behavior.

## 3. Mechanism

Five responsibilities: resolve mode/sizes from config, platform defaults, attention capability, and phase role; capture in deterministic order into a shared pool with warmup and static buffers; cache/dispatch by a shape key covering every topology dimension; invalidate/recapture when validity breaks; account memory/time per phase. Optional sixth: persist graphs to disk and restore them under a strict address-layout contract.

## 4. Algorithm / Dataflow

1. Resolve `(mode, phase backend, capture sizes)`; apply disaggregation/role overrides.
2. Warm up, allocate persistent buffers/workspaces, lock workspace growth.
3. Capture in fixed order (larger shapes first / piecewise before full) under one pool; record memory/time per phase.
4. Per step, compute the shape key, look up the graph, pad to the captured bucket, replay, slice output.
5. No key → eager or piecewise.
6. On invalidation, drop and recapture, or defer to between forwards.
7. Optionally persist/restore across restarts.

## 5. Data Structures / Tensor Layout

- **vLLM `BatchExecutionDescriptor`**: `cg_mode`, `num_tokens`, `num_reqs`, `uniform_token_count`, `max_query_len`, `num_active_loras`, `num_ubatches`; key of `CudaGraphManager.graphs` `vllm/v1/worker/gpu/cudagraph_utils.py:75-90,194`.
- **vLLM candidates**: `_candidates` keyed by `(num_tokens, num_active_loras)`; `_decode_descs` keyed by `(query_len, num_active_loras, num_ubatches)` and indexed by request count `vllm/v1/worker/gpu/cudagraph_utils.py:210-240`.
- **SGLang `ShapeKey`**: `size` (tokens for prefill/ragged verify, requests for decode), `variant_label`, `attention_variant`, `logits_variant` `python/sglang/srt/model_executor/runner/shape_key.py:17-30`.
- **SGLang tables**: `_graphs`/`_outputs`/`_capture_inputs` keyed by `ShapeKey`; `BreakableCUDAGraph` holds segment graphs plus eager callables `python/sglang/srt/model_executor/runner_backend/full_cuda_graph_backend.py:105-140,236-270`, `.../runner_backend_utils/breakable_cuda_graph/breakable_cuda_graph.py:365-410`.
- **SGLang accounting**: `graph_memory_usage`/`graph_time_usage` keyed by `prefill`, `decode`, `target_verify`, `draft_prefill`, `draft_decode`, `draft_extend` `python/sglang/srt/model_executor/graph_memory_usage.py:5-40`.
- **vLLM accounting**: `CUDAGraphStat` per dispatch (unpadded/padded tokens, padding count, mode) aggregated by `CUDAGraphLogging` `vllm/compilation/cuda_graph.py:32-120`.

## 6. Cost Model

- **Startup:** `Σ(warmup + capture)`; prefill and full decode graphs cost more than small decode buckets; profile-only capture estimates it without keeping graphs.
- **Memory:** graph intermediates share a pool; the largest shape sets the floor, smaller shapes reuse blocks if captured later. FULL graphs bake KV pointers, so the KV allocation precedes capture.
- **Replay win:** launch count × CPU cost, minus eager metadata and padding waste.
- **Invalidation:** recapture is a startup-like pause; elastic scaling and weight updates must schedule it between forwards.
- **Helps:** long-lived servers with stable traffic/parallelism; capture sizes matching p99 batch.
- **Does not:** short-lived jobs, highly elastic fleets, or shapes too diverse to bucket without padding waste.

## 7. When It Helps / When It Does Not

- Stable decode fleet: capture request buckets to p99 and prefill token buckets; replay nearly always.
- PD disaggregation: prefill disables decode graphs, decode disables prefill; role switch recaptures on demand.
- Elastic EP/DP: world-size changes invalidate graphs; recapture after scale, keeping old graphs until the new set is ready.
- Online weight update: in-place load keeps replay valid; reallocation needs recapture — expose as an option.
- Multi-tenant LoRA: separate graphs per active-LoRA count, or always run the LoRA path.
- Long-tail shapes: eager fallback is often cheaper than capturing every size.

## 8. vLLM Implementation
- **Mode and sizes resolve from capability, not just config.** `resolve_cudagraph_mode_and_sizes` downgrades to the weakest attention backend's support and records the result `vllm/config/compilation.py:1577-1680`; auto-resolution in [8f121f7](https://github.com/vllm-project/vllm/commit/8f121f7879669b5b6aced90f3d47a518ffd7f95d).
- **Platform defaults own size grids.** `get_cudagraph_capture_defaults` returns SM100 prefill/decode token/request caps; the platform exposes prefill/decode/varlen grids `vllm/platforms/cuda.py:640-652`, `vllm/platforms/interface.py:1515-1550`; sizing policy moved into the platform in [cf2e8d0](https://github.com/vllm-project/vllm/commit/cf2e8d036a5dd28a3bde0d831a9794a0b1e036dd).
- **The manager precomputes candidates and dispatches by descriptor.** `_init_candidates` expands token/request grids, LoRA cases, and microbatch twins; `dispatch` picks the smallest captured graph covering the batch `vllm/v1/worker/gpu/cudagraph_utils.py:210-300,553-600`.
- **Full graphs replay without passing tensors.** Inputs are already in static buffers; `run_fullgraph` receives the descriptor and returns the captured output `vllm/v1/worker/gpu/model_runner.py:2183-2196`, `.../cudagraph_utils.py:599-630`.
- **Capture order is piecewise then full.** FULL graphs no wider than the widest PIECEWISE graph fit in buffers already allocated in the shared pool `vllm/v1/worker/gpu/cudagraph_utils.py:478-500`.
- **Graph memory is profiled before the real KV cache.** `profile_cudagraph_memory` bootstraps a minimal KV cache, captures a sample of the largest FULL graphs into a throwaway pool, extrapolates, discards every profiling graph, and reserves headroom `vllm/v1/worker/gpu/cudagraph_utils.py:1005-1100`, `.../model_runner.py:1152-1170`.
- **Workspace is locked after capture.** `lock_workspace` makes later scratch growth/new persistent resources raise, so a resize cannot free storage a graph points into `vllm/v1/worker/workspace.py:384-400`.
- **Invalidation is global.** `CUDAGraphWrapper` and `BreakableCUDAGraphWrapper` expose `clear_all_graphs`; vLLM uses it on shutdown (RCCL comm abort on ROCm) and after profiling captures `vllm/compilation/cuda_graph.py:172-235`, `.../breakable_cudagraph.py:277-325`, `vllm/v1/worker/gpu/model_runner.py:2562-2568`.
- **Weight updates do not recapture graphs.** The update session loans KV-cache memory for staging, loads into the selected model, and ends without `capture_model` or clearing graphs; address stability is the loader's contract `vllm/v1/worker/gpu_worker.py:1766-1900`. A loader that reallocates parameter storage would require a recapture this path does not do.
- **Breakable graphs have their own cache.** `BreakableCUDAGraphWrapper` stores an entry per descriptor and replays segments plus eager callables; clearing is explicit `vllm/compilation/breakable_cudagraph.py:248-340`.
- **Cross-process graph persistence is not implemented at this pin.** Searching `vllm/compilation/` and `vllm/v1/worker/gpu/` finds sleep-mode offload and profiling capture, not a restorable archive.

## 9. SGLang Implementation
- **Phase config resolves defaults plus role overrides.** Decode defaults to full and prefill to breakable on CUDA; a prefill role disables decode capture and vice versa `python/sglang/srt/model_executor/cuda_graph_config.py:28-141`, `python/sglang/srt/arg_groups/cuda_graph_hook.py:663-674`.
- **Capture sizes come from deterministic grids.** Decode uses a dense small-batch grid plus coarser large-batch steps; spec decode is denser; `disable_cuda_graph_padding` captures every batch size up to max `python/sglang/srt/arg_groups/cuda_graph_hook.py:588-660`.
- **The runner filters buckets by parallel alignment.** `get_batch_sizes_to_capture` filters by attention TP/CP alignment, clamps to the request pool, appends the padded max request count, and derives the compile bucket from `torch_compile_max_bs` `python/sglang/srt/model_executor/runner/base_cuda_graph_runner.py:64-130`.
- **Dispatch is bucket lookup plus padding.** `can_run_graph` rejects above the largest key; `_pad_to_bucket` rounds up; `load_batch` copies live state into static buffers `python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py:999,1666`, `.../base_cuda_graph_runner.py:189-200`.
- **Graphs cache by full shape key.** `ShapeKey` includes size, LoRA/prefix variant, attention variant (DSA dense/sparse, candidate), and logits variant `python/sglang/srt/model_executor/runner/shape_key.py:17-30`, `.../runner_backend/full_cuda_graph_backend.py:105-140`.
- **Memory/time is tracked per phase and replaced on recapture.** `replace_graph_memory_usage` zeroes only recaptured phases and keeps the rest `python/sglang/srt/model_executor/graph_memory_usage.py:19-40`, `.../model_runner.py:1900-1915,2590-2610`.
- **Elastic EP invalidates and rebuilds decode graphs.** `_recapture_elastic_cuda_graphs` drops state, recaptures, and replaces accounting; scale-up recapture in [de123f3](https://github.com/sgl-project/sglang/commit/de123f38bbc95ea9b14c5c01bab2cac89832b9e1), freeing old graphs in [c67db7c](https://github.com/sgl-project/sglang/commit/c67db7c76280986ee936af4b3a1019397b0c285e) `python/sglang/srt/model_executor/model_runner.py:2571-2630`.
- **Recapture is deferred between forwards.** `maybe_recapture_elastic_graphs` clears a pending flag and rebuilds outside the forward, because capture at the tail of a forward would free the pool its output points into `python/sglang/srt/model_executor/model_runner.py:2571-2585`.
- **PD role switch captures decode graphs on demand.** `ensure_decode_cuda_graphs` enables the backend and captures default or router-provided capture-to-fit sizes; idempotent and skips if graphs exist `python/sglang/srt/model_executor/model_runner.py:1855-1892`, `python/sglang/srt/disaggregation/role_switch.py:164-168`; role switching in [1f60dde](https://github.com/sgl-project/sglang/commit/1f60ddef5dc2ae3bbfbe0c5cea45690c4b60a251), graph reuse in [889658a](https://github.com/sgl-project/sglang/commit/889658a5be0331a23794eb43ab7fa6421029d651), DP fix in [af49ada](https://github.com/sgl-project/sglang/commit/af49ada16d9b4e7535fd6ff542247f50b8c92c9f).
- **Weight updates can request recapture explicitly.** `update_weights_from_disk(..., recapture_cuda_graph=True)` calls the runner's recapture after loading; default False because an in-place load keeps addresses valid `python/sglang/srt/model_executor/model_runner_components/weight_updater.py:196-283`, `.../model_runner.py:1842-1853`.
- **Cross-process persistence exists via Foundry.** `--cuda-graph-persistence` saves captured graphs and their layout on first start and restores them later; unsupported configs fall back to native capture `python/sglang/srt/utils/foundry_adapter.py:1-40,87-108,197`, `.../runner/decode_cuda_graph_runner.py:1343-1360`.
- **Breakable graphs segment at eager ops.** `eager_on_graph` ends the segment, records the eager callable, starts a new segment; `SharedReadEnds` orders when metadata may be read relative to replay `python/sglang/srt/model_executor/runner_backend_utils/breakable_cuda_graph/breakable_cuda_graph.py:269-370`, `python/sglang/srt/layers/attention/base_attn_backend.py:73-88`.
- **Graph variants are part of cache identity.** DSA dense/sparse and sequence-length buckets are captured separately and selected from host-side metadata `python/sglang/srt/layers/attention/graph_variants.py:19-103`.

## 10. Comparison

vLLM centers on `CudaGraphManager` with descriptor-keyed candidates and one global clear/recapture hook; it profiles graph memory before the real KV cache and locks workspace after capture. SGLang centers on per-phase runner/backend objects with `ShapeKey` caches, per-phase memory/time accounting, and first-class recapture paths for elastic EP, PD role switch, and weight update. vLLM has no cross-process persistence; SGLang integrates Foundry save/load. Both defer to eager above the captured set and treat invalidation as global.

## 11. Configuration / Compatibility

- vLLM: `--compilation-config`/`-cc` JSON with `cudagraph_mode`, `prefill_cudagraph_capture_token_sizes`, `decode_cudagraph_capture_request_sizes`, `max_decode_cudagraph_capture_tokens`, `cudagraph_capture_sizes`; top-level `--cudagraph-capture-sizes`, `--max-cudagraph-capture-size`; `sleep_mode_offload_cudagraph` `vllm/engine/arg_utils.py:1857-1868,1931`.
- SGLang: `--cuda-graph-config` per-phase JSON, `--disable-cuda-graph`, `--disable-cuda-graph-padding`, `--cuda-graph-max-bs-decode`, `--cuda-graph-bs-decode`, `--cuda-graph-persistence`.
- FULL capture requires KV allocation first; elastic/DP changes require recapture; breakable needs backends with out-of-graph metadata; memory saver + breakable are incompatible on XPU/NPU.

## 12. Failure Modes / Diagnostics

| Symptom | Likely cause | Cheapest check |
|---|---|---|
| Long startup, no speedup | Buckets do not match traffic | Compare dispatch histogram with capture list |
| Eager fallback at high concurrency | Max captured request/token too low | Raise decode request or prefill token cap |
| Crash after elastic scale | Old world-size graphs replayed | Check recapture flag and clear path |
| Corrupt output after weight reload | Weights moved, graphs kept old pointers | Recapture or load in place |
| Graph memory reported 0 then OOM | Memory profiling skipped/incorrect | Check `profile_cudagraph_memory` |
| Recapture spikes ITL | Recapture inside forward | Defer to between forwards |
| Restart always recaptures | Persistence off/unsupported | Check `--cuda-graph-persistence` and fallback log |
| Capture-to-fit misses router batch | Role switch got no/incorrect list | Check `ensure_decode_cuda_graphs(capture_bs)` caller |

## 13. Performance Evidence

No measured numbers were captured. Startup, memory, and recapture costs are workload-specific and remain `待验证` until measured with `gpu/dtype/shape/metric/value/source`.

## 14. Related Mechanisms

- manages: `mechanisms/graph-compile/cuda-graph.md`
- uses: `mechanisms/graph-compile/torch-compile.md`
- requires: `mechanisms/attention/attention-backend-dispatch.md`
- requires: `mechanisms/kv-cache-state/paged-kv-allocation.md`
- extends: `mechanisms/parallelism/expert-parallelism.md`
- extends: `mechanisms/disaggregation/pd-disaggregation.md`
- extends: `mechanisms/weight-memory/weight-loading.md`
- measured_by: `mechanisms/observability/end-to-end-metrics.md`

## 15. Sources

- vLLM: `vllm/config/compilation.py`, `vllm/platforms/cuda.py`, `vllm/platforms/interface.py`, `vllm/v1/worker/gpu/cudagraph_utils.py`, `vllm/v1/worker/gpu/model_runner.py`, `vllm/v1/worker/gpu_worker.py`, `vllm/v1/worker/workspace.py`, `vllm/compilation/cuda_graph.py`, `vllm/compilation/breakable_cudagraph.py`.
- SGLang: `python/sglang/srt/model_executor/cuda_graph_config.py`, `.../runner/`, `.../runner_backend/full_cuda_graph_backend.py`, `.../runner_backend_utils/breakable_cuda_graph/`, `.../graph_memory_usage.py`, `.../model_runner_components/weight_updater.py`, `python/sglang/srt/disaggregation/role_switch.py`, `python/sglang/srt/utils/foundry_adapter.py`, `python/sglang/srt/layers/attention/graph_variants.py`.
