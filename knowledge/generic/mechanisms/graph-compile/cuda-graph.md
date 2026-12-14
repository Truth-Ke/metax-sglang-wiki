---
id: mechanism.graph-compile.cuda-graph
type: mechanism
domain: graph-compile
family: cuda-graph
title: CUDA Graph
aliases: [CUDA graph capture, graph replay, full graph, piecewise graph, breakable CUDA graph]
frameworks: [vllm, sglang]
phases: [prefill, decode, cross-phase]
bottlenecks: [kernel-launch, cpu, synchronization]
scope: [engine, gpu]
model_patterns: [dense, gqa, mla, sparse, hybrid, moe]
priority: P0
verified_at: '2026-12-03'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: A decode step launches hundreds to thousands of small kernels.
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# CUDA Graph

## 1. Problem

A decode step launches hundreds to thousands of small kernels. At batch 1-32 each runs for microseconds while the CPU spends microseconds dispatching, so the GPU idles between kernels and step latency tracks Python/launch overhead rather than math. Operators see decode ITL that does not improve with a faster GPU, a profile dominated by gaps, or CPU-bound warnings from `torch.cuda.graph`. CUDA graphs replace per-launch CPU work with one `cudaGraphLaunch`.

## 2. First Principles

For `K` kernels per forward, launch cost `t_l`, GPU work `t_k`:

```
eager ≈ Σ(t_k + t_l);   replay ≈ Σ t_k + t_graph_launch
```

Savings are `K·t_l - t_graph_launch`: large when `t_k` is small (decode, small batch), negligible when the GPU is saturated (large prefill). Replay also removes CPU jitter.

Replay re-executes recorded addresses and grid dimensions, so every tensor must keep its address and shape. That forces static input buffers, fixed batch shapes (or padding to a captured shape), stable KV-cache addresses, and kernels whose grid does not depend on dynamic values.

## 3. Mechanism

Capture the forward once per shape into `torch.cuda.CUDAGraph`, then replay. Three granularities: **full** (whole forward including attention metadata; fastest, requires graph-safe backends and captured shapes), **piecewise** (split at attention/graph-unsafe ops, each piece captured, unsafe ops eager between replays), and **breakable** (one capture pass interrupted at registered eager break points by ending/restarting stream capture; artifact is an ordered list of graph segments and eager callables, without torch.compile FX splitting). Captures share one memory pool so intermediates are reused across shapes; capture order matters (larger shapes first).

## 4. Algorithm / Dataflow

1. Warm up outside capture (load kernels, autotune, allocate workspaces), run dummy forwards.
2. Prepare static inputs: persistent buffers, copy the real batch, build host-side attention metadata if required.
3. Capture: `with torch.cuda.graph(g, pool=pool): forward(static_inputs)`.
4. Replay: copy inputs into the same buffers, run eager metadata ops if any, `g.replay()`, read captured outputs.
5. Dispatch by batch descriptor (tokens, requests, query length, LoRA count); no match → eager or piecewise.
6. Invalidate and recapture when addresses/topology change.

## 5. Data Structures / Tensor Layout

- `torch.cuda.CUDAGraph` plus a shared mempool id.
- **vLLM `BatchDescriptor`**: `num_tokens`, `num_reqs` (None for piecewise), `uniform`, `num_active_loras` — graph cache key `vllm/forward_context.py:30-53`.
- **vLLM `BatchExecutionDescriptor`**: `cg_mode`, `num_tokens`, `num_reqs`, `uniform_token_count`, `max_query_len`, `num_active_loras`, `num_ubatches` `vllm/v1/worker/gpu/cudagraph_utils.py:75-90`.
- **SGLang `CudaGraphConfig`**: per-phase `PhaseConfig(backend, max_bs, bs, max_context_size, full_prefill_max_req, ...)` `python/sglang/srt/model_executor/cuda_graph_config.py:39-150`.
- **SGLang static buffers**: `ForwardInputBuffers` at `python/sglang/srt/model_executor/input_buffers.py:60`, `ShapeKey` at `python/sglang/srt/model_executor/runner/shape_key.py:22`, and `GraphSlot`/`CudaGraphBufferRegistry` with padding policy at `python/sglang/srt/model_executor/cuda_graph_buffer_registry.py:157,322`.
- Captured outputs are owned by the graph pool; vLLM weak-refs them, SGLang optionally reuses one output buffer across shapes `vllm/compilation/cuda_graph.py:250-340`, `python/sglang/srt/model_executor/runner_backend/full_cuda_graph_backend.py:56-120`.

## 6. Cost Model

- **Capture:** ≥1 warmup plus one capture forward per shape; startup time and graph memory grow with buckets.
- **Replay:** one graph launch plus eager work left outside (attention metadata for piecewise/breakable, sampling tail).
- **Memory:** each graph holds intermediates in the shared pool; the largest graph sets the floor.
- **Helps:** small-batch decode, MoE with many small expert kernels, prefill small enough that launch overhead is visible.
- **Does not:** large prefill where GPU work dominates; dynamic shapes whose padding wastes more than the launch saving; backends that synchronize inside the forward.

## 7. When It Helps / When It Does Not

- Decode batch 1-64: canonical win; full graph when the backend supports it.
- Prefill: full prefill graphs help small/prefill-light workloads; large chunked prefill is GPU-bound and padding can dominate.
- Spec decode: verify has query length `1+k`; a one-token graph cannot serve it unless the backend declares `UNIFORM_BATCH` or varlen decode.
- Hybrid/linear: recurrent state updates must be graph-safe; scatter/track kernels and checkpoints need static buffers.
- Dynamic batches: pad to buckets; `disable_cuda_graph_padding` captures every size and pays startup/memory.
- Weight updates: graphs hold parameter addresses; in-place is safe, reallocation needs recapture.

## 8. vLLM Implementation
- **Modes are an enum with a default.** `CUDAGraphMode` = `NONE`, `PIECEWISE`, `FULL`, `FULL_DECODE_ONLY`, `FULL_AND_PIECEWISE`; V1 defaults to `FULL_AND_PIECEWISE` `vllm/config/compilation.py:163-203,750-790`; the default changed from PIECEWISE in [24fab45](https://github.com/vllm-project/vllm/commit/24fab45d96a91b491db338ee02cd24e55b7fbb5f).
- **Mode resolves against backend capability.** If mixed-mode FULL is unsupported, the resolver downgrades to `FULL_AND_PIECEWISE`/`FULL_DECODE_ONLY`; spec decode with query length > 1 needs at least `UNIFORM_BATCH`; missing piecewise capture drops piecewise `vllm/config/compilation.py:1577-1680`, `vllm/v1/attention/backend.py:567-579`; auto-resolution landed in [8f121f7](https://github.com/vllm-project/vllm/commit/8f121f7879669b5b6aced90f3d47a518ffd7f95d).
- **Piecewise capture is the default fallback.** `CUDAGraphWrapper` wraps a compiled piece and replays when the forward context's runtime mode matches; it captures a graph per `BatchDescriptor` on first sight and checks input addresses in debug `vllm/compilation/cuda_graph.py:127-340`.
- **Full capture is centralized.** `CudaGraphManager.capture` iterates descriptors, warms up each shape, captures PIECEWISE first and FULL second so FULL fits the piecewise pool, and records each graph `vllm/v1/worker/gpu/cudagraph_utils.py:454-540`.
- **The model runner owns the lifecycle.** `capture_model` freezes GC, captures encoder/decoder/inner graphs/speculator, then locks workspace so later resizes cannot free graph buffers `vllm/v1/worker/gpu/model_runner.py:1172-1240`.
- **Capture sizes split by batch kind.** Prefill is token-keyed; uniform decode is request-keyed per query length; adaptive verification uses token-keyed varlen decode. Defaults: prefill ≤ 8192 tokens on SM100, decode requests ≤ `max_num_seqs`, decode tokens ≤ 8192 `vllm/config/compilation.py:812-880`, `vllm/platforms/cuda.py:640-652`.
- **The pool is shared and sleep-aware.** `capture_pool` yields the cuMem graph pool when sleep offloads graph memory and points NCCL's allocator at it `vllm/compilation/cudagraph_pool.py:31-45`.
- **Static input buffers are the runner's job.** `cudagraph_copy_inputs` is deprecated with no effect; the runner already passes persistent buffers `vllm/config/compilation.py:858-860,1114-1117`.
- **Breakable graphs replace FX splitting.** `eager_break_during_capture` decorates attention/KV custom ops, ends the segment, runs eager, records, starts a new segment; outputs must be in-place buffers `vllm/compilation/breakable_cudagraph.py:1-134`; landed in [8a56da3](https://github.com/vllm-project/vllm/commit/8a56da3845270837424ef4b7ee83ca97a7883025).
- **Full graphs work with separate attention routines.** FA2/FlashInfer support landed in [74f441f](https://github.com/vllm-project/vllm/commit/74f441f4b517a895ad12afd314a6f40caf657c4e); full graphs became the default for hybrid V1 models in [5f1af97](https://github.com/vllm-project/vllm/commit/5f1af97f86021cf2819e5ab2d84722dac53c2257).
- **Spec decode captures inside the draft context.** `capture_model` calls `self.speculator.capture()` under `draft_context()`; inner graphs are captured by the model state `vllm/v1/worker/gpu/model_runner.py:1216-1222`.
- **Fallback is explicit.** A batch without a descriptor runs eager/piecewise; a backend without full-graph support downgrades the mode at startup `vllm/v1/worker/gpu/model_runner.py:2183-2210`.

## 9. SGLang Implementation
- **Graph config is per phase.** `Phase` = decode/prefill, `Backend` = full/breakable/disabled; decode defaults to full, prefill to breakable on CUDA and disabled elsewhere `python/sglang/srt/model_executor/cuda_graph_config.py:28-141`.
- **Decode full graph is one CUDAGraph per shape.** `DecodeCudaGraphRunner` supports DECODE, TARGET_VERIFY, and DLLM_EXTEND under a pluggable backend `python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py:16-24`.
- **Capture warms up twice and shares one pool.** `FullCudaGraphBackend` runs two warmups, captures into the global graph pool, keeps captured outputs strongly in `_outputs` for replay, and `cleanup()` calls `graph.reset()` `python/sglang/srt/model_executor/runner_backend/full_cuda_graph_backend.py:141-235,266-273`.
- **The runner controls capture environment.** `_capture` warms up, restores fill values static metadata expects, freezes GC, opens one global capture stream, and captures all shapes `python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py:1343-1440`.
- **Buckets are generated from architecture and spec mode.** Decode uses dense small-batch grids (denser under spec decode); prefill uses token buckets; lists are filtered by attention TP/CP alignment and clamped to the request pool `python/sglang/srt/arg_groups/cuda_graph_hook.py:588-660`, `python/sglang/srt/model_executor/runner/base_cuda_graph_runner.py:64-130`.
- **Breakable graphs segment without torch.compile.** `BreakableCudaGraphBackend` breaks at `eager_on_graph` markers on attention/mamba; metadata is recomputed at replay outside segments `python/sglang/srt/model_executor/runner_backend/breakable_cuda_graph_backend.py:1-120`, `python/sglang/srt/model_executor/runner_backend_utils/breakable_cuda_graph/breakable_cuda_graph.py:269-370`.
- **Breakable prefill is the CUDA default**, introduced in [0543246](https://github.com/sgl-project/sglang/commit/0543246184b227ad026e383d2c88395edcf3aa61); the experimental breakable piecewise graph was [60bbb80](https://github.com/sgl-project/sglang/commit/60bbb800db812e1a8a9069abad4b2e391b894578).
- **Full prefill is opt-in**, introduced in [3cbb756](https://github.com/sgl-project/sglang/commit/3cbb7568bd47da8ecde305557583c15fc8f58c22); the prefill runner captures one graph per token bucket with `full_prefill_max_req` request slots and falls back to eager for larger batches `python/sglang/srt/model_executor/runner/prefill_cuda_graph_runner.py:16-33`.
- **Graph variants make sparse/spec metadata capturable.** DSA captures dense and sparse variants selected by max KV length; sequence-length buckets select a graph with matching context capacity `python/sglang/srt/layers/attention/graph_variants.py:19-103`.
- **Spec decode captures target-verify and draft graphs.** The runner captures `capture_forward_mode` variants (target verify, draft extend/verify); `capture_hidden_mode` fixes the hidden-state output mode, the batch check compares it at `.../decode_cuda_graph_runner.py:1112-1120`, and `_validate_capture_hidden_mode` raises if runtime demands more `python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py:401-414`, `.../base_cuda_graph_runner.py:205-210`.
- **Graph memory/time is tracked per phase** (`prefill`, `decode`, `target_verify`, draft phases) `python/sglang/srt/model_executor/graph_memory_usage.py:1-65`.
- **Fallback is a bucket check.** `can_run_graph` rejects batches above the largest bucket and runs eager; `_pad_to_bucket` asserts the contract `python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py:999`, `.../base_cuda_graph_runner.py:189-200`.

## 10. Comparison

vLLM drives graphs from `BatchDescriptor` keys and a compilation-mode enum; its default is full decode plus piecewise prefill, and breakable is an alternative to FX splitting. SGLang drives from a per-phase backend enum and `ShapeKey` + bucket list; its default is full decode plus breakable prefill, with full prefill opt-in. vLLM captures piecewise before full so the full graph reuses the piecewise pool; SGLang uses one global pool across phases and tracks per-phase usage. vLLM's full-graph eligibility is decided by `AttentionCGSupport`; SGLang's by the backend and explicit `eager_on_graph` markers. Both pad to captured shapes and fall back to eager.

## 11. Configuration / Compatibility

- vLLM: `--compilation-config`/`-cc` JSON with `cudagraph_mode`, `prefill_cudagraph_capture_token_sizes`, `decode_cudagraph_capture_request_sizes`, `max_prefill_cudagraph_capture_tokens`, `max_decode_cudagraph_capture_tokens`, `cudagraph_num_of_warmups`; top-level `--cudagraph-capture-sizes`, `--max-cudagraph-capture-size`; `--optimization-level` presets `cudagraph_mode`; `VLLM_USE_BREAKABLE_CUDAGRAPH` `vllm/engine/arg_utils.py:1857-1868,1931`, `vllm/config/compilation.py:750-880`.
- SGLang: `--cuda-graph-config` per-phase JSON (`backend`, `max_bs`, `bs`, `max_context_size`, `full_prefill_max_req`, `full_prefill_prefix_chunk_tokens`, `max_seq_len`), `--disable-cuda-graph`, `--disable-cuda-graph-padding`, `--cuda-graph-max-bs-decode`/`-prefill`, `--cuda-graph-bs-decode`/`-prefill`, `--enable-profile-cuda-graph` `python/sglang/srt/model_executor/cuda_graph_config.py:203-283`, `python/sglang/srt/arg_groups/cuda_graph_hook.py:588-660`.
- Backends must be graph-safe: vLLM declares `AttentionCGSupport`; SGLang backends implement out-of-graph and in-graph metadata phases and declare `SharedReadEnds` `python/sglang/srt/layers/attention/base_attn_backend.py:73-155`.
- Memory saver/sleep wraps capture in a pauseable allocator; breakable graphs are incompatible with memory saver on XPU/NPU `python/sglang/srt/model_executor/runner_backend/breakable_cuda_graph_backend.py:95-125`.

## 12. Failure Modes / Diagnostics

| Symptom | Likely cause | Cheapest check |
|---|---|---|
| Replay returns stale logits | Inputs not copied into static buffers | Compare input `data_ptr` with capture-time addresses |
| Capture OOM at startup | Too many/wide buckets; pool not shared | Reduce capture sizes; check pool sharing/order |
| "hidden-state mode exceeds fixed capture mode" | Runtime asks for more aux outputs | Check `capture_hidden_mode` and spec config |
| Batch above max bucket silently slow | Fell back to eager | Log `can_run_graph` and bucket list |
| Replay crashes after weight reload | Parameter storage moved | Recapture or update in place |
| Spec verify wrong under graph | Metadata not refreshed outside the graph | Check `init_forward_metadata_out_graph` |
| NCCL hang after capture | Graph pool not registered with the communicator | Check `set_graph_pool_id` / capture pool |

## 13. Performance Evidence

No measured numbers were captured. The launch-overhead saving is analytic; end-to-end gains depend on model, batch, and backend and remain `待验证` until measured with `gpu/dtype/shape/metric/value/source`.

## 14. Related Mechanisms

- requires: `mechanisms/attention/attention-backend-dispatch.md`
- requires: `mechanisms/kv-cache-state/paged-kv-allocation.md`
- uses: `mechanisms/graph-compile/torch-compile.md`
- uses: `mechanisms/graph-compile/runtime-graph-management.md`
- extends: `mechanisms/speculative-decoding/speculative-runtime.md`
- extends: `mechanisms/kernel-gpu/kernel-dispatch.md`
- conflicts_with: dynamic-shape execution
- measured_by: `mechanisms/observability/end-to-end-metrics.md`

## 15. Sources

- vLLM: `vllm/config/compilation.py`, `vllm/compilation/cuda_graph.py`, `vllm/compilation/breakable_cudagraph.py`, `vllm/compilation/cudagraph_pool.py`, `vllm/v1/worker/gpu/cudagraph_utils.py`, `vllm/v1/worker/gpu/model_runner.py`, `vllm/forward_context.py`, `vllm/v1/attention/backend.py`.
- SGLang: `python/sglang/srt/model_executor/cuda_graph_config.py`, `.../runner/decode_cuda_graph_runner.py`, `.../runner/prefill_cuda_graph_runner.py`, `.../runner/base_cuda_graph_runner.py`, `.../runner_backend/full_cuda_graph_backend.py`, `.../runner_backend/breakable_cuda_graph_backend.py`, `.../runner_backend_utils/breakable_cuda_graph/`, `python/sglang/srt/arg_groups/cuda_graph_hook.py`, `python/sglang/srt/layers/attention/graph_variants.py`.
