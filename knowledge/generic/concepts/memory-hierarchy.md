---
id: mechanism.fundamentals.memory-hierarchy
type: mechanism
domain: fundamentals
family: memory-planning
title: Memory Hierarchy
aliases: [GPU memory tiers, HBM/SRAM/DRAM hierarchy, KV memory budget]
frameworks: [vllm, sglang]
phases: [cross-phase]
bottlenecks: [hbm-capacity, hbm-bandwidth, cache-miss]
scope: [operator, gpu, engine]
model_patterns: [dense, gqa, mla, moe, hybrid, multimodal]
priority: P0
verified_at: '2026-12-02'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: 'Operators see three distinct symptoms that all look like "memory": startup OOM before any request, KV-cache exhaustion (preemption or admission rejection) at a concurrency well below the expected'
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# Memory Hierarchy

## 1. Problem

Operators see three distinct symptoms that all look like "memory": startup OOM before any request, KV-cache exhaustion (preemption or admission rejection) at a concurrency well below the expected batch size, and decode latency that keeps rising with context even though the batch is unchanged. They correspond to different tiers and different mechanisms. A serving engine must decide how much HBM to give weights, KV, activations/workspace, CUDA graphs, and communication buffers; then it must move KV between HBM, host DRAM, and storage without letting a transfer sit on the token critical path.

## 2. First Principles

The memory hierarchy relevant to inference, from fastest/smallest to slowest/largest:

1. Registers and shared memory / SRAM per SM — consumed by a kernel tile.
2. L2 cache — shared across SMs; hit rate determines whether KV/weight reads reach HBM.
3. HBM — weights, KV cache, activations, workspaces, graph pools.
4. Host DRAM (pinned) — KV offload, weight staging, IPC buffers.
5. NVMe / remote DRAM — tiered KV cache.

Capacity identities:

```
KV_bytes_per_token(dense) = 2 * L * H_kv * d_head * bytes_kv
KV_bytes_per_token(MLA)   = L * (kv_lora_rank + qk_rope_head_dim) * bytes_kv
Weight_bytes              = P * bytes_weight
GPU_budget                = weights + KV_pool + activations + workspace
                          + graph_pool + comm_buffers + fragmentation
```

Bandwidth identity: every decode step reads all weights plus the KV of every running sequence. Once `KV_bytes_read > Weight_bytes`, KV bandwidth dominates; that crossover defines the context length at which decode shifts from weight-bound to KV-bound.

## 3. Mechanism

The invariant idea is **static planning plus dynamic paging**:

- At startup, profile the model's non-KV footprint (weights + peak activation + graph capture), subtract it from the memory budget, and convert the remainder into a fixed number of KV slots/blocks.
- At runtime, allocate those slots per request from a free pool, map logical token positions to physical slots, and return slots on finish, preemption, or eviction.
- Above HBM, a tiered cache keeps a copy of prefix KV in host DRAM or storage and restores it on a hit; the decision is transfer cost versus recompute.

The key invariant is that capacity accounting and bandwidth accounting are separate: a layout that saves capacity (quantization, MLA, paging) can add bandwidth or kernel constraints, and a layout that improves bandwidth (fused K/V, page-major) can waste capacity through alignment.

## 4. Algorithm / Dataflow

1. Load weights; measure or estimate `model_memory_usage`.
2. Run a dummy forward at the maximum batch/token shape to measure peak activation and workspace growth.
3. Capture CUDA graphs and measure the graph pool; subtract it from the budget.
4. Compute `available_kv_bytes`; divide by `KV_bytes_per_token * page_size` to get the number of pages/blocks.
5. Allocate the KV pool once; register a free-page queue.
6. Per request: allocate prefix-hit blocks, then new blocks as tokens are computed; write KV through the attention kernel.
7. On finish/preemption: decrement refcounts, return blocks to the free queue or to the prefix cache.
8. On tiered hit: restore blocks from host/remote before the request can run; otherwise recompute the prefix.

Synchronization points: the KV write must complete before the block is published to the prefix cache, and a block cannot be reused while a graph or DMA still reads it.

## 5. Data Structures / Tensor Layout

- vLLM `BlockPool`: a list of `KVCacheBlock`, a `FreeKVCacheBlockQueue` in eviction order, and `cached_block_hash_to_block` for prefix lookup; block 0 is a null placeholder. `vllm/v1/core/block_pool.py:107-170`
- vLLM `KVCacheManager.allocate_slots` checks free blocks, reserves blocks for in-flight steps, and raises/returns `None` on exhaustion. `vllm/v1/core/kv_cache_manager.py:428,597,636`
- vLLM KV config generation maps layer groups to block counts: `vllm/v1/core/kv_cache_planning.py:1339`, `vllm/v1/core/kv_cache_utils.py:1191`.
- SGLang `MHATokenToKVPool` stores per-layer K/V buffers; `MLATokenToKVPool` stores the compressed latent KV. `python/sglang/srt/mem_cache/memory_pool.py:2448,5076`
- SGLang `TokenToKVPoolAllocator` keeps `free_pages` as an int64 tensor and hands out slices; slot 0 is reserved for padded dummy outputs. `python/sglang/srt/mem_cache/allocator/token.py:28-70`
- SGLang `ReqToTokenPool` owns the per-request row mapping request index to token slots. `python/sglang/srt/mem_cache/memory_pool.py:467`

## 6. Cost Model

- Capacity: `max_concurrency ~ available_kv_bytes / (KV_bytes_per_token * avg_context)`. Doubling KV bytes per token halves concurrency at fixed context.
- Bandwidth: decode reads `P * bytes_w + B * S * KV_bytes_per_token` per step. The ratio to compute (`2P` FLOPs) is the arithmetic intensity.
- Transfer: restoring `S` tokens over a link of bandwidth `BW` costs `S * KV_bytes_per_token / BW`; recomputing costs `2 * P * S / FLOPS`. Restore wins when `KV_bytes_per_token / BW < 2P / FLOPS`.
- Fragmentation: page granularity wastes at most `page_size - 1` slots per sequence; large pages reduce metadata but increase waste.
- When it helps: long context, many sequences, prefix reuse, and multi-turn.
- When it does not: short context and small batch are weight-bound; a larger KV pool does not raise throughput.

## 7. When It Helps / When It Does Not

A larger KV pool helps when concurrency is KV-limited (preemption or admission rejection is the symptom). Quantizing KV or using MLA helps capacity but can hurt when the attention kernel loses a fast path or scales add bandwidth. Offload helps when prefixes are reused and the restore link is fast relative to recompute. It does not help when every request is unique, when the host link is PCIe and the prefix is short, or when the restore lands on the token critical path.

## 8. vLLM Implementation

- `determine_available_memory` profiles a dummy forward, records `non_kv_cache_memory`, estimates CUDA graph memory, and computes `available_kv_cache_memory_bytes = requested_memory - non_kv_cache_memory - cudagraph_estimate`. `vllm/v1/worker/gpu_worker.py:744-855`
- `enable_extensible_kv_cache` resolves on by default on CUDA/ROCm where supported (it turns off for overrides such as `kv_cache_memory_bytes` or a custom-memory-pool connector); the KV pool reserves its address range with device virtual memory and commits physical pages after warmup from the memory actually free, rather than treating the profiling estimate as the final size. `vllm/config/cache.py:391-400`, `vllm/config/vllm.py:3416-3499`, `vllm/v1/worker/gpu_worker.py:980-1015`
- Setting `kv_cache_memory_bytes` skips the profiling-based KV sizing and reserves exactly that many bytes; the code warns that it ignores `gpu_memory_utilization`. `vllm/v1/worker/gpu_worker.py:752-780`, `vllm/config/cache.py:382-400`
- `gpu_memory_utilization` resolves to a requested byte budget; the worker snapshots free memory before and after profiling to separate weights, activations, and graph pools. `vllm/config/cache.py:220-231`, `vllm/v1/worker/gpu_worker.py:820-870`
- Blocks are the allocation unit; the free queue doubles as the eviction order for prefix caching, and a cached block is found by hash. `vllm/v1/core/block_pool.py:107-170`
- `KVCacheManager.allocate_slots` is the admission point: it returns `None` when the request cannot get blocks, which drives preemption/queueing. `vllm/v1/core/kv_cache_manager.py:428`
- Per-block CPU cost of allocation/caching was reduced so the scheduler can manage many small blocks without becoming the bottleneck. [518c624a](https://github.com/vllm-project/vllm/commit/518c624a1c731cfc6c73369ced6351cb03754ddf)
- KV allocation policy was moved out of the cache spec into an explicit policy object, separating "what layout" from "how many blocks". [43c1db8c](https://github.com/vllm-project/vllm/commit/43c1db8c9f30526fe0342c700e99d2c2648d92e4)
- The model loader gained `on_sleep`/`on_wake_up`/`reload_model` hooks, so a custom loader can pause state tied to weight memory, reload weights in place after a level-2 sleep, and resume after wake-up. [afb35f85](https://github.com/vllm-project/vllm/commit/afb35f85e7e25720a9acb656d0b20b20d33ffcd0)

## 9. SGLang Implementation

- `ModelRunner.alloc_memory_pool` runs the KV configurator and stores `max_total_num_tokens`, `max_running_requests`, the request-to-token pool, and the token-to-KV pool/allocator. `python/sglang/srt/model_executor/model_runner.py:1101-1135`
- `MemoryPoolConfigurator.calculate_pool_sizes` converts available bytes into tokens via `available_bytes // cell_size`, then rounds down to a page multiple. `python/sglang/srt/model_executor/pool_configurator.py:843-848`
- `cell_size` is the bytes per token per pool: layers, KV heads, head dim, dtype, indexer, and draft-model additions are folded into it once. `python/sglang/srt/model_executor/pool_configurator.py:337-460`
- `mem_fraction_static` sets the static memory fraction; `page_size` sets the allocation granularity. `python/sglang/srt/arg_groups/fields/schedule.py:28,180`
- MHA and MLA pools own the actual K/V tensors; hybrid models add separate full-attention and sliding-window capacities. `python/sglang/srt/mem_cache/memory_pool.py:2448,5076`
- Unified hybrid-SWA memory is opt-in (`--enable-unified-memory`) and uses one shared byte budget instead of two independent pools, so capacity is not stranded in the wrong pool. `python/sglang/srt/arg_groups/fields/memory.py:89`, [2929a399](https://github.com/sgl-project/sglang/commit/2929a39927a3943cee03e498f4e5f651185f1b1f)
- KV sizing accounts for resident (preloaded) weight memory via `pre_model_load_memory`, so the free-memory baseline is not understated (and the KV budget not overstated) when the loader already holds weights. [08315c56](https://github.com/sgl-project/sglang/commit/08315c56df3886d8d584f2766712018402c4f585)
- Startup, memory, and hybrid-SWA diagnostics expose pool sizes and the full/SWA split for capacity debugging. [4794b401](https://github.com/sgl-project/sglang/commit/4794b401d51ff47049ec0d9f94e15995bc6d6571)
- The per-request token-table row width is owned by the pool, so attention backends size their tables from one source instead of recomputing it. [62891fac](https://github.com/sgl-project/sglang/commit/62891face2acda943737d78132d6fa1efa6ef6fa)

## 10. Comparison

vLLM profiles a dummy forward and subtracts measured non-KV memory, and by default commits an extensible KV cache from the free memory measured after warmup; SGLang computes a symbolic `cell_size` and divides the available byte budget, with a configurator that models hybrid pools. vLLM allocates fixed blocks with a hash-indexed prefix cache; SGLang allocates token slots/pages from a tensor-backed free list and keeps a request-to-token table. vLLM's default KV unit is a block shared by all layers of a group; SGLang's MHA pool allocates per-layer buffers and its MLA pool allocates the compressed latent. Both expose a manual KV-size override (vLLM `kv_cache_memory_bytes`; SGLang `mem_fraction_static`/pool config), but vLLM's override bypasses profiling while SGLang's fraction still runs the configurator.

## 11. Configuration / Compatibility

- vLLM: `gpu_memory_utilization` (default resolved, not fixed), `kv_cache_memory_bytes` (manual override), `kv_offloading_size` (opt-in CPU/offload tier, `vllm/config/cache.py:406`), `enable_prefix_caching`, block size. `vllm/config/cache.py:220-400`
- SGLang: `mem_fraction_static`, `page_size`, `max_total_tokens` (manual override for development/debugging), hybrid-SWA ratios, and per-pool sizes in `MemoryPoolConfig`. `python/sglang/srt/arg_groups/fields/schedule.py:28,46,180`
- Quantized KV changes `bytes_kv` and therefore `cell_size`; the attention backend must support the quantized layout or the configurator rejects it.
- CUDA graph pools are counted against the same budget; raising graph capture sizes reduces KV capacity.

## 12. Failure Modes / Diagnostics

- **Startup OOM before serving** → weights + activation + graph pool exceed the budget; lower `max_num_batched_tokens` or graph capture size. The utilization fraction only sets the byte budget (`requested = total × util`) and cannot create headroom.
- **KV OOM at low concurrency** → check `KV_bytes_per_token`, page size, and whether the pool is split across hybrid groups; compare `max_total_num_tokens` with `concurrency * context`.
- **Throughput drops as context grows** → decode crossed from weight-bound to KV-bandwidth-bound; measure KV read bytes per step, not just capacity.
- **Prefix-cache hit but no speedup** → blocks were restored but the transfer serialized with the forward; check the offload/restore path.
- **Memory leak after aborts** → refcount/free path; inspect `free` in `vllm/v1/core/kv_cache_manager.py:693` and `python/sglang/srt/mem_cache/allocator/token.py:54-90`.

## 13. Performance Evidence

No measured capacity or bandwidth number is asserted at these pins; concrete values are 待验证. When measuring, report `gpu`, `dtype`, `KV dtype`, `page_size`, `context_len`, `batch`, and the metric (`max_total_num_tokens`, `preemption_rate`, `decode_step_ms`). For a bandwidth claim, show HBM read bytes per decode step from a profiler; for a capacity claim, show achieved concurrency at a fixed context.

## 14. Related Mechanisms

- implements: [paged-kv-allocation](../mechanisms/kv-cache-state/paged-kv-allocation.md)
- implements: [kv-lifecycle](../mechanisms/kv-cache-state/kv-lifecycle.md)
- uses: [prefix-cache](../mechanisms/kv-cache-state/prefix-cache.md)
- uses: [kv-offload-tiering](../mechanisms/kv-cache-state/cache-offload-tiering.md)
- constrains: [gpu-memory-planning](../mechanisms/weight-memory/gpu-memory-planning.md)
- measured_by: [latency-throughput-goodput](latency-throughput-goodput.md)

## 15. Sources

- vLLM: `vllm/v1/worker/gpu_worker.py`, `vllm/v1/core/block_pool.py`, `vllm/v1/core/kv_cache_manager.py`, `vllm/v1/core/kv_cache_planning.py`, `vllm/v1/core/kv_cache_utils.py`, `vllm/config/cache.py`, `vllm/config/vllm.py`.
- SGLang: `python/sglang/srt/model_executor/model_runner.py`, `python/sglang/srt/model_executor/pool_configurator.py`, `python/sglang/srt/mem_cache/memory_pool.py`, `python/sglang/srt/mem_cache/allocator/token.py`, `python/sglang/srt/arg_groups/fields/schedule.py`.
- Commits are inline in sections 8 and 9; pins in frontmatter.
