---
id: mechanism.kv-cache-state.offload
type: mechanism
domain: kv-cache-state
family: offload
title: KV Offload and Tiering
aliases: [HiCache, hierarchical cache, CPU offload, L2/L3 cache, KV tiering]
frameworks: [vllm, sglang]
phases: [prefill, decode, cross-phase]
bottlenecks: [hbm-capacity, hbm-bandwidth, network, cache-miss]
scope: [engine, gpu, cluster]
model_patterns: [dense, gqa, mla, hybrid]
priority: P1
verified_at: '2026-12-03'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: HBM cannot hold every reusable prefix at long context.
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# KV Offload and Tiering

## 1. Problem

HBM cannot hold every reusable prefix at long context. A request that misses
HBM but could hit a host copy pays full prefill instead of a transfer; one that
could hit remote storage pays recompute even though the KV exists elsewhere.
The operator sees high TTFT on repeated long prompts while host DRAM and the
storage cluster idle. The mechanism is a tiered cache: GPU HBM (L1), pinned host
DRAM (L2), remote DRAM/storage (L3), with promotion, demotion and prefetch.

## 2. First Principles

- Transfer time approximates `bytes / bandwidth` plus fixed latency; recompute
  is `tokens * prefill_cost_per_token`. Offload wins when `transfer < recompute`,
  i.e. long prefixes and fast links.
- Per-token KV bytes are fixed by the model and dtype (GQA/MHA or MLA), so the
  crossover is a token count for a given link: PCIe, NVLink, RDMA and local
  NVMe have very different crossover points.
- L2 is usually `ratio * L1`, L3 unbounded or shared. A hit is useful only if
  the transfer completes before the scheduler needs the KV.
- Every tier adds a key namespace: the same block hash must map to the same
  bytes only when dtype, layout and model match.

## 3. Mechanism

KV pages are written to a lower tier keyed by the same prefix fingerprint used
by the GPU prefix cache. On a lookup, the engine checks L1, then L2, then L3;
a hit in a lower tier allocates an L1 page and copies (promotes) the bytes,
while a miss recomputes. Write policy decides when bytes leave L1: write-through
on every full block, selectively on reuse count, or write-back only when the L1
page is evicted. Prefetch starts the lower-tier read while the request is still
queued, so the copy overlaps scheduling; a prefetch that misses its deadline
falls back to recompute.

## 4. Algorithm / Dataflow

1. Insert: on block full (or finish), compute the storage key and either enqueue
   a write to L2/L3 (write-through) or mark the L1 page dirty for write-back.
2. Lookup: probe the tiers in order with the request's key chain; return the
   longest contiguous hit per tier.
3. Promote: allocate an L1 page, submit an async H2D/D2D copy, and gate the
   request's forward on the copy's completion event.
4. Demote: when L1 evicts a cached page, either drop it (write-through already
   has a copy) or write it back first.
5. Prefetch: while queued, issue the lower-tier read for the expected hit and
   stop it on timeout or on a scheduling decision that no longer needs it.
6. Capacity: L2 evicts by its own policy (LRU/ARC) independent of the radix
   tree's policy; L3 eviction is the backend's responsibility.
7. Consistency: a key includes model, dtype and layout so a re-quantized or
   re-laid-out pool never reads stale bytes.

## 5. Data Structures / Tensor Layout

- vLLM `OffloadKey` packs the block hash and KV group index into raw bytes;
  `Medium` is CPU or STORAGE and `Locality` is LOCAL or REMOTE.
  `vllm/v1/kv_offload/base.py:38-100`.
- vLLM `OffloadingManager` defines the tier contract: `lookup`, `prepare_load`,
  `prepare_store`, `complete_load/store`, `on_request_finished`, `take_events`.
  `vllm/v1/kv_offload/base.py:329-562`.
- vLLM CPU tier: `CPUOffloadingManager` owns a chunk pool, a pluggable
  `CachePolicy` (`lru` or `arc`), refcounts and a `store_threshold`.
  `vllm/v1/kv_offload/cpu/manager.py:58-130`,
  `vllm/v1/kv_offload/cpu/policies/lru.py:145`,
  `vllm/v1/kv_offload/cpu/policies/arc.py:28`.
- vLLM CPU storage is `int8[num_cpu_blocks, cpu_page_size_bytes]` per tensor;
  transfers use `blocks_per_chunk` and a per-direction handler with its own
  stream/event pool. `vllm/v1/kv_offload/cpu/gpu_worker.py:314-420`.
- vLLM shared offload region: one mmap region shared by all workers of the
  instance, split into 32 segments so workers pre-fault in parallel.
  `vllm/v1/kv_offload/cpu/shared_offload_region.py:36`,
  `vllm/v1/kv_offload/cpu/shared_offload_region.py:127-180`.
- vLLM secondary tier: `SecondaryTierManager` sees only the CPU primary tier;
  store is GPU -> CPU -> secondary, load is secondary -> CPU -> GPU.
  `vllm/v1/kv_offload/tiering/base.py:162-220`,
  `vllm/v1/kv_offload/tiering/manager.py:284-360`.
- SGLang host pool: `HostKVCache` exposes `alloc`, `free`,
  `load_to_device_per_layer`, `backup_from_device_all_layer`, page-buffer
  views and a storage page index.
  `python/sglang/srt/mem_cache/pool_host/base.py:414-898`.
- SGLang storage contract: `HiCacheStorage` with `batch_get_v2`/`batch_set_v2`,
  page keys, pool transfers and optional KV hints.
  `python/sglang/srt/mem_cache/hicache_storage.py:399-620`.
- SGLang transfer units: `CacheOperation(host_indices, device_indices,
  node_id, priority, pool_transfers)` and `PrefetchOperation`.
  `python/sglang/srt/managers/cache_controller.py:130-330`.

## 6. Cost Model

- L2: `2 * bytes / PCIe_bw` for a round trip with pinned memory, plus launch.
- L3: `bytes / RDMA_bw` plus backend lookup and queueing.
- Break-even: `tokens* = transfer_latency / prefill_per_token`.
- Capacity: L2 hit rate grows with `hicache_ratio`, but each unit removes that
  many tokens from L1; an over-large L2 starves active KV.
- Write-through spends bandwidth on blocks that may never be reused;
  write-back spends it at eviction, under pressure.

## 7. When It Helps / When It Does Not

Helps for long shared prefixes, multi-turn sessions, RAG documents and agentic
revisits. It does not help when prefixes are unique, when the link is slower
than recompute, when L2 holds too little, or when L3 latency exceeds the queue
delay it saves. A key that omits dtype/layout erases the gain via misses or
wrong hits.

## 8. vLLM Implementation

- The multi-tier offloading framework introduced the primary CPU tier plus
  secondary tiers and the promotion/cascade model.
  [11f6b545d4](https://github.com/vllm-project/vllm/commit/11f6b545d41a42422410bb529466463f466cafd9)
  `vllm/v1/kv_offload/tiering/base.py:117-220`
- CPU offloading is organized around a pluggable `CachePolicy` and the `cpu/`
  package.
  [e3c6c10cad](https://github.com/vllm-project/vllm/commit/e3c6c10cad9b0f9c36b4ca58933316b3e400f1cf)
  `vllm/v1/kv_offload/cpu/manager.py:58-130`
- The manager contract uses a single manager interface with explicit
  prepare/complete phases.
  [c42981d034](https://github.com/vllm-project/vllm/commit/c42981d034713da814913ebd2e53269346f3ecea)
  `vllm/v1/kv_offload/base.py:329-470`
- The CPU LRU policy avoids O(n) heap compaction stalls, keeping eviction
  O(log n) under pressure.
  [b365572548](https://github.com/vllm-project/vllm/commit/b365572548479efe4bbe7e0641153d6d477bc0ba)
  `vllm/v1/kv_offload/cpu/policies/lru.py:26-145`
- Replicated GQA heads are deduplicated in canonical storage, so an offloaded
  page is stored once even when several TP ranks hold copies.
  [683e390ccc](https://github.com/vllm-project/vllm/commit/683e390ccc35d53b5b6f96f8ed7fd6bb394e4fe4)
  `vllm/v1/kv_offload/cpu/gpu_worker.py:314-420`
- The offloading connector supports the LHBNC layout, so a layer-compact GPU
  pool can be copied page-contiguously to canonical storage.
  [6b013f5773](https://github.com/vllm-project/vllm/commit/6b013f57739fd3d7d3d009921b5391b27825cc49)
  `vllm/v1/kv_offload/cpu/gpu_worker.py:144-220`
- Configuration: `cpu_bytes_to_use` is mandatory for the CPU tier; chunk count
  is `cpu_bytes_to_use // kv_bytes_per_chunk`, and `store_threshold` suppresses
  one-shot stores. `vllm/v1/kv_offload/cpu/spec.py:150-245`.
- Secondary lookup is asynchronous per tier, with one batch per scheduler step
  and results drained on the next lookup. `vllm/v1/kv_offload/async_lookup.py:72-190`.

## 9. SGLang Implementation

- HiCache introduced the L1/L2/L3 hierarchy and the cache controller that
  moves pages between device and host.
  [6c7a152c5a](https://github.com/sgl-project/sglang/commit/6c7a152c5aa1ec87b5a402014fce0234ddb0efce)
  `python/sglang/srt/managers/cache_controller.py:371-470`
- MXFP8 KV pages are stored in L3 as payload plus scales objects; the logical
  KV dtype is part of the storage key.
  [9780c52155](https://github.com/sgl-project/sglang/commit/9780c521554153b70bd62dbaee00a93dcfec83c7),
  [a05c729c4e](https://github.com/sgl-project/sglang/commit/a05c729c4eb233c73b22f7a9289bcd11868d8cee)
  `python/sglang/srt/mem_cache/pool_host/mha_mxfp8.py:282-300`,
  `python/sglang/srt/mem_cache/hicache_storage.py:948-958`
- Write policy is `write_through`, `write_through_selective` or `write_back`;
  the server argument defaults to `write_through`, while a directly constructed
  controller defaults to `write_through_selective`.
  `python/sglang/srt/managers/cache_controller.py:385-460`,
  `python/sglang/srt/arg_groups/fields/memory.py:132-143`.
- Host layout defaults to `page_first` with the default `kernel` IO backend;
  `page_first_direct` pairs with `direct` IO, and `page_unified` pairs with the
  topology-free L3 key scheme (`--hicache-storage-key-scheme unified`).
  `layer_first`/`layer_first_kv_split` are the
  compatibility layouts (`page_first` with the `direct` backend is rewritten to
  `page_first_direct`; plain `page_first` is rejected there), while
  `page_first_kv_split`/`page_head` serve NPU and Mooncake head-sharded pools.
  `python/sglang/srt/arg_groups/hicache_hook.py:381-385`,
  `python/sglang/srt/managers/cache_controller.py:1177-1192`
  `python/sglang/srt/arg_groups/fields/memory.py:151-175`,
  `python/sglang/srt/arg_groups/fields/memory.py:221-248`,
  `python/sglang/srt/mem_cache/pool_host/mha.py:337-376`,
  `docs/docs/advanced_features/hicache_best_practices.mdx:62-63`.
- IO backend defaults to `kernel`; `direct` is the direct-I/O path used on some
  ROCm configurations, and `kernel_ascend` is the Ascend NPU path. The kernel
  path needs a supported layout.
  `python/sglang/srt/arg_groups/fields/memory.py:144-150`.
- `buffer_only` host mode uses host memory as a transient staging buffer rather
  than a persistent tier; ratio defaults differ (2.0 cache, 1.2 buffer-only).
  `python/sglang/srt/arg_groups/fields/memory.py:113-131`.
- Prefetch stops by `timeout` by default (`--hicache-storage-prefetch-policy`
  default `timeout`), threshold 256 tokens, timeout `1.0 s + 0.25 s/page`; a
  storage hit is loaded back while the request waits.
  `python/sglang/srt/mem_cache/unified_radix_cache.py:393-396`,
  `python/sglang/srt/mem_cache/unified_radix_cache.py:685`,
  `python/sglang/srt/mem_cache/unified_radix_cache.py:2781-2830`.
- `--hicache-storage-backend` selects file/fast_file/mooncake/kvcr/hf3fs/nixl/
  aibrix/tensorcast/seaweedfs/etc.; `python/sglang/srt/arg_groups/fields/memory.py:178-220`.

## 10. Comparison

vLLM's offload is connector-shaped: a CPU primary tier with a chunk cache
(LRU/ARC), optional secondary tiers, keys derived from the block hash, and
promotion/cascade jobs in the scheduler. SGLang's HiCache is a first-class
hierarchy: the radix tree owns host values, a controller runs H2D/D2H and
storage I/O on threads, and write policy is per request. vLLM stores canonical
pages and dedups replicated GQA heads; SGLang stores per-pool pages in a
transfer-friendly layout. Both separate L2 eviction from radix eviction. SGLang
additionally makes prefetch a configurable policy (best-effort, timeout or
wait-complete; `--hicache-storage-prefetch-policy`, default `timeout`)
`python/sglang/srt/arg_groups/fields/memory.py:190-199`
`python/sglang/srt/mem_cache/unified_radix_cache.py:685`;
vLLM's KV offload exposes no prefetch-stop policy.

## 11. Configuration / Compatibility

- vLLM: `kv_connector=OffloadingConnector`, `kv_role`, `cpu_bytes_to_use`,
  `blocks_per_chunk`, `store_threshold`, `eviction_policy` (`lru`/`arc`, or a
  registered/out-of-tree `CachePolicy`); the CPU region must fit and can be
  pre-faulted asynchronously (`async_init`).
  `vllm/v1/kv_offload/cpu/spec.py:150-245`,
  `vllm/v1/kv_offload/cpu/policies/factory.py:86-91`.
- SGLang: `--enable-hierarchical-cache`, `--hicache-ratio`/`--hicache-size`,
  `--hicache-write-policy`, `--hicache-io-backend`, `--hicache-mem-layout`,
  `--hicache-storage-backend`, `--hicache-host-memory-mode`;
  `python/sglang/srt/arg_groups/fields/memory.py:109-220`.
- Both require pinned host memory for direct GPU access; a non-pinned or
  exhausted host region degrades to staged copies or fails prefetch.

## 12. Failure Modes / Diagnostics

- L2 hit rate zero despite warm prompts -> key namespace mismatch (dtype,
  layout, model name); diff the key components.
- TTFT worse after enabling offload -> transfers are slower than recompute or
  prefetch misses its deadline; compare transfer latency with prefill time.
- Host OOM / allocation failure -> ratio too high or cgroup limit; reduce
  `hicache_ratio`/`cpu_bytes_to_use` or enable `buffer_only`.
- Stale output after re-quantizing KV -> storage key omits the logical dtype;
  see the key builder.
- Storage backend stalls the scheduler -> backend calls are supposed to run on
  the storage thread; check `_run_storage_worker` and queue depth.

## 13. Performance Evidence

No measured number is recorded. The offload/tiering commits publish no
gpu/dtype/shape/metric/value, so their TTFT or hit-rate effect is 待验证. The
提交口径 is qualitative: "removes stalls", "supports peer reuse", "saves
memory".

## 14. Related Mechanisms

- requires: `mechanism.kv-cache-state.prefix-cache` (keys),
  `mechanism.kv-cache-state.lifecycle` (demotion on eviction).
- alternative_to: recompute after a cache miss.
- used by: `mechanism.kv-cache-state.transfer` (P/D handoff),
  `mechanism.disaggregation.multiturn` (session reuse).
- measured_by: `mechanism.observability.cache-state`.
## 15. Sources

- Pinned code: `vllm/v1/kv_offload/` (base, cpu, tiering, async_lookup);
  `python/sglang/srt/mem_cache/hicache_storage.py`,
  `python/sglang/srt/managers/cache_controller.py`,
  `python/sglang/srt/mem_cache/pool_host/`,
  `python/sglang/srt/mem_cache/storage/`.
- Tests: `tests/v1/kv_offload/` (vLLM); `test/registered/mem_cache/` and
  `test/manual/mem_cache/` (SGLang).
- Docs: SGLang `docs/docs/advanced_features/hicache.mdx`,
  `docs/docs/advanced_features/hicache_design.mdx`.
