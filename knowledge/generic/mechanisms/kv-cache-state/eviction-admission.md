---
id: mechanism.kv-cache-state.eviction
type: mechanism
domain: kv-cache-state
family: eviction
title: Eviction and Admission
aliases: [Cache eviction, admission control, retention, LRU/SLRU/TLRU]
frameworks: [vllm, sglang]
phases: [prefill, decode, cross-phase]
bottlenecks: [hbm-capacity, cache-miss, queueing]
scope: [engine, gpu]
model_patterns: [dense, gqa, mla, hybrid]
priority: P1
verified_at: '2026-12-03'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: Cached KV and active KV draw from one pool.
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# Eviction and Admission

## 1. Problem

Cached KV and active KV draw from one pool. If every cached page is kept, the
next request cannot be admitted and the scheduler preempts a live sequence; if
every page is reclaimed eagerly, repeated prefixes miss and prefill is
recomputed. The operator sees a sawtooth: hit rate rises, admission stalls,
preemptions spike, then hit rate collapses. Eviction chooses which cached page
to drop; admission chooses how much headroom to keep and whether a new request
may enter at all.

## 2. First Principles

- Evict the page whose expected future value is lowest. LRU approximates value
  by recency; LFU by hit count; SLRU separates a protected segment; TLRU
  treats tokens beyond the next-turn budget as evictable regardless of recency.
- Cache value per page is the prefill it saves on reuse, `saved_flops(page)`,
  minus the capacity it denies to active requests.
- Admission is a queueing decision: keep `watermark` pages free so an arriving
  request does not immediately displace a running one. Too high a watermark
  wastes capacity; too low causes preemption storms.
- Leaf-only radix eviction is required for correctness: dropping an interior
  node would orphan its descendants' values.

## 3. Mechanism

Free pages live in a queue ordered by the policy. Allocation pops from the
head; release appends to the tail, with the ordering chosen so the least
valuable page is at the head. In a radix tree only leaves are evictable; when a
leaf is removed its parent may become a leaf and enter the candidate heap.
Admission reserves a watermark and, for each waiting request, checks that the
full sequence (or the current chunk under a full-sequence gate) fits before
committing pages. A request that cannot fit either waits or preempts a running
one.

## 4. Algorithm / Dataflow

1. Allocate: if the free queue is empty, evict cached blocks until enough are
   free or no evictable block remains.
2. Evict a block: drop its hash, emit a removal event, and return it to the
   free queue at the position its policy dictates.
3. Radix: pop the least-priority leaf, free its value, delete it, and reinsert
   its parent if the parent is now an unreferenced leaf.
4. Admission: compute required pages for the request; require
   `required + watermark <= free`; if not, optionally reclaim on demand.
5. Preempt: free a running request's pages, reset its computed length, and
   requeue it; recompute or restore on re-admission.
6. Reset: invalidate every cached hash and return all evictable pages.

## 5. Data Structures / Tensor Layout

- vLLM `FreeKVCacheBlockQueue`: a doubly linked list over `KVCacheBlock`
  objects, ordered so the least recently used block is at the front; among
  blocks freed by the same request, the one with more hash tokens (chain tail)
  is evicted first. `vllm/v1/core/kv_cache_utils.py:248-304`.
- vLLM release ordering: non-cached blocks and blocks asked to evict first are
  prepended; cached blocks are appended (FIFO for LRU behavior).
  `vllm/v1/core/block_pool.py:812-854`.
- vLLM per-block metrics: `KVCacheMetricsCollector` samples lifetime, idle time
  and reuse gaps on allocate/access/evict.
  `vllm/v1/core/kv_cache_metrics.py:46-93`.
- SGLang default tree: the TreeCore owns the per-component evictable leaves
  and returns leaf candidates; priorities come from
  `eviction_strategy.get_priority(node)`. The `RadixCache` fallback (pure-SWA,
  FlexKV) keeps the same heap over an `evictable_leaves` set.
  `python/sglang/srt/mem_cache/unified_cache/unified_tree_core_interface.py:409-492`,
  `python/sglang/srt/mem_cache/radix_cache.py:593-622`.
- SGLang policies return a scalar or tuple priority: LRU `last_access_time`,
  LFU `(hit_count, time)`, priority `(priority, time)`, SLRU `(segment, time)`,
  TLRU `(tel_safe, time)`, `state_cost` keeps LRU order for full KV and ranks
  Mamba checkpoints by restore cost, and `joint_lru` uses the shared Full/SWA
  LRU order. `python/sglang/srt/mem_cache/evict_policy.py:11-137`.
- SGLang admission helpers: `reclaim_for_prealloc`, `admit_preallocation`,
  `tokens_fit`, `evict_to_free_tokens`, `check_decode_capacity`.
  `python/sglang/srt/mem_cache/capacity.py:233-330`.

## 6. Cost Model

- Eviction cost: O(1) pointer work per block in vLLM; O(log n) heap work per
  radix leaf in SGLang's `RadixCache` fallback, while the default Rust tree
  core owns the leaf index.
- Value: each retained page saves `bytes_per_token * saved_prefill` work but
  denies one page of active capacity; the optimum depends on the reuse
  distribution, not on a fixed hit-rate target.
- Watermark: `watermark_blocks = watermark_ratio * num_blocks`; it reduces
  effective capacity by that fraction but cuts the probability that admission
  triggers preemption.
- Session/priority retention: keeping a session's KV raises its hit rate at the
  cost of evicting unrelated cold prefixes.

## 7. When It Helps / When It Does Not

Eviction policy matters when the working set exceeds HBM and there is a skewed
reuse distribution (shared prompts, sessions). It does not matter when the
working set fits, when every prefix is unique, or when the engine is
compute-bound and cache capacity is not the limiter. Admission control matters
most with long prompts and tight KV; it can hurt when it leaves capacity idle
for requests that rarely arrive.

## 8. vLLM Implementation

- The cache watermark was introduced to avoid frequent eviction/re-admission
  churn; it remains the admission headroom knob.
  [64e0e38314](https://github.com/vllm-project/vllm/commit/64e0e383148a613c327d4bf9e866b7a185df8277)
  `vllm/v1/core/kv_cache_manager.py:210-214`
- v1's free queue encodes the eviction order directly in block links, and
  `popleft_n`/`append_n` batch the work.
  [ed25054577](https://github.com/vllm-project/vllm/commit/ed25054577f7abca2aee32a5290200c4a1aed561)
  `vllm/v1/core/kv_cache_utils.py:345-523`
- Per-block allocation/caching was optimized so eviction and admission do not
  pay avoidable Python and map costs.
  [518c624a1c](https://github.com/vllm-project/vllm/commit/518c624a1c731cfc6c73369ced6351cb03754ddf)
  `vllm/v1/core/block_pool.py:681-723`
- Blocks whose contents another tier already holds are returned to the front
  of the free queue, so they are evicted before unrelated cached blocks.
  [a92efadb30](https://github.com/vllm-project/vllm/commit/a92efadb30f5759e31ca683be159586d84efb1b6)
  `vllm/v1/core/block_pool.py:812-830`
- EAGLE lookahead hashing changes the value of a block: the drafter's KV at the
  block's last position is part of the key, so a block is cached only when its
  lookahead tokens exist.
  [2fb320d830](https://github.com/vllm-project/vllm/commit/2fb320d8304381e224dd27fbf8c13c30b4e1020f)
  `vllm/v1/core/kv_cache_utils.py:1013-1050`
- `get_new_blocks` pops from the free queue; `_maybe_evict_cached_block` drops
  the hash and emits `BlockRemoved` before reuse.
  `vllm/v1/core/block_pool.py:681-787`.
- `touch` removes a hit block from the free list and raises its refcount;
  `deprioritize_blocks` moves superseded blocks toward eviction.
  `vllm/v1/core/block_pool.py:751-807`.
- Reset walks the free queue, resets hashes and clears the hash map;
  `reset_prefix_cache` is the public entry. `vllm/v1/core/block_pool.py:875-917`.
- Preemption frees a running request and requeues it; vLLM v1 always
  recomputes rather than swapping. `vllm/v1/core/sched/scheduler.py:1877-1922`.

## 9. SGLang Implementation

- HiCache introduced the eviction-policy layer; the selectable policies at the
  pin are `lru` (the default), `lfu`, `slru`, `priority`, `tlru`, `joint_lru`
  and `state_cost` (`python/sglang/srt/arg_groups/choices.py:259-267`,
  `python/sglang/srt/mem_cache/evict_policy.py:11-137`). The
  `fifo`/`mru`/`filo` strategy classes remain constructible in
  `evict_policy.py`/`utils.py` but are not selectable through
  `--radix-eviction-policy`.
  [1ccd59c715](https://github.com/sgl-project/sglang/commit/1ccd59c7152a0205eb1a5184298310d0304295f0),
  [585e1223f0](https://github.com/sgl-project/sglang/commit/585e1223f0f39ee42f4df156f255abd128510f00)
- SLRU introduced a protected segment and fixed the hit-count bookkeeping that
  LFU/SLRU depend on.
  [cc73355a1f](https://github.com/sgl-project/sglang/commit/cc73355a1fbd2607743da32b7082edc3b1040a01)
  `python/sglang/srt/mem_cache/evict_policy.py:121-137`
- Tail-optimized LRU evicts tokens past the next-turn budget before falling
  back to recency, targeting tail TTFT for agent sessions.
  [1a90ae6727](https://github.com/sgl-project/sglang/commit/1a90ae6727014089e4e90ab81773429e3df08032)
  `python/sglang/srt/mem_cache/evict_policy.py:50-84`
- `state_cost` ranks Mamba checkpoints by the prefill each saves, aged by an
  eviction watermark; it is state-only and falls back to LRU elsewhere.
  [883476951c](https://github.com/sgl-project/sglang/commit/883476951c2b252f5f6c2e56c16a9b339e1b150a)
  `python/sglang/srt/mem_cache/evict_policy.py:85-120`
- `joint_lru` evicts full-attention and SWA KV in one shared order on unified
  memory, so a SWA-heavy workload cannot pin the full pool.
  [a65c9c5969](https://github.com/sgl-project/sglang/commit/a65c9c5969055788fce6b99ba78e3eb133e7e6d0)
  `python/sglang/srt/mem_cache/unified_cache/unified_tree_core.py:535-571`,
  `python/sglang/srt/mem_cache/rust_tree_core/adapter.py:640-641`
- `UnifiedRadixCache.evict` drives the TreeCore leaf walk
  (`evict_device_start` -> `evict_device_next_node`/`evict_device_leaf` ->
  `evict_device_end`), which frees each leaf's value through the allocator and
  re-offers a parent that became a leaf.
  `python/sglang/srt/mem_cache/unified_radix_cache.py:830-880`,
  `python/sglang/srt/mem_cache/unified_cache/unified_tree_core_interface.py:409-492`;
  the `RadixCache` fallback keeps `_update_leaf_status`
  (`python/sglang/srt/mem_cache/radix_cache.py:831-845`).
- `UnifiedRadixCache.inc_lock_ref`/`dec_lock_ref` move a path between protected
  and evictable size, so eviction never removes a request's live prefix.
  `python/sglang/srt/mem_cache/unified_radix_cache.py:1522-1540`.
- Admission helpers in `capacity.py` distinguish owner vs shared memory, and
  `admit_preallocation`/`reclaim_for_prealloc` decide whether to evict before
  reserving. `python/sglang/srt/mem_cache/capacity.py:233-330`.
- Policy selection is `--radix-eviction-policy` plus an optional JSON config;
  `python/sglang/srt/arg_groups/fields/memory.py:25-80`.
- Session-aware retention (`--enable-session-radix-cache`, requires
  `UnifiedRadixCache`) makes unreferenced entries evict before entries a
  session still references.
  `python/sglang/srt/arg_groups/fields/memory.py:98-108`.

## 10. Comparison

vLLM's eviction order is an intrusive linked list whose ordering is maintained
at free time; there is no heap and no per-eviction policy dispatch, and a
single policy (LRU with chain-tail priority) is hard-wired. SGLang exposes a
pluggable `EvictionStrategy` over radix leaves, including SLRU, TLRU and
state-cost. vLLM's admission gate is a watermark plus an optional
`reclaim_blocks` callback; SGLang's capacity module separates owner memory from
shared memory and has explicit preallocation admission. Both tie eviction
correctness to prefix-cache references, but vLLM's unit is a block and
SGLang's is a leaf node whose value may cover many tokens.

## 11. Configuration / Compatibility

- vLLM: `--watermark` (`vllm/config/scheduler.py:237`), `--enable-prefix-caching`,
  `--prefix-cache-retention-interval` (checkpoint retention for SWA/Mamba),
  `--num-gpu-blocks-override`; `vllm/config/cache.py:266-296`.
- SGLang: `--radix-eviction-policy`
  (`lru|lfu|slru|priority|tlru|joint_lru|state_cost`),
  `--radix-eviction-policy-config`, `--enable-session-radix-cache`,
  `--disable-radix-cache`; `python/sglang/srt/arg_groups/fields/memory.py:25-108`.
- Policy parameters are validated at startup: unknown keys fail naming the key
  and the policy; `state_cost` requires finite non-negative `d`/`e` with at
  least one positive. `python/sglang/srt/mem_cache/evict_policy.py:85-120`.

## 12. Failure Modes / Diagnostics

- Hit rate oscillates and preemptions spike -> watermark too low or working set
  above capacity; raise `--watermark` and measure eviction rate.
- A session's KV disappears between turns -> retention off or refs dropped;
  check `session_ref`/`lock_ref`.
- Eviction frees a block still in a running request -> refcount bug; compare
  `ref_cnt` and the request's block list.

## 13. Performance Evidence

No measured number is recorded. Policy commits publish no
gpu/dtype/shape/metric/value, so all hit-rate or TTFT claims are 待验证. The
提交口径 for TLRU is tail-latency improvement from the cited paper, not a
measurement on this pin.
## 14. Related Mechanisms

- requires: `mechanism.kv-cache-state.prefix-cache` (cached entries to evict),
  `mechanism.kv-cache-state.lifecycle` (references).
- extends: `mechanism.scheduling.preemption` (which request to displace).
- used by: `mechanism.kv-cache-state.offload` (demotion/promotion),
  `mechanism.kv-cache-state.hybrid-state` (per-component eviction).
- measured_by: `mechanism.observability.cache-state`.

## 15. Sources

- Pinned code: `vllm/v1/core/kv_cache_utils.py`,
  `vllm/v1/core/block_pool.py`, `vllm/v1/core/kv_cache_metrics.py`,
  `vllm/v1/core/sched/scheduler.py`;
  `python/sglang/srt/mem_cache/radix_cache.py`,
  `python/sglang/srt/mem_cache/evict_policy.py`,
  `python/sglang/srt/mem_cache/capacity.py`.
- Tests: `tests/v1/core/test_kv_cache_utils.py`,
  `tests/v1/core/test_kv_cache_metrics.py` (vLLM);
  `test/registered/mem_cache/test_int8_checkpoint_store.py` (SGLang).
- Docs: SGLang `docs/docs/advanced_features/radix_eviction_policy.mdx`.
