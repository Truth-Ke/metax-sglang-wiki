---
id: mechanism.kv-cache-state.lifecycle
type: mechanism
domain: kv-cache-state
family: kv-lifecycle
title: Request KV Lifecycle
aliases: [KV ownership, KV append/release, preemption and recompute]
frameworks: [vllm, sglang]
phases: [prefill, decode, cross-phase]
bottlenecks: [hbm-capacity, cpu, queueing]
scope: [engine, gpu]
model_patterns: [dense, gqa, mla, hybrid]
priority: P0
verified_at: '2026-12-03'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: Every token of KV has an owner for exactly the interval in which it may be read.
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# Request KV Lifecycle

## 1. Problem

Every token of KV has an owner for exactly the interval in which it may be
read. If a block is released too early, an in-flight attention step reads
recycled bytes and the request emits garbage; if it is released too late, the
pool shrinks until admission stalls or preemption thrashes. The operator sees
either sporadic wrong output after load spikes, or `No free blocks` while the
cache still holds dead requests. Lifecycle is the set of state transitions that
keeps allocation, sharing, caching and release consistent across prefill,
decode, finish and preemption.

## 2. First Principles

- Ownership invariant: a page is valid while `ref_cnt = active readers +
  prefix-cache references`. Release decrements exactly once per owner.
- Capacity invariant: `free = total - active - prefix-cached - reserved -
  in-flight transfer`, where the last term exists only when a connector holds
  blocks after the request finished.
- Append rule: a token's slot is written before the forward that computes its
  KV, and the KV write completes before any reader can observe the slot.
- Reuse rule: a block becomes shareable only when it is full and its hash is
  committed; a partially filled block is private.
- Recompute beats swap when `prefill_cost(tokens) < transfer_cost(tokens)`;
  vLLM v1 always recomputes; SGLang also supports host backup and restore.

## 3. Mechanism

A request moves through admitted -> prefilling -> decoding -> finished, and at
each transition the engine takes or returns the exact pages the transition
needs. Prefix-cached pages are handed to the tree, which keeps its own
reference; the request's reference and the tree's reference are independent, so
a finished request can leave its KV behind for a later hit. Preemption returns
the request to the waiting state and either recomputes its KV or restores a
host copy, but never leaves a page reachable from two owners.

## 4. Algorithm / Dataflow

1. Admit: allocate a request row; KV length is zero.
2. Prefill chunk: allocate pages for the chunk, write slots, run forward,
   commit the chunk's KV, then insert full pages into the prefix cache.
3. Decode step: allocate one slot (or one page at a boundary), write it, run
   forward, commit.
4. Finish: insert the final full pages into the cache, drop the request's
   reference, return non-cached pages, free the row.
5. Preempt: free or back up the request's pages, reset its computed length,
   prepend it to the waiting queue; the next admission re-allocates.
6. Abort/failure: the same release path runs, but nothing is inserted into the
   cache, and any in-flight transfer must be drained before the pages return.
7. Cache insertion is idempotent: a page whose hash is already present is not
   duplicated, and a request that re-inserts its own prefix does not count a
   second hit.

## 5. Data Structures / Tensor Layout

- vLLM request state: `request.num_computed_tokens`, `num_in_flight_tokens`,
  the per-group `KVCacheBlocks` tuple, and `request.block_hashes`. A block's
  `ref_cnt` and `block_hash` are the ownership record.
  `vllm/v1/core/kv_cache_utils.py:160-201`,
  `vllm/v1/core/kv_cache_manager.py:428-500`.
- vLLM allocation is staged over `comp | new_comp | ext_comp | new |
  lookahead`; the docstring at `vllm/v1/core/kv_cache_manager.py:455-500` is the
  authoritative layout of a request's slot ranges.
- vLLM frees in reverse order so tail blocks, which carry the longest hash
  chain, are evicted first: `vllm/v1/core/kv_cache_manager.py:693-730`,
  `vllm/v1/core/kv_cache_coordinator.py:365-395`.
- vLLM null blocks replace skipped positions (sliding window, Mamba) without
  releasing the underlying page; `remove_skipped_blocks` is the transition.
  `vllm/v1/core/kv_cache_coordinator.py:396-418`.
- SGLang `ReqKvInfo` separates `cache_protected_len` (tree-owned prefix),
  `cache_inserted_len`, `kv_committed_len` and `kv_allocated_len`, plus
  per-window `window_evicted_seqlens` and the Mamba slot/ping-pong fields.
  `python/sglang/srt/managers/req.py:130-300`.
- SGLang writes the row through `ReqToTokenPool.write`; a fused decode path
  writes it from the allocator kernel.
  `python/sglang/srt/mem_cache/memory_pool.py:521-523`,
  `python/sglang/srt/mem_cache/allocation.py:682-760`.

## 6. Cost Model

- Compute: commits are O(tokens) hash and bookkeeping work; no model FLOPs.
- Memory: a live request holds `kv_allocated_len` slots; a finished-but-cached
  request holds up to its full prefix until eviction. Preemption temporarily
  doubles nothing in vLLM (recompute) but can hold a host copy in SGLang.
- Communication: one slot write per token; recompute after preemption repeats
  the prefill FLOPs and HBM writes for `num_computed_tokens`.

## 7. When It Helps / When It Does Not

A clean lifecycle is what makes prefix caching free: without correct tree
ownership, caching either leaks or corrupts. It matters most under (a) high
concurrency with preemption, (b) chunked prefill where a request holds pages
across steps, (c) P/D where a connector owns pages after the request finishes,
and (d) hybrid models where a KV group and a Mamba slot have different release
rules. It is least visible in single-sequence, no-cache serving.

## 8. vLLM Implementation

- v1's prefix caching established the refcounted block, the free queue and the
  reverse-order release that defines ownership.
  [201fc07730](https://github.com/vllm-project/vllm/commit/201fc07730ec96dd88b758064f148a424f4b251b)
  `vllm/v1/core/kv_cache_utils.py:160-201`
- The pool object and its free/allocate operations live in `BlockPool`.
  [28943d36ce](https://github.com/vllm-project/vllm/commit/28943d36cee711e707c2f5a1fb554f77eb5ede47)
  `vllm/v1/core/block_pool.py:681-760`
- Sliding window introduced the null-block placeholder and the rule that
  skipped positions are freed while the block table keeps an entry.
  [3a5f0afcd2](https://github.com/vllm-project/vllm/commit/3a5f0afcd2e91264f9ac812badaa0ed3cd0a623e)
  `vllm/v1/core/kv_cache_coordinator.py:396-418`
- The hybrid allocator gave each KV group its own manager, so release is a
  per-group loop rather than one block list.
  [f8a1a2d108](https://github.com/vllm-project/vllm/commit/f8a1a2d108d290791ae1245b2ee309f38fdd7619)
  `vllm/v1/core/kv_cache_coordinator.py:560-690`
- HiSparse reclaims resident pages before the next prefill chunk, closing the
  window where a finished request's pages were neither free nor reusable.
  [66e8914fc9](https://github.com/vllm-project/vllm/commit/66e8914fc93c1b49f27fda3da33b6f1126d37a37)
  `vllm/v1/core/kv_cache_manager.py:600-690`
- Pipeline-parallel admission admits past idle empty steps and sizes prefill
  microbatches from the backlog, so a rank with no in-flight work does not hold
  the lifecycle open.
  [249e652909](https://github.com/vllm-project/vllm/commit/249e652909228b61bba2c409ca5ae6c84d236783)
  `vllm/v1/core/sched/scheduler.py:416-452`, `:768-769`
- Preemption frees blocks, resets `num_computed_tokens = 0`, marks in-flight
  output stale and prepends the request to the waiting queue.
  `vllm/v1/core/sched/scheduler.py:1877-1922`.
- Watermark keeps headroom so admission does not immediately preempt:
  `vllm/v1/core/kv_cache_manager.py:210-214`; the policy dates to
  [64e0e38314](https://github.com/vllm-project/vllm/commit/64e0e383148a613c327d4bf9e866b7a185df8277).

## 9. SGLang Implementation

- The initial release defined the request row; the token allocator sits beside
  it, and every lifecycle transition touches both.
  [22085081bb](https://github.com/sgl-project/sglang/commit/22085081bb247cc57fe971c3d72eb66f053d77b6)
  `python/sglang/srt/mem_cache/memory_pool.py:467-582`
- `release_kv_cache` owns row release, so finish and abort share one path.
  [8ca82118e0](https://github.com/sgl-project/sglang/commit/8ca82118e0e1a0a1b49f85f675843b19ebb388ba)
  `python/sglang/srt/mem_cache/common.py:399`
- Cache frees are batched per scheduler pass: `free_group_begin()` /
  `free_group_end()` hold and merge frees across the batch.
  [4d4f8023c4](https://github.com/sgl-project/sglang/commit/4d4f8023c405cade959afb5073e23505b2643a2a)
  `python/sglang/srt/managers/schedule_batch.py:2045-2104`,
  `python/sglang/srt/mem_cache/allocator/base.py:322-330`
- All KV length changes were routed through `ReqKvInfo` methods, making
  allocate/commit/truncate/protect the only writers.
  [f3f23d128c](https://github.com/sgl-project/sglang/commit/f3f23d128cd576352492334534be7e20fdd8fab6)
  `python/sglang/srt/managers/req.py:193-291`
- `Req` moved to `managers/req.py`, so the KV state machine is independent of
  scheduler internals. [57d5896402](https://github.com/sgl-project/sglang/commit/57d58964020fb0d0eed525d459e0e8cb526c12c5)
  `python/sglang/srt/managers/req.py:130-320`
- Extend allocation allocates the request row, pages/slots, and writes
  `req_to_token`; decode allocation commits the new slot at allocation time.
  `python/sglang/srt/mem_cache/allocation.py:364-565`,
  `python/sglang/srt/mem_cache/allocation.py:682-760`.
- Decode retraction releases the least preferred requests (by output length,
  then prompt length, or by priority) and requeues them; a request that cannot
  be resumed is aborted instead. `python/sglang/srt/managers/schedule_batch.py:1424-1560`.
- `UnifiedRadixCache.inc_lock_ref`/`dec_lock_ref` are the ownership transfer
  between a request and the cache: a node is evictable only at `lock_ref == 0`.
  `python/sglang/srt/mem_cache/unified_radix_cache.py:1522-1540`.
- Mamba slots are released and restored independently of KV; the ping-pong
  fields and `reset_for_retract` clear them together.
  `python/sglang/srt/managers/req.py:257-291`.

## 10. Comparison

vLLM models ownership on the block (`ref_cnt`, `block_hash`) and releases in
reverse order; preemption is pure recompute. SGLang models ownership on the
request (`ReqKvInfo` lengths) plus the radix tree's `lock_ref`; its scheduler
can back up to host and restore instead of recomputing, and its retraction
policy is explicit. vLLM stages allocation over computed/new/external/lookahead
ranges in one call; SGLang splits extend and decode allocation into separate
paths with separate kernels. Both defer frees until after the forward step that
reads the blocks.

## 11. Configuration / Compatibility

- vLLM: `--enable-prefix-caching` controls whether finish inserts; `--watermark`
  sets admission headroom (`vllm/config/scheduler.py:237`);
  `--num-gpu-blocks-override` exists for preemption tests
  (`vllm/config/cache.py:266-296`).
- SGLang: `--disable-radix-cache` turns off tree insertion; retraction policy
  and priorities are scheduler options; `--enable-hierarchical-cache` adds a
  host backup that makes retraction resumable
  (`python/sglang/srt/arg_groups/fields/memory.py:109-160`).
- With a KV connector, blocks may outlive the request until the transfer
  completes; `_free_request` delays the free while the connector reports the
  request unfinished (`vllm/v1/core/sched/scheduler.py:3313-3343`).

## 12. Failure Modes / Diagnostics

- Output garbage only under load -> use-after-free; compare block refcounts at
  release and check that preemption waits for the in-flight forward.
- `No free blocks` with idle requests -> a request finished without releasing
  its row, or a connector never acknowledged; count live rows versus pool use.
- Prefix hit repeats the same tokens twice -> insertion happened after the
  cache was reset, or `cache_inserted_len` was not advanced.
- Retraction loop -> watermark plus long prompts; lower admission or raise host backup capacity.
- Mamba state stale after retraction -> `reset_for_retract` did not clear the
  slot; check `mamba_pool_idx` and ping-pong fields.

## 13. Performance Evidence

No measured number is attached. The batch-free change
([4d4f8023c4](https://github.com/sgl-project/sglang/commit/4d4f8023c405cade959afb5073e23505b2643a2a))
and PP admission
([249e652909](https://github.com/vllm-project/vllm/commit/249e652909228b61bba2c409ca5ae6c84d236783))
state no gpu/dtype/shape/metric/value: 提交口径, effect 待验证.

## 14. Related Mechanisms

- implements: `mechanism.kv-cache-state.paged-kv` allocation and release.
- uses: `mechanism.kv-cache-state.prefix-cache` for cache insertion;
  `mechanism.kv-cache-state.recurrent` for Mamba slots.
- extended by: `mechanism.kv-cache-state.offload` (host backup on preemption)
  and `mechanism.kv-cache-state.transfer` (blocks outliving a request).
- failure_mode: use-after-free, leak, double free.

## 15. Sources

- Pinned code: `vllm/v1/core/kv_cache_manager.py`,
  `vllm/v1/core/kv_cache_coordinator.py`,
  `vllm/v1/core/sched/scheduler.py`;
  `python/sglang/srt/managers/req.py`,
  `python/sglang/srt/mem_cache/allocation.py`,
  `python/sglang/srt/managers/schedule_batch.py`.
- Tests: `tests/v1/core/test_single_type_kv_cache_manager.py` (vLLM);
  `test/registered/mem_cache/test_int8_checkpoint_store.py` (SGLang).
- Docs: vLLM `docs/design/prefix_caching.md`; SGLang
  `docs/docs/advanced_features/hicache_design.mdx`.
