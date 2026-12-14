---
id: mechanism.kv-cache-state.paged-kv
type: mechanism
domain: kv-cache-state
family: paged-kv
title: Paged KV Allocation
aliases: [PagedAttention, block allocator, page allocator, block table]
frameworks: [vllm, sglang]
phases: [prefill, decode]
bottlenecks: [hbm-capacity, cpu, kernel-launch]
scope: [engine, gpu]
model_patterns: [dense, gqa, mqa, mla, hybrid]
priority: P0
verified_at: '2026-12-03'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: A decoder that reserves KV for the worst case of every request must admit only `HBM_kv / (max_model_len * bytes_per_token)` sequences, and early-stopped requests leave their reservation idle.
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# Paged KV Allocation

## 1. Problem

A decoder that reserves KV for the worst case of every request must admit only
`HBM_kv / (max_model_len * bytes_per_token)` sequences, and early-stopped
requests leave their reservation idle. The operator sees low HBM utilization, a
small batch, and OOM on a long prompt. Paged KV allocates pages only for
computed tokens and maps logical positions to them per request.

## 2. First Principles

- GQA/MHA KV bytes per token: `2 * L * H_kv * D * dtype_bytes`; MLA stores one
  latent vector per layer, `(D_c + D_rope) * dtype_bytes`.
- Contiguous reservation costs `batch * max_model_len * bytes_per_token`;
  paged costs `batch * ceil(len / block_size) * block_size *
  bytes_per_token`, so tail waste is at most one page per request and external
  fragmentation is zero.
- Indirection: one block-table entry per page (read by attention every step)
  plus a slot write per token. Larger pages shrink tables but enlarge tail
  waste and coarsen prefix matching; smaller pages do the reverse.
- Translation: `block_table[logical_page] * block_size + offset_in_page`;
  pages never move, so block IDs stay valid.

## 3. Mechanism

The pool is cut into equal pages that can serve any request. A per-request
table records which page backs each logical page. Allocation pops from a free
list when a token is scheduled; release pushes pages back at finish or window exit. Sharing needs only reference counts:
coinciding prefixes point at the same read-only page and a writer copies
first. A null page absorbs padded or masked-out writes.

## 4. Algorithm / Dataflow

1. Startup: measure free HBM after weights, divide by the bytes one page
   occupies across a KV group's layers, round down to whole pages, take the
   minimum over ranks so all tables agree.
2. Admission: a request gets a request-row and zero KV pages.
3. Prefill chunk: pop `ceil(new_tokens / block_size)` pages, append their IDs
   to the table, write every computed token's physical slot.
4. Decode: usually no page; crossing a boundary pops one page and records the
   slot for `position`.
5. Finish or preempt: pages return in eviction order; cached pages stay
   allocated with a nonzero refcount.
6. Synchronization: table and slot writes precede the forward. vLLM's free
   list is host-side; SGLang's paged allocator keeps most state on device.

## 5. Data Structures / Tensor Layout

- vLLM `KVCacheBlock`: `block_id`, `ref_cnt`, optional
  `block_hash`/`block_hash_num_tokens`, and two free-list links.
  `FreeKVCacheBlockQueue` manipulates those links as a doubly linked list over
  the block objects (no per-operation Python allocation); `BlockPool` owns the
  list, the queue, the hash map and `null_block`.
  `vllm/v1/core/kv_cache_utils.py:160-201`,
  `vllm/v1/core/kv_cache_utils.py:248-560`,
  `vllm/v1/core/block_pool.py:107-170`.
- vLLM tables: `int32[max_num_reqs, max_blocks]` block tables per KV group and
  `int64[num_groups, num_tokens]` slot maps.
  `vllm/v1/worker/gpu/block_table.py:34-110`,
  `vllm/v1/worker/gpu/block_table.py:247-280`.
- vLLM placement: `KVCacheTensor(size, layers, layer_stride, block_stride,
  offset)`; layer `l`'s page for block `b` starts at
  `offset + l * layer_stride + b * block_stride`. A KV group shares one block
  size and manager, hence one table, whose width `get_block_table_width`
  aligns. `vllm/v1/kv_cache_interface.py:629-651`,
  `vllm/v1/kv_cache_interface.py:683-796`,
  `vllm/v1/kv_cache_interface.py:272-286`.
- SGLang `ReqToTokenPool` is `int32[size+1, row_width]`; row 0 is padding and
  `alloc_rows` pops from the tail (`O(need)` allocation).
  `python/sglang/srt/mem_cache/memory_pool.py:467-582`.
- SGLang unpaged allocation hands out token slots from
  `free_pages = arange(1, size+1)`; the paged sibling hands out page IDs and
  page-aligned runs. `python/sglang/srt/mem_cache/allocator/token.py:28-96`,
  `python/sglang/srt/mem_cache/allocator/paged.py:133-240`.
- SGLang MHA pools store one `[size + page_size, head_num, head_dim]` K and V
  tensor per layer (NHD; V uses `v_head_dim`), so a slot is the first index.
  `python/sglang/srt/mem_cache/memory_pool.py:2847-2890`.

## 6. Cost Model

- Compute: no extra FLOPs; one `block_table[p]` load per page touched,
  amortized over `block_size` tokens.
- Memory: `num_pages * page_bytes` for the pool, `num_reqs * max_blocks * 4 B`
  per group for tables, `num_groups * num_tokens * 8 B` for slot mapping; the
  null page is permanently unavailable.
- Communication: one H2D per appended page in a host-side allocator (vLLM),
  so a prefill chunk and any boundary-crossing decode step pay a small copy.
- Helps: long `max_model_len`, variable output lengths, high concurrency,
  prefix sharing. Does not help: short-context workloads where indirection
  rivals KV bytes, or a compute-bound engine already at its FLOP ceiling.

## 7. When It Helps / When It Does Not

Helps when average `actual_len / max_model_len` is small, when the mix has
many short requests, and when requests share a system prompt. It does not help
when `max_model_len` approximates every actual length, when the attention
backend cannot consume a paged table (some small-head-dim or CPU kernels force
`page_size = 1`), or when a hybrid model's page size is pinned by the GCD of
participants. A hybrid also pays a second table per KV group, even when the
groups could share one.

## 8. vLLM Implementation

- `BlockTables` is the GPU model runner's table contract, introduced with GPU
  Model Runner V2 on top of the original paged block design.
  [30b44a1598](https://github.com/vllm-project/vllm/commit/30b44a1598ea62fd3dcfd0d72a799ca4685e829e)
  `vllm/v1/worker/gpu/block_table.py:34-110`
- v1 moved pool bookkeeping into `BlockPool`, one object owning blocks, the
  free queue and the hash map.
  [28943d36ce](https://github.com/vllm-project/vllm/commit/28943d36cee711e707c2f5a1fb554f77eb5ede47)
  `vllm/v1/core/block_pool.py:107-170`
- v1 prefix caching introduced the refcounted block and the free queue that
  doubles as the LRU order.
  [201fc07730](https://github.com/vllm-project/vllm/commit/201fc07730ec96dd88b758064f148a424f4b251b)
  `vllm/v1/core/kv_cache_utils.py:160-201`
- `popleft_n`/`append_n` batch linked-list work for a whole request or chunk.
  [ed25054577](https://github.com/vllm-project/vllm/commit/ed25054577f7abca2aee32a5290200c4a1aed561)
  `vllm/v1/core/kv_cache_utils.py:345-523`
- Per-block allocation was rewritten for CPU cost: the group ID rides as a
  hash suffix instead of being repacked per lookup, and the cache stores
  integer block IDs rather than block objects.
  [518c624a1c](https://github.com/vllm-project/vllm/commit/518c624a1c731cfc6c73369ced6351cb03754ddf)
  `vllm/v1/core/block_pool.py:38-105`
- Allocation policy moved from `KVCacheSpec` into `ManagerConfig`, so one page
  format serves full-attention, sliding-window, Mamba and cross-attention
  managers. [43c1db8c9f](https://github.com/vllm-project/vllm/commit/43c1db8c9f30526fe0342c700e99d2c2648d92e4)
  `vllm/v1/kv_cache_interface.py:658-796`
- Page count is `available_memory // bytes_per_block`, then the minimum over
  workers, so every rank keeps identical tables.
  `vllm/v1/core/kv_cache_planning.py:1443-1466`.
- HiSparse reuses a finished request's GPU pages before cached prefixes,
  keeping the free queue from draining under sparse workloads.
  [8782331b3b](https://github.com/vllm-project/vllm/commit/8782331b3bc95eed6612aa55a99f2a03285c4799)
- Default `block_size` is 64. `vllm/config/cache.py:185-191`.

## 9. SGLang Implementation

- The initial release defined `ReqToTokenPool`; the token allocator now lives
  beside it under `mem_cache/`.
  [22085081bb](https://github.com/sgl-project/sglang/commit/22085081bb247cc57fe971c3d72eb66f053d77b6)
  `python/sglang/srt/mem_cache/memory_pool.py:467-582`
- `--page-size > 1` added page-aligned allocation: whole pages, page IDs as
  values, contiguous runs to the caller.
  [c76040e31b](https://github.com/sgl-project/sglang/commit/c76040e31b90a9a7515b56a7165fe9e17fb3afd0)
  `python/sglang/srt/mem_cache/allocator/paged.py:133-240`
- The allocator was split into an `allocator/` package so unpaged, paged, SWA
  and page-interleaved variants share one interface.
  [c06220159b](https://github.com/sgl-project/sglang/commit/c06220159bca623b139018c8fe5c3822a8ded5de)
  `python/sglang/srt/mem_cache/allocator/token.py:28-96`
- Decode allocation and the request-row write were fused: the paged allocator
  picks pages and `assign_req_to_token_pool` writes slots in the same launch.
  [5b478f175b](https://github.com/sgl-project/sglang/commit/5b478f175b188ee0298decdab1df2f2981d7dcc1)
  `python/sglang/srt/mem_cache/allocation.py:646-810`
- On `page_size > 1`, hybrid SWA pools free one representative per page so an
  aliased page returns exactly once.
  [28ebede865](https://github.com/sgl-project/sglang/commit/28ebede86571a319b25061a2081323c32a387154)
  `python/sglang/srt/mem_cache/allocator/swa.py:583-618`
- Scheduler cache frees are batched per pass: `free_group_begin()` /
  `free_group_end()` hold and merge frees across the batch's requests.
  [4d4f8023c4](https://github.com/sgl-project/sglang/commit/4d4f8023c405cade959afb5073e23505b2643a2a)
  `python/sglang/srt/managers/schedule_batch.py:2045-2104`,
  `python/sglang/srt/mem_cache/allocator/base.py:322-330`
- Effective page size defaults to 1 on CUDA/ROCm/XPU/NPU, 64 on MUSA and for
  ROCm `vectorized_5d`; `python/sglang/srt/arg_groups/overrides.py:1713-1744`.
- The scheduler resolves it once and passes it to the builder:
  `python/sglang/srt/managers/scheduler.py:594`,
  `python/sglang/srt/mem_cache/kv_cache_builder.py:369-390`.

## 10. Comparison

vLLM always pages and keeps the allocator host-side; each KV group gets a typed
GPU block table and the free queue is the eviction order. SGLang defaults to one
slot per token and pages only when a flag or backend forces it; its
`req_to_token` row is both block table and token-slot map. vLLM's hash unit
defaults to the page but `prefix_match_unit` can make it finer; SGLang hashes at
its (default one-token) page, so matching is finer but the tree has more nodes.
Both reserve slot/page 0.

## 11. Configuration / Compatibility

- vLLM: `--block-size` (default 64), `--num-gpu-blocks-override`,
  `--gpu-memory-utilization` (leave unset with the extensible cache); the block size must be supported by every
  attention backend, and hybrid layers are unified to one physical page size by
  scaling the block size or padding the page (`vllm/config/cache.py:185-191`,
  `vllm/v1/core/kv_cache_planning.py:240-277`).
- SGLang: `--page-size`, `--disable-radix-cache`, `--enable-unified-memory`;
  backends force 64 for FlashMLA/TensorRT-LLM/HPC-Ops and 128 for Intel XPU MLA
  (`python/sglang/srt/arg_groups/overrides.py:1435-1490`,
  `python/sglang/srt/arg_groups/overrides.py:1658-1695`).
- vLLM requires the page size to be a multiple of each backend's kernel block
  size (`vllm/v1/attention/backend.py:135-151`); SGLang backends enforce their
  own page-size constraints
  (`python/sglang/srt/arg_groups/overrides.py:1435-1490`).

## 12. Failure Modes / Diagnostics

- `No free blocks available` while HBM looks free -> watermark or connector
  reservations; compare `get_num_free_blocks` with `get_usage`.
- Garbage after preemption -> a block was freed while an in-flight step read
  it; check frees follow the forward and rejected drafts roll back slots.
- Prefix hit rate collapses after raising `--page-size` -> matching is now
  page-granular; compare hit length before and after.
- SGLang hybrid SWA allocation fails -> aliased pages freed twice; see
  `python/sglang/srt/mem_cache/allocator/swa.py:583-618`.

## 13. Performance Evidence

No measured number is recorded. The per-block CPU-cost rewrite
([518c624a1c](https://github.com/vllm-project/vllm/commit/518c624a1c731cfc6c73369ced6351cb03754ddf))
and fused decode allocation
([5b478f175b](https://github.com/sgl-project/sglang/commit/5b478f175b188ee0298decdab1df2f2981d7dcc1))
publish no gpu/dtype/shape/metric/value: 提交口径, gain 待验证.

## 14. Related Mechanisms

- uses: `mechanism.kv-cache-state.layout`,
  `mechanism.kv-cache-state.lifecycle`.
- required by: `mechanism.kv-cache-state.prefix-cache`,
  `mechanism.kv-cache-state.transfer`.
- alternative_to: contiguous per-request KV reservation.
- failure_mode: tail waste and alias double-free; see
  `mechanism.kv-cache-state.eviction`.

## 15. Sources

- Pinned code: `vllm/v1/core/kv_cache_utils.py`,
  `vllm/v1/core/block_pool.py`, `vllm/v1/core/kv_cache_manager.py`,
  `vllm/v1/kv_cache_interface.py`, `vllm/v1/worker/gpu/block_table.py`;
  `python/sglang/srt/mem_cache/memory_pool.py`,
  `python/sglang/srt/mem_cache/allocator/`,
  `python/sglang/srt/mem_cache/allocation.py`.
- Tests: `tests/v1/core/test_kv_cache_utils.py`,
  `tests/v1/worker/test_gpu_block_table.py`,
  `tests/v1/core/test_kv_cache_planning.py` (vLLM);
  `test/registered/mem_cache/test_post_capture_kv_sizing.py` (SGLang).
- Paper: Kwon et al., PagedAttention, SOSP 2023.
