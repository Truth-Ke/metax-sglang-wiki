---
id: mechanism.kv-cache-state.layout
type: mechanism
domain: kv-cache-state
family: kv-layout
title: KV Layout and Addressing
aliases: [NHD/HND, page-major layout, block table addressing, slot mapping]
frameworks: [vllm, sglang]
phases: [prefill, decode, cross-phase]
bottlenecks: [hbm-bandwidth, kernel-launch, network]
scope: [operator, layer, gpu]
model_patterns: [dense, gqa, mqa, mla, hybrid]
priority: P0
verified_at: '2026-12-03'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: The attention kernel reads KV through a physical address computed from a logical (layer, block/page, head, token, channel) coordinate.
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# KV Layout and Addressing

## 1. Problem

The attention kernel reads KV through a physical address computed from a
logical (layer, block/page, head, token, channel) coordinate. If the bytes for
one head's token are split across non-contiguous runs, a vectorized load
degenerates into many transactions; if a page is not contiguous, a transfer
must gather it; if the block table or slot map is miscomputed, the kernel reads
another request's KV. The operator sees bandwidth below the roofline, transfer
engines that cannot use zero-copy, or wrong output after a layout flag change.
Layout is the contract between the allocator, the attention kernel and the
transfer path.

## 2. First Principles

- Logical KV is `[L, B, H, N, C]` (layers, pages, KV heads, tokens per page,
  content bytes); a physical layout is an axis permutation giving strides.
- The contiguous run length along the kernel's vectorized axis sets coalescing
  and TMA/`cp.async` efficiency: head-major makes one head's token run
  contiguous, token-major makes one token's heads contiguous.
- Page contiguity decides whether a page is one copy descriptor and zero-copy
  transferable; layer-compact gives each layer a region, block-compact gives
  each page a run across layers.
- Addressing costs one block-table load per page and one slot write per token;
  padding trades HBM for alignment/kernel compatibility.

## 3. Mechanism

At allocation time the engine chooses a layout, computes byte strides, and
creates one view per layer over a shared backing tensor. The attention kernel
receives a block table (logical page -> physical page) and, per token, a slot
index or computes `page * page_size + offset`. The same physical pages are
exposed to the transfer path as a list of (pointer, length, item length), so a
layout that is contiguous per page can be registered and copied without a
gather. A layout change is a pool-level decision, not a per-request one.

## 4. Algorithm / Dataflow

1. Resolve layout: platform/backend default, user override, or a connector's
   required layout.
2. Compute `bytes_per_page = num_heads * tokens_per_page * content_bytes`
   (plus padding), and the strides for the chosen axis order.
3. Allocate one backing tensor per KV group (or per layer), then `as_strided`
   views for each layer; store offsets and strides in the tensor descriptor.
4. Build block tables `[reqs, max_blocks]` and slot maps `[groups, tokens]`.
5. Kernel: read `block_table[req, logical_page]`, multiply by page bytes, add
   the token offset, load K/V or the MLA latent.
6. Transfer: register the per-layer base pointers and page strides; copy a page
   as one run when the layout is block-contiguous.
7. Free: return page IDs; no address changes, because pages never move.

## 5. Data Structures / Tensor Layout

- vLLM `KVCacheLayout` enumerates six stride permutations of `[L,B,H,N,C]`:
  `LBHNC`, `LBNHC`, `LHBNC`, `BLHNC`, `BLNHC`, `BHLNC`, with derived predicates
  `is_layer_compact`, `is_block_contiguous`, `is_block_compact`,
  `is_block_outermost`. `vllm/v1/kv_cache_layout.py:15-58`.
- vLLM stride computation: `compute_layer_kv_cache_shape_bytes` returns
  `(B, H, N, C_bytes)`; `compute_layout_strides` walks the permutation in
  reverse to assign byte strides, honoring fixed layer/block strides and page
  padding. `vllm/v1/kv_cache_interface.py:299-357`.
- vLLM views: `create_kv_cache_views` builds a 5D `as_strided` view and slices
  one 4D view per layer; a manager block may be split into kernel blocks only
  when the block stride is a whole page. `vllm/v1/kv_cache_interface.py:359-426`.
- vLLM `KVCacheTensor` records `size`, `layers`, `layer_stride`, `block_stride`
  and `offset`; aliasing tensors overlay groups. `vllm/v1/kv_cache_interface.py:629-651`.
- vLLM `AttentionSpec` carries `num_head_slots`, `kv_head_major_slots`
  (`H2ND`), `state_content_bytes`, `tokens_per_state` and `page_size_padded`;
  `MLAAttentionSpec` adds a single latent vector, `head_size_v = 0`, and
  optional alignment padding. `vllm/v1/kv_cache_interface.py:457-550`.
- vLLM block tables and slot maps: `int32[max_num_reqs, max_blocks]` and
  `int64[num_groups, num_tokens]`; `compute_slot_mappings` turns positions into
  physical slots. `vllm/v1/worker/gpu/block_table.py:34-280`.
- SGLang `MHATokenToKVPool` supports `nhd` (default), `hnd`
  (`SGLANG_USE_HND_KVCACHE`), and the ROCm `vectorized_5d` shuffle; HND folds
  `(page, head)` into one paged index for per-head sparse page tables.
  `python/sglang/srt/mem_cache/memory_pool.py:2448-2560`.
- SGLang buffer shapes: `vectorized_5d` K is
  `(num_blocks, H, D_k // X, page, X)` and V is
  `(num_blocks, H, page // X, D_v, X)` with `X = 16 / itemsize`; NHD is
  `[size + page_size, head_num, head_dim]`. `python/sglang/srt/mem_cache/memory_pool.py:2847-2895`.
- SGLang `KvBufferDesc` records `row_bytes` and `tokens_per_row`, which is 1
  for NHD and `page_size` for HND/vectorized layouts.
  `python/sglang/srt/mem_cache/memory_pool.py:2072-2105`,
  `python/sglang/srt/mem_cache/memory_pool.py:2931-2970`.
- SGLang logical-page sharding: `PageShardSpec` and
  `loc = Q*(N*ps) + r*ps + o -> owner r, local row Q*ps + o`; ownership is pure
  arithmetic, so no map is stored. `python/sglang/srt/mem_cache/page_interleave.py:61-115`.
- SGLang VMM backing: `KvVmmArena` reserves a large VA range and commits
  granularity-aligned ranges, giving stable virtual addresses while physical
  backing grows. `python/sglang/srt/mem_cache/kv_vmm_backing.py:27-110`.

## 6. Cost Model

- A contiguous page read costs `page_bytes / bandwidth`; a strided layout can
  multiply transactions by its discontiguous runs.
- Slot-map writes are `4-8 B` per token per group; block-table reads one 4 B
  entry per page per step.
- Padding adds `page_size_padded - payload` per page across all pages; a
  kernel (MLA, FP4 scales) may require it.
- Block-compact = one descriptor per page; layer-compact = one per (layer,
  page), more registration/copy-launch cost but a contiguous layer region.

## 7. When It Helps / When It Does Not

Layout matters when the kernel vectorizes along heads (HND for per-head sparse
tables), when a transfer engine needs page contiguity, or when a backend
mandates a layout (FlashMLA 64, TensorRT-LLM 32/64, Intel XPU 16-128). It does
not matter when the kernel is latency-bound, pages are tiny, or MLA has a fixed
latent layout. A wrong layout usually fails fast in a supported backend but can
pass silently in a generic kernel.

## 8. vLLM Implementation

- The KV-cache layout refactor standardized the logical `[L,B,H,N,C]` shape and
  the stride-permutation descriptor.
  [8bdc70ec7b](https://github.com/vllm-project/vllm/commit/8bdc70ec7b379279ec0152343239c2d50aced687)
  `vllm/v1/kv_cache_layout.py:15-58`
- Cross-layer KV layout for MLA was re-enabled through stride-aware kernels,
  instead of forcing a layer-major copy.
  [aa4990a9a2](https://github.com/vllm-project/vllm/commit/aa4990a9a2024b3f93f1f26f828931f7301daa15)
  `vllm/v1/kv_cache_interface.py:318-426`
- The CPU attention backend declares its supported layouts, so a mismatched
  engine fails at startup rather than copying wrong.
  [965d076148](https://github.com/vllm-project/vllm/commit/965d076148326f4511b6b832cbe7d974db74dbe9)
  `vllm/v1/attention/backends/cpu_attn.py:81-100`
- The offloading connector supports LHBNC (layer-compact, head-outermost) by
  copying each head's per-head run.
  [6b013f5773](https://github.com/vllm-project/vllm/commit/6b013f57739fd3d7d3d009921b5391b27825cc49)
  `vllm/v1/kv_offload/cpu/gpu_worker.py:144-220`
- Kernel block splitting requires a block-contiguous page; the layout check
  raises with the exact page/stride mismatch.
  `vllm/v1/kv_cache_interface.py:380-425`.
- The resolved layout is engine-wide: the core resolves once and every worker
  adopts it via `set_kv_cache_layout` or `KVCacheConfig.kv_cache_layout`.
  `vllm/config/cache.py:193-204`.

## 9. SGLang Implementation

- HND support was added to the MHA KV writers and HiCache, giving per-head
  sparse page tables a single paged index.
  [e2eb414ab8](https://github.com/sgl-project/sglang/commit/e2eb414ab83a2dc5ced3fd41ba26a24c6e5161b7)
  `python/sglang/srt/mem_cache/memory_pool.py:2448-2560`
- CP layout hooks and padded storage accounting made the layout aware of
  context parallelism and its padding.
  [15bb4a0fc9](https://github.com/sgl-project/sglang/commit/15bb4a0fc967d59e65ab065ebe56608fa6046014)
  `python/sglang/srt/mem_cache/page_interleave.py:61-115`
- Byte storage was separated from allocation identity, so a layout can be
  chosen without changing allocator IDs.
  [ca8184e13a](https://github.com/sgl-project/sglang/commit/ca8184e13a92c076565c582bccb3617fe65f587e)
  `python/sglang/srt/mem_cache/kv/alloc/chain.py:253-330`
- KV sharding over the tree core uses logical-page interleave; allocation,
  prefix matching and chunk boundaries stay on the physical page.
  [71b149cb30](https://github.com/sgl-project/sglang/commit/71b149cb3009536e0e0c1e28642475d353a8808b)
  `python/sglang/srt/mem_cache/page_interleave.py:85-140`
- `--enable-page-major-kv-layout` stores Mamba state and full/SWA KV as one
  entry per token slot in a page-granular buffer; it is implied by
  `--enable-unified-memory`. `python/sglang/srt/arg_groups/fields/memory.py:82-96`.
- Page-major entry layout: `DenseEntryLayout`/`build_mamba_entry_views` build
  conv and temporal views into one byte arena.
  `python/sglang/srt/mem_cache/layout/token_major.py:72-230`.
- `set_kv_buffer` writes K and V through `store_cache` when the rows are
  contiguous; the fallback indexes `k_cache[indices]`, so the index is the
  physical slot. `python/sglang/srt/mem_cache/memory_pool.py:242-300`,
  `python/sglang/srt/mem_cache/memory_pool.py:3171-3290`.
- `SGLANG_USE_HND_KVCACHE` selects HND when no explicit layout is given; the
  explicit `kv_cache_layout` argument wins.
  `python/sglang/srt/mem_cache/memory_pool.py:2500-2525`.

## 10. Comparison

vLLM models layout as an explicit stride permutation over a logical 5D shape,
resolved once engine-wide; it can split manager blocks into kernel blocks only
for block-contiguous permutations. SGLang picks among NHD/HND/vectorized_5d per
pool and encodes the choice in buffer shape and `tokens_per_row`, with separate
machinery for logical-page sharding and VMM backing. vLLM's canonical layout is
what offload stores; SGLang derives transfer pointers from per-buffer
descriptors and can re-layout across ranks. Both require page-aligned strides
and reject a kernel-block split that breaks page contiguity.

## 11. Configuration / Compatibility

- vLLM: `VLLM_KV_CACHE_LAYOUT` (env; the resolved `kv_cache_layout` has no CLI
  flag) also accepts `NHD`/`HND` as compatibility aliases for `LBNHC`/`LBHNC`;
  `--block-size` and each backend's `supported_kv_cache_layouts` still apply;
  `vllm/config/cache.py:26-29`, `vllm/config/cache.py:193-204`,
  `vllm/envs.py:2024-2026`.
- SGLang: `--page-size`, `SGLANG_USE_HND_KVCACHE`,
  `SGLANG_AITER_KV_CACHE_LAYOUT` (`nhd`/`vectorized_5d`),
  `--enable-page-major-kv-layout`; `python/sglang/srt/arg_groups/fields/memory.py:82-96`.
- Backend constraints: FlashMLA page 64, TensorRT-LLM 32/64 (MHA 16-128),
  HPC-Ops 64, Intel XPU MLA 16-128; SGLang adjusts page size in
  `python/sglang/srt/arg_groups/overrides.py:1435-1490`.
- MLAAttentionSpec can pad the latent page to an alignment; a padded page is
  still copied as one run but wastes bytes per page.

## 12. Failure Modes / Diagnostics

- Kernel reads another request's KV -> block table width or slot-map group
  mismatch; dump the table row and the computed slot.
- Transfer copies wrong bytes -> canonical layout differs from the worker's
  layout; check `get_required_kvcache_layout` or the connector's layout flag.
- Bandwidth far below peak -> head/token axes not contiguous for the kernel;
  try HND or the backend-recommended permutation.
- Startup error "block stride != page" when splitting kernel blocks -> choose a
  block-compact layout or lower `--block-size`.

## 13. Performance Evidence

No measured number is recorded. Layout commits publish no
gpu/dtype/shape/metric/value, so bandwidth gains are 待验证; the 提交口径 is
kernel/backend compatibility and fewer copies.

## 14. Related Mechanisms

- required by: `mechanism.kv-cache-state.paged-kv`,
  `mechanism.kv-cache-state.transfer`, `mechanism.kv-cache-state.offload`.
- interacts with: `mechanism.kv-cache-state.quantization` (packed FP4 scales),
  `mechanism.kv-cache-state.hybrid-state` (state envelope).
- failure_mode: misaddressed KV; see `mechanism.attention.layout`.

## 15. Sources

- Pinned code: `vllm/v1/kv_cache_layout.py`,
  `vllm/v1/kv_cache_interface.py`, `vllm/v1/worker/gpu/block_table.py`;
  `python/sglang/srt/mem_cache/memory_pool.py`,
  `python/sglang/srt/mem_cache/page_interleave.py`,
  `python/sglang/srt/mem_cache/kv_vmm_backing.py`,
  `python/sglang/srt/mem_cache/layout/`.
- Tests/docs: `tests/v1/attention/test_sparse_mla_kv_cache_layout.py`,
  `tests/v1/worker/test_gpu_block_table.py`, vLLM `docs/design/prefix_caching.md`;
  SGLang `test/registered/mem_cache/test_post_capture_kv_sizing.py`.
