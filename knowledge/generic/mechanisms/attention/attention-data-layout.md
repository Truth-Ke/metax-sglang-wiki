---
id: mechanism.attention.layout
type: mechanism
domain: attention
family: attention-layout
title: Attention Data Layout
aliases: [KV cache layout, NHD, HND, block table, slot mapping, MLA latent layout]
frameworks: [vllm, sglang]
phases: [prefill, decode]
bottlenecks: [hbm-bandwidth, cache-miss]
scope: [layer, gpu]
model_patterns: [dense, gqa, mqa, mla, sparse, hybrid]
priority: P0
verified_at: '2026-12-03'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: Attention kernels are addressed by raw pointers.
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# Attention Data Layout

## 1. Problem

Attention kernels are addressed by raw pointers. The layout decides which dimension is contiguous, how many bytes a page occupies, whether K and V share an allocation, and whether a page is one vector load or a strided walk. A mismatch does not always crash: it can read the right bytes with the wrong stride and return garbage only for certain head counts or page sizes. Operators see accuracy failures, page-size assertions, KV connectors moving 2× bytes, or CUDA graphs that capture but replay stale data because the write-slot mapping changed.

## 2. First Principles

A paged KV cache is a 5-D logical tensor

```
logical shape = [L, B, H, N, C]
L = layers, B = blocks, H = KV heads, N = tokens/block, C = content
C = 2 · head_dim · dtype_size (MHA) or kv_lora_rank + qk_rope_head_dim (MLA)
```

The physical layout is a permutation of the axes. `C` must be innermost for vectorized loads; `H` vs `N` order decides head-major (HND) vs token-major (NHD); `B` vs `L` outermost decides whether pages or layers are compact. If a kernel indexes K and V from one base pointer, K and V must live in a block-aligned fused allocation; if it receives two pointers, they may be separate.

## 3. Mechanism

vLLM resolves one physical layout for the whole KV cache; SGLang selects a layout per pool. The runtime then makes every backend and writer agree. Agreement has three parts: a layout descriptor naming the permutation and deriving block/layer compactness; a block table and slot mapping translating logical request positions to physical pages/write slots; and a page-size contract shared by allocation, kernel block size, and transfer connectors. When layers of different shapes share one pool (hybrid MLA+SWA, latent+indexer), the shared layout must be block-compact so pages of different HNC shapes can alias the same bytes; otherwise every such spec must agree on its HNC shape.

## 4. Algorithm / Dataflow

1. Model load reports each layer's KV spec: heads, head size, dtype, block size, MLA/sparse role.
2. The engine resolves one layout all workers/backends can consume; explicit configuration wins, else the layout most workers rank first.
3. The allocator creates pages and returns block ids; the block table is filled per request.
4. Each forward computes `slot_mapping` for new tokens; attention receives block table, sequence lengths, and query start locations.
5. The KV write kernel scatters K/V at `slot = block_id * page_size + offset`.
6. Decode reads pages through the block table; prefix caching and KV transfer operate on whole pages.

## 5. Data Structures / Tensor Layout

- **vLLM permutations.** `KVCacheLayout` defines `LBHNC`, `LBNHC`, `LHBNC`, `BLHNC`, `BLNHC`, `BHLNC` as stride permutations of `[L,B,H,N,C]`, with `is_block_compact`, `is_block_contiguous`, `is_layer_compact`, `stride_order` `vllm/v1/kv_cache_layout.py:15-58`.
- **vLLM `AttentionSpec`.** `num_kv_heads`, `head_size`, `head_size_v`, `kv_quant_mode`, `page_size_padded`, `num_head_slots`, `state_content_bytes`, `kv_head_major_slots`, `tokens_per_state` (multiple tokens per state), `cache_role`, `topk_buffer_width`, `is_index_group_leader` `vllm/v1/kv_cache_interface.py:457-515`.
- **vLLM `BlockTables`.** Per group `[max_num_reqs, max_num_blocks]` int32 tables and a `[num_groups, num_batched_tokens]` int64 slot-mapping buffer; rows are 128-byte aligned for DSV4's 64-byte CuTe requirement `vllm/v1/worker/gpu/block_table.py:18-110`.
- **vLLM `CommonAttentionMetadata`.** `query_start_loc`, `seq_lens`, `block_table_tensor`, `slot_mapping`, `causal`, encoder lengths, `dcp_local_seq_lens`, `positions`, `rswa_prefix_lens`, optional token-to-request indices `vllm/v1/attention/backend.py:410-470`.
- **SGLang MHA pools.** NHD: K `[size+page, H, D]`, V `[size+page, H, D_v]`; HND: K `[num_pages, H, page, D]`, V `[num_pages, H, page, D_v]`; vectorized-5D: K `[blocks, H, D/X, page, X]`, V `[blocks, H, page/X, D_v, X]` `python/sglang/srt/mem_cache/memory_pool.py:2508-2543,2834-2881`.
- **SGLang fused K/V.** Same shapes + non-HIP + no torch.compile → K and V are block-aligned halves of one allocation so a single-base kernel reaches V by block offset `python/sglang/srt/mem_cache/memory_pool.py:2882-2925`.
- **SGLang MLA/DSA pools.** MLA: one `[rows, 1, kv_lora_rank + qk_rope_head_dim]` buffer per layer `python/sglang/srt/mem_cache/memory_pool.py:5076-5123,5186-5200`. DSA adds an index-K cache: fp8 costs `index_head_dim + index_head_dim/128*4` bytes/token, fp4 costs `index_head_dim/2 + index_head_dim/32` `python/sglang/srt/mem_cache/memory_pool.py:5685-5706`.
- **SGLang request table.** `ReqToTokenPool` holds `req_to_token [size+1, row_width]` int32; row 0 is padding for graph-padded batches `python/sglang/srt/mem_cache/memory_pool.py:467-519`.
- **SGLang forward metadata.** `req_pool_indices`, `seq_lens`, `out_cache_loc`, `seq_lens_cpu`, `out_cache_loc_virtual`, `out_cache_loc_is_physical`, `out_cache_loc_dsv4` `python/sglang/srt/model_executor/forward_batch_info.py:458-502`.
- **Quantized scales.** MHA FP4 stores packed `[rows, H, D/2]` + scales `[rows, H·D/16]`; MLA FP4 stores `[rows,1,D/2]` + `[rows,D/16]` `python/sglang/srt/mem_cache/memory_pool.py:3823-3870,5526-5560`.

## 6. Cost Model

- **Bytes per page:** `N · H · C` (block-compact); padding to `page_size_padded` or kernel block size adds capacity without useful KV.
- **Gather:** NHD reads a token's heads contiguously; HND reads one head across tokens; the winner depends on whether the kernel tiles over tokens or heads.
- **Write:** slot scatter writes `num_tokens · C` bytes; fused K/V halves base pointers/allocations but forbids independent resize.
- **Transfer:** connectors move whole pages; larger pages reduce descriptors but add tail waste.
- **Helps:** HND for per-head page tables/trtllm-style kernels; NHD for generic Triton/vLLM kernels; block-compact for hybrid pools.
- **Does not:** HND with page size 1 degenerates to NHD plus index arithmetic; non-block-compact cannot alias mixed HNC shapes.

## 7. When It Helps / When It Does Not

- Page size 1 (SGLang default): simplest token addressing; no page-level gather efficiency.
- Page 16-128: fewer block-table entries, better transfer granularity; required by FlashMLA (64) and TensorRT-LLM.
- HND: beneficial for per-head sparse page tables (trtllm_mha) or head-major walks; requires `(size + page_size) % page_size == 0`.
- Fused K/V: for single-base paged kernels; disabled on HIP (Mooncake PD decode reads garbage when V aliases K) and under torch.compile (AOTAutograd clones the whole allocation).
- Hybrid pools: need block-compact layout or equal HNC shapes.

## 8. vLLM Implementation
- **One logical shape, many permutations.** The layout enum is a permutation table; each member exposes stride order and block compactness `vllm/v1/kv_cache_layout.py:15-58`. Standardization is [8bdc70e](https://github.com/vllm-project/vllm/commit/8bdc70ec7b379279ec0152343239c2d50aced687); AMD's blocks-first layout [5b115bb](https://github.com/vllm-project/vllm/commit/5b115bb8a33d72820075450ecefcd292607bfe57).
- **Layout resolves once in the engine core.** Workers report supported layouts, most preferred first; the candidate set is the intersection, the most-first layout wins, and mixed HNC shapes narrow to block-compact layouts. `VLLM_KV_CACHE_LAYOUT` must be a candidate; `NHD`/`HND` alias `LBNHC`/`LBHNC` `vllm/v1/attention/backends/utils.py:312-380`, `vllm/v1/engine/core.py:320-340`.
- **Backends declare preferences.** FlashInfer on SM100 returns `(LBHNC, BLHNC)` for TRTLLM-Gen's head-major block interiors; otherwise its NHD/HND set, rejecting `LHBNC` `vllm/v1/attention/backends/flashinfer.py:865-876`.
- **Specs carry packing and role.** `tokens_per_state > 1` compresses tokens into one state (DSV4 sparse MLA); `num_head_slots`/`kv_head_major_slots` allow per-head packing; `cache_role`/`is_index_group_leader` describe index groups `vllm/v1/kv_cache_interface.py:457-515`.
- **Block tables are per group and staged.** `BlockTables` keeps CPU-staged and GPU input tables, per-group slot mappings, optional sliding-window reach and DCP sharding `vllm/v1/worker/gpu/block_table.py:34-110`; allocation policy moved out of `KVCacheSpec` in [43c1db8](https://github.com/vllm-project/vllm/commit/43c1db8c9f30526fe0342c700e99d2c2648d92e4).
- **Block size defaults to 64.** `CacheConfig` records `user_specified_block_size` so the selector knows it was constrained; backends expose `get_supported_kernel_block_sizes` `vllm/config/cache.py:185-193`, `vllm/v1/attention/backend.py:73-87`.
- **KV quantization is a typed enum.** `KVQuantMode` covers per-tensor fp8, per-token-head int8/fp8/int4, NVFP4, TurboQuant, UltraQuant, Octave, and custom layouts; kernels dispatch on the enum `vllm/v1/kv_cache_interface.py:41-80`.
- **Minority layouts remain supported.** MiniMax-M3 allows `BLHNC` with NVFP4 [539366a](https://github.com/vllm-project/vllm/commit/539366a773793e8219fb5d5699d0778e75f271a7).

## 9. SGLang Implementation
- **The pool class is the layout.** `MHATokenToKVPool` chooses `nhd`, `hnd`, or `vectorized_5d` from the resolved layout or `SGLANG_USE_HND_KVCACHE`; HND and vectorized-5D are mutually exclusive and HND wins `python/sglang/srt/mem_cache/memory_pool.py:2508-2543`.
- **HND folds `(page, head)` into one paged index** and requires `(size + page_size) % page_size == 0`; it stores `num_pages` rows and feeds per-head sparse page tables `python/sglang/srt/mem_cache/memory_pool.py:2526-2533,2834-2845`; HND in writers/HiCache landed in [e2eb414](https://github.com/sgl-project/sglang/commit/e2eb414ab83a2dc5ced3fd41ba26a24c6e5161b7).
- **vectorized-5D is AITER-only.** K/V have different 5-D shapes with inner vector `X = 16/dtype_bytes`; non-AITER kernels ignore it `python/sglang/srt/mem_cache/memory_pool.py:2508-2513,2855-2881`.
- **K/V fusion is conditional.** Same shape + non-HIP + no torch.compile → one `[2, rows, ...]` allocation with K/V views; else separate buffers `python/sglang/srt/mem_cache/memory_pool.py:2882-2925`.
- **MLA has one buffer and one head.** `MLATokenToKVPool` stores `kv_cache_dim` (latent plus RoPE, or an fp8 DSA override) per token with one head `python/sglang/srt/mem_cache/memory_pool.py:5076-5123,5186-5200`; Triton MLA began in [e1eae1f](https://github.com/sgl-project/sglang/commit/e1eae1fd15ed8e125ddcd18d0193ae8529c0c309).
- **DSA adds explicit index-K accounting.** `index_bytes_per_token_for` returns packed fp8/fp4 size so capacity planning includes the indexer `python/sglang/srt/mem_cache/memory_pool.py:5685-5706`; NVFP4 sparse MLA landed in [0ffd0a3](https://github.com/sgl-project/sglang/commit/0ffd0a3995e537c2ec6f450cbb7d4b4db44550aa).
- **The request table is a dense int32 matrix.** `[size+1, row_width]`, row 0 reserved for graph padding, `row_width` sized for context plus speculative over-read `python/sglang/srt/mem_cache/memory_pool.py:467-519`.
- **Forward metadata separates logical and physical ids.** `out_cache_loc` holds write slots, `out_cache_loc_virtual` allocator ids, `out_cache_loc_is_physical` records the space, `out_cache_loc_dsv4` carries the DSV4 write descriptor `python/sglang/srt/model_executor/forward_batch_info.py:466-502`.
- **Quantized pools keep token-major scales.** MHA FP4 packed data + `[rows, H·D/16]`; MLA FP4 `[rows, D/16]` `python/sglang/srt/mem_cache/memory_pool.py:3823-3870,5526-5560`.
- **Page-major envelope is retired.** `PageMajorMHATokenToKVPool` documents that the strided 4-D builder and write kernel are gone and startup rejects the static arm; the class remains as a seat for a per-layer-view reimplementation `python/sglang/srt/mem_cache/memory_pool.py:3977-4005`.

## 10. Comparison

vLLM models layout as a permutation of one logical `[L,B,H,N,C]` tensor and resolves one layout across all backends, so connectors and kernels share a descriptor; SGLang chooses a pool class whose buffers encode the layout, including an AITER-specific 5D shuffle with no vLLM analogue. vLLM keeps `AttentionSpec` as the single source of packing/role metadata; SGLang encodes it in pool subclasses and forward-batch fields. Both use a per-request block/row table and per-token slot mapping, but vLLM stages tables per KV group with per-group block sizes, while SGLang uses one page size and one `req_to_token` width per pool.

## 11. Configuration / Compatibility

- vLLM: `--block-size` (default 64; user-specified can preclude a backend), `--kv-cache-dtype`, `VLLM_KV_CACHE_LAYOUT` (must be supported; `NHD`/`HND` aliases), per-group `backend_per_kind`.
- SGLang: `--page-size` (default 1; MUSA and vectorized-5D AITER default 64), `SGLANG_USE_HND_KVCACHE`, `SGLANG_AITER_KV_CACHE_LAYOUT`, `SGLANG_NATIVE_MOVE_KV_CACHE`.
- Backend page constraints: FlashMLA 64; trtllm_mla 32/64; cutedsl_mla 32/64; trtllm_mha 16/32/64/128; hpc_ops 64 `python/sglang/srt/arg_groups/overrides.py:1431-1489`.
- Hybrid pools require block-compact layouts or equal HNC shapes; otherwise layout resolution fails.

## 12. Failure Modes / Diagnostics

| Symptom | Likely cause | Cheapest check |
|---|---|---|
| Correct prefill, garbage decode | Kernel built for a different NHD/HND order | Compare `kv_cache_layout` with the kernel's page view |
| Wrong only for GQA head counts | K/V fusion or head stride mismatch | Disable fusion/HND and rerun the batch |
| Page-size assertion at startup | Pool page size violates backend constraint | Print resolved page size and backend table |
| Connector transfers 2× bytes | Connector reads K and V as one fused block | Check `get_contiguous_buf_infos` / layout descriptor |
| Graph-padded batch corrupts request 0 | Request table lacks a padding row | Check row 0 and graph padding indices |
| torch.compile clones KV every step | Fused mutation functionalized by AOTAutograd | Separate K/V under compile |
| HND divisibility assert | `(size + page_size) % page_size != 0` | Round slot count up to a page |

## 13. Performance Evidence

No measured numbers were captured. Layout effects (HND vs NHD, fused vs separate K/V, page size) are kernel- and shape-specific and remain `待验证` until measured with `gpu/dtype/shape/metric/value/source`.

## 14. Related Mechanisms

- requires: `mechanisms/kv-cache-state/paged-kv-allocation.md`
- requires: `mechanisms/kv-cache-state/kv-layout-addressing.md`
- implements: `mechanisms/attention/attention-kernels.md`
- constrains: `mechanisms/attention/attention-backend-dispatch.md`
- extends: `mechanisms/kv-cache-state/hybrid-state.md`
- extends: `mechanisms/kv-cache-state/kv-quantization.md`
- uses: `mechanisms/kv-cache-state/kv-transfer-connector.md`
- failure_mode: `mechanisms/graph-compile/cuda-graph.md`

## 15. Sources

- vLLM: `vllm/v1/kv_cache_layout.py`, `vllm/v1/kv_cache_interface.py`, `vllm/v1/worker/gpu/block_table.py`, `vllm/v1/attention/backend.py`, `vllm/v1/attention/backends/utils.py`, `vllm/v1/engine/core.py`, `vllm/v1/attention/backends/flashinfer.py`, `vllm/config/cache.py`.
- SGLang: `python/sglang/srt/mem_cache/memory_pool.py`, `python/sglang/srt/model_executor/forward_batch_info.py`, `python/sglang/srt/arg_groups/overrides.py`.
