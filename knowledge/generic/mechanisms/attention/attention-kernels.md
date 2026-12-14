---
id: mechanism.attention.kernels
type: mechanism
domain: attention
family: attention-kernel
title: Attention Kernel Families
aliases: [prefill kernel, decode kernel, FlashAttention kernel, FlashMLA kernel, split-KV kernel, sparse attention kernel]
frameworks: [vllm, sglang]
phases: [prefill, decode]
bottlenecks: [compute, hbm-bandwidth, kernel-launch]
scope: [operator]
model_patterns: [dense, gqa, mqa, mla, sparse, linear, hybrid]
priority: P1
verified_at: '2026-12-03'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: Backend dispatch chooses a kernel family; this page is what those families are.
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# Attention Kernel Families

## 1. Problem

Backend dispatch chooses a kernel family; this page is what those families are. Operators hit the consequence when a kernel supports the head dim but not the page size, when a decode kernel exists only for one token per request and breaks under speculative verification, when a prefix-cache kernel assumes page size 1, or when a sparse kernel exists only for one SM generation. The same mathematical attention has different kernels per phase, cache layout, KV dtype, and architecture; selecting a family by name is not enough.

## 2. First Principles

A kernel family is defined by four decisions: **phase** (prefill reads a long query and growing KV, decode reads one or `1+k` rows and the whole KV), **addressing** (paged block table, contiguous varlen `cu_seqlens`, or fixed graph buffer), **parallel split** (query tiles, heads, KV chunks, sequences), and **data type** (input dtype, KV dtype, per-tensor/per-token-head/block scales).

The launch geometry must match the phase: a prefill kernel with `Bq=128` wastes work on a one-row decode; a decode kernel with one split leaves SMs idle at long context. A kernel returning only `O` cannot participate in prefix/suffix merging or context parallelism; one emitting `(O, LSE)` can.

## 3. Mechanism

Production families: (1) dense prefill/extend — FlashAttention varlen, Triton unified attention, FlashInfer prefill, TensorRT-LLM MHA, vendor kernels; (2) dense decode — FlashAttention `with_kvcache`, Triton two-stage split-KV, FlashInfer paged decode, FlashMLA, CUTLASS MLA, AITER; (3) paged/prefix — kernels reading existing pages and writing new K/V through a slot mapping; (4) sparse/indexer — indexer top-k, gather attention, index-K quant/dequant; (5) merge/reduction — LSE-weighted partial combination; (6) recurrent/linear — causal conv, chunked SSM scan, selective state update, state scatter/tracking.

## 4. Algorithm / Dataflow

**Prefill:** load Q tile, loop over KV blocks (paged gather or contiguous), online softmax, write O (and optionally LSE). Extend treats cached prefix as KV and new tokens as Q and KV.

**Decode:** load Q row(s), split KV into `S` chunks, stage 1 writes partial `O`/LSE, stage 2 reduces per (token, head); vendor kernels fuse stages or use tensor cores.

**Paged write:** a separate kernel scatters new K/V into slots from the block table; fused variants apply RoPE, quantization, or cache scaling.

**Sparse:** indexer logits → top-k indices → gather selected rows/pages → dense attention over the gathered set → scatter back; some backends fuse top-k into the indexer.

**Recurrent:** conv1d over the new chunk → chunked SSM/delta-rule scan → write final state; decode performs one selective state update in place.

## 5. Data Structures / Tensor Layout

- Q/K/V: `[tokens, heads, dim]` (varlen) or `[batch, heads, seq, dim]` (dense); GQA shares one KV head across `G` query heads.
- KV cache: paged `[blocks, heads, page, dim]` or `[pages, heads, dim]`; see `attention-data-layout`.
- Split partials: `O_partial [S, tokens, heads, dim]`, `LSE [S, heads, tokens]`.
- Sparse: `topk_indices [tokens, top_k]` int32 plus page-table transforms.
- Recurrent: conv state `[batch, conv_dim, d_conv]`, SSM state `[batch, heads, head_dim, state_dim]`, prefill checkpoints.
- Quantized: packed data + scales; layouts differ per kernel (per-tensor, per-token-head, NVFP4, TurboQuant codes).

## 6. Cost Model

- **Prefill:** `O(L² d)` compute; tiling keeps `Bq × Bk` scores in SRAM; efficient when `L` amortizes the prologue.
- **Decode:** `O(L d)` bytes; split-KV adds `S × O(tokens·heads·d)` partial writes and a second launch; optimum `S` grows with `L`, shrinks with batch × heads.
- **Paged write:** `num_tokens × (2·n_kv·d)` bytes; fused RoPE+quantize+store saves a pass.
- **Sparse:** indexer `O(L d_idx)` + top-k `O(L log k)` + gather `O(k d)`; wins only when `k d ≪ L d` and the indexer is cheap.
- **Recurrent:** `O(chunk · state)` per layer, independent of `L`; checkpoints add state writes every `N` tokens.

## 7. When It Helps / When It Does Not

- FA3/FA4: Hopper/Blackwell dense prefill/decode including GQA and sliding window; FA4 adds paged dense prefill and split-KV combine.
- FlashInfer: paged prefill/decode with a fixed page layout; TRTLLM-Gen kernels on SM100 for supported head dims. It is the SM100 MLA default in both vLLM (FlashInfer MLA first) and SGLang (`vllm/platforms/cuda.py:94-131`, `python/sglang/srt/arg_groups/model_override_base.py:461-477`).
- FlashMLA/CUTLASS MLA: MLA decode when latent layout and page size match (FlashMLA page 64); not for non-MLA. On SM90 vLLM orders FlashAttention MLA before FlashMLA, and on SM100 both sit behind FlashInfer MLA (`vllm/platforms/cuda.py:120-153`).
- Triton split-KV: portable fallback and long-context decode; loses at short context.
- TensorRT-LLM MHA/MLA: MHA runs FMHA v2 + XQA on SM90/SM120 and TRTLLM-GEN on SM100; MLA runs the Blackwell TRTLLM-GEN path (SM100/SM12x). Page and head dims are constrained (`python/sglang/srt/layers/attention/trtllm_mha_backend.py:1-12`; `python/sglang/srt/arg_groups/overrides.py:1493-1502`).
- AITER: AMD with limited head counts/page sizes, else Triton.
- Sparse kernels: DSA/NSA/MSA only; recurrent kernels: linear/hybrid only.

## 8. vLLM Implementation
- **The FlashAttention backend uses varlen prefill.** It calls
  `flash_attn_varlen_func` for prefill/extend and cross-attention, including DCP
  and encoder paths `vllm/v1/attention/backends/flash_attn.py:1583,1673,1705,1781`;
  on SM90 it is the first priority, while SM100 orders FlashInfer ahead of it
  and uses it first for non-causal attention `vllm/platforms/cuda.py:154-176`.
- **FA4 compiles per-shape kernels.** `CompileKey` carries dtype, GQA ratio, head dim, page size, window, softcap, single-batch, split count, and sequence capacity; `compile()` builds the FA4 kernel and SplitKV combine `vllm/v1/attention/backends/flash_attn.py:100-180,274-376`.
- **A portable unified Triton prefill/decode kernel exists.** `unified_attention` dispatches on query length and KV dtype; a segmented variant handles long sequences `vllm/v1/attention/ops/triton_unified_attention.py:990`, `vllm/v1/attention/ops/segmented_attention.py`.
- **Triton decode is two-stage split-KV.** Stage 1 has normal and grouped-head variants; stage 2 reduces splits; `decode_attention_fwd` selects the launch `vllm/v1/attention/ops/triton_decode_attention.py:81-226,298-514,691-760,910`.
- **FlashMLA provides dense and sparse MLA.** The op wrapper imports `flash_mla_with_kvcache`, `get_mla_metadata`, and `flash_mla_sparse_fwd`, guarded by head dim and capability `vllm/v1/attention/ops/flashmla.py:33-123`; `FlashMLABackend` and `CutlassMLABackend` bind them `vllm/v1/attention/backends/mla/flashmla.py:46`, `.../cutlass_mla.py:38`. Flash MLA for V1 landed in [2e94b9c](https://github.com/vllm-project/vllm/commit/2e94b9cfbb411f04d8232cc0246a72e369a04173).
- **Sparse MLA has a shared impl and model backends.** `SparseMLACommonImpl` handles top-k buffers and index groups `vllm/model_executor/layers/attention/sparse_mla_attention.py:922-930`; DSV4 sparse MLA classes are registered in the backend enum `vllm/v1/attention/backends/registry.py:115-140`.
- **Prefix and chunked-prefill kernels are separate from decode.** `context_attention_fwd` handles paged prefix attention; the unified chunked-prefill kernel handles cached + new tokens in one launch `vllm/v1/attention/ops/prefix_prefill.py:832-856`, `.../chunked_prefill_paged_decode.py:299-323`.
- **LSE merge is its own family.** Native CUDA and Triton implementations share one API and support fp8 output scaling `vllm/v1/attention/ops/merge_attn_states.py:71-186`, `.../triton_merge_attn_states.py`; the native merge kernel landed in [e9528f6](https://github.com/vllm-project/vllm/commit/e9528f6dc614879952aa871fae8df296adcfc559).
- **KV writes are Triton kernels.** `triton_reshape_and_cache_flash` scatters K/V into paged slots with fp8 scaling `vllm/v1/attention/ops/triton_reshape_and_cache_flash.py:32-170`.
- **Quantized decode families are separate.** TurboQuant and UltraQuant have their own decode/store kernels and graph split caps `vllm/v1/attention/ops/turboquant_soa/`, `.../flydsl_kernels/ultraquant_decode_hd256.py`.
- **Recurrent kernels are shared with Mamba/GDN.** `causal_conv1d_fn`/`causal_conv1d_update` handle continuous batching and single-step updates; `selective_state_update` and `mamba_chunk_scan_combined_varlen` handle state and chunked prefill `vllm/model_executor/layers/mamba/ops/causal_conv1d.py:513,1120`, `.../mamba_ssm.py:507`, `.../ssd_combined.py:164`.

## 9. SGLang Implementation
- **Triton extend is the generic fallback prefill kernel** (the default NVIDIA
  path is `fa3`/`trtllm_mha`/`flashinfer`). `extend_attention_fwd` accepts a
  `page_size` (default 1) and KV-cache extend; block sizes are chosen from
  `(Lq, Lv)`; a unified variant serves the Triton backend's contiguous/paged
  extend path
  `python/sglang/kernels/ops/attention/extend_attention.py:69-180,945-960,1623`.
- **Triton decode (the portable fallback) is split-KV with grouped heads.**
  `decode_attention_fwd` launches normal or grouped stage 1 and a
  softmax-reduce stage 2, with lean and gfx950-tuned paths
  `python/sglang/kernels/ops/attention/decode_attention.py:449,845,1140,1213,1272,1340,1592-2145`.
- **FlashAttention wrappers select FA3/FA4 and varlen vs KV entry.** `FlashAttentionBackend` loads FA3/FA4, uses `flash_attn_varlen_func` for extend and `flash_attn_with_kvcache` for decode, with per-layer FA overrides and block-anchored windows `python/sglang/srt/layers/attention/flashattention_backend.py:85-106,440-464,1677,2037-2258`; tree-attention optimization landed in [530db9b](https://github.com/sgl-project/sglang/commit/530db9b470556f24a9e9615cdbc5f05cfa7e5b50).
- **FlashInfer wrappers are built per batch and mode.** Prefill/decode wrappers get CUDA-graph-safe pointers, and `plan()` receives fixed split sizes when configured `python/sglang/srt/layers/attention/flashinfer_backend.py:1293-1360,1831-1965`.
- **MLA has three decode families.** FlashInfer MLA, FlashMLA, and Triton MLA each have a backend; FlashMLA requires page 64 `python/sglang/srt/layers/attention/flashinfer_mla_backend.py:224`, `.../flashmla_backend.py:47`, `python/sglang/srt/arg_groups/overrides.py:1435-1443`.
- **Sparse DSA has indexer and gather kernels.** `Indexer` computes top-k via `_get_topk_paged`/`_get_topk_ragged`; the backend gathers/dequantizes selected KV with `quantize_k_cache`/`dequantize_k_cache_paged_dsa` `python/sglang/srt/layers/attention/dsa/dsa_indexer.py:311,1473,1894`, `python/sglang/srt/layers/attention/dsa_backend.py:40-61,3216,4245`; MTP draft prefill cache filling landed in [b2ce7f8](https://github.com/sgl-project/sglang/commit/b2ce7f8811bc40fd0d67000030c22edbbe0f2a37).
- **Merge state has native and Triton variants.** `merge_state` prefers `sgl_kernel.merge_state_v2` on CUDA for supported dtype/head dims, else `merge_state_triton`; MLU has its own kernel `python/sglang/srt/layers/attention/merge_state.py:1-56`.
- **Recurrent kernels are shared with the Mamba backend.** `causal_conv1d_fn` is a dispatcher (`python/sglang/srt/layers/attention/mamba/causal_conv1d.py:43-125`); on CUDA contiguous input it calls the JIT `causal_conv1d_fwd` (`:114`), with the Triton/FlyDSL op in `python/sglang/kernels/ops/mamba/causal_conv1d_triton.py:792` as fallback, and JIT `causal_conv1d_update` at `python/sglang/srt/layers/attention/mamba/causal_conv1d.py:48,78`; state scatter/track kernels in `.../mamba_state_scatter_triton.py:56,192,229,312`; `MambaMixer2` binds them `python/sglang/srt/layers/attention/mamba/mamba.py:183`.
- **Projection/quantization fusion reduces passes.** DSA backends use `concat_and_cast_q_fp8_heads`, `mla_quantize_and_rope_for_fp8`, and `concat_cast_kv_fp8_pad` to fuse Q/KV prep with quantization `python/sglang/srt/layers/attention/dsa_backend.py:38-59`.
- **Vendor families register through the registry.** `trtllm_mha`, `trtllm_mla`, `cutedsl_mla`, `hpc_ops`, `aiter`, `ascend` each have factories `python/sglang/srt/layers/attention/attention_registry.py:79-330`.

## 10. Comparison

vLLM's kernel surface is narrower and more generic: FlashAttention varlen, FlashInfer, Triton unified prefill/decode plus split-KV, FlashMLA/CUTLASS MLA, and merge kernels, with quantized variants behind backends. SGLang keeps a larger first-party Triton surface (extend, split-KV decode with a device-side split scheduler, DSA indexer/gather, Mamba kernels) and delegates more to vendor backends (TRTLLM, CUTEDSL, AITER, Ascend). Both share the two-stage split-KV idea; vLLM exposes merge as a standalone op, SGLang exposes `merge_state` as a shared utility. vLLM's FA4 path is compile-specialized per shape; SGLang's FA path is wrapper-driven with Python control flow.

## 11. Configuration / Compatibility

- vLLM: `--attention-backend`, `--kv-cache-dtype`, `--block-size`, `AttentionConfig.flash_attn_max_num_splits_for_cuda_graph`, `tq_max_kv_splits_for_cuda_graph`, `flash_attn_version`.
- SGLang: `--attention-backend`, `--page-size`, `--triton-attention-num-kv-splits`, `--enable-deterministic-inference`, `SGLANG_FLASHINFER_*_SPLIT_TILE_SIZE`.
- Kernel constraints: page size, head dim, compute capability, dtype, KV quant mode, sinks, sliding window, attention type, and whether LSE is returned.
- CUDA graphs: kernels with dynamic grid need a fixed split count or a pre-captured graph variant; split-KV and FlashInfer plans are the usual offenders.

## 12. Failure Modes / Diagnostics

| Symptom | Likely cause | Cheapest check |
|---|---|---|
| Output zero/garbage at long context | Split count exceeds allocated partial buffer | Compare `S` with buffer shape; check graph split cap |
| Prefill works, decode crashes only with spec decode | Decode kernel assumes one query row | Check `max_query_len` / varlen decode path |
| FlashMLA startup error | Page size not 64 or head layout wrong | Print resolved page size and latent dim |
| Sparse model has dense-like latency | Indexer/gather not fused or top-k too large | Profile indexer vs main attention separately |
| Recurrent model wrong after preemption | State checkpoint/rollback missing | Check state pool and checkpoint metadata |
| FP8 KV accuracy loss only in one kernel | Scale layout mismatch | Compare `KVQuantMode` with kernel expectation |

## 13. Performance Evidence

No measured numbers were captured. Kernel-family comparisons (FA vs Triton, split vs unsplit, FlashMLA vs FlashInfer MLA) are shape- and hardware-specific and remain `待验证` until measured with `gpu/dtype/shape/metric/value/source`.

## 14. Related Mechanisms

- implements: `mechanisms/attention/attention-algorithms.md`
- selected_by: `mechanisms/attention/attention-backend-dispatch.md`
- requires: `mechanisms/attention/attention-data-layout.md`
- requires: `mechanisms/kv-cache-state/kv-quantization.md`
- extends: `mechanisms/kv-cache-state/hybrid-state.md`
- extends: `mechanisms/kernel-gpu/kernel-fusion.md`
- measured_by: `mechanisms/observability/gpu-kernel-metrics.md`

## 15. Sources

- vLLM: `vllm/v1/attention/backends/flash_attn.py`, `vllm/v1/attention/backends/mla/`, `vllm/v1/attention/ops/triton_unified_attention.py`, `.../triton_decode_attention.py`, `.../prefix_prefill.py`, `.../chunked_prefill_paged_decode.py`, `.../merge_attn_states.py`, `.../triton_reshape_and_cache_flash.py`, `vllm/model_executor/layers/mamba/ops/`.
- SGLang: `python/sglang/kernels/ops/attention/`, `python/sglang/kernels/ops/mamba/`, `python/sglang/srt/layers/attention/flashattention_backend.py`, `.../flashinfer_backend.py`, `.../dsa/`, `.../merge_state.py`.
