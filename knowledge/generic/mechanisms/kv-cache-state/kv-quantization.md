---
id: mechanism.kv-cache-state.quantization
type: mechanism
domain: kv-cache-state
family: kv-quantization
title: KV Quantization
aliases: [FP8 KV, NVFP4 KV, per-token-head scales, KV compression]
frameworks: [vllm, sglang]
phases: [prefill, decode, cross-phase]
bottlenecks: [hbm-capacity, hbm-bandwidth, compute]
scope: [operator, layer, gpu]
model_patterns: [dense, gqa, mla, sparse, hybrid]
priority: P0
verified_at: '2026-12-03'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: KV bytes grow linearly with context and batch and can exceed the weight footprint at long context.
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# KV Quantization

## 1. Problem

KV bytes grow linearly with context and batch and can exceed the weight
footprint at long context. Storing K/V in BF16 costs 2 bytes per element; FP8
halves it and FP4 quarters it, directly raising the number of resident tokens
and lowering the bytes each decode step reads. The operator sees concurrency
limited by HBM and decode bandwidth limited by KV reads. The price is numerical
error: a bad scale or an unsupported backend turns a memory win into an
accuracy regression or a silent fallback.

## 2. First Principles

- Bytes/token: BF16 2 B/element, FP8 1 B, FP4 0.5 B (two packed per byte), plus
  scale bytes.
- Error depends on scale granularity: per-tensor < per-head < per-token <
  per-token-head < block-wise (16/32 elements, progressively finer and costlier).
- The kernel either dequantizes before the dot product (workspace/bandwidth) or
  consumes packed FP4 natively with block scales; native avoids dequant but
  constrains backend/layout.
- Error compounds with context: every attended token shifts the logits a bit.
- Structural compression (MLA latent, cross-layer/head sharing, token pruning)
  cuts element count rather than width; the two compose.

## 3. Mechanism

K and V are written through a quantize-on-write path: compute a scale (static
from the checkpoint or dynamic per token/head/block), divide, cast, store the
scale beside the data. On read the kernel dequantizes into a workspace or feeds
packed data plus scales to a native FP4/FP8 kernel. The page layout keeps packed
data and scales page-contiguous for transfer. A skip list can keep selected
layers in higher precision.

## 4. Algorithm / Dataflow

1. Resolve dtype (model default, user flag, checkpoint algorithm) and validate
   backend support.
2. Allocate the pool in the storage dtype with scale buffers and any dequant
   workspace.
3. Write: for each new token, compute or load scales, quantize K/V, store data
   and scales at the slot.
4. Read: the backend either dequantizes a page/tile into a workspace, or binds
   the packed buffer plus scales to a native kernel.
5. Transfer/offload: move data and scales as separate contiguous objects; the
   storage key includes the logical KV dtype.
6. Fallback: if the backend cannot read the format, the engine either rejects
   startup or overrides the draft/skip layer to compute dtype.

## 5. Data Structures / Tensor Layout

- vLLM `KVQuantMode`: `NONE`, `FP8_PER_TENSOR`, `INT8_PER_TOKEN_HEAD`,
  `FP8_PER_TOKEN_HEAD`, `INT4_PER_TOKEN_HEAD`, `NVFP4`, TurboQuant variants,
  `NVFP4_DS_MLA`, `ULTRAQUANT_4BIT`, Octave variants, `CUSTOM`.
  `vllm/v1/kv_cache_interface.py:41-110`.
- vLLM mode predicates (`is_per_token_head`, `is_nvfp4`, `is_turboquant`) let
  kernels dispatch without string matching; `get_kv_quant_mode` maps the CLI
  string to the enum. `vllm/v1/kv_cache_interface.py:111-150`.
- vLLM `AttentionSpec` carries `kv_quant_mode`, `state_content_bytes` and
  `page_size_padded`; `MLAAttentionSpec` uses `cache_dtype_str` and optional
  alignment padding. `vllm/v1/kv_cache_interface.py:457-550`.
- vLLM scales: `BaseKVCacheMethod` adds `q_scale`, `k_scale`, `v_scale`,
  `prob_scale`; per-token-head modes set scales to 1.0 and compute them in the
  kernel at write time. `vllm/model_executor/layers/quantization/kv_cache.py:42-120`.
- SGLang dtype resolution: `configure_kv_cache_dtype` maps `auto`, `fp8_e5m2`,
  `fp8_e4m3`, `mxfp8`, `bf16`, `int8`, `nvfp4`/`fp4_mx_block16` and
  plugin-registered storage dtypes to a torch dtype plus a label.
  `python/sglang/srt/mem_cache/kv_cache_dtype.py:45-150`.
- SGLang FP4 pool: K and V are `uint8[m, n, k//2]` with scale
  `uint8[m, (n*k)//16]` per layer; `m = size + page_size`.
  `python/sglang/srt/mem_cache/memory_pool.py:3823-3900`.
- SGLang quant method interface: `KVCacheQuantMethodBase` owns
  `quantize_and_store`, `dequantize`, `create_buffers` and attention access
  rules; `NVFP4KVCacheMethod` uses a global FP32 scale plus per-16-element FP8
  E4M3 scales; `FP4MXBlock16KVCacheMethod` uses per-16-element exponent-only
  scales. `python/sglang/srt/layers/quantization/fp4_kv_cache_quant_method.py:110-180`,
  `python/sglang/srt/layers/quantization/fp4_kv_cache_quant_method.py:443-520`,
  `python/sglang/srt/layers/quantization/fp4_kv_cache_quant_method.py:771-850`.
- SGLang block quantizer: `FP4MXBlock16KVQuantizeUtil.batched_quantize` packs
  two E2M1 values per byte and emits one uint8 scale per 16 elements.
  `python/sglang/srt/layers/quantization/kvfp4_tensor.py:48-140`.
- SGLang NVFP4 util uses a second-level global scale and a different unpack
  path. `python/sglang/srt/layers/quantization/kvfp4_tensor.py:142-260`.

## 6. Cost Model

- Memory: `tokens * elements * bytes + scales`; FP8 halves data, FP4 quarters
  it and adds ~1/16 or 1/32 scale bytes.
- Bandwidth: decode reads KV every step, so halving bytes can nearly halve the
  KV read term when decode is KV-bandwidth-bound.
- Compute: dequant adds ALU and often a workspace copy; native FP4 avoids the
  copy but is backend-specific.
- Accuracy: coarser scales and longer context increase error; per-token-head
  and block scales reduce it at the cost of scale storage and write work.
- Transfer: data plus scales both move; interleaved costs one descriptor, split
  costs two.

## 7. When It Helps / When It Does Not

Helps for long-context or high-concurrency workloads when the backend has a
native or efficient dequant path (FP8 on most CUDA/ROCm, NVFP4 on SM100/SM120,
MXFP8 on SM90/SM120 with a BF16 copy). It does not help when the backend falls
back to a slow dequant kernel, accuracy is already marginal, or a draft cannot
read the target format and needs its own compute-dtype KV. Skip layers and
calibrated scales are the usual mitigations.

## 8. vLLM Implementation

- FP8-E5M2 KV cache uses per-tensor scales, with backend support gated by the
  attention kernel.
  [9090bf02e7](https://github.com/vllm-project/vllm/commit/9090bf02e74334a8020b454814e0d00fa780fd79)
  `vllm/config/cache.py:44-69`
- FP8 KV scaling factors can be loaded from the checkpoint instead of
  defaulting to 1.0, which is what makes calibrated FP8 accurate.
  [a3a73ab069](https://github.com/vllm-project/vllm/commit/a3a73ab0696b6692f3eecf80271a01fa97bd001d)
  `vllm/model_executor/layers/quantization/kv_cache.py:74-130`
- Per-token-head INT8/FP8 quantization introduced dynamic scales computed at
  cache-write time and the `*_per_token_head` dispatch.
  [2ce3d0ce36](https://github.com/vllm-project/vllm/commit/2ce3d0ce360bf1e31e7ea3b2b0971a37bf5707c6)
  `vllm/v1/kv_cache_interface.py:41-150`
- NVFP4 KV cache support added packed FP4 data with FP8 block scales and the
  SM100/SM120 native path.
  [947138b6c2](https://github.com/vllm-project/vllm/commit/947138b6c22f9a4751b63b9aa75a2bc4b42835e9)
  `vllm/v1/kv_cache_interface.py:57-110`
- `kv_cache_dtype_skip_layers` keeps selected layers (index or attention type)
  unquantized; their page size is padded to the quantized primary's page.
  `vllm/config/cache.py:296-306`.
- `get_kv_quant_mode` is the single mapping from CLI string to dispatch enum;
  unknown strings fall back to `NONE` only after the registered handler check.
  `vllm/v1/kv_cache_interface.py:111-140`.

## 9. SGLang Implementation

- FP8 E5M2 KV cache is supported with FlashInfer; E4M3 is the common CUDA
  path.
  [2c615d120f](https://github.com/sgl-project/sglang/commit/2c615d120fa5da4ff6b88f59ca7656b8d595ccd0),
  [0bb0f76311](https://github.com/sgl-project/sglang/commit/0bb0f7631114b8a4b614ec8f197327ea7fce645d)
  `python/sglang/srt/mem_cache/kv_cache_dtype.py:45-100`
- KV dtype configuration was extracted into `mem_cache/kv_cache_dtype.py`, so
  pools, backends and speculative drafts resolve one label and dtype.
  [45dfa318fb](https://github.com/sgl-project/sglang/commit/45dfa318fb170c8f33559c7b4357cd042021430a)
  `python/sglang/srt/mem_cache/kv_cache_dtype.py:45-150`
- The MSA-v1 sparse backend added an NVFP4 KV pool with native packed reads.
  [4991bd33ae](https://github.com/sgl-project/sglang/commit/4991bd33ae1c9d7468394eaf966d7db88f352b7b)
  `python/sglang/srt/mem_cache/memory_pool.py:3823-3900`
- MXFP8 KV is served on SM90/SM120 by keeping a BF16 copy for prefill and
  dequantizing inline for decode; the pool stores e4m3 data plus scales.
  [7dda67aeda](https://github.com/sgl-project/sglang/commit/7dda67aeda4a9fec8a7996751ab3932f3e364319)
  `python/sglang/srt/mem_cache/kv_cache_dtype.py:39-44`
- `MHATokenToKVPool._create_quantized_buffers` delegates buffer shapes to the
  quant method; `_set_quantized_kv_buffer` calls `quantize_and_store` with the
  per-layer scale buffers and any native FP4 scale buffers.
  `python/sglang/srt/mem_cache/memory_pool.py:2701-2750`,
  `python/sglang/srt/mem_cache/memory_pool.py:3356-3395`.
- A draft that cannot read the target's packed format (for example a DFLASH
  fa4 draft with FP8 KV) is overridden to compute dtype with a logged reason.
  `python/sglang/srt/mem_cache/kv_cache_dtype.py:100-150`.
- NVFP4 decode requires `trtllm_mha`; prefill uses a dequant workspace
  (`fp8_e4m3`) or native NVFP4 on SM100. `python/sglang/srt/arg_groups/kv_cache_hook.py:20-90`.
- `--kv-cache-dtype` choices and constraints are documented in
  `python/sglang/srt/arg_groups/fields/model.py:234-253`.

## 10. Comparison

vLLM models quantization as a `KVQuantMode` enum on the attention spec, with a
registered handler per dtype and per-token-head/NVFP4 predicates; scales live on
the attention layer or in the kernel. SGLang models it as a per-pool strategy:
the resolver picks a torch dtype/label, the pool allocates data/scale/workspace
buffers, and the quant method implements quantize/dequantize plus access rules.
vLLM has more exotic modes (TurboQuant, Octave, UltraQuant, NVFP4 DS-MLA);
SGLang has a focused set plus plugin dtypes. Both key storage by logical dtype.

## 11. Configuration / Compatibility

- vLLM: `--kv-cache-dtype` (`fp8`, `fp8_e4m3`, `fp8_e5m2`, `fp8_inc`,
  `fp8_ds_mla`, `fp8_per_token_head`, `int8_per_token_head`,
  `int4_per_token_head`, `nvfp4`, `nvfp4_4over6`, `nvfp4_ds_mla`, `mxfp4_mla`,
  `ultraquant_4bit`, TurboQuant and Octave variants),
  `--kv-cache-dtype-skip-layers`; `vllm/config/cache.py:44-69`.
- SGLang: `--kv-cache-dtype` (`auto`, `bf16`, `fp8_e5m2`, `fp8_e4m3`,
  `mxfp8`, `nvfp4`, `fp4_mx_block16`, `int8` for DSA on Ascend A2, plus
  registered dtypes), `--quantization-param-path` (KV scaling factors),
  `--prefill-kv-cache-dequant-dtype`; `python/sglang/srt/arg_groups/fields/model.py:234-253`,
  `python/sglang/srt/arg_groups/kv_cache_hook.py:20-90`.
- Backend gating: NVFP4 requires SM100/SM120 and `trtllm_mha` decode; MXFP8 is
  native on SM100+, uses a BF16 copy on SM90 (Inkling 2 only) and SM120; INT8
  is a packed DSA record on Ascend A2. A mismatch fails at startup or overrides
  the draft to compute dtype.
  `python/sglang/srt/mem_cache/kv_cache_dtype.py:39-44`
  `python/sglang/srt/arg_groups/kv_cache_hook.py:105-129`
- FP8 without calibrated scales defaults to 1.0 and can lose accuracy; load a
  scaling-factor file or use per-token-head dynamic scales.

## 12. Failure Modes / Diagnostics

- Perplexity/accuracy drops after enabling FP8 -> missing calibration scales or
  a backend that dequantizes incorrectly; compare a short logprob eval with
  and without the flag.
- No memory saving despite the flag -> the pool fell back to compute dtype;
  check the resolved label and the startup warning.
- Transfer/offload hit returns wrong bytes -> storage key lacks the logical
  dtype; inspect the key builder.
- FP4 decode slow -> the backend uses the dequant workspace instead of the
  native path; check the prefill/decode backend pair.

## 13. Performance Evidence

Commit subjects advertise memory savings ("790MB per rank",
[bc11b62ca8](https://github.com/vllm-project/vllm/commit/bc11b62ca8203aff20440a84c601864531a8df75);
"2.3%~5.5% E2E Throughput",
[fba31f31a9](https://github.com/vllm-project/vllm/commit/fba31f31a9d14a8fbe52e4246ba5b3fcd1a9ba63))
without gpu/dtype/shape/metric/value: 提交口径, accuracy/throughput 待验证.

## 14. Related Mechanisms

- requires: `mechanism.kv-cache-state.layout` (packed page and scale layout),
  `mechanism.kv-cache-state.paged-kv` (page sizing).
- measured_by: `mechanism.quantization.numerical`.
- interacts with: `mechanism.kv-cache-state.transfer`,
  `mechanism.kv-cache-state.offload` (data + scales).
## 15. Sources

- Pinned code: `vllm/v1/kv_cache_interface.py`,
  `vllm/model_executor/layers/quantization/kv_cache.py`,
  `vllm/config/cache.py`;
  `python/sglang/srt/mem_cache/kv_cache_dtype.py`,
  `python/sglang/srt/layers/quantization/fp4_kv_cache_quant_method.py`,
  `python/sglang/srt/layers/quantization/kvfp4_tensor.py`.
- Tests: `tests/config/test_kv_cache_dtype.py`,
  `tests/quantization/test_per_token_kv_cache.py` (vLLM);
  `test/registered/mem_cache/` (SGLang).
- Docs: vLLM `docs/features/quantization/llm_compressor/fp8.md`; SGLang
  `docs/docs/advanced_features/quantized_kv_cache.mdx`.
