---
id: mechanism.quantization.compute
type: mechanism
domain: quantization
family: quantized-compute
title: Quantized Compute
aliases: [FP8 GEMM, FP4 GEMM, Block-scaled GEMM, Grouped GEMM, Quantized MoE, 量化计算]
frameworks: [vllm, sglang]
phases: [prefill, decode]
bottlenecks: [compute, hbm-bandwidth, kernel-launch]
scope: [operator, layer, gpu]
model_patterns: [dense, moe, mla]
priority: P0
verified_at: '2026-12-03'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: A quantized checkpoint is useful only if the matrix multiplication consumes the packed values and scales directly.
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# Quantized Compute

## 1. Problem

A quantized checkpoint is useful only if the matrix multiplication consumes the
packed values and scales directly. Dequantizing to BF16 before `torch.mm`
throws away the byte saving and adds a kernel; scaling after a full-precision
GEMM throws away the tensor-core format. The mechanism is the scaled GEMM: it
loads low-precision operands, applies per-tensor/token/channel/block scales in
the mainloop or epilogue, and accumulates in FP32. The operator sees a
dequantize-GEMM pair and an extra HBM pass; the remaining symptoms are low MMA
utilization at small `M`, scale-layout mismatches, and slow fallbacks.

## 2. First Principles

- FP8 MMA throughput is 2x BF16 on SM89+/SM90+ and FP4 is 4x on Blackwell;
  the GEMM becomes compute-bound only when the tile feeds the MMA pipeline.
- A scaled GEMM computes `Y = (A*s_a) @ (B*s_b)`. Scales apply (a) per K-block
  in the mainloop, (b) per output tile in the epilogue, or (c) through the
  MMA's block-scaled encoding (UE8M0/MXFP). The choice changes accuracy and
  scale layout.
- Per-tensor scales are scalars; per-token `s_a [M,1]` and per-channel
  `s_b [1,N]` broadcast in the epilogue; block scales are indexed by
  `(m_block, k_block)` and `(n_block, k_block)`, so the mainloop applies a
  different scale per K step.
- FP8/INT8 MMA accumulates in FP32; the output cast happens once. FP16
  accumulation rounds every K-block and depends on tile order.
- Grouped GEMM replaces `E` launches with one `(expert, m-tile, n-tile)` loop
  over `expert_offsets`/`problem_sizes`; its waste is per-expert tile padding.
- At decode `M` is tiny and the kernel is weight-bandwidth-bound, so the win is
  the byte reduction, not the MMA rate.

## 3. Mechanism

One kernel tiles `M/N/K`, stages quantized operands into shared memory (often
with TMA and a multi-stage pipeline), runs the MMA, applies the scale set at
the right granularity, accumulates in FP32, and writes the activation dtype.
For MoE the same kernel is indexed by expert and consumes an offsets array. The
invariant: every output element's scale product matches its
`(row, column, K-block)` path, and the kernel reads the layout the loader made.

## 4. Algorithm / Dataflow

1. Quantize (or receive) `A`; select `B` in its runtime layout.
2. Build the problem: dense `M x N x K`, or grouped `sum_e M_e x N x K` with
   `expert_offsets`/`problem_sizes` and per-expert weight pointers.
3. Mainloop: async/TMA-load `A`, `B`, and (for block scales) the scale tile for
   the current `K` block; issue MMA.
4. Accumulate FP32; apply per-tensor/token/channel scales at the end of K, or
   block scales per K step.
5. Epilogue: bias, cast, optional activation or next quantization.
6. Grouped path: advance to the next expert's tile range.

## 5. Data Structures / Tensor Layout

- vLLM `cutlass_scaled_mm` broadcasts scales with an extended numpy rule:
  `scale_a.shape * [1,128] == a.shape`, `scale_b.shape * [128,128] == b.shape`
  for block FP8; output is BF16/FP16 `vllm/_custom_ops.py:793-835`.
- vLLM `FP8ScaledMMLinearKernel.apply_weights` extracts `w, w_s, x_s,
  x_s_ub`, accepts a pre-quantized activation tuple, and calls
  `apply_scaled_mm(A, B, out_dtype, As, Bs, bias, output_shape)`
  `vllm/model_executor/kernels/linear/scaled_mm/ScaledMMLinearKernel.py:103-170`.
- vLLM kernel tables are per-platform ordered lists passed through
  `prioritize_humming`, which on SM90 moves Humming directly ahead of Marlin.
  CUDA FP8 therefore prefers FlashInfer, CUTLASS, B12X, Torch, then Humming,
  Marlin (SM90) or Marlin, Humming (earlier SM); block FP8 prefers FlashInfer
  DeepGEMM, DeepGEMM, CUTLASS, B12X, then Humming, Marlin, Triton, Torch (SM90)
  or Marlin, Humming, Triton, Torch.
  `vllm/model_executor/kernels/linear/__init__.py:454,474-549`
  `vllm/model_executor/layers/quantization/utils/humming/priority.py:11-48`.
- vLLM grouped MoE `cutlass_moe_mm` takes `out_tensors`, `a_tensors`,
  `b_tensors`, `a_scales`, `b_scales`, `expert_offsets`, `problem_sizes`, and
  `a/b/c_strides` `vllm/_custom_ops.py:1006-1050`.
- SGLang FP8 block matmul is split into `w8a8_block_fp8_matmul_deepgemm` and
  `w8a8_block_fp8_matmul_triton`, both taking `(A, B, As, Bs, block_size,
  output_dtype)`; DeepGEMM also takes an `output` buffer and the linear
  wrapper adds bias outside the GEMM
  `python/sglang/kernels/ops/gemm/fp8_kernel.py:562-724`,
  `python/sglang/srt/layers/quantization/fp8_utils.py:2353-2409`.
- SGLang `Fp8ScaledMMOp` has priority `(AOT, TORCH)` with CUDA-only AOT and a
  per-call eligibility gate `python/sglang/kernels/ops/gemm/__init__.py:220-300`.

## 6. Cost Model

- Compute: `2*M*N*K` MACs at the format rate; block scaling adds
  `O(M*N*K/block_k)` multiplies, per-tensor `O(M*N)`.
- Memory: operand bytes `M*K*b_a/8 + K*N*b_w/8`; scales `M*K/g_a + N*K/g_w`;
  output `M*N*2`.
- Launch: one kernel per GEMM; grouped MoE replaces `E_local` launches with one,
  at the cost of building offsets on device.
- Helps: FP8/FP4 weights+activations, `M` large enough for the tile, block
  granularity matching the checkpoint.
- Does not help: `M` below the tile where a weight-only GEMV wins; scale layouts
  that need a per-forward permutation.

## 7. When It Helps / When It Does Not

- Helps: dense prefill with FP8 W8A8; MoE prefill with grouped FP8/FP4;
  DeepSeek-style `[128,128]` block FP8; MLA decode with FP8 KV/MMA.
- Helps: FP4/NVFP4 on Blackwell where 4x MMA rate and 4x weight bytes compound.
- Does not help: decode `M=1` where the scaled-MMA kernel has a 16/32-row
  minimum tile; a Marlin/GEMV path can be faster.

## 8. vLLM Implementation

- `choose_scaled_mm_linear_kernel` filters the platform list by
  `is_supported`/`can_implement`, applies `--linear-backend` overrides, and
  returns the first kernel whose activation fallback is acceptable
  `vllm/model_executor/kernels/linear/__init__.py:780-849`.
- `init_fp8_linear_kernel` builds an `FP8ScaledMMLinearLayerConfig` from the
  quant keys and dispatches to the block or tensor kernel table
  `vllm/model_executor/kernels/linear/__init__.py:852-913`.
- CUTLASS FP8 pads weights to alignment, then calls `ops.cutlass_scaled_mm`
  with `As`, `Bs`, `out_dtype`
  `vllm/model_executor/kernels/linear/scaled_mm/cutlass.py:154-265`.
- Block FP8 has CUTLASS and Triton implementations of the
  `[1,128]`/`[128,128]` broadcast; they sit after the FlashInfer
  DeepGEMM/DeepGEMM entries in the CUDA priority list, and Triton is the
  portable block fallback
  `vllm/model_executor/kernels/linear/scaled_mm/triton.py:178`,
  `vllm/model_executor/layers/quantization/utils/fp8_utils.py:976-1113`.
- INT8 scaled MM has CUTLASS kernels tuned for SM80 and SM90, with Triton as
  the portable fallback
  `vllm/model_executor/kernels/linear/scaled_mm/cutlass.py:35-153`.
  [a7dcc62086](https://github.com/vllm-project/vllm/commit/a7dcc62086ea751b46b4821c2811cf8ac83711bf),
  [111af1fa2c](https://github.com/vllm-project/vllm/commit/111af1fa2c4fdb2d83b466935a327b1a5009874a)
- Linear kernels share a `LinearKernel` base with `is_supported`,
  `can_implement`, `supports_batch_invariance`, and
  `process_weights_after_loading` contracts
  `vllm/model_executor/kernels/linear/base.py:121-180`.
  [2409a8f844](https://github.com/vllm-project/vllm/commit/2409a8f844e9af4664e604c39c9846846c770f14)
- FP8 MoE picks its experts kernel from an ordered oracle: AITER on ROCm,
  then FlashInfer TRTLLM, FlashInfer CUTLASS, DeepGEMM, vLLM CUTLASS
  (`run_cutlass_moe_fp8`/`CutlassExpertsFp8`, only when the quantization
  method allows it), Triton, then Humming, Marlin on SM90 (Marlin, Humming
  elsewhere); on
  Hopper block FP8 the oracle puts Triton first for TP and FlashInfer
  CUTLASS first for EP
  `vllm/model_executor/layers/fused_moe/oracle/fp8.py:94-138`,
  `vllm/model_executor/layers/fused_moe/oracle/fp8.py:111,449-545`,
  `vllm/model_executor/layers/fused_moe/experts/cutlass_moe.py:58-282`.

## 9. SGLang Implementation

- `Fp8ScaledMMOp` is the dense FP8 GEMM contract: priority `(AOT, TORCH)`,
  CUDA-only AOT; `forward_native` runs a scaled FP8 GEMM via
  `torch._scaled_mm` with per-row/per-column scales, and `forward_aot` calls
  `sgl_kernel` `python/sglang/kernels/ops/gemm/__init__.py:220-305`.
- `fp8_scaled_mm` is the public per-row-A/per-column-B entry
  `python/sglang/kernels/ops/gemm/__init__.py:388-397`.
- Block FP8 has a generic Triton kernel with FP32 accumulator, a Hopper
  swap-AB/split-K variant, and a gfx1250 variant
  `python/sglang/kernels/ops/gemm/fp8_kernel.py:52-390`,
  `python/sglang/kernels/ops/gemm/fp8_kernel.py:114-138`.
- `w8a8_block_fp8_matmul_triton` and `_deepgemm` are the portable block
  backends, while `auto` also selects FlashInfer TRTLLM/CUTLASS on Blackwell
  and CUTLASS on SM120 ahead of Triton, and
  `get_w8a8_block_fp8_configs` provides per-shape tiles/warps/stages
  `python/sglang/srt/layers/quantization/fp8_utils.py:1444-1500`,
  `python/sglang/kernels/ops/gemm/fp8_kernel.py:391-456`,
  `python/sglang/kernels/ops/gemm/fp8_kernel.py:562-724`.
- H20 tuned block-FP8 configs replace the generic heuristic
  `python/sglang/kernels/ops/gemm/fp8_kernel.py:391-456`.
  [732cd768c6](https://github.com/sgl-project/sglang/commit/732cd768c695b42dfd79f902e58d679ad2728820)
- The H20 swapAB path is selected for small-`M` block FP8 by
  `_h20_swapab_opt_out` and the block-FP8 dispatch
  `python/sglang/srt/layers/quantization/fp8_utils.py:762`,
  `python/sglang/srt/layers/quantization/fp8_utils.py:1448-1481`.
  [af80e8ce0d](https://github.com/sgl-project/sglang/commit/af80e8ce0dcf59197814fe216a7bf3976dbc1e07)
- INT8 block runs `w8a8_block_int8_matmul`; `int8_scaled_mm_via_int_mm` uses
  `torch._int_mm` plus an FP32 epilogue
  `python/sglang/kernels/ops/gemm/int8_kernel.py:149-279`,
  `python/sglang/kernels/ops/gemm/int8_kernel.py:280-310`.
- A JIT blockwise FP8 custom op wraps the CUDA kernel with arch-specific flags
  `python/sglang/kernels/ops/gemm/fp8_blockwise_gemm.py:16-83`.
- MXFP8 weights are quantized to the backend layout with a JIT kernel,
  including the swizzled scale layout
  `python/sglang/srt/layers/quantization/fp8.py:1187-1226`.
  [51401babd1](https://github.com/sgl-project/sglang/commit/51401babd16ead3e5ea39f6c5a4daba050066872)

## 10. Comparison

- vLLM selects a kernel object once per layer at load; SGLang resolves a
  `BaseFusedOp` backend once per process and may gate per call.
- vLLM exposes grouped GEMM as `cutlass_moe_mm` with problem sizes/strides;
  SGLang exposes it as a quant-info object consumed by MoE runners.
- Both accumulate FP32 and cast once; vLLM restricts output to BF16/FP16,
  SGLang's Triton kernels can emit BF16/FP16/FP32.

## 11. Configuration / Compatibility

- vLLM: `KernelConfig.linear_backend`/`linear_backend_per_quant` override the
  kernel list; `moe_backend` selects grouped MoE
  `vllm/config/kernel.py:302-505`.
- vLLM: `--linear-backend` filtering happens before `can_implement`; a
  backend with no kernel for the layer type falls back to automatic selection,
  while a backend whose kernels all reject the shape raises with the per-kernel
  reasons `vllm/model_executor/kernels/linear/__init__.py:827-849`.
- SGLang: `--fp8-gemm-backend` selects dense FP8 and MXFP8 GEMMs;
  `--moe-runner-backend` selects grouped MoE
  `python/sglang/srt/arg_groups/fields/exec_.py:326-334`,
  `python/sglang/srt/arg_groups/choices.py:203-249`.
- SGLang: `--fp8-gemm-backend auto` order is DeepGEMM (if installed),
  FlashInfer TRTLLM on SM100, CUTLASS on SM120, AITER on ROCm, then Triton
  `docs/docs/advanced_features/quantization.mdx:260`. DeepGEMM takes
  `[128,128]` block FP8 on SM90/SM100 and `[32,32]` on SM90 (SM100 only with
  explicit `deep_gemm` and UE8M0 scales); other K-block widths use Triton (a
  32-wide-K ue8m0 block weight may instead run as MXFP8)
  `python/sglang/srt/layers/quantization/fp8_utils.py:791-826`,
  `python/sglang/srt/layers/quantization/fp8_utils.py:1045-1075`,
  `python/sglang/srt/layers/quantization/fp8_utils.py:1444-1500`.
  MXFP8 dense has its own auto order: FlashInfer CuTeDSL/CUTLASS on Blackwell,
  DeepGEMM on Hopper, gfx95 dot-scaled on ROCm, and XPU `scaled_mm`
  `python/sglang/srt/layers/quantization/fp8_utils.py:956-1041`.
- Both: grouped offsets/problem sizes must be built on device under CUDA graphs.

## 12. Failure Modes / Diagnostics

- Wrong values for some experts -> `expert_offsets`/`problem_sizes` disagree
  with the permuted token order; compare with the dispatch histogram.
- Slow FP8 path -> the selected kernel is the weight-only Marlin/dequant
  fallback; check capability and `linear_backend_per_quant`.
- Illegal access in block FP8 -> scale layout mismatch (row-major vs
  column-major/TMA) or `K` not divisible by the block.

## 13. Performance Evidence

- No measured quantized-GEMM number with `gpu/dtype/shape/metric/value` was
  produced. Commit titles are 提交口径 only.
- SM90 block-FP8 MegaMoE
  [94febce756](https://github.com/vllm-project/vllm/commit/94febce7563ae2d67a062dc0f8ab408cd817f66c).
- H20 swapAB small-M
  [af80e8ce0d](https://github.com/sgl-project/sglang/commit/af80e8ce0dcf59197814fe216a7bf3976dbc1e07).
- FP8 vs BF16 GEMM throughput at `M=1/16/128/4096`, grouped MoE time vs
  expert count, and quantized MLA decode latency: 待验证.

## 14. Related Mechanisms

- requires: [Weight Quantization](weight-quantization.md) — packed weight and
  scale layout.
- uses: [GEMM and GEMV](../kernel-gpu/gemm-gemv.md) — tiling/split-K/epilogue.
- extends: [Expert Compute](../moe/expert-compute.md) — grouped GEMM for MoE.

## 15. Sources

- vLLM: `vllm/model_executor/kernels/linear/` (base, scaled_mm, mxfp8, nvfp4,
  mxfp4), `vllm/_custom_ops.py`,
  `vllm/model_executor/layers/fused_moe/experts/cutlass_moe.py`,
  `vllm/config/kernel.py`.
- SGLang: `python/sglang/kernels/ops/gemm/` (`fp8_kernel.py`,
  `fp8_blockwise_gemm.py`, `int8_kernel.py`, `__init__.py`),
  `python/sglang/srt/layers/quantization/fp8.py`.
