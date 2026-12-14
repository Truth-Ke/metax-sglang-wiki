---
id: mechanism.quantization.activation
type: mechanism
domain: quantization
family: activation-quant
title: Activation Quantization
aliases: [W8A8, FP8 Activation, Dynamic Scale, Static Scale, Per-token Scale, 激活量化]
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
description: A W8A8 kernel needs both operands in FP8/INT8.
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# Activation Quantization

## 1. Problem

A W8A8 kernel needs both operands in FP8/INT8. The weight is quantized once at
load, but the activation is produced every forward, so the stack must choose a
scale (calibrated static or runtime dynamic), quantize `[T, K]`, and feed the
GEMM. The operator sees an extra launch and an extra read/write between the
producer (norm, residual, SiLU) and the GEMM, which at decode can cost as much
as the GEMM; or accuracy drift when one per-tensor scale is applied to tokens
with very different maxima.

## 2. First Principles

- Activation traffic is `T*K*2` bytes in BF16 and `T*K` in FP8; an unfused
  quantizer reads BF16, writes FP8, and adds `T*K/g*4` scale bytes.
- Per-tensor: one FP32 scale, `scale = max(|x|)/qmax`; cheapest, but one
  outlier token compresses every other token.
- Per-token: `scale[t] = max_k |x[t,k]|/qmax`; `T` scales, removes cross-token
  outlier coupling at the cost of a row reduction.
- Per-token-group: `scale[t,g]` over `g` contiguous channels (32/64/128);
  matches block-scaled GEMM and further limits outlier damage.
- FP8 e4m3 has 3 mantissa bits; relative error is ~`2^-4` of the group max.
  INT8 has 7 magnitude bits, error ~`max/127`.
- Dynamic quant adds a reduction and a divide per element; static is one
  multiply. The crossover is launch-bound: small `T` hides the reduction,
  large `T` needs a fused producer to amortize it.
- Fusing quantize into the producer removes one full pass because the values
  are already in registers.

## 3. Mechanism

Choose a scale granularity and whether it is known before the forward. At
runtime, reduce the activation to the scale(s), clamp/cast into range, and pass
`(q_x, x_scale)` to the GEMM. When producer and consumer agree, the producer
writes the quantized activation directly (norm+quant, SiLU-mul+quant, or GEMM
epilogue+quant), so the BF16 intermediate never reaches HBM. The invariant: the
scale the GEMM uses produced `q_x`, and every fused producer either emits that
pair or falls back to the unfused path as a unit.

## 4. Algorithm / Dataflow

1. Select the activation key: static per-tensor, dynamic tensor/token/group.
2. Static: load `input_scale`; dynamic: compute amax per tensor/token/group and
   `scale = amax/qmax` (or a UE8M0 power-of-two scale for DeepGEMM/MXFP8).
3. Quantize: `q = clamp(x/scale, qmin, qmax).to(fp8/int8)`.
4. GEMM: `y = q @ w^T * (x_scale*w_scale)`; block kernels apply the scale per
   `[1, block_k]` tile.
5. Optional fusion: the producer emits `(q, scale)`; the consumer detects the
   pre-quantized dtype and skips steps 2-3.

The scale reduction is per row or row-group, so it parallelizes across tokens
and needs no cross-block reduction.

## 5. Data Structures / Tensor Layout

- vLLM `QuantKey` pairs the element dtype with a `ScaleDesc` (dtype, static/
  dynamic, `GroupShape`); `kFp8StaticTensorSym`, `kFp8DynamicTokenSym`,
  `kFp8Dynamic128Sym`, `kMxfp8Dynamic` are the named keys
  `vllm/model_executor/layers/quantization/utils/quant_utils.py:175-267`.
- Dynamic per-token scales are `[T,1]`; per-token-group scales are
  `[T, K/group]`, optionally column-major and TMA-aligned
  `vllm/model_executor/layers/quantization/utils/fp8_utils.py:633-719`.
- Static per-tensor scales are `input_scale`
  `vllm/model_executor/layers/quantization/fp8.py:301-379`.
- SGLang returns `(q_input, x_scale)`; a pre-quantized input is passed as
  `(q, scale[, orig_dtype])`
  `python/sglang/srt/layers/quantization/fp8.py:1541-1560`.

## 6. Cost Model

- Compute: `O(T*K)` for amax, `O(T*K)` for scale/clamp/cast; fused into the
  producer this is nearly free.
- Memory: unfused adds `2*T*K` read + `T*K` write + scale bytes per quantized
  linear; fused removes the BF16 intermediate.
- Helps: W8A8 checkpoints, FP8/FP4 tensor cores, decode (bandwidth-bound), and
  producers that can fuse.
- Does not help: BF16 weights (no FP8 consumer), deterministic/batch-invariant
  modes that disable fusion, or very small `K` where the reduction dominates.

## 7. When It Helps / When It Does Not

- Helps: FP8 weight+activation on SM89+; block-scaled `[1,128]`/`[1,32]`
  groups; MoE expert GEMMs with fused up-GEMM epilogue quant.
- Helps: long-context prefill with outlier-heavy activations when per-token-
  group scales keep the dynamic range small.
- Does not help: static per-tensor calibration on a distribution with rare huge
  activations; a single scale can lose several bits for normal tokens.
- Does not help: deterministic inference or LoRA runs where the fused-producer
  gate deliberately turns off.

## 8. vLLM Implementation

- `Fp8LinearMethod.__init__` chooses the key: static tensor when
  `activation_scheme == "static"`, dynamic per-token when CUTLASS FP8 is
  supported or XPU, else dynamic per-tensor; block FP8 uses `[1, block_n]`
  `vllm/model_executor/layers/quantization/fp8.py:284-299`.
- `scaled_fp8_quant` is the shared dynamic/static entry and selects per-token
  vs per-tensor from `use_per_token_if_dynamic`
  `vllm/_custom_ops.py:1846`.
- `per_token_group_quant_fp8` emits per-group scales with optional
  column-major/TMA-aligned layout and UE8M0 rounding
  `vllm/model_executor/layers/quantization/utils/fp8_utils.py:633-719`.
- Channel-wise weight scales pair with dynamic per-token activations (PTPC);
  no activation path uses a static per-channel key at this pin
  (`kFp8StaticChannelSym` exists for weight-only use) — static activation is
  per-tensor (per-token is also accepted on XPU)
  `vllm/model_executor/layers/quantization/compressed_tensors/schemes/compressed_tensors_w8a8_fp8.py:49-58`,
  `vllm/model_executor/kernels/linear/scaled_mm/xpu.py:22-34`,
  `vllm/model_executor/layers/quantization/online/fp8.py:422-434`.
- A device scale pointer lets the quantize kernel read a static scale without
  a host scalar `vllm/_custom_ops.py:1846`.
- The CUTLASS block-FP8 linear fuses SiLU-and-mul with the `[1,128]` input
  quant, so the down projection needs no BF16 intermediate
  `vllm/model_executor/layers/quantization/utils/fp8_utils.py:142-260`.
  [269fca48a1](https://github.com/vllm-project/vllm/commit/269fca48a1463ccb13c61739b1fbbb25a180327e)
- MoE activation quant uses `amax_for_moe_activation_quant` and
  `process_fp8_input_tensor_strategy_moe`
  `vllm/model_executor/layers/quantization/utils/quant_utils.py:81-120`.

## 9. SGLang Implementation

- `apply_fp8_linear` detects a pre-quantized FP8 input, uses static scale when
  `input_scale` is present, and otherwise selects per-token (CUDA) or
  per-token-group quant
  `python/sglang/srt/layers/quantization/fp8_utils.py:3217-3345`.
- `scaled_fp8_quant` dispatches to dynamic per-token/tensor, static per-tensor,
  or native fallbacks; the CPU overload prefers `sgl_kernel`
  `python/sglang/kernels/ops/quantization/fp8_kernel.py:1241-1335`.
- `sglang_per_token_quant_fp8`, `per_token_group_quant_fp8`, and
  `static_quant_fp8` are the three kernel families
  `python/sglang/kernels/ops/quantization/fp8_kernel.py:802-960`.
- The per-token FP8 quantizer is a JIT kernel
  `python/sglang/kernels/ops/quantization/fp8_kernel.py:802-835`.
  [2d193077f7](https://github.com/sgl-project/sglang/commit/2d193077f70fbd6dba25977b4acbc9b77aa46a8f)
- Hopper group-32 FP8 quantization uses FP32 scales
  `python/sglang/kernels/ops/quantization/per_token_group_quant.py:229`.
  [2ad35d4535](https://github.com/sgl-project/sglang/commit/2ad35d4535927c23fcd55fa05e329e981261a24d)
- `DenseSiluAndMulQuant` lets the down projection consume a fused `(q, scale)`
  from SiLU-and-mul; it is gated off under torch.compile, deterministic mode,
  batch-invariant mode, and LoRA
  `python/sglang/srt/layers/quantization/fp8_activation.py:57-150`.
- On gfx950 the `[1,128]` FP8 input quant is fused into RMSNorm and
  SiLU-and-mul for block-FP8 linears
  `python/sglang/kernels/ops/activation/silu_mul_fp8_group_quant.py:9-74`.
  [db680c5b80](https://github.com/sgl-project/sglang/commit/db680c5b801ee234cd514f8eba2c0adbc6980963)
- Quantization kernels moved to `sglang.kernels.ops.quantization`; the linear
  methods call the op group instead of `sgl_kernel` directly
  `python/sglang/kernels/ops/quantization/__init__.py:1-40`.
- W8A8 FP8 creates `weight` and a per-channel `weight_scale` (no static
  `input_scale`; it stays `None` for dynamic activation quant) and delegates
  to `apply_fp8_linear`; block INT8 quantizes per group then runs the block
  matmul `python/sglang/srt/layers/quantization/w8a8_fp8.py:103-194`,
  `python/sglang/srt/layers/quantization/int8_utils.py:9-31`.

## 10. Comparison

- vLLM expresses activation quantization as a typed `QuantKey` consumed by
  linear-kernel selection; SGLang passes explicit `input_scale`/
  `use_per_token_if_dynamic` flags into `apply_fp8_linear`.
- Both fuse the producer with quantization on recent hardware: vLLM in the
  CUTLASS block-FP8 epilogue, SGLang in `DenseSiluAndMulQuant` and gfx950
  norm/SiLU producers.
- Both disable fused producers in deterministic/batch-invariant modes, vLLM
  inside the FP8 `apply`, SGLang at the producer gate.
- SGLang's `--fp8-gemm-backend` selects the dense FP8/MXFP8 GEMM and thereby
  its scale layout; vLLM encodes it in `linear_backend_per_quant` and the
  `QuantKey` group shape
  `python/sglang/srt/arg_groups/fields/exec_.py:326-334`.

## 11. Configuration / Compatibility

- vLLM: `activation_scheme` is read from the checkpoint; block FP8 asserts
  dynamic activations
  `vllm/model_executor/layers/quantization/fp8.py:160-166`,
  `vllm/model_executor/layers/quantization/fp8.py:278-299`.
- SGLang: MXFP8 requires `weight_block_size=[1,32]`; block FP8 may be
  reinterpreted as MXFP8 for backends that only read MXFP8 scales
  `python/sglang/srt/layers/quantization/fp8.py:292-310`,
  `python/sglang/srt/layers/quantization/fp8.py:571-578`.
- Both: the activation dtype must match the epilogue `out_dtype`; a
  pre-quantized tuple must carry the original dtype or the output falls back
  to BF16.

## 12. Failure Modes / Diagnostics

- Scale shape error -> `[T,1]` vs `[]` mismatch, or a scale layout the backend
  does not expect (row-major vs column-major vs TMA-aligned).
- A fused producer silently falls back -> deterministic mode, LoRA,
  torch.compile, or unsupported `T`; inspect the producer's `enabled` flag.
- Throughput below BF16 W8A8 -> unfused quantize is launch-bound; profile the
  quantize and GEMM separately.

## 13. Performance Evidence

- No measured activation-quantization number with
  `gpu/dtype/shape/metric/value` was produced. Commit titles are 提交口径 only.
- Dynamic per-token FP8
  [4cc24f01b1](https://github.com/vllm-project/vllm/commit/4cc24f01b1f1a3e4fc0e740979ebecee0980fbe8);
  vectorized quantize
  [5985e3427d](https://github.com/vllm-project/vllm/commit/5985e3427dc4a10b8483fd08013fa8df563f04fb).
- Fused SiLU+quant
  [269fca48a1](https://github.com/vllm-project/vllm/commit/269fca48a1463ccb13c61739b1fbbb25a180327e);
  SGLang fused norm/SiLU quant
  [db680c5b80](https://github.com/sgl-project/sglang/commit/db680c5b801ee234cd514f8eba2c0adbc6980963).
- Quantize-kernel latency at decode/prefill `T`, and W8A8 vs W8A16 speedup:
  待验证 (depends on `gpu`, `K`, `T`, fusion).

## 14. Related Mechanisms

- requires: [Weight Quantization](weight-quantization.md) — W8A8 pairs an
  activation key with the weight scale layout.
- feeds: [Quantized Compute](quantized-compute.md) — the block-scaled GEMM.
- uses: [Kernel Fusion](../kernel-gpu/kernel-fusion.md) — producer+quant
  fusion removes the intermediate.
- affects: [Numerical Quality](numerical-quality.md) — scale granularity and
  clamping decide the error.

## 15. Sources

- vLLM: `vllm/model_executor/layers/quantization/fp8.py`,
  `utils/quant_utils.py`, `utils/fp8_utils.py`, `utils/w8a8_utils.py`,
  `vllm/config/quantization.py`, `vllm/_custom_ops.py`.
- SGLang: `python/sglang/srt/layers/quantization/fp8.py`, `fp8_utils.py`,
  `fp8_activation.py`, `w8a8_fp8.py`, `int8_utils.py`,
  `python/sglang/kernels/ops/quantization/fp8_kernel.py`,
  `python/sglang/srt/arg_groups/choices.py`.
- Commit URLs are inline in sections 8 and 9.
