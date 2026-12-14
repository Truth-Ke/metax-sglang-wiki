---
id: mechanism.kernel-gpu.fusion
type: mechanism
domain: kernel-gpu
family: fusion
title: Kernel Fusion
aliases: [Operator Fusion, Epilogue Fusion, Fused Norm, Fused RoPE, 算子融合]
frameworks: [vllm, sglang]
phases: [prefill, decode]
bottlenecks: [kernel-launch, hbm-bandwidth, compute]
scope: [operator, layer, gpu]
model_patterns: [dense, moe, mla]
priority: P0
verified_at: '2026-12-03'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: A transformer block is a chain of small elementwise, normalization, RoPE, and quantization steps around a few large GEMMs and one attention kernel.
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# Kernel Fusion

## 1. Problem

A transformer block is a chain of small elementwise, normalization, RoPE, and
quantization steps around a few large GEMMs and one attention kernel. Run
separately, each step is a launch (a few microseconds) plus a full read/write
of its intermediate tensor. At decode the intermediates are small and the
launch cost dominates; at prefill the intermediates are large and the HBM
round-trip dominates. The operator sees a long tail of tiny kernels in a
profile, a gap between GEMM end and attention start, or activation/norm
kernels whose bandwidth is far below peak because each one is a separate pass.

## 2. First Principles

- Two adjacent ops `y = f(x)`, `z = g(y)` cost two launches and
  `read x + write y + read y + write z` bytes. Fused, they cost one launch
  and `read x + write z`; the saving is one intermediate write+read.
- Fusion pays when the intermediate is large relative to the arithmetic, i.e.
  elementwise and normalization chains, RoPE, quantize/dequantize, and
  attention output projection.
- Fusion does not pay when the fused kernel exceeds the register/shared-memory
  budget, drops occupancy, or serializes work that the separate kernels could
  overlap.
- A fused kernel must preserve the exact math and rounding of the unfused
  path, or it changes logits. This is the main reason a fused producer is
  disabled under deterministic/batch-invariant modes.
- Fusion categories must be kept distinct: kernel fusion (this page) combines
  math inside one kernel; communication overlap overlaps collectives with
  compute; CUDA Graph removes CPU launch overhead; compiler fusion lets
  Inductor merge ops; a megakernel/persistent kernel keeps a phase resident.
- The producer's output layout is the contract: a fused norm+quant must emit
  the scale layout the GEMM expects, and a fused RoPE+KV-write must write the
  paged cache layout attention expects.

## 3. Mechanism

Move the consumer's math into the producer kernel so the intermediate stays
in registers or shared memory, and write only the final tensor (and any
scale/metadata). The invariant: the fused result is bitwise or
tolerance-equivalent to the unfused sequence, the output layout matches the
next consumer's contract, and a runtime gate can fall back to the unfused
pair when fusion is unsafe (deterministic mode, LoRA, unsupported shape).

## 4. Algorithm / Dataflow

1. Identify a producer-consumer pair with a private intermediate: norm→quant,
   add→norm, SiLU→mul→quant, RoPE→KV write, attention→output projection,
   expert GEMM→activation→quant.
2. Extend the producer's tile to compute the consumer's elementwise math on
   values already in registers; load the consumer's extra operands (weight,
   cos/sin, scale) in the same loop.
3. Write the final tensor and any side outputs (quantized value + scale,
   KV page + slot mapping).
4. Gate: if the shape/layout/mode is unsupported, call the unfused pair.

The fused kernel's parallel decomposition is the producer's; the consumer
must be elementwise or row-local so it does not need a cross-block reduction.

## 5. Data Structures / Tensor Layout

- vLLM activation kernel: `act_and_mul_kernel` reads `[..., 2d]`, writes
  `[..., d]`; `silu_and_mul(out, x)` is the C++ entry
  `csrc/activation_kernels.cu:110-180`, `csrc/activation_kernels.cu:299-316`.
- vLLM norm+quant: `rms_norm_static_fp8_quant_kernel` writes the normalized
  FP8 tensor and its scale; `fused_add_rms_norm_static_fp8_quant` fuses the
  residual add as well `csrc/layernorm_quant_kernels.cu:23-88`,
  `csrc/layernorm_quant_kernels.cu:209-312`.
- vLLM QK-norm+RoPE+cache: `qknorm_rope_cache_kernel` reads Q/K, applies
  RMSNorm and RoPE, and writes the paged KV cache in one launch
  `csrc/fused_qknorm_rope_cache_kernel.cu:31-315`,
  `csrc/fused_qknorm_rope_cache_kernel.cu:395-430`.

## 6. Cost Model

- Launch saving: one launch per eliminated intermediate, ~2-5 us each;
  at decode with a 100-layer model this is the dominant win.
- Traffic saving: `2 * intermediate_bytes` per fused pair (one write + one
  read), e.g. `2*T*2N*2` bytes for a `[T,2N]` SwiGLU intermediate.
- Occupancy cost: extra registers/smem for the consumer can reduce active
  CTAs; a fused kernel that spills loses more than the launch saved.

## 7. When It Helps / When It Does Not

- Helps: residual add + RMSNorm + FP8 quant before a linear; QK-norm + RoPE +
  KV-cache write; SiLU-and-mul + per-group quant; expert GEMM + activation +
  quant; attention output + projection epilogue.
- Helps: decode with small `T`, where each unfused elementwise kernel is
  launch-bound and the intermediate is L2-resident anyway.

## 8. vLLM Implementation

- `SiluAndMul` binds `torch.ops._C.silu_and_mul` at construction on
  CUDA-alike/XPU/PowerPC and calls it with a preallocated output; the native
  path is `F.silu(x[..., :d]) * x[..., d:]`
  `vllm/model_executor/layers/activation.py:116-160`.
- The activation kernel is a single `act_and_mul_kernel` with per-activation
  branches (`silu`, `gelu`, `gelu_tanh`, `situ`, masked variants), so the
  gate/up multiply never becomes a second pass
  `csrc/activation_kernels.cu:110-180`.
- Activation kernels were vectorized and then moved to 256-bit LDG/STG,
  which is what makes the fused elementwise pass bandwidth-efficient
  [0a1ab1e565](https://github.com/vllm-project/vllm/commit/0a1ab1e565fce5070bc1c1b1f3374537e437550c),
  [1485396abb](https://github.com/vllm-project/vllm/commit/1485396abb7c575d0196c2f52f4cdff7f9280a19)
  `csrc/activation_kernels.cu:110-180`.
- RMSNorm can fuse the residual add and a static FP8 quantize; the kernel
  writes the normalized tensor and its scale in one pass
  `csrc/layernorm_quant_kernels.cu:23-88`,
  `vllm/_custom_ops.py:412-530`.
- Per-token dynamic and per-block FP8 variants exist for the same fusion, so
  the norm's output can go straight into a block-scaled GEMM
  `vllm/_custom_ops.py:412-530`.

## 9. SGLang Implementation

- `SiluAndMul` is a `BaseFusedOp`: `forward_cuda` allocates the output and
  calls `silu_and_mul`, which runs the JIT activation kernel when the row width
  is vector-aligned and falls back to the AOT `sgl_kernel` op otherwise, with
  `forward_aiter`, `forward_cpu`, `forward_npu`, and `forward_xpu` variants
  selected by the op dispatcher
  `python/sglang/srt/layers/activation.py:87-104`,
  `python/sglang/srt/layers/activation.py:135-200`,
  `python/sglang/kernels/fused_op.py:342-752`.
- `RMSNorm` is also a `BaseFusedOp`; its `forward_cuda` handles empty input,
  variance override, batch-invariant mode, and the fused residual+quant
  paths before calling the selected norm kernel
  `python/sglang/srt/layers/layernorm.py:452-560`.
- `fused_qk_norm_rope` applies QK RMSNorm and RoPE in one JIT kernel;
  `can_use_fused_qk_norm_rope` gates on head dim, layout, and dtype
  `python/sglang/kernels/ops/attention/fused_qknorm_rope.py:37-150`.
- The fused QK-norm/RoPE kernel runs in decode as well as prefill, the more
  launch-sensitive phase
  [8368f86fd7](https://github.com/sgl-project/sglang/commit/8368f86fd7a71b07e2b7dda5d4146695ec54cbfa)
  `python/sglang/kernels/ops/attention/fused_qknorm_rope.py:130-180`,
  `python/sglang/srt/models/qwen3_moe.py:657,662-678`.
- On ROCm, prefill QK-norm + RoPE is fused with the JIT `qknorm_rope`
  kernel, avoiding the eager pair on gfx950
  [703e763d5f](https://github.com/sgl-project/sglang/commit/703e763d5f3af75ea3587275d79155c28d3c5d4f)
  `python/sglang/kernels/ops/attention/fused_qknorm_rope.py:37-100`.
- `fused_qk_rope_reshape_and_cache` writes the paged KV cache in the same
  kernel as RoPE; a tiled variant handles large `T` on gfx1250
  [a8101b6a9f](https://github.com/sgl-project/sglang/commit/a8101b6a9ff44cdf141d00b2cd644fef13776c15)
  `python/sglang/kernels/ops/attention/fused_qk_rope_reshape_and_cache.py:759-900`.
- `fused_qk_norm_rope_swa_store` goes further and fuses QK-norm, RoPE,
  sliding-window masking, and the FP8 KV store
  `python/sglang/kernels/ops/attention/fused_qk_norm_rope_store.py:78-120`,
  `python/sglang/kernels/ops/attention/fused_qk_norm_rope_store.py:450-520`.
- The FP8 KV store also exists as `fused_fp8_qkv_kv_cache`, which quantizes
  QKV and writes the cache in one JIT kernel
  `python/sglang/kernels/ops/kvcache/fused_fp8_qkv_kv_cache.py:19-75`.
- RMSNorm can fuse a dual residual add (`fused_dual_residual_rmsnorm`) and
  the `[1,128]` FP8 quant (`rmsnorm_fp8_e8m0_quant`), so the next block-FP8
  linear consumes the normalized activation directly
  `python/sglang/kernels/ops/layernorm/fused_rmsnorm.py:11-130`,
  `python/sglang/kernels/ops/layernorm/rmsnorm_fp8_e8m0.py:23-98`.
- On gfx950 the `[1,128]` FP8 input quant is fused into both RMSNorm and
  SiLU-and-mul for block-FP8 linears
  [db680c5b80](https://github.com/sgl-project/sglang/commit/db680c5b801ee234cd514f8eba2c0adbc6980963)
  `python/sglang/kernels/ops/activation/silu_mul_fp8_group_quant.py:9-74`.
- The fused QK-norm/RoPE kernel lives in `sglang.kernels.ops.attention` with
  a registry entry and tests, behind the same public call path
  [74338e94f1](https://github.com/sgl-project/sglang/commit/74338e94f10ec1f2cc9f3f1b5060612082f45c3d)
  `python/sglang/kernels/ops/attention/fused_qknorm_rope.py:1-40`.

## 10. Comparison

- vLLM binds a fused CUDA kernel as a `CustomOp`/`torch.ops._C` entry and
  exposes IR ops for compiler-visible fusion; SGLang wraps the same kind of
  kernels in `BaseFusedOp`, which also carries platform and kernel-backend
  variants.
- vLLM's QK-norm+RoPE+KV fusion is a single C++ kernel specialized per model
  family; SGLang's `fused_qk_norm_rope` is a JIT kernel with a tile variant
  for large `T` and a separate FP8-store variant.

## 11. Configuration / Compatibility

- vLLM: `CustomOp.dispatch_forward` selects `forward_cuda`/`forward_hip`/
  `forward_xpu`/`forward_oot`/`forward_native`; `--enforce-eager` and
  `--compilation-config` change whether the op is traced or eager
  `vllm/model_executor/custom_op.py:102-233`.
- vLLM: `VLLM_BATCH_INVARIANT` disables the fused norm/quant path that would
  change reduction order `vllm/model_executor/layers/layernorm.py:101-118`.

## 12. Failure Modes / Diagnostics

- Profile shows `silu_and_mul` and `mul` as separate kernels -> the fused
  activation was not selected; check the op backend and dtype.
- Logits differ only after enabling a fused producer -> reduction order or
  rounding changed; compare against `forward_native` and the deterministic
  gate.

## 13. Performance Evidence

- No measured fusion number with `gpu/dtype/shape/metric/value` was produced
  for this page. The commit titles below are 提交口径 only.
- vLLM 256-bit activation loads/stores
  [1485396abb](https://github.com/vllm-project/vllm/commit/1485396abb7c575d0196c2f52f4cdff7f9280a19);
  fused QK-norm/RoPE/KV
  [e56b1603af](https://github.com/vllm-project/vllm/commit/e56b1603afd94d4da880972eeca47491b5dfaaf6).

- Launch-count reduction and latency saving per fused pair, end-to-end
  throughput change, and occupation/register cost: 待验证.

## 14. Related Mechanisms

- uses: [Memory Access](memory-access.md) — vectorized loads, TMA, and
  shared-memory staging decide whether the fused pass is bandwidth-efficient.
- extends: [GEMM and GEMV](gemm-gemv.md) — epilogue fusion.
- alternative_to: [torch.compile](../graph-compile/torch-compile.md) —
  compiler fusion versus hand-written kernels.
- distinct_from: [CUDA Graph](../graph-compile/cuda-graph.md) — graphs remove
  launch overhead, fusion removes the work.
- conflicts_with: [Numerical Quality](../quantization/numerical-quality.md)
  in deterministic mode.
- measured_by: [GPU and Kernel Metrics](../observability/gpu-kernel-metrics.md).

## 15. Sources

- vLLM pinned code: `csrc/activation_kernels.cu`,
  `csrc/layernorm_quant_kernels.cu`, `csrc/fused_qknorm_rope_cache_kernel.cu`,
  `vllm/model_executor/layers/activation.py`, `layernorm.py`,
  `rotary_embedding/base.py`, `vllm/_custom_ops.py`,
  `vllm/model_executor/layers/fused_moe/silu_mul_token_quant.py`,
  `vllm/ir/ops/activation.py`.
- SGLang pinned code: `python/sglang/kernels/fused_op.py`,
  `python/sglang/kernels/ops/attention/fused_qknorm_rope.py`,
  `fused_qk_rope_reshape_and_cache.py`, `fused_qk_norm_rope_store.py`,
  `python/sglang/kernels/ops/activation/silu_mul_fp8_group_quant.py`,
  `python/sglang/kernels/ops/layernorm/fused_rmsnorm.py`,
  `python/sglang/kernels/ops/kvcache/fused_fp8_qkv_kv_cache.py`,
  `python/sglang/srt/layers/quantization/fp8_activation.py`.
- Commit URLs are inline in sections 8 and 9.