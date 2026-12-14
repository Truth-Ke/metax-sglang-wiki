---
id: mechanism.quantization.numerical
type: mechanism
domain: quantization
family: numerical-quality
title: Numerical Quality
aliases: [Quantization Accuracy, Scale Granularity, Accumulation Precision, Batch Invariance, 数值质量]
frameworks: [vllm, sglang]
phases: [prefill, decode, cross-phase]
bottlenecks: [compute, hbm-bandwidth]
scope: [operator, layer, engine]
model_patterns: [dense, moe, mla]
priority: P1
verified_at: '2026-12-03'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: Quantization trades bits for bytes, and the operator sees the trade as a distribution shift in logits.
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# Numerical Quality

## 1. Problem

Quantization trades bits for bytes, and the operator sees the trade as a
distribution shift in logits. Symptoms are a small but nonzero KL divergence
between BF16 and quantized outputs, a handful of token flips on greedy
decoding, accuracy loss that grows with context length, or nondeterminism
where the same request returns different tokens at different batch sizes.
The mechanism is the set of numerical choices - scale granularity, rounding,
clipping range, accumulation dtype, reduction order, and per-layer precision
policy - plus the parity checks that prove those choices are acceptable.

## 2. First Principles

- Quantization error has two parts: clipping error (values outside the
  representable range) and rounding error (values inside it). For a group of
  `g` values with max `m` and `b` magnitude bits, rounding error is bounded by
  `m/2^b` per element; clipping error is unbounded and dominates when the
  scale is stale.
- Finer scale granularity reduces clipping and rounding error but costs scale
  bytes and forces a block-scaled kernel. With FP32 scales the overhead is
  `32/g` bits per weight, i.e. 25% for `g=128`, 100% for `g=32`.
- FP8 e4m3 has 3 mantissa bits: relative error is ~`2^-4` of the group max.
  E8M0 scales quantize the scale itself to a power of two, adding up to a 2x
  scale error but enabling the block-scaled MMA encoding.
- Accumulation matters independently of operand precision: FP8/INT8 MMA
  accumulates in FP32, and the epilogue casts once. An FP16 accumulator
  rounds after every K-block and makes error depend on `K` and tile order.
- Floating-point addition is not associative. Two kernels that sum the same
  products in different orders produce different last bits; batch invariance
  therefore requires a fixed reduction tree, not just the same math.
- Per-layer sensitivity is not uniform: `lm_head`, the first/last layers, and
  routers are typically kept higher precision, while mid-stack projections
  tolerate INT4.

## 3. Mechanism

Pick the coarsest scale granularity that keeps each layer's error below its
budget, use FP32 accumulation, and make the reduction order fixed when
determinism is required. Validate the choice with a ladder: kernel-level
tolerance, layer-level logit parity, end-to-end KL, greedy token match, and a
task metric such as GSM8K. When any level fails, the fix is a numerical
choice (finer scales, a higher-precision layer, a deterministic kernel), not a
different model.

## 4. Algorithm / Dataflow

1. Calibration (static schemes): run a calibration set, collect per-layer
   `amax` at the chosen granularity, optionally clip at a percentile.
2. Scale computation: `scale = amax / qmax` or a power-of-two `e8m0` scale;
   store the scale layout the kernel expects.
3. Inference: quantize operands, accumulate in FP32, apply scales in the
   mainloop or epilogue, cast once.
4. Validation: compare one operator against a reference (tolerance table),
   then a layer, then the full model (KL/logit/token parity).
5. Regression: keep the parity check in CI; a kernel or scale-layout change
   must re-run it.

The only data-dependent step is calibration; everything after load is
deterministic given the same kernel and reduction order.

## 5. Data Structures / Tensor Layout

- vLLM publishes per-dtype tolerances for IR-op comparisons:
  FP32 `atol=1e-5, rtol=1.3e-6`, FP16 `1e-3/1e-3`, BF16 `1e-3/1.6e-2`,
  FP8 e4m3 `0.1/0.1`, FP4 e2m1 `0.3/0.3`, INT8 `atol=1, rtol=0`
  `vllm/ir/tolerances.py:8-35`.
- vLLM lets an op override a tolerance when its reduction shape makes the
  default too tight, e.g. RMSNorm in FP16
  `vllm/ir/ops/layernorm.py:35-40`.
- vLLM's kernel contract exposes `supports_batch_invariance()` per linear
  kernel, so selection can reject a kernel that is not row-independent
  `vllm/model_executor/kernels/linear/base.py:145-148`.
- SGLang's FP8 block scales may be canonicalized to `e8m0`; the conversion is
  explicit and reversible only if the original scale is kept
  `python/sglang/srt/layers/quantization/fp8_utils.py:204-245`.

## 6. Cost Model

- Accuracy budget: per-group error ~`max/2^b`; doubling group size roughly
  doubles the chance an outlier sets the scale for more values, which can add
  a bit of effective error.
- Memory: FP32 scales cost `32/g` bits per weight; e8m0 costs 8 bits.
- Compute: FP32 accumulation is free on tensor cores for FP8/INT8 inputs; an
  FP16 accumulator is not a supported speedup.
- When it helps: quantizing mid-stack layers, using block scales, and keeping
  sensitive layers higher precision gives most of the byte saving with little
  accuracy loss.
- When it does not: forcing a single per-tensor scale on outlier-heavy
  activations, or quantizing the output head, usually costs more accuracy
  than the latency it buys.

## 7. When It Helps / When It Does Not

- Helps: per-token-group activation scales plus per-channel/block weight
  scales for LLMs with outlier channels; FP32 accumulation everywhere.
- Helps: a per-model precision policy that keeps `lm_head`, routers, and the
  first/last blocks in BF16 while quantizing the middle.
- Does not help: comparing two quantized runs without fixing the reduction
  order; the difference may be nondeterminism, not quantization error.

## 8. vLLM Implementation

- IR ops compare implementations against the native reference using the
  per-dtype tolerance table; `IrOp.get_tolerance` and `override_tolerance`
  are the enforcement points. The IR path is deprecated at this pin (removal
  planned in v0.34.0), but the table is still the reference for those ops
  `vllm/ir/op.py:471-482`, `vllm/ir/tolerances.py:8-35`,
  `vllm/config/kernel.py:302-312`.
- `VLLM_BATCH_INVARIANT` switches RMSNorm to a batch-invariant kernel and
  forces FP8 linears to dequantize to BF16 when the direct FP8 path is not
  batch-invariant `vllm/envs.py:95`,
  `vllm/model_executor/layers/layernorm.py:101-118`,
  `vllm/model_executor/layers/quantization/fp8.py:440-475`.
- `VLLM_BATCH_INVARIANT` is the single env var that controls norm,
  attention, and quantized GEMMs consistently
  [b2f78cbad4](https://github.com/vllm-project/vllm/commit/b2f78cbad4e86c484a0fcc518c9e8e3cded0e2cd)
  `vllm/envs.py:95`.
- With `VLLM_BATCH_INVARIANT=1`, GPTQ linear layers switch to the
  `gptq_linear_batch_invariant` unpacking path, so the same prompt at
  different batch positions produces the same logits; the default
  Marlin/Machete path is not batch-invariant
  `vllm/model_executor/layers/quantization/auto_gptq.py:332`,
  `vllm/model_executor/layers/quantization/auto_gptq.py:482-510`.
  [57371c4e28](https://github.com/vllm-project/vllm/commit/57371c4e283c65b348303829b7f515ea74a94fb2)
- Activation-quantization fallbacks are explicit and
  `VLLM_STRICT_QUANT_SCHEME` turns a silent fallback into an error
  [9f2aee118e](https://github.com/vllm-project/vllm/commit/9f2aee118e02c30405611c41f60f5318ee51d158)
  `vllm/envs.py:209`, `vllm/model_executor/kernels/linear/__init__.py:805-849`.
- Block-FP8 Triton GEMMs use 64-bit row offsets, preventing overflow-induced
  wrong indexing at very large token counts
  `vllm/model_executor/layers/quantization/utils/fp8_utils.py:842-940`.
  [9f20ef655b](https://github.com/vllm-project/vllm/commit/9f20ef655b9c638768cbbc2a63e5f4d321ae64fc)

## 9. SGLang Implementation

- `apply_fp8_linear_deterministic` fixes the K reduction and N tiling and
  varies only the M tile, so prefill and decode agree bitwise for a row
  `python/sglang/srt/layers/quantization/fp8_utils.py:3131-3161`.
- Block-FP8 linears run through Triton on ROCm in deterministic mode, because
  the CUTLASS/AITER kernels do not guarantee the same reduction order
  [c2e95cec0d](https://github.com/sgl-project/sglang/commit/c2e95cec0db0f9ee067357f30341c2df62f745ca)
  `python/sglang/srt/layers/quantization/fp8_utils.py:1423`.
- SM12x FP8 linear kernels preserve batch invariance in deterministic mode,
  rejecting kernel choices that would change row results with batch shape
  [a187006c24](https://github.com/sgl-project/sglang/commit/a187006c248259154c9707fa341ec260a9ca6d79)
  `python/sglang/srt/layers/quantization/fp8_utils.py:3131-3161`,
  `python/sglang/srt/layers/quantization/modelopt_quant.py:653-655`.
- The fused producer gate turns off norm+quant and SiLU+quant when
  deterministic inference, batch-invariant mode, torch.compile, or LoRA is
  active, so the fused path cannot silently change the numerics
  `python/sglang/srt/layers/quantization/fp8_activation.py:57-70`.
- MXFP8 scale conversion to `e8m0` is centralized, including the fallback
  scale kept for backends that cannot read the swizzled layout
  `python/sglang/srt/layers/quantization/fp8_utils.py:204-245`.
- W8A8 end-to-end tests carry a GSM8K accuracy threshold and a throughput
  threshold per model, so a kernel change that trades accuracy for speed is
  visible `test/registered/e2e/quantization/test_w8a8_quantization.py:1-40`.
- Speculative decoding requires the draft's predicted quant config to match
  the loaded one; the test enforces the agreement before the draft KV region
  is sized `test/registered/unit/models/test_draft_kept_quant_config.py:1-30`.

## 10. Comparison

- vLLM encodes numerical contracts as per-op tolerance tables in the IR and
  per-kernel `supports_batch_invariance`; SGLang encodes them as deterministic
  kernel variants plus a bit-exact numerics library for Triton.
- vLLM's batch-invariant mode can dequantize and run BF16 when no
  batch-invariant FP8 kernel exists; SGLang switches the block-FP8 GEMM to a
  fixed-schedule Triton kernel.
- Both exclude fused producer/quant paths under deterministic modes, but
  vLLM does it inside the linear `apply` while SGLang gates at the producer.

## 11. Configuration / Compatibility

- vLLM: `VLLM_BATCH_INVARIANT=1` enables the deterministic path;
  `VLLM_STRICT_QUANT_SCHEME=1` rejects silent activation fallbacks
  `vllm/envs.py:95`, `vllm/envs.py:209`.
- Scale format is converted at load when the selected kernel needs it: vLLM
  requantizes FP32 block scales to UE8M0 for DeepGEMM, and SGLang converts an
  MXFP8 checkpoint to block FP8 (lossy) or serves a `[.., 32]` ue8m0 block-FP8
  weight as MXFP8
  `vllm/model_executor/layers/quantization/utils/fp8_utils.py:1114-1166`,
  `python/sglang/srt/layers/quantization/fp8.py:528-581`,
  `python/sglang/srt/layers/quantization/fp8_utils.py:1066-1075`.
- Both: a deterministic build may be slower because split-K and autotuned
  tiles are restricted; benchmark the deterministic path separately.

## 12. Failure Modes / Diagnostics

- Same prompt, different batch sizes, different tokens -> nondeterministic
  reduction; enable the batch-invariant mode and compare per-layer logits.
- KL grows with context length -> KV or attention quantization error
  accumulation; isolate by keeping KV BF16 and re-running.
- One layer dominates the error -> check its scale granularity and whether it
  was skipped by the precision policy.
- A quantized run is unexpectedly slow -> a strict/failure path fell back to
  BF16 dequant; check the kernel selection log and `VLLM_STRICT_QUANT_SCHEME`.

## 13. Performance Evidence

- No measured accuracy or performance number with
  `gpu/dtype/shape/metric/value` was produced for this page. The commit
  titles are 提交口径 only.
- Batch invariance for GPTQ
  [57371c4e28](https://github.com/vllm-project/vllm/commit/57371c4e283c65b348303829b7f515ea74a94fb2);
  ROCm batch invariance
  [e0317b28ce](https://github.com/vllm-project/vllm/commit/e0317b28ce3ba4c9bd2ff69d885e3f34688a6d71).
- SGLang deterministic block FP8 on ROCm
  [c2e95cec0d](https://github.com/sgl-project/sglang/commit/c2e95cec0db0f9ee067357f30341c2df62f745ca);
  SM12x FP8 batch invariance
  [a187006c24](https://github.com/sgl-project/sglang/commit/a187006c248259154c9707fa341ec260a9ca6d79).
- KL divergence BF16 vs FP8/INT4, GSM8K deltas, and deterministic-mode
  throughput penalty: 待验证.

## 14. Related Mechanisms

- requires: [Weight Quantization](weight-quantization.md) — scale granularity
  and packing determine the error budget.
- requires: [Activation Quantization](activation-quantization.md) — dynamic
  scales and clipping decide the activation error.
- uses: [Quantized Compute](quantized-compute.md) — accumulation dtype and
  epilogue placement.
- conflicts_with: [Kernel Fusion](../kernel-gpu/kernel-fusion.md) in
  deterministic mode; fused producers are disabled when bitwise parity is
  required.

## 15. Sources

- vLLM pinned code: `vllm/ir/tolerances.py`, `vllm/ir/op.py`,
  `vllm/ir/ops/layernorm.py`, `vllm/envs.py`,
  `vllm/model_executor/kernels/linear/base.py`,
  `vllm/model_executor/layers/quantization/fp8.py`, `auto_gptq.py`,
  `tests/quantization/`, `tests/model_executor/test_eagle_quantization.py`.
- SGLang pinned code: `python/sglang/srt/layers/quantization/fp8_utils.py`,
  `fp8_activation.py`, `python/sglang/srt/batch_invariant_ops/`,
  `test/registered/e2e/quantization/test_w8a8_quantization.py`.
