---
id: mechanism.quantization.compatibility
type: mechanism
domain: quantization
family: quantized-compute
title: Quantization Runtime Compatibility
aliases: [Kernel Backend Support, Quantization Fallback, Graph Compatibility, 量化兼容性]
frameworks: [vllm, sglang]
phases: [prefill, decode, cross-phase]
bottlenecks: [compute, kernel-launch]
scope: [engine, layer, gpu]
model_patterns: [dense, moe, mla]
priority: P1
verified_at: '2026-12-03'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: A quantization recipe is a tuple of decisions - checkpoint format, scale layout, kernel family, GPU architecture, KV dtype, adapter path, speculative draft - and each pair can be incompatible.
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# Quantization Runtime Compatibility

## 1. Problem

A quantization recipe is a tuple of decisions - checkpoint format, scale
layout, kernel family, GPU architecture, KV dtype, adapter path, speculative
draft - and each pair can be incompatible. The failure is late: a model loads,
then a layer silently dequantizes to BF16, a CUDA graph captures a kernel with
a different address, a LoRA adapter multiplies the wrong tensor, or a draft
rejects the target's quant config at startup. The mechanism is an explicit
compatibility contract: capability declarations checked at startup, a named
fallback with a visible cost, and layout conversion done once at load.

## 2. First Principles

- A method is usable only if `(checkpoint format, kernel, arch)` agree. The
  format decides the scale tensor shape; the kernel decides the required
  layout; the arch decides whether the MMA format exists.
- Fallback costs differ: a BF16 dequant restores weight bytes and loses the
  quantized win; a slower quantized kernel keeps the bytes but loses
  throughput. The fallback must be named and observable.
- Minimum capability (`SM89` for FP8, `SM100` for NVFP4 MMA) is necessary but
  not sufficient; `N`, `K`, block size, and group size still gate
  `can_implement`.
- CUDA graphs freeze addresses and shapes. A method that lazily allocates,
  repacks, or reads a host scalar on first `apply` captures a cold path or
  fails capture.

## 3. Mechanism

Declare capability next to the implementation, verify it before allocating the
KV pool and capturing graphs, and resolve every mismatch to one of three
outcomes: a supported alternative kernel, a named fallback with a logged
reason, or a startup error. The invariant: the layer that runs is the layer
that was selected and logged; no runtime branch changes the numeric format
after capture.

## 4. Algorithm / Dataflow

1. Parse the checkpoint config; apply platform `override_quantization_method`
   (e.g. an FP8 checkpoint spelled `compressed-tensors` on another platform).
2. `verify_quantization` checks the platform's supported-name list.
3. Build layers; `get_quant_method` applies mixed precision and returns the
   method or the unquantized fallback.
4. Select the kernel: capability, shape, dtype, and scale layout must satisfy
   `can_implement`.
5. Prepare the KV dtype/scale; check LoRA and spec-decode compatibility.
6. Capture CUDA graphs; every kernel/workspace must already be warm and
   statically addressed.

Steps 1-5 are startup; step 6 must not discover new incompatibilities.

## 5. Data Structures / Tensor Layout

- vLLM: `Platform.supported_quantization` is a per-platform name list;
  `verify_quantization` raises when the name is absent
  `vllm/platforms/interface.py:179`, `vllm/platforms/interface.py:1259-1264`.
- vLLM: `QuantizationConfig.get_min_capability()` returns the minimum compute
  capability, `get_supported_act_dtypes()` the activation dtypes, and
  `override_quantization_method()` the platform rename
  `vllm/model_executor/layers/quantization/base_config.py:148-213`.
- vLLM: `QuantKey` (element dtype + `ScaleDesc`) is the compatibility unit
  between a method and a linear kernel
  `vllm/model_executor/layers/quantization/utils/quant_utils.py:175-267`.
- vLLM: `BaseKVCacheMethod` adds `k_scale`/`v_scale` to attention layers,
  independent of the weight method
  `vllm/model_executor/layers/quantization/kv_cache.py:19-60`.
- SGLang: `get_supported_act_dtypes`, `get_min_capability`,
  `override_quantization_method`, and `get_quant_method` mirror the contract
  `python/sglang/srt/layers/quantization/base_config.py:185-287`.

## 6. Cost Model

- Fallback: BF16 dequant multiplies weight traffic by `16/b` and removes the
  tensor-core format; a slower quantized kernel may halve MMA throughput.
- Startup: capability checks are `O(1)`; layout conversion (Marlin repack,
  scale swizzle) is `O(N*K)` and runs once.
- Helps: heterogeneous fleets, FP8 on GPUs without FP8 MMA, per-expert scale
  layouts, LoRA on a quantized base, quantized drafts.

## 7. When It Helps / When It Does Not

- Helps: the same image on SM80/SM90/SM100 nodes; FP8 checkpoints on
  non-FP8-MMA GPUs; MoE checkpoints with per-expert scale layouts.
- Helps: LoRA on a quantized base and speculative decoding with a differently
  quantized draft.
- Does not help: one known-good GPU/checkpoint where the plumbing only adds
  startup time.

## 8. vLLM Implementation

- `register_quantization_config` adds an out-of-tree method to
  `QUANTIZATION_METHODS` and, at this pin, appends it to the platform's
  `supported_quantization`, so a plugin passes the same verification
  `vllm/model_executor/layers/quantization/__init__.py:65-113`.
  [32eb0da808](https://github.com/vllm-project/vllm/commit/32eb0da808ea162a2d6758ff0bd9bdd0934b5fd5)
- FP8 on a GPU without FP8 MMA falls back to a weight-only W8A16 kernel
  (Marlin or Humming on CUDA, the CPU W8A16 kernels on CPU) and logs the
  choice; it does not pretend to run W8A8. `VLLM_STRICT_QUANT_SCHEME=1`
  forbids the fallback. Marlin always runs 16-bit activations at this pin,
  and W4A8 uses Humming instead
  `vllm/model_executor/layers/quantization/fp8.py:267-275`,
  `vllm/model_executor/layers/quantization/fp8.py:390-395`,
  `vllm/model_executor/kernels/linear/scaled_mm/marlin.py:30-52`,
  `vllm/model_executor/kernels/linear/__init__.py:551-558`,
  `vllm/model_executor/layers/quantization/utils/quant_utils.py:362-392`,
  `docs/features/quantization/README.md:53-61`.
- LoRA on quantized models is supported: the LoRA linear wrapper asks the base
  layer for its `quant_method`; the adapter branch consumes the original
  activation (`requires_unquantized_input = True`), and a base layer without
  `quant_method` raises
  [1096717ae9](https://github.com/vllm-project/vllm/commit/1096717ae9e0b414ad625c1a12354dd1d949ffb1)
  `vllm/lora/layers/base_linear.py:75-76`,
  `vllm/lora/layers/base_linear.py:193-214`.
- KV data types are pluggable: `BaseKVCacheMethod` loads `k_scale`/`v_scale`,
  and the attention runtime resolves the KV dtype per layer
  `vllm/model_executor/layers/quantization/kv_cache.py:19-60`.
  [9499c949be](https://github.com/vllm-project/vllm/commit/9499c949be17a8a10ac4176a33843e82469d2ff5),
  [8530a778f7](https://github.com/vllm-project/vllm/commit/8530a778f78dc7cd9a31e108ebc035c4b27ceb3c)
- Speculative draft quantization is resolved separately via
  `get_draft_quant_config`/`map_draft_quant_config`
  `vllm/model_executor/models/utils.py:1166-1210`,
  `tests/model_executor/test_eagle_quantization.py:1-40`.
- `VLLM_STRICT_QUANT_SCHEME` upgrades an activation-key fallback to an error
  `vllm/envs.py:209`.
  [9f2aee118e](https://github.com/vllm-project/vllm/commit/9f2aee118e02c30405611c41f60f5318ee51d158)

## 9. SGLang Implementation

- The registry is platform-conditional: `mxfp4` only on CPU/CUDA/gfx95/XPU,
  GPTQ maps to `GPTQAscendConfig` (NPU), `CPUGPTQConfig` (CPU), `GPTQConfig`
  (HIP), `GPTQXPUConfig`/`AWQXPUConfig` (XPU)
  `python/sglang/srt/layers/quantization/__init__.py:106-173`.
- GPTQ and AWQ are enabled for XPU INT4 dense linear with separate config
  classes, so the checkpoint geometry stays and only the kernel changes
  `python/sglang/srt/layers/quantization/gptq/gptq.py:467-498`,
  `python/sglang/srt/layers/quantization/awq/awq.py:333-360`.
  [fbdec2855a](https://github.com/sgl-project/sglang/commit/fbdec2855a6b47fd2139ba7c2105c46797ebc8cc)
- MXFP4 on Intel XPU uses the XPU grouped GEMM that consumes packed
  e2m1+ue8m0 g32; other backends reject the method instead of upcasting
  `python/sglang/srt/layers/quantization/__init__.py:100-111`.
  [72078cd7f5](https://github.com/sgl-project/sglang/commit/72078cd7f5169cb82e6b25ac38309c51e794214d)
- LoRA on quantized MoE carries a `MarlinMoeQuantInfo` with packed weights,
  scales, zero points, global scales, and expert map
  `python/sglang/srt/lora/lora_moe_runner_marlin.py:64-135`.
  [8642dbe416](https://github.com/sgl-project/sglang/commit/8642dbe41601fd6a9cf5ba7f5667b8fc648b9bfd)
- Speculative DFlash refuses to slice a fused QKV weight when its
  `quant_method` is not `UnquantizedLinearMethod`, and uses a quantized
  lm_head under capture only when the target's logits path runs the same
  kernel `python/sglang/srt/speculative/dflash_utils.py:910-923`,
  `python/sglang/srt/speculative/dflash_worker_v2.py:1299-1347`.
- A draft keeps the quant config its class declares; startup refuses if the
  pre-load KV dtype disagrees with the loaded config
  `test/registered/unit/models/test_draft_kept_quant_config.py:1-30`.
- KV dtype choices are a separate registry (`fp8_e5m2`, `fp8_e4m3`, `mxfp8`,
  `int8`, `nvfp4`, `fp4_mx_block16`)
  `python/sglang/srt/arg_groups/choices.py:74-85`,
  `python/sglang/srt/layers/quantization/kv_cache.py:1-83`.

## 10. Comparison

- vLLM's compatibility unit is the `QuantKey` plus the kernel's
  `can_implement`; SGLang's is the `KernelSpec` capability set plus the
  `BaseFusedOp` eligibility gate.
- vLLM keeps KV dtype pluggable through `BaseKVCacheMethod` and per-layer
  resolution; SGLang exposes a KV dtype registry and a ported
  `BaseKVCacheMethod`.
- Both resolve the draft's quantization separately and test draft/target
  agreement before allocating KV.
- Both support LoRA on quantized bases: vLLM through the LoRA wrapper's
  `_get_quant_method`, SGLang through a quant-info object.
- vLLM exposes strict mode to fail closed; SGLang fails closed through
  registry membership and runner compatibility checks.

## 11. Configuration / Compatibility

- vLLM: the platform's `supported_quantization` list is the first gate;
  `get_min_capability` the second; `--quantization` must appear in both
  `vllm/model_executor/layers/quantization/__init__.py:11-40`,
  `vllm/platforms/interface.py:1259-1264`.
- vLLM: a deprecated method (only `fbgemm_fp8` at this pin) also needs
  `--allow-deprecated-quantization`
  `vllm/model_executor/layers/quantization/__init__.py:57-58`,
  `vllm/config/model.py:1613-1614`.
- vLLM: `--linear-backend` and the `KernelConfig.linear_backend_per_quant`
  field (supplied through `--kernel-config`) override selection but are still
  subject to `can_implement`
  `vllm/config/kernel.py:448-505`, `vllm/engine/arg_utils.py:771,1938`.
- SGLang: `--quantization` and `--kv-cache-dtype` are independent; the GEMM/
  MoE runner flags choose the kernel after the method is resolved
  `python/sglang/srt/arg_groups/choices.py:37-90`,
  `python/sglang/srt/arg_groups/choices.py:203-249`.
- Both: capture after every quant kernel is warm and every derived buffer is
  allocated; otherwise the graph captures a cold path.
- Both: a checkpoint's `quant_method` and the CLI `--quantization` must agree.

## 12. Failure Modes / Diagnostics

- "quantization is currently not supported" -> name absent from the
  platform's list; check the platform plugin and the checkpoint.
- Model runs but is 2-4x slower -> silent BF16 dequant fallback; enable strict
  mode and inspect the selected kernel log.
- Capture fails only with quantization -> a first-call allocation, host scalar
  read, or lazy repack; move it to `process_weights_after_loading`.
- LoRA output wrong only on a quantized base -> adapter applied to the packed
  weight or wrong scale; check the wrapper's quant-method branch.
- Speculative decode rejects/corrupts output -> draft quant/KV dtype mismatch.

## 13. Performance Evidence

- No measured compatibility/fallback number with
  `gpu/dtype/shape/metric/value` was produced. Commit titles are 提交口径 only.
- LoRA on quantized models
  [1096717ae9](https://github.com/vllm-project/vllm/commit/1096717ae9e0b414ad625c1a12354dd1d949ffb1);
  pluggable KV data types
  [9499c949be](https://github.com/vllm-project/vllm/commit/9499c949be17a8a10ac4176a33843e82469d2ff5).
- SGLang XPU INT4 dense
  [fbdec2855a](https://github.com/sgl-project/sglang/commit/fbdec2855a6b47fd2139ba7c2105c46797ebc8cc);
  XPU MXFP4
  [72078cd7f5](https://github.com/sgl-project/sglang/commit/72078cd7f5169cb82e6b25ac38309c51e794214d).
- Supported quantized kernel vs fallback throughput, graph replay latency, and
  LoRA-on-quantized serving cost: 待验证.

## 14. Related Mechanisms

- requires: [Weight Quantization](weight-quantization.md) — the method and
  checkpoint format being checked.
- requires: [Quantized Compute](quantized-compute.md) — the kernel that must
  implement the shape and scale layout.
- uses: [Kernel Dispatch](../kernel-gpu/kernel-dispatch.md) — capability and
  shape filters.
- uses: [CUDA Graph](../graph-compile/cuda-graph.md) — capture imposes static
  addresses and warm kernels.

## 15. Sources

- vLLM: `vllm/platforms/interface.py`,
  `vllm/model_executor/layers/quantization/__init__.py`, `base_config.py`,
  `kv_cache.py`, `vllm/lora/layers/base_linear.py`, `vllm/config/kernel.py`, `vllm/envs.py`.
- SGLang: `python/sglang/srt/layers/quantization/` (registry,
  `base_config.py`, `kv_cache.py`, `gptq/`, `awq/`),
  `python/sglang/srt/speculative/dflash_utils.py`.
