---
id: mechanism.quantization.weight
type: mechanism
domain: quantization
family: weight-quant
title: Weight Quantization
aliases: [INT4 Weight-only, INT8 Weight-only, AWQ, GPTQ, FP8 Weight, FP4 Weight, 权重量化]
frameworks: [vllm, sglang]
phases: [prefill, decode]
bottlenecks: [hbm-capacity, hbm-bandwidth]
scope: [operator, layer, gpu]
model_patterns: [dense, moe, mla]
priority: P0
verified_at: '2026-12-03'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: At decode, a batch of `T` tokens reads every weight matrix once per forward, and the kernel is a GEMV whose traffic is the weight bytes.
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# Weight Quantization

## 1. Problem

At decode, a batch of `T` tokens reads every weight matrix once per forward,
and the kernel is a GEMV whose traffic is the weight bytes. The operator sees
TPOT scale with checkpoint precision rather than batch size, and the weight
pool squeeze the KV pool. A quantized checkpoint replaces `W` with packed
low-bit words plus scales (and optionally zeros), cutting bytes at the cost of
dequant arithmetic and a stricter layout contract.

## 2. First Principles

- Weight traffic per token step is `B_w = sum_l N_l*K_l*(b/8)` bytes; a
  group-wise scheme adds `16/group_size` bits per weight for FP16 scales and
  the same again for zero points.
- A GEMV has arithmetic intensity `2*N*K / (N*K*b/8) = 16/b` FLOP/byte; at
  `b=4` it is 4 FLOP/byte, far below the ridge point, so decode is bandwidth-
  bound and byte reduction translates almost linearly.
- At prefill the same weights feed `T` rows, so intensity is `16*T/b`; a large
  prefill can be compute-bound and the tensor-core format matters more.
- Scale granularity is a traffic/accuracy knob: per-tensor, per-channel,
  per-group (`N*K/g`), block (`ceil(N/bn)*ceil(K/bk)`). Finer granularity
  costs scale bytes and forces a block-scaled GEMM.
- INT4 packs 8 values per int32, so `K` must divide by the pack factor or the
  loader pads and the kernel reads padding.

## 3. Mechanism

Store each matrix in a low-bit format with the smallest scale set the
checkpoint provides, pack values in the checkpoint's word order, and convert
once at load into the compute kernel's order. The invariant: the dequantized
value is `q * scale` (minus `zero * scale`), and loader and kernel agree on
bit order, pack axis, scale shape, and padding.

## 4. Algorithm / Dataflow

1. Parse `quantization_config`/`--quantization`; resolve per-layer exceptions
   to the unquantized method.
2. `create_weights` allocates packed parameters for the rank's shard and
   attaches the checkpoint weight loader.
3. The loader copies checkpoint tensors shard by shard, validating dtype,
   shape, and packing axis.
4. `process_weights_after_loading` transposes to the kernel layout, repacks
   AWQ bit order to the standard MPLinearKernel order, permutes the selected
   kernel's scales, pads rows/columns, and frees checkpoint-only tensors.
5. `apply` quantizes the activation (W8A8) and launches the quantized GEMM.

Steps 1-4 are host-side; step 5 is the steady-state GPU path and must be
CUDA-graph safe.

## 5. Data Structures / Tensor Layout

- vLLM GPTQ: `qweight` is `[K/pack, N]` int32; `qzeros` is
  `[K/group, N/pack]` and `scales` is `[K/group, N]`; `pack_factor = 32 // weight_bits`
  `vllm/model_executor/layers/quantization/auto_gptq.py:155`,
  `vllm/model_executor/layers/quantization/auto_gptq.py:406-459`.
- vLLM AWQ packs along the output dim with a non-standard bit order; the
  loader converts it to the GPTQ-like `[K/pack, N]` layout
  `vllm/model_executor/layers/quantization/auto_awq.py:102-174`.
- vLLM FP8: `weight [N,K]` e4m3 plus per-tensor/channel scale or
  `weight_scale_inv [ceil(N/128), ceil(K/128)]`
  `vllm/model_executor/layers/quantization/fp8.py:301-379`.
- vLLM MXFP4/NVFP4: `e2m1` packed 2-per-byte with `e8m0` block scales, plus a
  global scale for NVFP4
  `vllm/model_executor/layers/quantization/mxfp4.py:631-862`,
  `vllm/model_executor/layers/quantization/modelopt.py:770`.
- vLLM parameter classes encode sharding: `PackedvLLMParameter` carries
  `packed_factor`/`packed_dim`, `GroupQuantScaleParameter` shards by group,
  `ChannelQuantScaleParameter` by channel, `BlockQuantScaleParameter` by block
  `vllm/model_executor/parameter.py:232-380`.
- SGLang FP8 block: `weight [N,K]` e4m3, `weight_scale_inv` with
  `block_n, block_k` from `weight_block_size`
  `python/sglang/srt/layers/quantization/fp8.py:736-762`.
- SGLang INT8 block requires an int8-serialized checkpoint and dynamic
  activations `python/sglang/srt/layers/quantization/blockwise_int8.py:139-221`.

## 6. Cost Model

- Compute: dequant inside the GEMM is `O(T*N*K)`; tensor cores fold it into
  the operand load, so the marginal cost is small for large groups.
- Memory: weights `N*K*b/8`; scales `N*K/group*2` bytes plus zeros for
  asymmetric; W8A8 adds `T*K` activation bytes. Under TP the packed shard and
  scales move with the layer; uneven shards force padding.
- Helps: decode with small `T`, weight-bound models, any layer where
  `N*K*b/8` dominates the roofline.

## 7. When It Helps / When It Does Not

- Helps: dense/MoE linears at decode; FP8 on Ada/Hopper/Blackwell tensor
  cores and FP4 on Blackwell; checkpoints already serialized in the target
  format; a
  capacity-limited deployment where freed bytes become KV blocks.
- Does not help: `lm_head`, first/last layers, routers that must stay high
  precision; hardware without the matching MMA where the fallback reads BF16.

## 8. vLLM Implementation

- The registry is a `Literal` of accepted names plus a lazy import map;
  out-of-tree methods register through `register_quantization_config` and are
  appended to `QUANTIZATION_METHODS`
  `vllm/model_executor/layers/quantization/__init__.py:11-89`.
  [32eb0da808](https://github.com/vllm-project/vllm/commit/32eb0da808ea162a2d6758ff0bd9bdd0934b5fd5)
- `QuantizationConfig.get_quant_method` returns a per-layer method;
  `resolve_quant_method` overlays online quantization on the checkpoint
  method `vllm/model_executor/layers/quantization/base_config.py:215-311`.
- FP8 `create_weights` allocates the serialized or unquantized parameter and
  the scale/`weight_scale_inv`; `process_weights_after_loading` requantizes
  non-FP8 checkpoints and canonicalizes to `(K,N)` for Marlin
  `vllm/model_executor/layers/quantization/fp8.py:301-432`.
- GPTQ allocates `PackedvLLMParameter` `qweight` (`packed_dim=0`), shards
  `qzeros`/`scales` by group, and retires symmetric `qzeros`
  `vllm/model_executor/layers/quantization/auto_gptq.py:348-510`.
  [fa2a33b893](https://github.com/vllm-project/vllm/commit/fa2a33b893d8ede4234911f912738ade601738ac)
- AWQ converts output-dim packing/bit order into standard input-dim packing,
  then hands the standardized layout to the selected mixed-precision kernel
  (`Machete` on SM90, otherwise `Marlin`/`Conch`/`Exllama`)
  `vllm/model_executor/layers/quantization/auto_awq.py:107-174`,
  `vllm/model_executor/layers/quantization/auto_awq.py:454`,
  `vllm/model_executor/kernels/linear/__init__.py:567-576`.
  [8d4f54966c](https://github.com/vllm-project/vllm/commit/8d4f54966cdb8f1d0768fbe5319e400047877a3d)
- The FP8-Marlin path is the compatibility fallback for GPUs without native
  FP8 MMA; it keeps the FP8 weight bytes but executes 16-bit activations
  `vllm/model_executor/layers/quantization/fp8.py:267-275`,
  `vllm/model_executor/layers/quantization/fp8.py:390-395`,
  `vllm/model_executor/kernels/linear/scaled_mm/marlin.py:30-52`,
  `docs/features/quantization/README.md:44`.
  [889da130e7](https://github.com/vllm-project/vllm/commit/889da130e747b1382268ed428352f2e73e51a30b),
  [ff9b7d3ae3](https://github.com/vllm-project/vllm/commit/ff9b7d3ae3abb3f71cffba5e2bc1ff5d2c4f33c5)
- On CUDA, NVFP4 checkpoints select FlashInfer CuTeDSL first, then FlashInfer
  CUTLASS/B12X; the weight-only W4A16 entries (including Marlin) are explicit
  fallbacks, not preferences
  `vllm/model_executor/kernels/linear/__init__.py:624-632`.
- When Marlin is the selected mixed-precision kernel, support is decided by
  `check_marlin_supported` and the scale layout is produced by
  `marlin_permute_scales`
  `vllm/model_executor/layers/quantization/utils/marlin_utils.py:153`,
  `vllm/model_executor/layers/quantization/utils/marlin_utils.py:519`.

## 9. SGLang Implementation

- The registry maps method names to config classes and is extended per
  platform (CPU/NPU/HIP/XPU/MPS) before `get_quantization_config`
  `python/sglang/srt/layers/quantization/__init__.py:60-199`.
- `QuantizationConfig` exposes `create_weights`, `apply`,
  `process_weights_after_loading`, `get_quant_method`, and
  `is_linear_unquantized`
  `python/sglang/srt/layers/quantization/base_config.py:24-163`,
  `python/sglang/srt/layers/quantization/base_config.py:275-303`.
- AWQ/GPTQ are split into `schemes` (checkpoint geometry) and methods (kernel
  call). On NVIDIA a checkpoint auto-upgrades to `awq_marlin`/`gptq_marlin`
  when Marlin can implement it and the user did not pass `awq`/`gptq`
  explicitly; the same geometry targets CPU AMX, XPU, or Ascend through
  per-platform configs
  `python/sglang/srt/layers/quantization/awq/awq.py:448-473`,
  `python/sglang/srt/layers/quantization/gptq/gptq.py:622-648`,
  `python/sglang/srt/layers/quantization/awq/schemes/awq_marlin.py:19`,
  `python/sglang/srt/layers/quantization/gptq/schemes/gptq_marlin.py:29`.
  [577dbc4ab9](https://github.com/sgl-project/sglang/commit/577dbc4ab9761ba1f0548e97fa83ca4b70eb134b),
  [e33bbbb467](https://github.com/sgl-project/sglang/commit/e33bbbb467e45680f44869801ff2d087e6e354fa)
- FP8 allocates `weight` and `weight_scale_inv`; the block path validates
  `N`/`K` divisibility and `process_weights_after_loading_block_quant`
  prepares the DeepGEMM/FlashInfer/CUTLASS scale layout. When the
  compatibility Marlin fallback is selected (auto-enabled on SM80-88), the
  common Marlin branch runs after the block path and
  `prepare_fp8_layer_for_marlin` converts block scales to group-wise scales
  before the repack
  `python/sglang/srt/layers/quantization/fp8.py:736-762`,
  `python/sglang/srt/layers/quantization/fp8.py:763-1226`,
  `python/sglang/srt/layers/quantization/fp8.py:1227-1391`,
  `python/sglang/srt/layers/quantization/marlin_utils_fp8.py:150-176`,
  `python/sglang/srt/layers/quantization/fp8_utils.py:3506-3512`.
- INT8 block-wise weights were added for DeepSeek V3/R1-style checkpoints,
  requiring int8 serialization and dynamic activations
  `python/sglang/srt/layers/quantization/blockwise_int8.py:39-245`.
  [1a6e97577a](https://github.com/sgl-project/sglang/commit/1a6e97577acb017fa9c25daf8a533969e941aa09)
- MXFP4 creates packed `e2m1` weights and `e8m0` scales and repacks per MoE
  runner `python/sglang/srt/layers/quantization/mxfp4.py:270-348`,
  `python/sglang/srt/layers/quantization/mxfp4.py:411-607`.
- On CUDA, NVFP4 runs through `--fp4-gemm-backend auto`: FlashInfer CuTeDSL
  on SM100, the Marlin W4A16 compatibility fallback on SM80-SM90, and
  FlashInfer CUTLASS otherwise
  `python/sglang/srt/arg_groups/fields/exec_.py:335-342`,
  `docs/docs/advanced_features/quantization.mdx:299-331`.
- Block-quantized FP8 MoE experts are served as W8A16 on Marlin when the
  Marlin runner is selected
  [5c165be56f](https://github.com/sgl-project/sglang/commit/5c165be56fb75343179962ea340c565e724cd58f)
  `python/sglang/srt/layers/quantization/marlin_utils_fp8.py:196-235`.
- Mixed precision uses `is_layer_skipped` over `ignored_layers`; the package
  moved into `srt/layers/quantization`
  `python/sglang/srt/layers/quantization/utils.py:107-160`,
  `python/sglang/srt/layers/quantization/fp8.py:390-402`.
  [874fc07d9b](https://github.com/sgl-project/sglang/commit/874fc07d9bbbb714a71e5d4cbe5e005a885168ef)

## 10. Comparison

- vLLM selects a typed kernel (`FP8ScaledMMLinearKernel`, `MxFp4LinearKernel`)
  inside `vllm/model_executor/kernels/linear`; SGLang keeps the method in
  `srt/layers/quantization` and selects the GEMM runner inside `apply`
  `vllm/model_executor/kernels/linear/mxfp4/base.py:31`.
- vLLM encodes sharding declaratively in parameter classes; SGLang computes
  per-rank shapes in `create_weights` and uses `weight_loader_v2`.
- Both treat `modules_to_not_convert`/`ignored_layers` as first-class mixed
  precision and support FP8, INT4 GPTQ/AWQ, MXFP4, and NVFP4; blockwise W8A8
  INT8 is SGLang-only, while vLLM's INT8 paths include per-tensor/per-channel
  W8A8 and modelopt per-block INT8 weight-only
  `vllm/model_executor/layers/quantization/compressed_tensors/schemes/compressed_tensors_w8a8_int8.py:24-62`,
  `vllm/model_executor/layers/quantization/modelopt.py:1722-1723,1931-1981`,
  `python/sglang/srt/layers/quantization/blockwise_int8.py:39-245`.
- Both require the post-load layout to be final before CUDA-graph capture.

## 11. Configuration / Compatibility

- vLLM: `--quantization <name>` accepts the registry literal;
  `quantization_config` is used when absent; `ignored_layers`/
  `modules_to_not_convert` select mixed precision
  `vllm/model_executor/layers/quantization/fp8.py:160-199`.
- vLLM: FP8 needs FP8 MMA; otherwise it falls back to a weight-only W8A16
  kernel (Marlin or Humming on CUDA, the CPU W8A16 kernels on CPU) with a
  warning, and `VLLM_STRICT_QUANT_SCHEME=1` forbids the fallback.
  `cutlass_scaled_mm_supports_fp8` gates the native path
  `vllm/model_executor/layers/quantization/utils/w8a8_utils.py:11-40`,
  `vllm/model_executor/kernels/linear/scaled_mm/marlin.py:30-52`,
  `vllm/model_executor/kernels/linear/__init__.py:551-558`,
  `vllm/model_executor/layers/quantization/utils/quant_utils.py:362-392`,
  `docs/features/quantization/README.md:53-61`.
- SGLang: `--quantization` accepts `awq`, `gptq_marlin`, `awq_marlin`, `fp8`,
  `mxfp8`, `w8a8_int8`, `w8a8_fp8`, `mxfp4`, `modelopt*`, `quark*`,
  `compressed-tensors`, `auto-round`, `humming`
  `python/sglang/srt/arg_groups/choices.py:37-78`. Plain `gptq` is not
  registered on CUDA at this pin (use `gptq_marlin`); the name remains for
  HIP/CPU/XPU/NPU
  `python/sglang/srt/layers/quantization/__init__.py:60-160`.

## 12. Failure Modes / Diagnostics

- `size mismatch for qweight` -> `pack_factor`/group size differs from config;
  check `bits`, `group_size`, `packed_dim`.
- Garbage logits with plausible shapes -> AWQ bit order not converted, or
  `qzeros` retired on an asymmetric checkpoint; compare one layer's dequant
  against the reference.
- Scale count mismatch under TP -> scales sharded on the wrong axis.
- Marlin "unsupported" -> capability below SM80, unsupported group size, or
  `N`/`K` not divisible by the tile.
- OOM after load -> checkpoint-only tensors not freed, or an ignored layer
  stayed BF16.

## 13. Performance Evidence

- No measured weight-quantization number with `gpu/dtype/shape/metric/value`
  was produced. The commit title below is 提交口径 only.
- FP8-Marlin weight-only fallback
  [889da130e7](https://github.com/vllm-project/vllm/commit/889da130e747b1382268ed428352f2e73e51a30b).
- Decode TPOT INT4 vs BF16, prefill throughput change from FP8 weights, and
  realized concurrency gain: 待验证 (need `gpu/model/T/context`).

## 14. Related Mechanisms

- requires: [Weight Loading](../weight-memory/weight-loading.md) — the
  sharded checkpoint and `weight_loader` contract.
- uses: [Quantized Compute](quantized-compute.md) — the GEMM consuming the
  packed weight.

## 15. Sources

- vLLM: `vllm/model_executor/layers/quantization/` (`__init__.py`,
  `base_config.py`, `auto_awq.py`, `auto_gptq.py`, `fp8.py`, `mxfp4.py`,
  `modelopt.py`, `utils/marlin_utils.py`), `vllm/model_executor/parameter.py`.
- SGLang: `python/sglang/srt/layers/quantization/` (registry, `base_config.py`,
  `fp8.py`, `blockwise_int8.py`, `awq/`, `gptq/`, `mxfp4.py`,
  `modelopt_quant.py`, `utils.py`).
