---
id: mechanism.kernel-gpu.gemm
type: mechanism
domain: kernel-gpu
family: gemm
title: GEMM and GEMV
aliases: [Matrix Multiplication, Tiling, Split-K, Grouped GEMM, Small-M GEMM, 矩阵乘]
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
description: 'Every linear layer is a matrix multiplication, and its shape changes by an order of magnitude between phases: prefill has `M` in the thousands, decode has `M = T` tokens (often 1-64).'
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# GEMM and GEMV

## 1. Problem

Every linear layer is a matrix multiplication, and its shape changes by an
order of magnitude between phases: prefill has `M` in the thousands, decode
has `M = T` tokens (often 1-64). A single `torch.mm`/cuBLAS call leaves
tensor cores idle at small `M`, while a naive tiling wastes bandwidth at large
`M`. The operator sees prefill GEMM-bound with low achieved TFLOPs, decode
GEMM launches whose duration is close to the launch overhead, or a small-M
shape that falls into a kernel tuned for a different tile. The mechanism is
shape-aware tiling plus the split-K/small-M/persistent/grouped variants that
keep the tensor cores fed across that range.

## 2. First Principles

- A GEMM computes `C[M,N] = A[M,K] @ B[K,N]` (or `A @ B^T` for row-major
  weights `[N,K]`) with `2*M*N*K` FLOPs and `M*K + K*N + M*N` element
  accesses. Arithmetic intensity grows with `M`; at `M=1` the weight read
  dominates.
- Tiling: a CTA computes a `BLOCK_M x BLOCK_N` output tile over `K` steps.
  `BLOCK_M*BLOCK_N` must be large enough to amortize the `A`/`B` loads, and
  the shared-memory footprint must fit the pipeline stages.
- Split-K: for small `M` and large `K`, one CTA per output tile cannot fill
  the SMs; splitting `K` across CTAs and reducing partials increases
  parallelism at the cost of a reduction pass.
- Persistent GEMM: one resident CTA loops over output tiles, removing the
  per-tile launch/scheduling cost and keeping weights in cache; it needs a
  tile scheduler and static workspace.
- Grouped GEMM: one kernel iterates `(group, m-tile, n-tile)` with per-group
  `M` and weight pointers; it replaces `E` launches and is the MoE expert
  kernel.
- Batched GEMM: many independent `[M,N,K]` products with a batch stride; used
  for attention and multi-head projections.
- MMA/WGMMA/TMA: the instruction and data-movement generation decides the
  attainable rate; TMA loads tiles asynchronously and frees registers for the
  MMA pipeline.
- Small-M: at `M <= 16` a SIMT/GEMV kernel often beats a tile-based MMA
  kernel because the MMA wastes most of its `BLOCK_M` rows.

## 3. Mechanism

Partition the output into tiles, stage the operands into shared memory with
an asynchronous pipeline, run the MMA over the K loop, and write the epilogue.
Choose the partition from `(M, N, K, dtype, arch)`: large `M` uses a regular
tile; small `M` uses split-K, a skinny tile, or a GEMV; MoE uses a grouped
scheduler; attention uses a batched kernel. The invariant: the tiling covers
every output element exactly once, and any split-K partials are reduced
before the output is consumed.

## 4. Algorithm / Dataflow

1. Compute the problem shape and pick a kernel/tactic: tile sizes, warps,
   stages, split-K factor, or grouped/batched variant.
2. Prologue: build the tile scheduler; for grouped GEMM, build
   `expert_offsets`/`problem_sizes`.
3. Mainloop: async-copy `A` tile and `B` tile for each `K` block; issue MMA;
   rotate the stage buffers.
4. Split-K: each CTA writes a partial to a workspace; a reduction kernel
   sums partials (or atomically accumulates).
5. Epilogue: add bias, apply scales, activation, or quantization; store `C`.

The K loop is the only serial dependency inside a CTA; tiles and split-K
CTAs are independent and are the parallel boundary.

## 5. Data Structures / Tensor Layout

- Unquantized weights are `[N, K]` row-major (vLLM `ModelWeightParameter`),
  so the GEMM is `x @ W^T`; `torch.nn.functional.linear` handles the
  transpose `vllm/model_executor/layers/linear.py:169-238`.
- vLLM's `MMLinearKernel` extracts typed `Params` (`weight`, `weight_scale`,
  `input_scale`) from the layer and passes them to a kernel-specific
  `apply_weights` `vllm/model_executor/kernels/linear/base.py:42-180`,
  `vllm/model_executor/kernels/linear/base.py:296-303`.
- vLLM's skinny-GEMM plan is keyed by `(N, K)` and stored on the layer as
  `use_skinny_gemm`; the op chooses its config from the runtime token count
  `vllm/model_executor/layers/utils.py:674-710`,
  `vllm/model_executor/kernels/linear/cute_dsl/skinny_gemm.py:20-100`.

## 6. Cost Model

- FLOPs: `2*M*N*K`; at tensor-core rate `R`, compute time is
  `2*M*N*K/R`.
- Memory: `M*K*b_a/8 + K*N*b_w/8 + M*N*b_c/8`; at decode `K*N` dominates.
- Tiling waste: `ceil(M/BLOCK_M)*BLOCK_M` rows and
  `ceil(N/BLOCK_N)*BLOCK_N` columns; a `BLOCK_M=128` kernel on `M=1` wastes
  127/128 of its MMA lanes.

## 7. When It Helps / When It Does Not

- Helps: prefill of dense models (`M` thousands) with `BLOCK_M=128/256`,
  `BLOCK_N=128/256`, multi-stage TMA; decode with a skinny/GEMV kernel.
- Helps: MoE with grouped GEMM when `E_local` is large and per-expert `M` is
  small; batched GEMM for attention heads.

## 8. vLLM Implementation

- `UnquantizedLinearMethod` dispatches to a backend-specific callable chosen
  once at construction: ROCm, CPU, CUDA, FlashInfer BF16, or the default
  `torch.nn.functional.linear`; batch-invariant mode replaces it with
  `linear_batch_invariant`
  `vllm/model_executor/layers/linear.py:169-238`,
  `vllm/model_executor/layers/utils.py:932-964`.
- `cuda_unquantized_gemm` uses `torch.ops.vllm.cuda_skinny_unquantized_gemm`
  when the layer has a skinny plan and `x` is 2D, otherwise
  `F.linear`; the op picks its config from the token count at runtime
  `vllm/model_executor/layers/utils.py:693-710`.
- The FP8/INT8 linear kernel abstraction has a common `LinearKernel` base
  (`is_supported`, `can_implement`, `supports_batch_invariance`,
  `process_weights_after_loading`) and a per-platform ordered candidate list
  [2409a8f844](https://github.com/vllm-project/vllm/commit/2409a8f844e9af4664e604c39c9846846c770f14)
  `vllm/model_executor/kernels/linear/base.py:121-180`,
  `vllm/model_executor/kernels/linear/__init__.py:474-549`.
- The kernel abstraction directory was reorganized so scaled-MM, MXFP8,
  NVFP4, MXFP4, and mixed-precision kernels live under one `kernels/linear`
  tree [6af03f2394](https://github.com/vllm-project/vllm/commit/6af03f2394b54e95440945d2659a8120288b21ea)
  `vllm/model_executor/kernels/linear/__init__.py:1-40`.

## 9. SGLang Implementation

- Dense linears are thin: `ColumnParallelLinear.forward` and
  `RowParallelLinear.forward` call `quant_method.apply`, so the method owns
  the GEMM choice and the TP shard is already applied
  `python/sglang/srt/layers/linear.py:607-630`,
  `python/sglang/srt/layers/linear.py:1737-1770`.
- On CUDA, `--bf16-gemm-backend auto` selects the CuTeDSL TGV BF16 GEMM on
  SM100/SM103 (the `torch`/cuBLAS path when deterministic inference is on);
  SM12x low-M projections use the SM12x GEMV, and other shapes use cuBLAS
  `python/sglang/srt/layers/quantization/unquant.py:480-585`,
  `python/sglang/srt/layers/quantization/unquant.py:1157-1182`,
  `python/sglang/srt/arg_groups/fields/exec_.py:344-351`.
- `UnquantizedLinearMethod` also has platform small-M variants: TLX GEMM
  behind `SGLANG_USE_TLX_GEMM` on gfx95, gfx950 row-major/tiled GEMMs and
  AITER, Intel AMX, and finally the generic path; the weight is
  pre-transformed at load for each variant
  `python/sglang/srt/layers/quantization/unquant.py:1096-1182`.
- `tiny_gemm_bf16` is a SIMT + `mma.sync` kernel keyed by `(N, K, arch)`,
  used for router/head-sized matrices where a full tile would be mostly
  padding [b09bda75c8](https://github.com/sgl-project/sglang/commit/b09bda75c89a88263811a49e13adeef7a7aa8bf7)
  `python/sglang/kernels/ops/gemm/tiny_gemm.py:54-160`.
- The unified tiny GEMM replaced the model-specific `dsv3_router_gemm`,
  removing a per-model kernel while keeping the small-M schedule
  [cb6dd58fbe](https://github.com/sgl-project/sglang/commit/cb6dd58fbeca2df1fce2c6ca90c4553aec099f60)
  `python/sglang/kernels/ops/gemm/tiny_gemm.py`.
- With the opt-in `--bf16-gemm-backend gemv`, Hopper BF16 GEMV and tiny GEMV
  are selected only when `(m, n, k)` matches their supported envelope, so
  decode does not fall into a tile GEMM; `auto` leaves SM90 on cuBLAS
  [5bf10d4c79](https://github.com/sgl-project/sglang/commit/5bf10d4c79a55a12f4503a1e03407e5cab9215f1)
  `python/sglang/srt/arg_groups/fields/exec_.py:344-351`,
  `python/sglang/srt/layers/quantization/unquant.py:726-746`,
  `python/sglang/kernels/ops/gemm/hopper_bf16_gemv.py:57-85`,
  `python/sglang/kernels/ops/gemm/hopper_bf16_tiny_gemv.py:28-40`.
- Block FP8 GEMM has a split-K reduction (`_reduce_block_fp8_split_k`) inside
  the Hopper swap-AB variant; the split-K partials are reduced before the
  epilogue `python/sglang/kernels/ops/gemm/fp8_kernel.py:150-281`.
- Tuned per-shape block-FP8 configs (`BLOCK_M/N/K`, warps, stages) are used
  when the runtime shape matches, replacing the generic heuristic
  [732cd768c6](https://github.com/sgl-project/sglang/commit/732cd768c695b42dfd79f902e58d679ad2728820)
  `python/sglang/kernels/ops/gemm/fp8_kernel.py:391-506`.
- Dense BF16 GEMMs have CuTe-DSL and split-K epilogue variants for SM100,
  selected by shape; the split-K epilogue can scatter/reduce into the
  communication buffer
  `python/sglang/kernels/ops/gemm/cutedsl_bf16_gemm.py:88-120`,
  `python/sglang/kernels/ops/gemm/dense_bf16_gemm_sm100_splitk_epilogue.py:72-180`.
- BF16 split-K partials are a reusable primitive
  (`bf16_splitk_gemm_partials`) so the reduction can be fused with the
  downstream op `python/sglang/kernels/ops/gemm/bf16_splitk_gemm.py:15-75`.
- GPTQ Marlin is exposed as `gptq_marlin_gemm` through
  `sglang.kernels.ops.gemm.gptq_marlin`, so INT4 decode uses the same
  packed-weight contract as the quant method
  `python/sglang/kernels/ops/gemm/gptq_marlin.py:20-80`.
- The GEMM op group is a facade: `fp8_scaled_mm`, `dual_gemm_swiglu*`,
  `bmm_fp8`, `tiny_gemm`, and `gptq_marlin_gemm` resolve through
  `get_kernel`/`register_fused_op` rather than importing a backend
  `python/sglang/kernels/ops/gemm/__init__.py:1-460`.

## 10. Comparison

- vLLM chooses an unquantized GEMM implementation once per method
  (`dispatch_unquantized_gemm`) and a quantized kernel once per layer
  (`init_*_linear_kernel`); SGLang's unquantized method makes a per-call
  shape decision (CuTeDSL/torch on CUDA, TLX/tiled/row-major/AITER on ROCm,
  AMX on CPU), and its quantized GEMMs are `BaseFusedOp`/kernel-spec
  selections.
- Both have split-K for small `M`: vLLM through `skinny_gemm` plans and
  ROCm `wvSplitKrc`; SGLang through block-FP8 split-K and SM100 split-K
  epilogues.

## 11. Configuration / Compatibility

- vLLM: on CUDA, unquantized GEMMs default to `cuda_unquantized_gemm` (the
  CuTe-DSL skinny plan when the layer has one, else `F.linear`/cuBLAS);
  `--linear-backend flashinfer_cutedsl|flashinfer_cudnn` opts into the
  FlashInfer low-M (`M <= 32`) / narrow-N paths, and
  `linear_backend_per_quant` overrides per quantization scheme
  `vllm/model_executor/layers/utils.py:150-204`,
  `vllm/model_executor/layers/utils.py:693-710`,
  `vllm/model_executor/layers/utils.py:932-964`,
  `vllm/config/kernel.py:448-505`.
- vLLM: a backend with no kernel for the layer type falls back to automatic
  selection with a warning; if its kernels exist but all reject the shape, the
  scaled-MM selector raises with the per-kernel reasons
  `vllm/model_executor/kernels/linear/__init__.py:805-849`.

## 12. Failure Modes / Diagnostics

- Low tensor-core utilization at prefill -> tile too small or `K` not
  divisible; check the selected `BLOCK_M/N/K` and achieved TFLOPs.
- Decode latency dominated by GEMM launches -> `M` small and the kernel is a
  tile GEMM; check whether the skinny/GEMV path was selected.

## 13. Performance Evidence

- No measured GEMM/GEMV number with `gpu/dtype/shape/metric/value` was
  produced for this page. The commit titles below are 提交口径 only.
- vLLM common linear-kernel base
  [2409a8f844](https://github.com/vllm-project/vllm/commit/2409a8f844e9af4664e604c39c9846846c770f14);
  FP8 WoQ kernel abstraction
  [27d5ee3e6f](https://github.com/vllm-project/vllm/commit/27d5ee3e6f392ed8eb4d2ceb956f6129547c0e6b).

- Achieved TFLOPs at `M=1/16/128/4096` (`N=K=4096`), split-K speedup at
  small `M`, and tiny GEMM vs cuBLAS: 待验证.

## 14. Related Mechanisms

- implements: [Tensor Parallelism](../parallelism/tensor-parallelism.md) —
  the per-rank shard is the GEMM's local shape.
- uses: [Quantized Compute](../quantization/quantized-compute.md) — scaled
  MMA and block scaling.
- uses: [Memory Access](memory-access.md) — TMA, async copy, swizzle.
- extends: [Expert Compute](../moe/expert-compute.md) — grouped GEMM.
- alternative_to: [Kernel Fusion](kernel-fusion.md) — a fused epilogue can
  absorb the next op.
- measured_by: [GPU and Kernel Metrics](../observability/gpu-kernel-metrics.md).

## 15. Sources

- vLLM pinned code: `vllm/model_executor/layers/linear.py`,
  `vllm/model_executor/layers/utils.py`,
  `vllm/model_executor/kernels/linear/` (base, scaled_mm, cute_dsl),
  `vllm/model_executor/layers/fused_moe/experts/cutlass_moe.py`,
  `vllm/_custom_ops.py`, `csrc/quantization/marlin/`.
- SGLang pinned code: `python/sglang/kernels/ops/gemm/` (`__init__.py`,
  `fp8_kernel.py`, `tiny_gemm.py`, `hopper_bf16_gemv.py`,
  `bf16_splitk_gemm.py`, `cutedsl_bf16_gemm.py`,
  `dense_bf16_gemm_sm100_splitk_epilogue.py`, `gptq_marlin.py`),
  `python/sglang/srt/layers/linear.py`,
  `python/sglang/srt/layers/quantization/unquant.py`.
- Commit URLs are inline in sections 8 and 9.