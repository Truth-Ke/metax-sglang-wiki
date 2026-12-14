---
id: mechanism.fundamentals.roofline
type: mechanism
domain: fundamentals
family: cost-model
title: Roofline and Arithmetic Intensity
aliases: [roofline model, compute-bound vs memory-bound, arithmetic intensity, ridge point]
frameworks: [vllm, sglang]
phases: [prefill, decode]
bottlenecks: [compute, hbm-bandwidth, kernel-launch]
scope: [operator, layer, gpu]
model_patterns: [dense, gqa, mla, moe, linear, multimodal]
priority: P0
verified_at: '2026-12-02'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: An operator changes batch size, dtype, or quantization and sees throughput move in a direction the FLOP count does not explain.
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# Roofline and Arithmetic Intensity

## 1. Problem

An operator changes batch size, dtype, or quantization and sees throughput move in a direction the FLOP count does not explain. A kernel can be "faster" in FLOPs but slower in wall time because it moved more bytes; a quantization that halves weight bytes can fail to speed up a compute-bound prefill; a small-M decode GEMM can run at a few percent of peak because it is latency- and bandwidth-bound, not compute-bound. The roofline model is the tool that predicts which resource binds, and the two engines encode that prediction in their kernel-dispatch heuristics.

## 2. First Principles

For an operation with `FLOPs` and bytes moved `Bytes`:

```
arithmetic_intensity AI = FLOPs / Bytes          [FLOP/byte]
attainable_perf = min(peak_flops, AI * peak_bw)  [FLOP/s]
ridge_point AI* = peak_flops / peak_bw           [FLOP/byte]
```

If `AI < AI*` the operation is memory-bound: time is `Bytes / peak_bw`. If `AI > AI*` it is compute-bound: time is `FLOPs / peak_flops`.

For a linear layer `Y[M,N] = X[M,K] @ W[N,K]^T`:

```
FLOPs = 2 * M * K * N
Bytes = M*K*bytes_x + K*N*bytes_w + M*N*bytes_y
AI    ~ 2*M / (bytes_w * (1 + M/N) + ...)   -> grows with M
```

`M` is the number of tokens in the step: large in prefill, 1 per sequence in decode. This is why prefill and decode need different kernels even for the same weights. For attention, bytes are dominated by KV reads in decode and by QK^T/PV tiles in prefill, so the crossover depends on context length and the KV dtype.

## 3. Mechanism

The roofline is not an optimization by itself; it is the **dispatch rule** that selects among implementations:

- Choose a kernel family whose tile shape matches `M` (GEMV/ skinny GEMM for tiny M, tensor-core GEMM for large M).
- Choose a data type whose bytes lower the binding resource: weight quantization lowers bytes for memory-bound decode; activation/weight quantization raises peak FLOPs for compute-bound prefill.
- Fuse epilogues to remove intermediate tensors and their HBM round trips, which raises effective AI without changing the math.
- Pad or bucket shapes so the chosen kernel runs in its efficient regime, accepting extra FLOPs for better tensor-core utilization.

The invariant: an optimization is beneficial only if it reduces the resource that is actually binding at the current `M`, dtype, and hardware.

## 4. Algorithm / Dataflow

1. Estimate `M` per step from the scheduler (prefill tokens or decode batch).
2. For each linear/attention/MoE op, compute `FLOPs` and `Bytes` for the candidate layouts.
3. Compare `AI` with the hardware ridge point (including the fact that real kernels attain only a fraction of peak).
4. Select a kernel/backend and tile configuration; record the choice in the compiled graph or dispatch table.
5. After execution, measure achieved bandwidth or tensor-core utilization; if far below the roofline bound, the bottleneck is launch latency, occupancy, or a layout mismatch, not the roofline resource.

The serial/parallel boundary is the kernel launch: all tiles of one op run in parallel; dependent ops serialize unless fused or overlapped.

## 5. Data Structures / Tensor Layout

- GEMM shapes are expressed as `(M, N, K)` with weights `[N, K]` (row-major) or a transposed layout; the chosen kernel may require a specific stride.
- vLLM `UnquantizedLinearMethod` dispatches an unquantized GEMM implementation once at construction: `vllm/model_executor/layers/linear.py:169-236`.
- vLLM `cuda_unquantized_gemm` selects the skinny-GEMM op from the token count at runtime; the op picks its config from `M` so the choice stays out of the compiled graph. `vllm/model_executor/layers/utils.py:693-709`
- SGLang's tiny-GEMV kernels encode shape constraints as dispatch predicates: bf16 tiny GEMV requires `1 <= M <= 4`, `1 <= N <= 64`, `K % 1024 == 0`, `K <= 16384`; FP8 block GEMV requires `M <= 8` (or `N <= 1536`) and 128x128 blocks. Both paths are opt-in: bf16 via `--bf16-gemm-backend gemv`, FP8 block GEMV via `SGLANG_ENABLE_FP8_BLOCK_GEMV=1`. `python/sglang/srt/arg_groups/fields/exec_.py:344-350`, `python/sglang/srt/environ.py:1650`, `python/sglang/kernels/ops/gemm/hopper_bf16_tiny_gemv.py:10-23`, `python/sglang/kernels/ops/gemm/hopper_fp8_block_gemv.py:90-107`
- MoE grouped GEMM uses a token-per-expert layout; its `M` per expert is the routed token count, which is often small and skewed.

## 6. Cost Model

- Compute: `2*M*K*N` for GEMM; attention `~4*S^2*d` per head for prefill.
- Memory: weight bytes + activation bytes + KV bytes; the binding term changes between prefill and decode.
- Communication: not part of the roofline, but a collective adds latency and occupies bandwidth that competes with HBM traffic if not overlapped.
- When it helps: shape-aware dispatch, dtype selection, epilogue fusion, and batch padding are all roofline-driven.
- When it does not: if the kernel is launch-bound (tiny M, many launches) or occupancy-bound (register/shared-memory pressure), the roofline bound is not attainable and the fix is fusion/graphs, not more FLOPs or bytes.

## 7. When It Helps / When It Does Not

Roofline reasoning is decisive for decode at small batch (memory-bound), long-context attention (KV-bandwidth-bound), and quantized GEMM selection. It is less decisive when the step is dominated by fixed overheads (kernel launch, Python, collectives) or when the GPU is not saturated because of occupancy. For a single request with a short prompt, launch latency and weight-read latency dominate; for a large prefill batch, tensor-core throughput dominates.

## 8. vLLM Implementation

- Unquantized linear layers choose a GEMM implementation at construction; `dispatch_unquantized_gemm` uses the CUDA path by default and selects a FlashInfer BF16 backend only when `--linear-backend` names one. `vllm/model_executor/layers/utils.py:932-960`, `vllm/model_executor/layers/linear.py:169-236`
- The skinny-GEMM path is enabled per layer only when a plan exists for the weight shape and the layer is bias-free bf16; the runtime op then picks the config from the token count. `vllm/model_executor/layers/utils.py:674-709`
- FP8 linear `apply` falls back to dequantize-then-BF16-GEMM under `VLLM_BATCH_INVARIANT` when the direct FP8 path is not batch-invariant, which is a numerical constraint overriding the roofline choice. `vllm/model_executor/layers/quantization/fp8.py:434-480`
- MoE uses grouped/batched expert GEMMs; the routed token count per expert is the `M` that decides whether the grouped kernel is efficient. `vllm/model_executor/layers/fused_moe/fused_moe.py`
- Blockwise FP8 GEMMs on SM120 with `M > 64` and `M % 4 != 0` use the regular config instead of the small-M swapAB config. [2b7fcbf5](https://github.com/vllm-project/vllm/commit/2b7fcbf52782f8729fd6ce6c9ab803617d72897b)
- The FP32 router GEMV path was optimized and extended to `(H,E)=(6144,256)` for the tiny-M router projection. [19069bcb](https://github.com/vllm-project/vllm/commit/19069bcbd5be607a9c502e007951d8325d6a340e); the dedicated path itself was added by [559d6710](https://github.com/vllm-project/vllm/commit/559d6710bf45e6fb3d48429855702b6ff24bdfe0).
- Fusing SiLU-and-mul with the next block-FP8 activation quant removes an intermediate tensor and its HBM round trip, raising effective intensity. [269fca48](https://github.com/vllm-project/vllm/commit/269fca48a1463ccb13c61739b1fbbb25a180327e)
- Memory-bound kernel work (e.g. Machete) is tuned separately from compute-bound GEMM, reflecting the two sides of the roofline. [136d750f](https://github.com/vllm-project/vllm/commit/136d750f5f421ca5be2e24b0a913e813d99bb831)

## 9. SGLang Implementation

- Parallel linear layers document the sharding contract: column-parallel splits `N`, row-parallel splits `K` and all-reduces the output. `python/sglang/srt/layers/linear.py:390-470,1544-1620`
- For 128x128 block-FP8 weights, the linear path dispatches with `--fp8-gemm-backend=auto` (the default): DeepGEMM when installed, then FlashInfer TRTLLM on Blackwell, CUTLASS on SM120, AITER on ROCm, and Triton as the portable fallback; the `w8a8_block_fp8_linear` callable is chosen once from the platform and dtype. On H20 with DeepGEMM enabled, `auto` returns the FlashInfer DeepGEMM+swapAB hybrid (swapAB for `M < 32`), a regime-optimal small-M path; AITER under deterministic inference routes to Triton. `python/sglang/srt/layers/quantization/fp8_utils.py:1444-1505,1477-1493,1618-1638`, `python/sglang/srt/layers/quantization/fp8.py:546-580`
- AITER block-FP8 linear has an explicit small-M rowwise-copy path, showing that the optimal layout flips with `M`. `python/sglang/srt/layers/quantization/fp8.py:768-790,930-945`
- Hopper bf16 tiny GEMV is opt-in (`--bf16-gemm-backend gemv`) and requires `M <= 4`; past four tokens cuBLAS wins. `python/sglang/srt/arg_groups/fields/exec_.py:344-350`, `python/sglang/kernels/ops/gemm/hopper_bf16_tiny_gemv.py:10-23,32`
- Hopper FP8 block GEMV is opt-in (`SGLANG_ENABLE_FP8_BLOCK_GEMV=1`) and requires `M <= 8` or `N <= 1536`; the comment records that at `K=384` on H200 the GEMV takes 1.1x-1.4x the time of DeepGEMM, so the predicate excludes odd K block counts. `python/sglang/srt/environ.py:1650`, `python/sglang/srt/layers/quantization/fp8_utils.py:1779-1785`, `python/sglang/kernels/ops/gemm/hopper_fp8_block_gemv.py:90-107`
- The small-M GEMV, fused KDA output quant, grouped top-k, and partial-block tail kernels were added as one shape-aware optimization set. [58484246](https://github.com/sgl-project/sglang/commit/58484246d26523eaf1a7f16ab524deee288d2120)
- Fusing SiLU-and-mul with the next linear's NVFP4 activation quant removes an intermediate tensor, the same fusion argument as vLLM's FP8 epilogue. [ed037608](https://github.com/sgl-project/sglang/commit/ed037608a6843bd4b269ca0652540dbbc78c26a0)

## 10. Comparison

vLLM expresses roofline dispatch mostly through per-layer backend selection (FlashInfer vs CUDA vs skinny) and quantization method `apply`; SGLang pushes shape predicates into JIT kernel modules with explicit `M/N/K` bounds and a per-platform dispatch table. vLLM's skinny-GEMM plans are looked up by weight shape; SGLang's tiny-GEMV predicates are hard-coded token-count ranges. Both fall back to a general GEMM when the specialized kernel's shape constraints are not met, which is the correct behavior: a specialized kernel outside its regime loses to the library GEMM.

## 11. Configuration / Compatibility

- vLLM: `--linear-backend` (opt-in FlashInfer BF16 selection), quantization config (`fp8`, `nvfp4`, `mxfp4`), `VLLM_BATCH_INVARIANT` (determinism mode that forces the dequant path for some FP8 modes). `vllm/config/kernel.py:448`
- SGLang: quantization method, `--bf16-gemm-backend`, `--fp8-gemm-backend`, and `--attention-backend` determine which GEMM and attention kernels are eligible; JIT kernels require the matching GPU architecture (Hopper for the tiny-GEMV paths). `python/sglang/srt/arg_groups/fields/exec_.py:326-350`, `python/sglang/kernels/ops/gemm/hopper_fp8_block_gemv.py:74-107`
- Shape constraints are hard: a tiny-GEMV predicate that fails falls back to cuBLAS/DeepGEMM, so tuning `M` (batch, chunk size) changes the selected kernel family. `python/sglang/kernels/ops/gemm/hopper_fp8_block_gemv.py:90-107`

## 12. Failure Modes / Diagnostics

- **Quantization does not speed up prefill** → prefill was compute-bound and the quantized kernel has lower tensor-core throughput or extra scales; measure achieved FLOPs, not bytes.
- **Decode throughput flat as batch grows** → the step is launch- or latency-bound, not bandwidth-bound; check kernel count and graph coverage.
- **A new kernel is slower at some shapes** → the dispatch predicate admits a shape outside the kernel's regime; compare against the library GEMM at that exact `(M,N,K)`.
- **Attention slows at long context** → KV bytes now dominate; check KV dtype, page size, and whether the decode kernel reads full pages.

## 13. Performance Evidence

Most absolute numbers for these pins are 待验证. One source-reported measurement is recorded in SGLang's dispatch comment: H200, FP8 block GEMM, `K=384` (M/N not given in the source), GEMV versus DeepGEMM, relative time 1.1x-1.4x in favor of DeepGEMM; source `python/sglang/kernels/ops/gemm/hopper_fp8_block_gemv.py:98-101`. Report `gpu`, `dtype`, `M/N/K`, metric, and value for any roofline claim; a FLOP/s number without the shape is not interpretable.

## 14. Related Mechanisms

- uses: [prefill-vs-decode](prefill-vs-decode.md)
- uses: [memory-hierarchy](memory-hierarchy.md)
- implements: [gemm-gemv](../mechanisms/kernel-gpu/gemm-gemv.md)
- implements: [kernel-fusion](../mechanisms/kernel-gpu/kernel-fusion.md)
- constrained_by: [weight-quantization](../mechanisms/quantization/weight-quantization.md)
- measured_by: [latency-throughput-goodput](latency-throughput-goodput.md)

## 15. Sources

- vLLM: `vllm/model_executor/layers/linear.py`, `vllm/model_executor/layers/utils.py`, `vllm/model_executor/layers/quantization/fp8.py`, `vllm/model_executor/layers/fused_moe/`.
- SGLang: `python/sglang/srt/layers/linear.py`, `python/sglang/srt/layers/quantization/fp8.py`, `python/sglang/srt/layers/quantization/fp8_utils.py`, `python/sglang/kernels/ops/gemm/hopper_bf16_tiny_gemv.py`, `python/sglang/kernels/ops/gemm/hopper_fp8_block_gemv.py`.
- Commits are inline in sections 8 and 9; pins in frontmatter.
