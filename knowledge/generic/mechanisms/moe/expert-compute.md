---
id: mechanism.moe.expert-compute
type: mechanism
domain: moe
family: moe-compute
title: Expert Compute
aliases: [Grouped GEMM, Fused MoE Kernel, Expert GEMM, MoE Backend, 专家计算, 分组矩阵乘]
frameworks: [vllm, sglang]
phases: [prefill, decode]
bottlenecks: [compute, hbm-bandwidth, kernel-launch]
scope: [operator, layer, gpu]
model_patterns: [moe]
priority: P0
verified_at: '2026-12-03'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: Once tokens are routed, a MoE layer must run `E_local` small FFNs with different row counts.
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# Expert Compute

## 1. Problem

Once tokens are routed, a MoE layer must run `E_local` small FFNs with
different row counts. Launching one GEMM per expert is launch-bound and leaves
SMs idle; concatenating every route into one dense GEMM redoes work for
experts a token did not choose. The mechanism is the fused/grouped expert
kernel that performs both projections plus activation and quantization in as
few launches as possible. Operator symptoms: decode MoE time dominated by
small kernel launches, low tensor-core utilization for low-traffic experts,
or a large gap between padded and real token counts inside the kernel.

## 2. First Principles

- Per route, gate+up is `[m,H] x [H,2N]` and down is `[m,N] x [N,H]`, i.e. `6*H*N` FLOPs and `3*H*N` weight elements per expert. Weights are shared by all routes that hit the expert, so arithmetic intensity grows with `m`, the number of routes per expert.
- At decode, `m = T*k/E` is often 1-4: the expert GEMM is a batched GEMV and is bound by reading `3*H*N*bpp` bytes per expert, not by FLOPs.
- At prefill, `m` is large enough that grouped GEMM becomes compute-bound and tiling (`BLOCK_M`, `BLOCK_N`, `BLOCK_K`) determines efficiency.
- Grouped GEMM removes the per-expert launch and the host loop; it still runs one tile per `(expert, m-block, n-block)`, so the cost is `sum_e ceil(m_e/BLOCK_M) * ceil(N/BLOCK_N)` tiles.
- Masked GEMM runs a fixed `[E, M_cap, H]` grid and skips rows where `row >= masked_m[e]`; its waste is `(M_cap - mean(m_e))/M_cap`.
- Contiguous grouped GEMM packs all routes into `[sum_e m_e, H]` and indexes experts with `m_indices`; it has no per-expert padding but needs a grouped scheduler that can handle variable `m`.
- Quantization changes the roofline: FP8 halves weight bytes and doubles tensor-core throughput; FP4 quarters bytes. Fusing activation quantization into the GEMM1 epilogue avoids a separate read/write pass over `[routes, 2N]`.

## 3. Mechanism

One kernel (or two, one per projection) owns all local experts. The dispatch
layout tells it how to find expert `e`'s rows: a sorted token id array with
block-aligned `expert_ids`, a contiguous `m_indices` array, or a masked
`[E, M_cap, H]` batch. The kernel applies GEMM1, the gated activation, an
optional quantize, GEMM2, and usually the router-weight/unpermute epilogue.
The invariant: every token's `k` routes are computed exactly once against the
experts it selected, and no route is silently dropped by alignment.

## 4. Algorithm / Dataflow

1. Receive the dispatch layout: permuted rows plus expert offsets, contiguous rows plus `m_indices`, or a masked batch plus `masked_m`.
2. GEMM1: for each expert block compute `gate_up = x @ w13[e]^T`; the result is `[routes, 2N]` (gate and up interleaved or split).
3. Activation: `silu(gate) * up` (or GeGLU/SiTU), then optionally quantize to FP8/FP4 with per-token or per-block scales in the same epilogue.
4. GEMM2: `out = act @ w2[e]^T`, producing `[routes, H]`.
5. Epilogue: apply router weight if the kernel owns it, scatter back to token order, and reduce the `k` routes (see [Combine](combine.md)).

The two GEMMs are serialized; the activation/quant between them is the fusion
seam. Across layers, the next layer's router can start only after combine, so
expert compute is the middle of the dispatch-compute-combine critical path.

## 5. Data Structures / Tensor Layout

- Weights: `w13 [E_local, 2N, K]` and `w2 [E_local, K, N]` (vLLM `w1`/`w2` naming; `K` is hidden size, `N` intermediate size). Scales are per-tensor, per-channel, or block-wise `[E, N/block, K/block]` depending on the quant scheme `vllm/model_executor/layers/fused_moe/config.py:202-260`.
- Workspaces: vLLM allocates `workspace13` and `workspace2` sized by `workspace_shapes(M, N, K, top_k, ...)`, and aliases the output buffer when the shape matches to avoid a copy `vllm/model_executor/layers/fused_moe/modular_kernel.py:1266-1330`.
- vLLM `ExpertTokensMetadata` carries `expert_num_tokens [E_local]` and `psum_recv_per_rank` for padded layouts `vllm/model_executor/layers/fused_moe/modular_kernel.py:157-163`.
- SGLang `TritonRunnerInput` carries `sorted_token_ids`, `expert_ids`, and `num_tokens_post_padded`; `DeepGemmRunnerInput` carries either `m_indices` (contiguous) or `masked_m` + `expected_m` (masked) `python/sglang/srt/layers/moe/moe_runner/triton.py:29-43`, `python/sglang/srt/layers/moe/moe_runner/deep_gemm.py:272-289`.
- SGLang quant info carries `w13_weight`, `w2_weight`, `w13_scale`, `w2_scale`, `a13_scale`, `a2_scale`, `block_shape`, and `w2_block_shape` `python/sglang/srt/layers/moe/moe_runner/triton.py:52-77`.
- Masked DeepGEMM activations are `[num_groups, M_cap, K]` plus scales; the persistent masked activation kernel consumes `masked_m` and an `expected_m` hint used by the tile scheduler `python/sglang/srt/layers/deep_gemm_wrapper/entrypoint.py:48-94`.

## 6. Cost Model

- Compute: `6*T*k*H*N` FLOPs per layer (gate+up 4, down 2), plus activation `O(T*k*N)`; grouped GEMM executes `sum_e ceil(m_e/BLOCK_M)` m-tiles.
- Memory: weight bytes `E_local*3*H*N*bpp`; activation workspace `O(T*k*max(2N,H))`; masked layout allocates `E_local*M_cap*H` per phase.
- Communication: none inside the expert kernel; the unpermute epilogue may write directly into the combine buffer.
- When it helps: `m_e >= BLOCK_M` for most experts (prefill), FP8/FP4 weights, and a layout with little padding.
- When it does not: decode with `m_e = 1-2`, where the kernel is a bandwidth bound GEMV and grouping only saves launches; or extreme expert skew where a few experts dominate and the rest idle.

## 7. When It Helps / When It Does Not

- Helps: prefill with large batches, MoE models whose experts fit per rank (EP), and quantized checkpoints where the GEMM epilogue can fuse activation quantization.
- Helps: masked low-latency decode because it avoids a host-visible count and runs under CUDA graphs, as long as capacity padding is small.
- Does not help: tiny per-expert batches with high capacity padding; a persistent kernel can beat masked GEMM only when weights stay resident and the tile loop is long enough to amortize setup.
- TP-only MoE (no EP) keeps every expert on every rank while the expert weights are sharded by TP on load (gate/up on the output dim, down on the input dim), so there is no dispatch/combine all-to-all but the per-rank expert set is larger than under EP `vllm/model_executor/layers/fused_moe/routed_experts.py:578-660`, `vllm/model_executor/layers/fused_moe/config.py:1088-1092`.

## 8. vLLM Implementation

- Default at the pin: `--moe-backend auto` resolves through the quantization
  oracle. On CUDA the order is FlashInfer TRT-LLM, then FlashInfer CUTLASS,
  then Triton/Batched Triton, except SM90 where FlashInfer CuTeDSL is preferred.
  NVFP4 is headed by FlashInfer TRT-LLM on CUDA; SM90 128x128 block FP8 uses
  Triton first for TP and FlashInfer CUTLASS first for EP, and ROCm uses AITER
  then Triton
  `vllm/config/kernel.py:349-400`,
  `vllm/model_executor/layers/fused_moe/oracle/unquantized.py:54-120`,
  `vllm/model_executor/layers/fused_moe/oracle/nvfp4.py:252-266`,
  `vllm/model_executor/layers/fused_moe/oracle/fp8.py:94-111`.
- `fused_experts_impl` is the Triton reference and fallback path: it picks a config from `try_get_optimal_moe_config(w1, w2, top_k, dtype, M)`, allocates a shared cache1/cache3 buffer plus a separate cache2, and runs the grouped kernel `vllm/model_executor/layers/fused_moe/fused_moe.py:1883-1990`, `vllm/model_executor/layers/fused_moe/fused_moe.py:1647-1665`.
- `TritonExperts.apply` quantizes deferred inputs, computes the problem size, allocates the three caches, and can skip top-k slots routed to non-local experts at alignment time instead of launching zero-only blocks. [9ed81581a8](https://github.com/vllm-project/vllm/commit/9ed81581a896a5bf0448b26d43f52486a435f799) `vllm/model_executor/layers/fused_moe/experts/triton_moe.py:316-435`
- `DeepGemmExperts.apply` permutes into the contiguous grouped layout, runs `m_grouped_fp8_gemm_nt_contiguous` for GEMM1, fuses activation and per-group quantization, runs GEMM2, then unpermutes and reduces `vllm/model_executor/layers/fused_moe/experts/deep_gemm_moe.py:337-464`.
- The block-FP8 DeepGEMM path skips padded work by threading `expert_ends` and `expert_alignment` into the activation-quant epilogue when the psum layout is active, so it processes only live expert rows. [5ab4e4445b](https://github.com/vllm-project/vllm/commit/5ab4e4445bcbe2bf07351b82d1af160234c32273) `vllm/model_executor/layers/fused_moe/experts/deep_gemm_moe.py:370-464`
- The SM100 FP4 DeepGEMM path applies the same skip-padded optimization for NVFP4 experts. [68ebea789a](https://github.com/vllm-project/vllm/commit/68ebea789a4652a6b16665d50d79805866b933ec) `vllm/model_executor/layers/fused_moe/experts/deep_gemm_moe.py:620-728`
- `BatchedDeepGemmExperts` is the masked path introduced with the batched/masked DeepGEMM integration: `fp8_m_grouped_gemm_nt_masked` consumes `expert_num_tokens` and `expected_m`, and at the pin `persistent_masked_m_silu_mul_quant` fuses the activation/quant epilogue. [c3fd4d669a](https://github.com/vllm-project/vllm/commit/c3fd4d669a4446578ea83bf7c330112339d2d8e1) `vllm/model_executor/layers/fused_moe/experts/batched_deep_gemm_moe.py:433-496`
- `CutlassExpertsFp8` provides the CUTLASS grouped/permuted alternative and `CutlassBatchedExpertsFp8` the batched variant; both declare the activation format they produce so the prepare/finalize contract can be checked `vllm/model_executor/layers/fused_moe/experts/cutlass_moe.py:283-500`.
- MegaMoE is the fused expert kernel for the checkpoints it supports: `--moe-backend deep_gemm_mega_moe` (MXFP4/MXFP8/NVFP4/BF16 on SM100, MXFP4 or 128x128 block-FP8 on SM90) and the FlashInfer MoE-EP variants (`flashinfer_moe_ep_cutedsl`, `flashinfer_moe_ep_mega_deep_gemm`, which bind `all2all_backend=passthrough`). It is never selected by `auto` `vllm/config/kernel.py:178-195`, `vllm/config/kernel.py:219-255`, `vllm/model_executor/layers/fused_moe/deep_gemm_mega_moe.py:1-10`.
- The expert class advertises `activation_format()` and `finalize_weight_and_reduce_impl()`; the modular kernel asserts the prepare/finalize format is a subset of the expert format before running `vllm/model_executor/layers/fused_moe/modular_kernel.py:567-800`, `vllm/model_executor/layers/fused_moe/modular_kernel.py:1891-1960`.

## 9. SGLang Implementation

- Default at the pin: `--moe-runner-backend auto` resolves per quantization. NVFP4 selects FlashInfer TRT-LLM on SM100-family, Marlin on SM80-SM99, and FlashInfer CUTLASS on SM11x/SM12x; block-FP8 selects DeepGEMM only when the A2A backend is `deepep`/`mooncake`/`nixl` and JIT DeepGEMM is enabled, else Triton; BF16 uses Triton on CUDA (AITER on ROCm when the CK kernel supports the shape) unless the model pins another runner; MXFP4 uses Triton on CUDA and AITER on ROCm `python/sglang/srt/layers/quantization/modelopt_quant.py:2502-2527`, `python/sglang/srt/layers/quantization/fp8.py:1679-1701`, `python/sglang/srt/layers/quantization/fp8.py:3250-3270`, `python/sglang/srt/layers/quantization/unquant.py:1783-1808`.
- `MoeRunner` selects a runner core for Triton, DeepGEMM, Ascend, Humming, AITER, and Marlin (LoRA only), or a registered custom factory; FlashInfer TRT-LLM/CUTLASS/CuteDSL/MXFP4/MegaMoE, CUTLASS, and HPC-Ops run only through registered fused funcs. TRT-LLM is the NVFP4 `auto` default; MegaMoE, CUTLASS, and HPC-Ops are explicit fused paths for their checkpoints/hardware `python/sglang/srt/layers/moe/moe_runner/runner.py:37-160`.
- `MoeRunnerConfig` carries the compute contract: activation, gated layout, `inplace`, `no_combine`, `apply_router_weight_on_input`, `routed_scaling_factor`, `gemm1_alpha/beta/clamp`, `swiglu_limit`, `silu_mul_keep_fp32` `python/sglang/srt/layers/moe/moe_runner/base.py:33-101`.
- `TritonRunnerCore.run` calls `_fused_moe_kernel_sequence` with the sorted token ids, expert ids, and `num_tokens_post_padded`; `filter_expert` drops non-local routes when the runner expects local ids `python/sglang/srt/layers/moe/moe_runner/triton.py:87-181`.
- DeepGEMM contiguous path: `_run_contiguous_gemm` calls `grouped_gemm_nt_f8f8bf16_contig` with `m_indices`, then fuses the activation into a per-group FP8 quant, then runs the down GEMM `python/sglang/srt/layers/moe/moe_runner/deep_gemm.py:410-540`.
- The Triton up-GEMM can fuse the SwiGLU epilogue, avoiding a separate activation pass over the `[routes, 2N]` intermediate. [b95a746948](https://github.com/sgl-project/sglang/commit/b95a74694842b0540c4682d94add777a5c2feeda) `python/sglang/srt/layers/moe/moe_runner/triton.py:138-179`
- A TMA-based up-GEMM path is available for the Triton runner, selected through `running_state["up_moe_use_tma"]` [ef7208d41d](https://github.com/sgl-project/sglang/commit/ef7208d41d8e690f3f69dae3fed6b518334fa839) `python/sglang/srt/layers/moe/moe_runner/triton.py:145-150`.
- A small-batch sorting path (`moe_sorting_small`) with fused MXFP8 quantization targets decode-sized expert batches; `AiterRunnerCore` installs it as an AITER fused-MoE sort patch. [36f59982fa](https://github.com/sgl-project/sglang/commit/36f59982faaaee22fc87ed6fdd072083c216c06a) `python/sglang/srt/layers/moe/moe_runner/aiter.py:171-180`, `python/sglang/kernels/ops/moe/moe_sorting_small.py`
- DeepGEMM masked path: `_run_masked_gemm` feeds `masked_m` and `expected_m` to `grouped_gemm_nt_f8f8bf16_masked`, then runs a varlen masked SiLU-multiply-quant before GEMM2 `python/sglang/srt/layers/moe/moe_runner/deep_gemm.py:727-900`.
- MegaMoE: `--moe-a2a-backend megamoe` (alias `--moe-runner-backend megamoe`) runs DeepGEMM's fused dispatch+GEMM+combine kernel on SM90 block-FP8 and SM100-class MXFP4/NVFP4 experts; `flashinfer_megamoe` is the FlashInfer variant. MegaMoE rejects SBO/TBO, requires chunked prefill (except PP>1 with dynamic chunking), and sizes its per-rank token budget to cover the largest decode/verify and prefill forward `python/sglang/srt/arg_groups/mega_moe_hook.py:32-52`, `python/sglang/srt/arg_groups/mega_moe_hook.py:253-330`.
- The masked-GEMM workspace is budgeted against captured inputs so CUDA-graph capture does not over-allocate (and `SGLANG_OPT_DG_MASKED_M_CAP` caps the padded `m_max` at the hottest expert's live row count outside capture). [03416e8c0f](https://github.com/sgl-project/sglang/commit/03416e8c0fb208c907584bad900a538f5b12bf89) `python/sglang/srt/layers/moe/moe_runner/deep_gemm.py:122-260`, `python/sglang/kernels/ops/moe/ep_moe_kernels.py:1747-1760`

## 10. Comparison

- vLLM expresses expert kernels as `FusedMoEExperts` subclasses with an explicit activation-format contract; SGLang expresses them as runner cores selected by a backend enum, with the layout encoded in the runner input `vllm/model_executor/layers/fused_moe/modular_kernel.py:567-800`, `python/sglang/srt/layers/moe/moe_runner/runner.py:37-140`.
- vLLM's Triton path keeps `[T,k,N]` caches and reduces later; SGLang's Triton path can keep `no_combine` and hand the unweighted rows to the model layer `vllm/model_executor/layers/fused_moe/fused_moe.py:1972-1990`, `python/sglang/srt/layers/moe/moe_runner/triton_utils/fused_moe.py:640-670`.
- Both have contiguous grouped GEMM (DeepGEMM `m_indices`) and masked GEMM (DeepEP low-latency `masked_m`) paths; SGLang also fuses the up-GEMM activation epilogue on Triton/TMA, while vLLM fuses activation+quant inside the DeepGEMM `apply` `vllm/model_executor/layers/fused_moe/experts/deep_gemm_moe.py:394-464`, `python/sglang/srt/layers/moe/moe_runner/triton.py:138-179`.
- vLLM supports a wider set of hardware-specific expert backends (CUTLASS, TRT-LLM, FlashInfer, AITER, Marlin, CPU); SGLang has a comparable set behind `--moe-runner-backend` but routes them through one `MoeRunner` interface `vllm/model_executor/layers/fused_moe/experts/`, `python/sglang/srt/layers/moe/moe_runner/runner.py:97-140`.
- Both treat weight quantization as part of the kernel contract rather than a separate dequant pass; the epilogue owns the activation quant `vllm/model_executor/layers/fused_moe/experts/deep_gemm_moe.py:337-464`, `python/sglang/srt/layers/moe/moe_runner/deep_gemm.py:410-540`.

## 11. Configuration / Compatibility

- vLLM: `--moe-backend` (`auto` default) selects the expert kernel; `auto` follows the quantization oracle and never picks MegaMoE. Shape-based tile configs come from a JSON config or `get_default_config` `vllm/config/kernel.py:349-400`, `vllm/model_executor/layers/fused_moe/fused_moe.py:1485-1665`.
- vLLM: `defer_input_quant` lets prepare hand unquantized activations to an expert that quantizes internally; only kernels declaring `expects_unquantized_inputs` may use it `vllm/model_executor/layers/fused_moe/experts/triton_moe.py:355-368`.
- SGLang: `--moe-runner-backend` (`auto`, `triton`, `deep_gemm`, `cutlass`, `flashinfer_*`, `marlin`, `hpc_ops`, ...) with backend/model/quant compatibility checks in `MoeRunner.__init__`; `experimental_sgl_trtllm` / `experimental_sgl_marlin` are experimental, `hpc_ops` is SM90-only, `intel_xpu` is hardware compatibility (NPU resolves to the Ascend runner internally), and `megamoe` is an alias for `--moe-a2a-backend megamoe` `python/sglang/srt/arg_groups/fields/exec_.py:1033-1042`, `python/sglang/srt/layers/moe/moe_runner/runner.py:63-110`, `python/sglang/srt/arg_groups/mega_moe_hook.py:406-421`.
- SGLang: DeepGEMM serves BF16, blockwise FP8 (including MXFP8 with 1x32 blocks and UE8M0 scales), and MXFP4 experts; `deepep_v2` requires the DeepGEMM runner, enforced at startup `python/sglang/srt/layers/moe/moe_runner/deep_gemm.py:310-340`, `python/sglang/srt/layers/moe/moe_runner/runner.py:84-93`.
- Hidden-size alignment traps: vLLM's permute asserts 16-byte alignment and its DeepEP low-latency FP8 dispatch requires `hidden_size % 128 == 0`; SGLang's FlashInfer MegaMoE MXFP8 path (and default NVFP4) requires hidden and intermediate sizes that are multiples of 128, while the NVFP4 W4A16 path uses 32/64 alignments `vllm/model_executor/layers/fused_moe/moe_permute_unpermute.py:182-186`, `vllm/model_executor/layers/fused_moe/prepare_finalize/deepep_ll.py:267-270`, `python/sglang/srt/layers/moe/flashinfer_megamoe.py:522-533,624-633`.

## 12. Failure Modes / Diagnostics

- Low SM utilization with many experts -> per-expert `m` below the tile size; check the expert histogram and consider a smaller `BLOCK_M` or the masked path `vllm/model_executor/layers/fused_moe/fused_moe.py:1485-1600`.
- OOM during CUDA-graph capture -> masked workspace sized for static capacity; check `expected_m`, `M_cap`, and SGLang's masked-memory budget `python/sglang/srt/layers/moe/moe_runner/deep_gemm.py:122-260`.
- Output rows for padding tokens contain garbage -> the kernel consumed rows past `masked_m` or ignored `-1` ids `vllm/model_executor/layers/fused_moe/modular_kernel.py:102-121`.
- Accuracy drop only with quantized experts -> activation-scale block shape mismatch (`block_shape`, `w2_block_shape`) or a dequant path that assumes per-tensor scales `python/sglang/srt/layers/moe/moe_runner/triton.py:52-77`.
- A shape falls back to a slow kernel -> check the oracle's supported-shape predicates before benchmarking; DeepGEMM rejects non-multiple-of-128 K/N in some paths `vllm/model_executor/layers/fused_moe/experts/deep_gemm_moe.py:73-143`.
- Non-deterministic logits with `--enable-torch-compile` -> autotuned tile reductions; see [torch.compile](../graph-compile/torch-compile.md) and the shape-keyed config selection `vllm/model_executor/layers/fused_moe/fused_moe.py:1647-1665`.

## 13. Performance Evidence

- No measured expert-GEMM numbers with `gpu/dtype/shape` were produced for this page. The cited PRs are 提交口径 only: "Skip padded work" titles [5ab4e4445b](https://github.com/vllm-project/vllm/commit/5ab4e4445bcbe2bf07351b82d1af160234c32273), [68ebea789a](https://github.com/vllm-project/vllm/commit/68ebea789a4652a6b16665d50d79805866b933ec), and fused SwiGLU/TMA Triton epilogues [b95a746948](https://github.com/sgl-project/sglang/commit/b95a74694842b0540c4682d94add777a5c2feeda), [ef7208d41d](https://github.com/sgl-project/sglang/commit/ef7208d41d8e690f3f69dae3fed6b518334fa839).
- Triton vs DeepGEMM vs CUTLASS expert GEMM latency at decode `T`: 待验证.
- Masked vs contiguous layout throughput at prefill: 待验证.
- FP8/FP4 expert GEMM speedup vs BF16: 待验证 (depends on `gpu`, `E`, `N`, `K`, `m`).

## 14. Related Mechanisms

- requires: [Token Dispatch](token-dispatch.md) — supplies the layout the expert kernel consumes.
- requires: [Weight Quantization](../quantization/weight-quantization.md) — FP8/FP4 expert weights and scales.
- uses: [Quantized Compute](../quantization/quantized-compute.md) — tensor-core formats and block scaling.
- feeds: [Combine](combine.md) — the unweighted/unreduced expert output.
- implements: [Expert Parallelism](../parallelism/expert-parallelism.md) — each rank computes only its local experts.
- measured_by: [GPU and Kernel Metrics](../observability/gpu-kernel-metrics.md).

## 15. Sources

- vLLM pinned code: `vllm/model_executor/layers/fused_moe/fused_moe.py`, `experts/triton_moe.py`, `experts/deep_gemm_moe.py`, `experts/batched_deep_gemm_moe.py`, `experts/cutlass_moe.py`, `modular_kernel.py`.
- SGLang pinned code: `python/sglang/srt/layers/moe/moe_runner/`, `python/sglang/srt/layers/deep_gemm_wrapper/entrypoint.py`.
- Commit URLs are inline in sections 8 and 9.
