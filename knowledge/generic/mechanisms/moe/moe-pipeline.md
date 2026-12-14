---
id: mechanism.moe.pipeline
type: mechanism
domain: moe
family: moe-pipeline
title: MoE Pipeline
aliases: [Dispatch Compute Combine Pipeline, MoE Overlap, SBO, DBO, TBO, MegaMoE, MoE 流水线]
frameworks: [vllm, sglang]
phases: [prefill, decode]
bottlenecks: [synchronization, network, kernel-launch, compute]
scope: [layer, rank-group, engine]
model_patterns: [moe]
priority: P1
verified_at: '2026-12-03'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: 'A MoE layer is a serial chain: dispatch (communication), expert GEMM (compute), combine (communication).'
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# MoE Pipeline

## 1. Problem

A MoE layer is a serial chain: dispatch (communication), expert GEMM
(compute), combine (communication). Each stage uses a different resource, so a
naive implementation leaves the GPU idle during the all-to-all and the fabric
idle during the GEMM. In decode the chain repeats every layer and every token
step, so the serialization is the latency. In prefill the same chain is the
throughput limit when the all-to-all cannot saturate the fabric. The operator
symptom is a profile where `nccl`/DeepEP kernels and expert GEMMs alternate
with no overlap, and where enabling EP makes TPOT worse rather than better.

## 2. First Principles

- Serial critical path per layer: `D + G + C` (dispatch, expert GEMM, combine). With perfect overlap the floor is `max(G, D + C)`; the achievable speedup is bounded by `(D+G+C)/max(G, D+C)`.
- Single-batch overlap (SBO) overlaps communication with compute *inside one batch* by partitioning SMs between a communication kernel and a compute kernel, or by running them on two streams with event dependencies.
- Dual/two-batch overlap (DBO/TBO) splits the batch into two microbatches and runs them on separate CUDA streams: while microbatches A computes, B dispatches or combines. The steady-state cost approaches `max(G, D+C)` per microbatch instead of the sum.
- Communication type matters: high-throughput all-to-all is bandwidth-optimal and needs many tokens; low-latency all-to-all uses fixed capacity and one-sided transfers and is the right choice for decode. Mixing them per phase is what `auto` mode does.
- CUDA graphs require static shapes and no host synchronization. A dispatch that reads a received count on the host cannot be captured; masked/fixed capacity collectives can.
- Speculative decoding multiplies the token count per step (one target forward verifies `1+draft` tokens), so the MoE batch shape changes and draft MoE layers add their own routing. Capture buffers must not collide between draft and target.
- Wide EP / attention DP replicates attention and gathers tokens before MoE; the combine then includes a reduce-scatter, so overlap must account for both collectives.
- MegaMoE goes further: it fuses dispatch, both expert GEMMs, activation, and combine into one persistent kernel using symmetric memory, removing the intermediate HBM round trips entirely.

## 3. Mechanism

Pipeline the three stages so that communication and compute run concurrently
on different resources. The scheduling primitive is a split of each stage into
an issue part and a wait part (`dispatch_a`/`dispatch_b`,
`combine_a`/`combine_b`, `prepare_async`/`finalize_async`) plus an explicit
stream/event or SM partition. The invariant: the expert kernel sees a complete
receive buffer, and combine sees a complete expert output, while the other
microbatch or the shared-expert MLP makes progress.

## 4. Algorithm / Dataflow

Serial baseline:

1. Dispatch all tokens for the layer.
2. Run expert GEMMs.
3. Combine and reduce.

SBO (one batch):

1. Issue dispatch on a communication stream with a reserved SM count.
2. Run shared-expert compute (and/or the previous layer's down GEMM) on the compute stream.
3. Wait for the dispatch event, run expert GEMMs.
4. Issue combine on the communication stream, overlapping the down GEMM or the shared-expert add; wait before the next layer.

DBO/TBO (two microbatches):

1. Split the batch by token count (TBO can also split by sequence/chunk).
2. Microbatch A: dispatch -> GEMM -> combine.
3. Microbatch B starts its dispatch while A computes; A's combine overlaps B's GEMM. Each microbatch owns its own dispatch handle and stream.
4. Merge the two outputs (TBO) or commit per ubatch (DBO).

Synchronization points: the receive event before the expert kernel, the
combine-send event before the next layer's dispatch, and the final merge/commit.
Every stage must be called by every EP rank, including ranks with zero tokens.

## 5. Data Structures / Tensor Layout

- vLLM modular pipeline: `FusedMoEPrepareAndFinalize` + `FusedMoEExperts` are composed by `FusedMoEKernel`; `prepare_async` returns `(hook, receiver)` and `finalize_async` returns a hook plus a receiver, which is what DBO registers `vllm/model_executor/layers/fused_moe/modular_kernel.py:244-498`, `vllm/model_executor/layers/fused_moe/modular_kernel.py:1891-1960`.
- vLLM DBO state lives in `vllm/v1/worker/ubatching.py`: a thread-local ubatch context, `dbo_enabled(schedule)`, `dbo_current_ubatch_id`, and `dbo_register_recv_hook`/`dbo_yield` `vllm/v1/worker/ubatching.py:157-200`.
- SGLang pipeline: `BaseDispatcher.dispatch/dispatch_a/dispatch_b` and `combine/combine_a/combine_b`, with an explicit `_Stage` state machine that rejects out-of-order calls `python/sglang/srt/layers/moe/token_dispatcher/base.py:322-447`, `python/sglang/srt/layers/moe/token_dispatcher/deepep.py:999-1166`.
- SGLang SBO state: `CombineOverlapArgs {overlap, stream, wait_event, num_sms, signal, block_m, threshold}` and `DownGemmOverlapArgs {num_sms, signal, start_event}` `python/sglang/srt/batch_overlap/single_batch_overlap.py:63-79`.
- SGLang TBO keeps two inner dispatchers (one per microbatch) inside `MaybeTboDeepEPDispatcher`; the microbatch index selects the inner dispatcher `python/sglang/srt/batch_overlap/two_batch_overlap.py:1162-1214`.
- SGLang DeepEP v2 dispatch output carries `is_expanded`, `use_masked_gemm`, `expected_m`, `masked_max_m`, and `total_expanded`, which selects the pipeline variant (masked vs contiguous) per phase `python/sglang/srt/layers/moe/token_dispatcher/deepep_v2.py:58-75`.

## 6. Cost Model

- Serial: `D + G + C` per layer, times the number of MoE layers.
- SBO: communication and compute share SMs, so the effective time is roughly `max(G * S_total/(S_total-S_comm), D+C)` when they overlap fully; splitting too many SMs to communication slows the GEMM.
- DBO/TBO: steady state per microbatch is `max(G, D+C)` plus the pipeline fill/drain (one dispatch at the start, one combine at the end).
- Communication bytes are unchanged by overlap: `T*k*H*bpp` each way plus counts; overlap changes utilization, not volume.
- When it helps: `D+C` is a large fraction of `G` (decode with EP, wide EP, slow inter-node links) and the collectives are asynchronous-capable.
- When it does not: `G >> D+C` (compute-bound prefill on NVLink), collectives that require host synchronization, or batches too small to split into two microbatches without hurting GEMM efficiency.

## 7. When It Helps / When It Does Not

- Helps: decode with EP where the all-to-all latency is comparable to the expert GEMM, and multi-node deployments where the inter-node combine is the bottleneck.
- Helps: shared-expert MLPs, which are dense compute that can run while the routed all-to-all is in flight (SBO/DBO both exploit this).
- Does not help: TP-only MoE (no all-to-all), single-GPU MoE, or prefill on a fast NVLink domain where the GEMM dominates.
- Two microbatches halve the per-GEMM batch, which can hurt small-M decode; TBO therefore has a token-distribution threshold to decide whether splitting is worthwhile `python/sglang/srt/arg_groups/fields/exec_.py:1254-1261`.
- CUDA graphs and collectives interact: DeepEP normal is not capturable in SGLang and runs as an eager node inside a breakable graph, while masked low-latency dispatch can be captured `python/sglang/srt/layers/moe/ep_moe/layer.py:189-221`.

## 8. vLLM Implementation

- Default at the pin: the deployed path is the modular prepare/finalize pipeline with `--all2all-backend auto`. `auto` selects FlashInfer NVLink one-sided only when the fabric and deployment gates pass (Blackwell/Rubin-class fabric, EP without an elastic/MoE-EP backend, no LoRA or batch-invariant mode, BF16/FP16/ModelOpt NVFP4 or 128x128 block FP8, supported top-k and homogeneous layers); otherwise it selects allgather+reduce-scatter. DBO and MegaMoE are opt-in `vllm/config/parallel.py:129-170`.
- `FusedMoEKernelModularImpl._prepare` wraps `prepare_async`; when DBO is active it registers the receive hook with the ubatch context and yields instead of calling the hook inline, so another ubatch can run `vllm/model_executor/layers/fused_moe/modular_kernel.py:1379-1467`.
- `_finalize` overlaps shared-expert compute with the async finalize and uses the same DBO hook registration, with an assertion that a synchronous prepare/finalize either supports DBO or is not run under it `vllm/model_executor/layers/fused_moe/modular_kernel.py:1558-1640`.
- DBO has two schedules: `dispatch-combine-overlap` overlaps the sparse all-to-all and runs with DeepEP HT/LL, `nixl_ep`, or `mooncake_ep` on CUDA (plus `allgather_reducescatter` on ROCm), DP+EP; `all-reduce-overlap` overlaps TP all-reduces with one DP rank and no EP. `vllm/config/vllm.py:2309-2339` `--enable-dbo` and `--ubatch-size` control DBO, and `--dbo-schedule` selects the schedule (defaulted from the deployment) [5e51c0ca10](https://github.com/vllm-project/vllm/commit/5e51c0ca1041168de7aa9e096982aebaeebabd38) `docs/design/dbo.md:33-40`, `docs/design/dbo.md:88-95`, `vllm/config/parallel.py:49`.
- Low-latency vs high-throughput all-to-all is a backend choice: `deepep_high_throughput` selects `DeepEPHTPrepareAndFinalize`, `deepep_low_latency` selects `DeepEPLLPrepareAndFinalize` with `max_tokens_per_rank = moe.max_num_tokens` `vllm/model_executor/layers/fused_moe/all2all_utils.py:245-300`, `vllm/model_executor/layers/fused_moe/config.py:1088-1102`.
- `PaddedStandard` exists for all-to-all backends (DeepEP v2) that cannot report the received count without a host sync, which is also what makes them capturable; consuming kernels must skip `-1` rows `vllm/model_executor/layers/fused_moe/modular_kernel.py:102-121`.
- MegaMoE is a single `DeepGemmMegaMoEExperts` launch that owns routed experts and optionally the shared expert, with weights registered in the kernel layout and no post-load transform. It is explicit (`--moe-backend deep_gemm_mega_moe` or a FlashInfer MoE-EP backend), never selected by `auto`, and the FlashInfer MoE-EP variants bind `all2all_backend=passthrough` `vllm/model_executor/layers/fused_moe/deep_gemm_mega_moe.py:270-306`, `vllm/config/kernel.py:178-195`, `vllm/config/kernel.py:219-255`.
- `prepare_megamoe_inputs` builds the fused input (top-k stores, quantization, EPLB kernel args) before the MegaMoE launch `vllm/model_executor/layers/fused_moe/prepare_megamoe.py:533-664`.
- SM90 MXFP4 MegaMoE runs FP4 experts through the same fused path. [127dd027d7](https://github.com/vllm-project/vllm/commit/127dd027d71afe6d349059245c887bb1c80bee1d) `vllm/model_executor/layers/fused_moe/deep_gemm_mega_moe.py:270-330`
- SM90 block-FP8 MegaMoE via FlashInfer MoE-EP is the FP8 fused path in the FlashInfer MoE-EP expert wrapper: the wrapper recognizes block-FP8 weights, reorders `w13` for the SM90 kernel, and guards router-weight-on-input. [94febce756](https://github.com/vllm-project/vllm/commit/94febce7563ae2d67a062dc0f8ab408cd817f66c) `vllm/model_executor/layers/fused_moe/experts/flashinfer_moe_ep.py:164-176`, `vllm/model_executor/layers/fused_moe/flashinfer_moe_ep.py:55-90`, `vllm/model_executor/layers/fused_moe/flashinfer_moe_ep.py:314-350`

## 9. SGLang Implementation

- For non-MegaMoE deployments the SGLang overlap path is DeepEP `auto` (normal prefill / low-latency decode) plus SBO or TBO; MegaMoE / FlashInfer MegaMoE replace the three-stage pipeline on supported checkpoints (SM90 block-FP8, SM100-class MXFP4/NVFP4; ROCm Aiter MegaMoEv2) and reject SBO/TBO `python/sglang/srt/arg_groups/mega_moe_hook.py:32-52`.
- `DeepEPMoE.forward_impl` is the explicit three-stage pipeline: `dispatcher.dispatch` -> `run_moe_core` -> `dispatcher.combine`; the breakable/piecewise CUDA-graph branches wrap the same stages `python/sglang/srt/layers/moe/ep_moe/layer.py:189-240`.
- Low-latency DeepEP combine can run on an alternate stream with `overlap=True`, a signal tensor, and an SM count, while the compute stream continues the down GEMM; a `wait_event` orders the two `python/sglang/srt/layers/moe/token_dispatcher/deepep.py:919-978`.
- SBO for MoE models partitions SMs and overlaps dispatch/combine with expert compute; `SboFlags` selects combine/down-GEMM two-stream overlap, dispatch/shared-expert one-stream overlap, and shared-expert fusion. [20aad5b5ab](https://github.com/sgl-project/sglang/commit/20aad5b5abcad8179563161aedefcdb152c4b70a) `python/sglang/srt/batch_overlap/single_batch_overlap.py:28-60`
- On Blackwell, shared experts can overlap the DeepEP dispatch inside SBO, which changes the SM split and the shared-expert fusion decision. [6ea491e439](https://github.com/sgl-project/sglang/commit/6ea491e4392d8cb4bcf38c21430eef594ed62eb6) `python/sglang/srt/batch_overlap/single_batch_overlap.py:43-60`
- TBO is the two-microbatch overlap selected by `--enable-two-batch-overlap`; `MaybeTboDeepEPDispatcher` instantiates two inner dispatchers and routes each call by microbatch index [0d47788025](https://github.com/sgl-project/sglang/commit/0d4778802576cb81add26aa4c8787a589e0d0076) `python/sglang/srt/batch_overlap/two_batch_overlap.py:1162-1214`, `python/sglang/srt/layers/moe/utils.py:748-752`.
- TBO splits sequences/chunks with `compute_split_seq_index` and `_split_array_by_balanced_sum`, and carries a CUDA-graph replay plugin for the split indices `python/sglang/srt/batch_overlap/two_batch_overlap.py:81-339`.
- MegaMoE in SGLang runs the routed experts (and the shared expert when fused) in one kernel; during capture it moves the mega launch to an alternate stream when the shared expert is fused or absent, so the caller can overlap other work, while a non-fused shared MLP runs separately on the main stream `python/sglang/srt/layers/moe/mega_moe.py:278-336`.
- MegaMoE supports DeepGEMM weight localization on SM 10.0/10.3. [24feb92de0](https://github.com/sgl-project/sglang/commit/24feb92de0678b33b9de4f42b908e015df11d6a3) `python/sglang/srt/layers/moe/mega_moe.py:59-106`
- FP4 MegaMoE (plus DSpark FP8 draft) serves ERNIE 5.5. [0d4d571d65](https://github.com/sgl-project/sglang/commit/0d4d571d6578b175e233c77dc808cb1591206757) `python/sglang/srt/layers/moe/mega_moe.py:54-106`
- MegaGate optionally fuses the router GEMM into the MoE launch and returns physical dispatch maps, removing a separate routing launch before MegaMoE; it is opt-in via `SGLANG_OPT_DEEPGEMM_MEGA_GATE` (default off) for DeepSeek V4.1 on SM100 `python/sglang/srt/layers/moe/mega_gate.py:33-60`, `python/sglang/srt/layers/moe/mega_gate.py:175-260`, `python/sglang/srt/environ.py:1783`.
- DeepEP mode `auto` is the per-phase pipeline policy: normal for an extend/prefill batch and low-latency for decode `python/sglang/srt/layers/moe/utils.py:344-363`, `python/sglang/srt/layers/moe/token_dispatcher/deepep.py:1124-1132`.

## 10. Comparison

- vLLM encodes overlap in the prepare/finalize interface (`prepare_async`, `finalize_async`, `supports_dbo`) and centralizes the scheduling decision in the modular kernel; SGLang encodes it in dispatcher hooks (`dispatch_a/b`, `combine_a/b`) and in the SBO/TBO wrappers around them `vllm/model_executor/layers/fused_moe/modular_kernel.py:244-498`, `python/sglang/srt/layers/moe/token_dispatcher/base.py:322-447`.
- vLLM's DBO is a worker-level ubatch context shared by all layers; SGLang's TBO is a dispatcher-level pair of inner dispatchers plus a batch splitter `vllm/v1/worker/ubatching.py:157-200`, `python/sglang/srt/batch_overlap/two_batch_overlap.py:1162-1214`.
- SGLang exposes SBO SM partitioning on the combine kernel itself (`num_sms`, `signal`, `threshold`); vLLM does not have an equivalent combine-kernel SM partition in the modular path `python/sglang/srt/batch_overlap/single_batch_overlap.py:63-79`, `vllm/model_executor/layers/fused_moe/modular_kernel.py:1558-1640`.
- Both offer MegaMoE-style fused kernels for DeepSeek-V4-class models, but as explicit backends rather than `auto` defaults: vLLM names it `DeepGemmMegaMoEExperts` and SGLang `forward_mega_moe`; both fuse the shared expert when the layout allows `vllm/model_executor/layers/fused_moe/deep_gemm_mega_moe.py:270-306`, `python/sglang/srt/layers/moe/mega_moe.py:278-336`.
- Both select high-throughput vs low-latency all-to-all per phase (vLLM by backend choice, SGLang by `deepep_mode=auto`) `vllm/model_executor/layers/fused_moe/config.py:1094-1102`, `python/sglang/srt/layers/moe/utils.py:344-363`.

## 11. Configuration / Compatibility

- vLLM: `--enable-dbo`, `--ubatch-size`, `--dbo-schedule`, and `VLLM_DBO_COMM_SMS` (default 20 SMs reserved for communication). `dispatch-combine-overlap` requires a DeepEP backend; `all-reduce-overlap` runs under pure TP with no EP. DBO schedules the modular prepare/finalize path, which MegaMoE bypasses `docs/design/dbo.md:33-40`, `vllm/config/parallel.py:399-415`, `vllm/envs.py:319`.
- vLLM: `--all2all-backend` defaults to `auto`; `deepep_high_throughput` / `deepep_low_latency` are the multi-node choices, and DeepEP HT/LL, `nixl_ep`, `mooncake_ep` (CUDA), plus `allgather_reducescatter` (ROCm) support `dispatch-combine-overlap` `vllm/config/parallel.py:339-365`, `vllm/config/vllm.py:2309-2339`.
- SGLang: `--enable-single-batch-overlap` and `--enable-two-batch-overlap` are mutually exclusive with `--moe-a2a-backend megamoe` `python/sglang/srt/arg_groups/fields/exec_.py:1248-1256`, `python/sglang/srt/arg_groups/mega_moe_hook.py:32-40`.
- SGLang: `--deepep-mode auto|normal|low_latency` and `--tbo-token-distribution-threshold` (0 disables two-chunk overlap) `python/sglang/srt/arg_groups/fields/exec_.py:1053-1060`, `python/sglang/srt/arg_groups/fields/exec_.py:1254-1261`.
- SGLang TBO has backend constraints (DeepEP, Mooncake, MoRI, NIXL, PPLX are wrapped; a plain `none` backend has no all-to-all to overlap) `python/sglang/srt/batch_overlap/two_batch_overlap.py:1162-1188`.
- CUDA graph: DeepEP normal is eager-only in SGLang, and the MoE layer routes standard/breakable/piecewise graph paths explicitly; MegaMoE's alt-stream launch is likewise gated on capture mode `python/sglang/srt/layers/moe/ep_moe/layer.py:189-221`, `python/sglang/srt/layers/moe/mega_moe.py:292-305`.
- Speculative decoding: SGLang marks draft MoE layers so they do not write the target's routed-expert capture buffer `python/sglang/srt/state_capturer/routed_experts.py:291-304`; vLLM gives the draft a separate EPLB model state and optional `draft_num_redundant_experts` `vllm/v1/worker/gpu/eplb_utils.py:154-160`, `vllm/config/parallel.py:195-201`.

## 12. Failure Modes / Diagnostics

- TPOT does not improve with EP -> dispatch/combine are serialized; check for a host sync between stages and whether the backend supports async prepare `vllm/model_executor/layers/fused_moe/modular_kernel.py:1379-1405`.
- Hang when enabling TBO/DBO -> one microbatch called a collective the other did not, or a rank had zero tokens and skipped the handle; every rank must participate in every stage `vllm/v1/worker/ubatching.py:157-200`, `python/sglang/srt/batch_overlap/two_batch_overlap.py:1162-1214`.
- CUDA-graph capture fails after enabling EP -> a collective needs a host count; use a masked/low-latency backend or keep that layer eager `python/sglang/srt/layers/moe/ep_moe/layer.py:189-201`.
- Overlap gives slower GEMM -> too many SMs reserved for communication; tune `num_sms` / `VLLM_DBO_COMM_SMS` `python/sglang/srt/batch_overlap/single_batch_overlap.py:100-140`.
- Shared-expert output double-counted -> the shared MLP ran both inside the fused kernel and in the model; check the `fused_shared` decision `python/sglang/srt/layers/moe/mega_moe.py:278-300`.
- Wrong tokens in a microbatch -> TBO split index and `num_token_non_padded` disagree; check the split and replay plugin `python/sglang/srt/batch_overlap/two_batch_overlap.py:289-339`.

## 13. Performance Evidence

- No measured overlap numbers with `gpu/dtype/shape` were produced for this page. The cited PRs are 提交口径 only: DBO under pure TP [5e51c0ca10](https://github.com/vllm-project/vllm/commit/5e51c0ca1041168de7aa9e096982aebaeebabd38), SBO for MoE [20aad5b5ab](https://github.com/sgl-project/sglang/commit/20aad5b5abcad8179563161aedefcdb152c4b70a), and MegaMoE extensions [127dd027d7](https://github.com/vllm-project/vllm/commit/127dd027d71afe6d349059245c887bb1c80bee1d), [24feb92de0](https://github.com/sgl-project/sglang/commit/24feb92de0678b33b9de4f42b908e015df11d6a3).
- SBO/DBO/TBO speedup over the serial pipeline: 待验证 (needs `gpu`, `EP`, `T`, hidden size, interconnect, and the schedule).
- MegaMoE vs modular dispatch-compute-combine: 待验证.
- Overlap efficiency vs SM split: 待验证.

## 14. Related Mechanisms

- implements: [Communication/Compute Overlap](../communication/communication-overlap.md) — the MoE-specific instance of the general overlap pattern.
- uses: [Token Dispatch](token-dispatch.md) and [Combine](combine.md) — the two communication stages being overlapped.
- uses: [Expert Compute](expert-compute.md) — the compute stage.
- requires: [Expert Parallelism](../parallelism/expert-parallelism.md) — EP is what makes dispatch/combine a network cost.
- extends: [CUDA Graph](../graph-compile/cuda-graph.md) — breakable/piecewise graphs wrap the pipeline.
- measured_by: [End-to-end Metrics](../observability/end-to-end-metrics.md).

## 15. Sources

- vLLM pinned code: `vllm/model_executor/layers/fused_moe/modular_kernel.py`, `prepare_finalize/`, `deep_gemm_mega_moe.py`, `prepare_megamoe.py`, `vllm/v1/worker/ubatching.py`, `vllm/config/parallel.py`.
- SGLang pinned code: `python/sglang/srt/batch_overlap/`, `python/sglang/srt/layers/moe/ep_moe/layer.py`, `python/sglang/srt/layers/moe/mega_moe.py`, `python/sglang/srt/layers/moe/mega_gate.py`, `python/sglang/srt/layers/moe/token_dispatcher/deepep.py`.
- Commit URLs are inline in sections 8 and 9.
