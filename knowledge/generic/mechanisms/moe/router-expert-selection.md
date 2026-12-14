---
id: mechanism.moe.router
type: mechanism
domain: moe
family: moe-router
title: Router and Expert Selection
aliases: [MoE Router, Top-k Gating, Expert Selection, 路由, 专家选择]
frameworks: [vllm, sglang]
phases: [prefill, decode]
bottlenecks: [compute, hbm-bandwidth, kernel-launch]
scope: [operator, layer]
model_patterns: [moe]
priority: P0
verified_at: '2026-12-03'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: A sparse MoE layer replaces one dense FFN with `E` experts and lets each token use only `k` of them.
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# Router and Expert Selection

## 1. Problem

A sparse MoE layer replaces one dense FFN with `E` experts and lets each token
use only `k` of them. The router is the small gate that decides which `k`. Its
own FLOPs are negligible, but its output decides everything downstream: the
all-to-all fan-out, the per-expert GEMM shapes, the combine traffic, and the
accuracy of the model. The operator symptoms are (a) a decode step dominated by
a chain of tiny launch-bound routing kernels, (b) a few hot experts that make
one EP rank the straggler, and (c) an accuracy drop after changing scoring,
bias, renormalization, or routed scaling. Metrics: router latency per layer,
top-k expert histogram, expert max/mean token load, and route-for-route
agreement against a reference gate.

## 2. First Principles

- Gate cost: `2*T*D*E` FLOPs and `E*D*bpp` weight bytes per layer, where `T` is the token count, `D` the hidden size, `E` the expert count. Decode has small `T`, so the gate is a GEMV bounded by reading the gate weight; prefill turns it into a GEMM.
- Selection cost is `O(T*E)` score scans plus `O(T*k log E)` for top-k. Group-limited routing first reduces `E` candidates to `E*topk_group/G`.
- Bias correction is a selection-time transform: the biased score picks the experts, the unbiased score supplies the routing weights.
- Renormalization divides the selected weights by their sum; `routed_scaling_factor` multiplies them (or is deferred to the epilogue). Applying either twice is a silent accuracy bug.
- Capacity/drop: at the pin, neither implementation exposes a token-dropping capacity factor in the router path; every token keeps `k` routes, including kernel-level alignment padding which is marked with id `-1`.

## 3. Mechanism

The invariant is a four-stage pipeline per token: score every expert, select
`k` (optionally within `topk_group` groups), turn the selected scores into
weights, then translate logical expert ids to the physical slots owned by EP
ranks. Only the first three stages are model semantics; the last is deployment
state and must not change the selected set. Implementations differ in where the
stages are fused and where the padding/expert-map fixups run, not in the
invariant.

## 4. Algorithm / Dataflow

1. Compute `router_logits = hidden_states @ gate_weight.T`, shape `[T, E]`.
2. Optional activation: `softmax`, `sigmoid`, or `sqrt(softplus)` (DeepSeek V4).
3. Optional bias: `scores_for_choice = scores + e_score_correction_bias`; the weights still come from unbiased `scores`.
4. Optional group stage: score each of `G` groups (max, or sum of top-2 when a correction bias exists), keep `topk_group` groups, mask the rest.
5. Top-k over the surviving candidates, yielding `topk_ids [T, k]` and `topk_weights [T, k]`.
6. Renormalize and/or multiply by `routed_scaling_factor` (unless the kernel folds the scale in and the epilogue is told to skip it).
7. Map logical ids to physical ids when EPLB/redundant experts are active, and record the logical load counters.
8. Convert ids to the dispatch dtype (`int32` locally, `int64` for DeepEP).

All stages are device-side; there is no host synchronization on the routing
path. The one ordering boundary is that EPLB load recording must observe the
logical ids *before* the logical-to-physical map is applied, and the kernel
selection (`RoutingMethodType`) must be fixed before the launch so the expert
kernel and the router agree on the weight semantics.

## 5. Data Structures / Tensor Layout

- `topk_weights`: `[T, k]`, `float32` in both frameworks; `k` may include fused shared-expert columns in SGLang (`topk = routed + shared slots`) `vllm/model_executor/layers/fused_moe/router/fused_topk_router.py:160-183`, `python/sglang/srt/layers/moe/topk.py:290-323`.
- `topk_ids`: `[T, k]`, `int32` at the router boundary. vLLM optionally emits `indices_type` (e.g. `int64` for DeepEP); SGLang converts to `int64` inside the DeepEP dispatcher `vllm/model_executor/layers/fused_moe/router/fused_topk_router.py:175-183`, `python/sglang/srt/layers/moe/token_dispatcher/deepep.py:770-783`.
- vLLM `RoutingMethodType` is an `IntEnum` encoding the exact score/bias/group/ renorm combination so kernel backends can select a matching implementation `vllm/model_executor/layers/fused_moe/config.py:133-199`.
- SGLang has three routing output formats: `StandardTopKOutput` (explicit ids and weights), `BypassedTopKOutput` (raw logits plus `TopKConfig`, for kernels that route internally), and `PackedTopKOutput` (int32 packing expert id in the upper 16 bits and a bf16 weight in the lower 16 bits) `python/sglang/srt/layers/moe/topk.py:385-460`.
- Group scoring temporaries are `[T, G]`; the group mask is expanded back to `[T, E]` before the final top-k.

## 6. Cost Model

- Compute: gate `2*T*D*E`; group stage `2*T*E` (top-2 sum) plus `T*G`; final top-k `O(T*E)` comparisons. For `E=256, k=8, G=8`, selection is a few percent of the layer's expert GEMM FLOPs.
- Memory: gate weight `E*D*bpp` read per token batch; the top-k tensors are `2*T*k*4` bytes (plus `token_expert_indices` in the Triton path).
- Communication: none inside the router; the routing distribution sets the dispatch volume (`T*k` routes) and the max per-expert load.
- When it helps: fused top-k kernels collapse score+bias+group+topk+renorm into one launch, which matters when `T` is small (decode) and each launch is a fixed cost.
- When it does not: with large prefill batches the gate GEMM dominates and router kernel choice is second order.

## 7. When It Helps / When It Does Not

- Helps: decode with small `T` (launch-bound), models with `E` in the hundreds where a Python or multi-kernel top-k becomes visible, and EP deployments where a biased router must also apply the physical-id map.
- Does not help: dense models (no router), `E` tiny (top-k over a handful of experts is noise), or batches so large that the gate GEMM is the bottleneck.
- Group-limited routing exists because ungrouped top-k on DeepSeek-style models concentrates load; it reduces the candidate set but adds a group reduction.
- Determinism matters for batch-invariant serving: `torch.topk(sorted=True)` in vLLM and eager routing kernels in SGLang remove order-dependent tie breaks `vllm/model_executor/layers/fused_moe/router/grouped_topk_router.py:147-149`, `python/sglang/srt/layers/moe/topk.py:114-125`.

## 8. vLLM Implementation

- `FusedMoEFactory` builds the router, the routed-expert weights, and the runner [6e311c6e20](https://github.com/vllm-project/vllm/commit/6e311c6e2014a54868e2cbedf944a6873d06228b) `vllm/model_executor/layers/fused_moe/layer.py:95-158`; `create_fused_moe_router` picks the router class by priority: zero-expert, CPU, grouped top-k, custom function, bias/hash, AITER shared, then plain fused top-k [327a02d8db](https://github.com/vllm-project/vllm/commit/327a02d8db86e57f2488779b0c1b133da5f03fb5) `vllm/model_executor/layers/fused_moe/router/router_factory.py:42-287`. Zero-expert, grouped, custom, bias/hash, and plain are the model-driven SOTA selection; `CPURouter` and `AiterSharedRoutedFusedMoERouter` are CPU and ROCm AITER compatibility `vllm/model_executor/layers/fused_moe/router/router_factory.py:44-76`.
- `BaseRouter` is a template method: validate EPLB state, call `_compute_routing`, capture logical ids, apply the EPLB logical-to-physical map, then cast ids. [327a02d8db](https://github.com/vllm-project/vllm/commit/327a02d8db86e57f2488779b0c1b133da5f03fb5) `vllm/model_executor/layers/fused_moe/router/base_router.py:248-293`
- Degenerate grouped routing (`num_expert_group<=1`, `topk_group<=1`) falls through to the non-grouped chain only when doing so preserves the advertised routing method and the scale is handled downstream `vllm/model_executor/layers/fused_moe/router/router_factory.py:172-220`.
- Plain top-k allocates `topk_weights [M,k] fp32`, `topk_ids [M,k] int32`, and `token_expert_indices`, then calls `ops.topk_softmax` or `ops.topk_sigmoid`; padding rows are masked through `get_moe_padding_mask` `vllm/model_executor/layers/fused_moe/router/fused_topk_router.py:160-207`, `vllm/model_executor/layers/fused_moe/router/base_router.py:132-144`.
- Grouped top-k uses one fused kernel when bias is present, `G<=32`, `k<=32`, and `VLLM_USE_FUSED_MOE_GROUPED_TOPK` (default on); otherwise it computes softmax/sigmoid, group scores (`top-2 sum` with bias, `max` without), masks groups, and runs `torch.topk`. [8a3cd90af5](https://github.com/vllm-project/vllm/commit/8a3cd90af534c39425ebfdfd295eea0a4582d541) `vllm/model_executor/layers/fused_moe/router/grouped_topk_router.py:31-178`
- `FusedTopKBiasRouter` adds the correction bias for selection only and keeps the original score for the weight; DeepSeek V4 additionally supports a `hash_indices_table` that maps `input_ids` directly to experts and a vision-specific `bias_vl` selected by five sentinel token ids. [4d51588e23](https://github.com/vllm-project/vllm/commit/4d51588e2381018348f1022dfa3a7698899805b7) `vllm/model_executor/layers/fused_moe/router/fused_topk_bias_router.py:348-407`
- DP/CUDA-graph padding rows are routed to no expert by default since PR #66799: the routing kernel is handed `is_padding` and writes `-1` ids and zero weights for those rows. [fee9686811](https://github.com/vllm-project/vllm/commit/fee9686811b7c060c404dba0c6a5a6007de4659b) `vllm/model_executor/layers/fused_moe/router/grouped_topk_router.py:348-378`
- `RoutingMethodType` drives kernel selection: sigmoid/softmax x renorm x group x bias maps to `DeepSeekV3`, `MiniMax2`, `SigmoidRenorm`, `RenormalizeNaive`, `Default`, and the non-FlashInfer `DeepseekV4`/`Custom` values `vllm/model_executor/layers/fused_moe/config.py:133-199`.
- `VLLM_MOE_ROUTING_SIMULATION_STRATEGY` replaces the chosen router with a `RoutingSimulatorRouter` after construction, without changing the advertised kernel routing method `vllm/model_executor/layers/fused_moe/router/router_factory.py:280-286`.

## 9. SGLang Implementation

- `select_experts` is the single entry point: it resolves `TopKConfig`, handles per-token dynamic bias, then dispatches to grouped, biased-grouped, native, custom, FlashInfer, AITER, or JIT router paths `python/sglang/srt/layers/moe/topk.py:2933-2962`, `python/sglang/srt/layers/moe/topk.py:3032-3092`.
- On CUDA the plain softmax/sigmoid router is the JIT `moe_fused_gate` kernel, which subsumes the AOT `topk_softmax`/`topk_sigmoid` CUDA kernels; a one-warp-per-token CUDA router covers sigmoid, sqrtsoftplus, and softmax shapes. [4494d68237](https://github.com/sgl-project/sglang/commit/4494d682373e36ac89ca1bd8a52cd5266f9baf84) `python/sglang/srt/layers/moe/topk.py:1321-1333`, `python/sglang/srt/layers/moe/topk.py:2082-2111`
- Grouped top-k without bias scores groups by `max`, masks with `0.0` (not `-inf`), then top-k; with bias it scores groups by the sum of the top-2 biased scores and masks with `-inf` `python/sglang/srt/layers/moe/topk.py:1412-1483`, `python/sglang/srt/layers/moe/topk.py:1773-1849`.
- Grouped routing on CUDA falls back to the unified Triton router (`moe_fused_gate`) when the FlashInfer envelope is not met `python/sglang/srt/layers/moe/topk.py:2173-2196`.
- The fused FlashInfer `fused_topk_deepseek` path is used when renormalization is on, `E` is a power of two, routed `k<=8`, and the group geometry fits `python/sglang/srt/layers/moe/topk.py:2112-2171`.
- `biased_grouped_topk_gpu` tries the JIT Triton grouped gate (opt-in), the one-warp CUDA router, then FlashInfer's `fused_topk_deepseek`; when that envelope is not met, CUDA grouped routing falls back to the unified Triton grouped gate, while AITER (HIP) and the Python grouped implementation are the compatibility paths for the remaining hardware/shape combinations. `SGLANG_OPT_USE_JIT_KERNEL_GROUPED_TOPK` is an opt-in consolidation switch, off by default `python/sglang/srt/layers/moe/topk.py:2047-2096`, `python/sglang/srt/environ.py:1789-1794`.
- Fused shared-expert columns are appended by the router or by post-processing; the router selects and renormalizes only routed experts when shared slots are per-rank/per-AITER `python/sglang/srt/layers/moe/topk.py:3022-3031`, `python/sglang/srt/layers/moe/topk.py:1606-1617`.
- Batch-invariant serving runs the routing functions eagerly, because Inductor autotuning can change reduction order and therefore expert ties. [19ef10682e](https://github.com/sgl-project/sglang/commit/19ef10682e6ef7864c6b5fda78aa5ca2c9673645) `python/sglang/srt/layers/moe/topk.py:114-137`
- Logical-to-physical remapping happens in `_post_process_topk_ids` at the end of `select_experts`, not inside the individual router kernels; the layer passes `ExpertLocationDispatchInfo` and the shared columns stay outside the EPLB table `python/sglang/srt/layers/moe/topk.py:3244-3260`, `python/sglang/srt/layers/moe/topk.py:2680-2730`, `python/sglang/srt/eplb/expert_location_dispatch.py:123-142`.
- DeepGEMM MegaMoE forces the standard TopK output format (`TopKOutputFormat.STANDARD`) so the fused kernel consumes the same `topk_ids`/`topk_weights` as every other runner [7b1ad1d861](https://github.com/sgl-project/sglang/commit/7b1ad1d861dc2d63a3caf6d5bab3d4993f1ea7ae) `python/sglang/srt/layers/moe/topk.py:821-826`; the optional MegaGate router fusion is opt-in via `SGLANG_OPT_DEEPGEMM_MEGA_GATE` (default off) `python/sglang/srt/environ.py:1783`.
- Benchmark-only balanced routing can override the gate through `SGLANG_SIMULATE_UNIFORM_EXPERTS` / `SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS` `python/sglang/srt/layers/moe/topk.py:2973-2980`, `python/sglang/srt/layers/moe/topk.py:2464-2545`.

## 10. Comparison

- vLLM models routing as a class hierarchy selected by a factory; SGLang models it as one `TopK` op with an output-format enum and a large internal dispatch `vllm/model_executor/layers/fused_moe/router/router_factory.py:42-287`, `python/sglang/srt/layers/moe/topk.py:369-460`.
- vLLM applies the EPLB logical-to-physical map inside the router base class after capturing logical ids; SGLang applies it in `_post_process_topk_ids` at the end of `select_experts`, after the router kernel has produced logical ids `vllm/model_executor/layers/fused_moe/router/base_router.py:248-293`, `python/sglang/srt/layers/moe/topk.py:2680-2730`.
- vLLM defaults to masking CUDA-graph/DP padding rows in the router; SGLang masks DP padding rows in the dispatcher or post-processing instead `vllm/model_executor/layers/fused_moe/router/base_router.py:132-144`, `python/sglang/srt/layers/moe/token_dispatcher/standard.py:252-285`.
- vLLM emits `int32` or a caller-chosen `indices_type`; SGLang emits `int32` and lets DeepEP widen to `int64` inside the dispatcher `vllm/model_executor/layers/fused_moe/router/fused_topk_router.py:175-183`, `python/sglang/srt/layers/moe/token_dispatcher/deepep.py:770-783`.
- Both keep the scale semantics explicit: vLLM has `RoutedScaleMode` (`ROUTER`/`OUTPUT`/`OUTPUT_FP16_GUARD`), and SGLang has `apply_routed_scaling_factor_on_output` plus a helper that tells the epilogue whether the router already folded the scale `vllm/model_executor/layers/fused_moe/config.py:111-128`, `python/sglang/srt/layers/moe/topk.py:2531-2545`.

## 11. Configuration / Compatibility

- vLLM: `VLLM_USE_FUSED_MOE_GROUPED_TOPK` default `1`, `VLLM_MOE_SKIP_PADDING` default `1`, `VLLM_BATCH_INVARIANT` forces `sorted=True`, `VLLM_MOE_ROUTING_SIMULATION_STRATEGY` for simulation `vllm/envs.py:226-227`, `vllm/envs.py:362`.
- vLLM model knobs: `scoring_func` (`softmax`/`sigmoid`/`sqrtsoftplus`), `renormalize`, `num_expert_group`, `topk_group`, `e_score_correction_bias`, `routed_scaling_factor`, `custom_routing_function`, `zero_expert_type`, `hash_indices_table`, `bias_vl` `vllm/model_executor/layers/fused_moe/layer.py:95-151`.
- SGLang: `SGLANG_OPT_USE_JIT_KERNEL_GROUPED_TOPK` (default off), `SGLANG_SIMULATE_UNIFORM_EXPERTS` / `SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS` `python/sglang/srt/environ.py:615`, `python/sglang/srt/environ.py:1794`.
- SGLang model knobs live in `TopKConfig`: `use_grouped_topk`, `topk_group`, `num_expert_group`, `correction_bias`, `routed_scaling_factor`, `scoring_func`, `sqrtsoftplus_log1p`, `custom_routing_function`, shared-slot configuration `python/sglang/srt/layers/moe/topk.py:290-323`.
- The router kernel must match the expert kernel's expected weight semantics; SGLang binds `runner_backend` and `routing_method_type` to the `TopK` op once `python/sglang/srt/layers/moe/topk.py:802-821`.

## 12. Failure Modes / Diagnostics

- Accuracy shift after enabling a fused router -> check scoring/bias/renorm semantics; vLLM's `RoutingMethodType` and SGLang's `TopKConfig` are the discriminating values `vllm/model_executor/layers/fused_moe/config.py:133-199`, `python/sglang/srt/layers/moe/topk.py:290-323`. Cheapest check: compare `topk_ids`/`topk_weights` against the eager reference for one layer.
- Straggler EP rank, low GPU utilization -> inspect the expert histogram (`topk_ids` bincount). Likely hot experts, not a router kernel bug; see [Expert Load Balance](expert-load-balance.md).
- `-1` ids leaking into an expert kernel -> padding rows were not masked, or a kernel that expects local ids received global ids `python/sglang/srt/layers/moe/token_dispatcher/standard.py:94-98`.
- NaN/garbage output rows under CUDA-graph decode -> padding rows were routed and their stale hidden states were combined; check `VLLM_MOE_SKIP_PADDING` and SGLang's `num_token_non_padded` masking `vllm/model_executor/layers/fused_moe/router/base_router.py:132-144`, `python/sglang/srt/layers/moe/topk.py:1965-2015`.
- Grouped routing silently falls back to ungrouped -> `num_experts` not divisible by `num_expert_group`; vLLM's `valid_grouping` check `vllm/model_executor/layers/fused_moe/router/grouped_topk_router.py:318-346`.
- Non-deterministic routes across runs -> autotuned reductions or unsorted top-k ties; enable batch-invariant mode `vllm/model_executor/layers/fused_moe/router/grouped_topk_router.py:147-149`, `python/sglang/srt/layers/moe/topk.py:114-125`.

## 13. Performance Evidence

- No measured router-only numbers were produced for this page. A router-kernel
  speedup reported in a commit title is 提交口径, not a measurement: the
  one-warp router PR reports no number in its title
  [4494d68237](https://github.com/sgl-project/sglang/commit/4494d682373e36ac89ca1bd8a52cd5266f9baf84).
- Router latency as a fraction of decode step: 待验证 (needs a per-layer profile with `E`, `k`, `T`, dtype recorded).
- Effect of fused grouped top-k on TTFT/TPOT: 待验证.

## 14. Related Mechanisms

- uses: [Expert Parallelism](../parallelism/expert-parallelism.md) — the logical-to-physical map and `-1` padding sentinel come from EP placement.
- uses: [Expert Load Balance](expert-load-balance.md) — routing counters feed EPLB; EPLB rewrites the physical map the router consumes.
- implements: [Token Dispatch](token-dispatch.md) — `topk_ids`/`topk_weights` are the dispatch input contract.
- measured_by: [End-to-end Metrics](../observability/end-to-end-metrics.md).
- failure_mode: [Numerical Quality](../quantization/numerical-quality.md) for scale/renorm semantics.

## 15. Sources

- vLLM pinned code: `vllm/model_executor/layers/fused_moe/router/`, `vllm/model_executor/layers/fused_moe/config.py`.
- SGLang pinned code: `python/sglang/srt/layers/moe/topk.py`, `python/sglang/srt/layers/moe/mega_gate.py`, `python/sglang/srt/eplb/expert_location_dispatch.py`.
- Commit URLs are inline in sections 8 and 9.
