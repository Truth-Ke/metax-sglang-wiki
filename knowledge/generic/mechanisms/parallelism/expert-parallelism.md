---
id: mechanism.parallelism.ep
type: mechanism
domain: parallelism
family: expert-parallel
title: Expert Parallelism
aliases: [EP, Expert Parallelism, 专家并行, Wide EP]
frameworks: [vllm, sglang]
phases: [prefill, decode]
bottlenecks: [hbm-capacity, network, synchronization]
scope: [rank-group, engine]
model_patterns: [moe, mla, sparse]
priority: P0
verified_at: '2026-12-02'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: 'MoE weights dominate HBM: a DeepSeek-class model has hundreds of experts, and TP-sharding every expert matrix is wasteful because only `top_k` experts are active per token.'
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# Expert Parallelism

## 1. Problem

MoE weights dominate HBM: a DeepSeek-class model has hundreds of experts, and
TP-sharding every expert matrix is wasteful because only `top_k` experts are
active per token. The operator sees the model not fitting even at high TP, or
TP all-reduce overhead on expert GEMMs whose local M is tiny. EP instead gives
each rank a disjoint set of experts and routes tokens to the ranks that own
their selected experts.

## 2. First Principles

Let there be `E` experts, `top_k` per token, `P` EP ranks, and `T` tokens per
step. Each rank stores `E/P` experts. With uniform routing, each rank receives
`T * top_k / P` tokens, so expert GEMM compute per rank is `1/P` of the
monolithic MoE. The price is an all-to-all:

Dispatch sends each token's hidden state (plus top-k weights/ids) to its expert
owners; combine returns the top-k outputs and weights them. Bytes per rank are
approximately `2 * (P-1)/P * T * top_k * hidden * dtype_bytes / P` for a
balanced permutation, plus metadata. EP wins when expert GEMM/HBM pressure
dominates the all-to-all; it loses at small `T`, skewed routing, or a slow
permutation fabric.

## 3. Mechanism

Shard experts, not tensors. The router runs on every rank and produces global
expert ids; a dispatcher permutes tokens to expert owners, each owner runs its
local experts, and a combine permutes results back. Placement is a separate
policy: contiguous, round-robin, replicated hot experts, or dynamically
rebalanced. All ranks in an EP group must execute the same collective sequence,
even if they own no token for a layer.

## 4. Algorithm / Dataflow

1. Router computes `top_k` global expert ids and weights per local token.
2. Dispatch builds a token→expert permutation, exchanges counts/sizes, then
   sends hidden states (and scales/ids) to owner ranks.
3. Each rank runs grouped GEMMs for its local experts.
4. Combine sends outputs back and applies the top-k weights.
5. A shared expert is computed separately (often TP-sharded) and added.
6. EPLB records per-expert load and periodically recomputes the map.

## 5. Data Structures / Tensor Layout

- Global→local expert map: `int32[global_num_experts]`, local slot for owned
  experts and `-1` otherwise
  (`vllm/model_executor/layers/fused_moe/expert_map_manager.py:22-115`).
- Placement strategy: `linear` (contiguous) or `round_robin`
  (`.../expert_map_manager.py:116-150`).
- SGLang builds the same map in `StandardDispatcher._build_local_expert_mapping`,
  with fused shared experts taking the last local ids
  (`.../token_dispatcher/standard.py:160-185`).
- EPLB maps: SGLang `ExpertLocationMetadata` holds per-layer logical experts and
  replicas (`python/sglang/srt/eplb/expert_location.py:85-120`); vLLM keeps
  `physical_to_logical_map` / `logical_to_physical_map` in `EplbModelState`,
  built initially by `EplbState.build_initial_global_physical_to_logical_map`
  (`vllm/distributed/eplb/eplb_state.py:112-165`, `:445-463`).
- Dispatch payload: hidden `[tokens, hidden]`, top-k ids/weights
  `[tokens, top_k]`, per-expert counts, and a pair of permutation indices.

## 6. Cost Model

- Compute: expert GEMM `1/P` per rank; router replicated; shared expert
  TP-sharded independently.
- Memory: expert weights `1/P` per rank; router and shared experts replicated
  (unless separately sharded); redundant EPLB replicas add `R/P` expert copies.
- Communication: dispatch + combine all-to-all, `O(T * top_k * hidden * bytes)`
  per MoE layer; NVLink for intra-node, RDMA/IB for multi-node.

## 7. When It Helps / When It Does Not

EP fits large MoE models and is usually paired with TP/attention-DP so attention
avoids the expert all-to-all. It helps at prefill and high-concurrency decode,
and stops helping when routed tokens per rank are too few for the grouped GEMM,
when load is skewed without EPLB, or when EP spans nodes over a slow fabric.

## 8. vLLM Implementation

- `--enable-expert-parallel` makes MoE layers use EP instead of TP for experts
  (`vllm/config/parallel.py:308-310`).
- The EP group is built across `DP x PCP x TP` for MoE models, one group per PP
  stage (`vllm/distributed/parallel_state.py:2410-2428`); a separate EPLB group
  with the same ranks isolates load-balancing collectives from the forward
  (`:2430-2455`).
- `FusedMoEParallelConfig.make` flattens TP across DP and PCP; when EP is on it
  sets `tp_size=1`, `ep_size=flattened_tp_size`, and `ep_rank=flattened_rank`,
  so each rank owns experts fully
  (`vllm/model_executor/layers/fused_moe/config.py:1188-1319`).
- `determine_expert_map` divides experts evenly, gives the remainder to the
  lowest ranks, and emits the `-1` map; `ExpertMapManager` also handles EPLB
  redundant slots and per-kernel routing tables
  (`vllm/model_executor/layers/fused_moe/expert_map_manager.py:22-150`,
  `:152-330`).
- Not every kernel supports `expert_map`; when it does not, the modular kernel
  sets `expert_map=None` even under EP, so those kernels require another
  dispatch strategy (`vllm/model_executor/layers/fused_moe/expert_map_manager.py:162-180`).
- EP support for DeepSeek V2 was added by
  [781096e3](https://github.com/vllm-project/vllm/commit/781096e385112f799c2b12a9aa2660b85efaf983);
  the TP-attention + EP-MoE + DP composition by
  [72c62eae](https://github.com/vllm-project/vllm/commit/72c62eae5f010e45e027f51593d68798f84ee789).
- All-to-all backends are selected by `--all2all-backend`; the default `auto`
  resolves to `flashinfer_nvlink_one_sided` only where it was measured to beat
  `allgather_reducescatter`, otherwise to `allgather_reducescatter`. CLI
  choices are `allgather_reducescatter`, `alltoall_batched`,
  `deepep_high_throughput`, `deepep_low_latency`, `deepep_v2`, `mori`,
  `moonep`, `nixl_ep`, `mooncake_ep`, `flashinfer_nvlink_one_sided`, and
  `flashinfer_nvlink_two_sided`; the deprecated
  `mori_high_throughput`/`mori_low_latency` spellings resolve to `mori`, and
  `flashinfer_all2allv` to `flashinfer_nvlink_two_sided`. `passthrough` is
  bound automatically for MoE-EP megakernels and is not a CLI choice, while
  `pplx`/`naive` were removed and fall back to `allgather_reducescatter` with a
  warning (`vllm/config/parallel.py:129-168,339-367`,
  `vllm/model_executor/layers/fused_moe/all2all_utils.py:144-200`).
- `ExpertMapManager` also owns the placement/update logic
  (`vllm/model_executor/layers/fused_moe/expert_map_manager.py:411-500`).
- EPLB: `EPLBConfig` uses a load window, a rearrangement interval, and
  `num_redundant_experts` (computed as the minimum count making
  `logical + redundant` divisible by `ep_size`)
  (`vllm/config/parallel.py:172-215`, `:795-812`); the policy runs in a
  persistent async policy subprocess
  ([8ad82dae](https://github.com/vllm-project/vllm/commit/8ad82dae1db5418b6f96d882d64721d13d68d7a8)),
  and the config shape was introduced by
  [e9fd658a](https://github.com/vllm-project/vllm/commit/e9fd658a736a4d30f7a367c317506c87ad7f5359).

## 9. SGLang Implementation

- `--ep-size` (`ep_size`, aliases `--expert-parallel-size`, `--ep`) sets the
  expert-parallel width; `moe_ep_size` is normalized from it
  (`python/sglang/srt/arg_groups/fields/parallel.py:327-340`).
- Groups: `_MOE_EP` is built over the EP axis, `_MOE_DP` and `_MOE_TP` are the
  remaining axes; the docstring example is `moe_dp=2, moe_ep=4, moe_tp=1` over
  `tp=8` (`python/sglang/srt/distributed/parallel_state.py:3020-3110`).
- The A2A backend enum covers `deepep`, `deepep_v2`, `mooncake`, `nixl`,
  `mori`, `flashinfer_nvlink_one_sided`, `flashinfer_megamoe`, `megamoe`,
  `pplx`, `ascend_fuseep`, `ascend_ops`, and `none`; the default is `none`
  (no A2A: every EP rank runs the MoE over the same tokens and partial outputs
  are summed), read by `get_moe_a2a_backend`
  (`python/sglang/srt/layers/moe/utils.py:35-49`, `:601-620`;
  `python/sglang/srt/arg_groups/fields/exec_.py:983-1018`;
  `python/sglang/srt/arg_groups/parallel_hook.py:894-896`).
- Every backend implements `BaseDispatcher.dispatch/combine`
  (`python/sglang/srt/layers/moe/token_dispatcher/base.py:322-360`); classes:
  `.../token_dispatcher/deepep.py:999`, `.../token_dispatcher/mooncake.py:314`,
  `.../token_dispatcher/pplx.py:417`, `.../token_dispatcher/moriep.py:1643`; the
  DeepEP dispatcher adds `dispatch_a`/`combine_a` halves for overlap
  (`.../token_dispatcher/deepep.py:419-429`, `:568-708`).
- `StandardDispatcher` keeps global expert ids in most kernels and builds a
  local map only when needed (`.../token_dispatcher/standard.py:117-260`);
  FlashInfer cutlass may all-gather top-k/hidden instead of all-to-all.
- DeepEP low-latency
  [23c764b1](https://github.com/sgl-project/sglang/commit/23c764b18aeb37c42ddedd7468f1a5753df1f232)
  and FlashInfer all-to-all
  [2c2c4e44](https://github.com/sgl-project/sglang/commit/2c2c4e446b99c529896b3377b24e1b48b6a52e61)
  were added in turn.
- Expert load is recorded cheaply, then rebalanced; dynamic rebalancing
  [7a80f565](https://github.com/sgl-project/sglang/commit/7a80f56513752e2ed63beed542daaf28119cd89a)
  and online relocation
  [0fde0356](https://github.com/sgl-project/sglang/commit/0fde0356cc44bca9a7727a3a2e2c2d10cd5bd30f)
  live in `python/sglang/srt/eplb/eplb_manager.py:35-110`.
- `--ep-num-redundant-experts` is at
  `python/sglang/srt/arg_groups/fields/exec_.py:1069`.

## 10. Comparison

- vLLM EP spans DP×PCP×TP and replaces MoE TP (`tp_size=1` for experts);
  SGLang keeps separate `moe_ep`, `moe_dp`, and `moe_tp` widths.
- vLLM defaults to `allgather_reducescatter`, selecting one-sided NVLink only
  where measured better (GB200/GB300/VR200, or a single-node HGX B200/B300
  deployment with supported dtype and MoE backend); SGLang defaults to no A2A
  (`none`) and exposes DeepEP/Mooncake/MORI/PPLX/MegaMoE as opt-in backends.
- Both use a global→local map with `-1`; vLLM also chooses linear/round-robin
  placement and handles kernels that cannot consume the map.
- EPLB: vLLM computes a minimum redundant count and runs policy in a subprocess;
  SGLang records distributions, supports hierarchical rebalance/LPLB, and can
  relocate online.

## 11. Configuration / Compatibility

- vLLM: `--enable-expert-parallel`, `--all2all-backend`, `--enable-eplb`,
  `--eplb-config.*`, `--enable-elastic-ep` (`vllm/config/parallel.py:308-400`).
- SGLang: `--ep-size`, `--moe-a2a-backend`, `--deepep-mode`,
  `--ep-num-redundant-experts`, `--max-ep-size`
  (`python/sglang/srt/arg_groups/fields/parallel.py:327-360`;
  `python/sglang/srt/layers/moe/utils.py:724-760`).
- Constraints: `global_num_experts % ep_size == 0` (vLLM fused MoE,
  `vllm/model_executor/layers/fused_moe/layer.py:285-291`); EPLB needs EP plus
  TP/PCP/DP > 1 (`vllm/config/parallel.py:730-760`); SGLang requires
  `ep_size * moe_dp_size <= tp_size`, equality when `ep_size > 1`
  (`python/sglang/srt/arg_groups/parallel_hook.py:150-166`).
- `--deepep-mode auto` means `low_latency` for a decode batch and `normal` for
  a prefill batch (`python/sglang/srt/arg_groups/fields/exec_.py:1054-1055`).
  `moe_hook.py` forces `low_latency` for flashinfer_cutedsl (462-473) and PPLX
  (672-678), forces `normal` for MORI (636-643), and disables CUDA graphs for
  DeepEP `normal` (481-496) (`python/sglang/srt/arg_groups/moe_hook.py`).

## 12. Failure Modes / Diagnostics

- Symptom: one expert rank saturated. Cause: skewed routing. Check per-expert
  counts and EPLB balancedness; rebalance or add redundant experts.
- Symptom: hang in dispatch. Cause: size-exchange disagreement or an empty
  layer that skipped the collective; check the zero-token path.
- Symptom: wrong outputs after EPLB. Cause: map not committed on all ranks or a
  migration in flight; check the EPLB step counter and async flag.
- Symptom: OOM at load. Cause: replicated router/shared experts or too many
  redundant experts; check per-rank expert count.
- Symptom: kernel ignores `expert_map`. Cause: the selected kernel lacks map
  support and vLLM sets it to `None`; check the MoE runner backend.

## 13. Performance Evidence

- Measured EP/all-to-all throughput and 提交口径 numbers for named
  GPU/dtype/shape: 待验证; no pinned artifact carries the required
  `gpu/dtype/shape/metric/value/source` tuple.

## 14. Related Mechanisms

- part_of: `parallelism-composition.md`; alternative_to:
  `tensor-parallelism.md` for expert layers.
- uses: `mechanisms/moe/router-expert-selection.md` and
  `mechanisms/moe/token-dispatch.md` (not yet written).
- interacts_with: `attention-data-parallelism.md` (TP attention + EP MoE),
  `pipeline-parallelism.md` (EP stays inside one PP stage).
- measured_by: `mechanisms/moe/expert-load-balance.md` (not yet written).

## 15. Sources

- vLLM: `vllm/config/parallel.py`, `.../fused_moe/config.py`,
  `.../fused_moe/expert_map_manager.py`, `vllm/distributed/parallel_state.py`,
  `vllm/distributed/eplb/`, `vllm/distributed/device_communicators/all2all.py`.
- SGLang: `python/sglang/srt/layers/moe/utils.py`,
  `.../moe/token_dispatcher/`, `.../distributed/parallel_state.py`,
  `python/sglang/srt/eplb/`, `.../arg_groups/fields/parallel.py`,
  `.../arg_groups/parallel_hook.py`.
- Commits are inline above; line numbers are from the pins in frontmatter.
