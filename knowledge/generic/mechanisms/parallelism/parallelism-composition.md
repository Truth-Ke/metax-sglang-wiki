---
id: mechanism.parallelism.composition
type: mechanism
domain: parallelism
family: tensor-parallel
title: Parallelism Composition
aliases: [Hybrid Parallelism, 混合并行, TP x PP x DP x EP]
frameworks: [vllm, sglang]
phases: [prefill, decode, cross-phase]
bottlenecks: [network, synchronization, hbm-capacity]
scope: [rank-group, engine, cluster]
model_patterns: [dense, moe, mla, sparse, hybrid]
priority: P0
verified_at: '2026-12-02'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: Real deployments combine TP, PP, DP, EP, and context parallelism on one rank set.
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# Parallelism Composition

## 1. Problem

Real deployments combine TP, PP, DP, EP, and context parallelism on one rank
set. The failure is not "which axis" but "which ranks form which group for each
layer": a rank can be TP rank 2, EP rank 5, DP rank 1, and PP rank 0 at once.
If membership, collective order, or tensor layout disagree between layers or
replicas, the job hangs or silently computes the wrong reduction.

## 2. First Principles

A composition is a factorization of the world into axes plus a mapping from each
layer's sharding decision to a subgroup. Two invariants must hold:

1. **Partition**: every rank appears exactly once in each axis group.
2. **Collective agreement**: all members call each collective in the same order
   with compatible shapes; a rank that skips one because its layer is replicated
   will hang its peers.

Cost is additive: TP adds per-layer all-reduces, PP adds hand-offs and bubbles,
DP adds routing (and lockstep sync when EP spans DP), EP adds all-to-all, CP adds
KV/query exchange. Feasibility requires each axis to divide the dimension it
shards and the process axes to multiply to the world size.

## 3. Mechanism

Define a global rank order, factor it into axes, and build one process group per
axis position. Each layer declares its group: attention may use attention-TP,
MoE EP/TP, and the residual stream may be replicated. Derived widths keep the
factorization consistent, so widening attention DP narrows attention TP.

The model graph is unchanged; only ownership and collective insertion points
move. A composition is correct when every rank's view of "my group" matches its
peers' view for every collective.

## 4. Algorithm / Dataflow

1. Validate widths: TP divisible by attention DP×CP; EP×MoE-DP divides TP; DCP
   divides TP; PP/DP independent except EP lockstep.
2. Enumerate the rank layout, usually `ExternalDP x DP x PP x PCP x TP`.
3. Build axis groups by transposing the layout tensor and reshaping; then build
   attention TP/CP, DCP, MoE EP/DP/TP, shared-expert TP, and PP.
4. Each layer picks its group and executes the matching collective sequence.
5. Cross-phase composition (PCP prefill, DCP decode) reuses ranks per phase.

## 5. Data Structures / Tensor Layout

vLLM:
- Layout order comment: `ExternalDP x DP x PP x PCP x TP`
  (`vllm/distributed/parallel_state.py:2201-2210`).
- The layout tensor is reshaped/transposed per axis to produce group ranks:
  TP contiguous, PCP by transposing PCP/TP, PP by transposing PP/TP, DP by
  transposing DP/TP, DCP by transposing the last two axes, EP by transposing
  DP/PP (`vllm/distributed/parallel_state.py:2211-2440`).
- `world_size = PP * TP * PCP`; `world_size_across_dp = world_size * DP`
  (`vllm/config/parallel.py:1195-1199`, `:830-833`).

SGLang:
- Widths: `tp_size`, `pp_size`, `dp_size`, `attn_dp_size`, `attn_cp_size`,
  `dcp_size`, `ep_size`, `moe_dp_size`, `shared_experts_tp_size`
  (`python/sglang/srt/arg_groups/fields/parallel.py:49-370`).
- Derived widths: `attn_tp_size = tp / (attn_dp * attn_cp)`,
  `moe_tp_size = tp / (ep * moe_dp)`, `num_dp_ranks = dp * attn_dp`
  (`python/sglang/srt/runtime_context.py:137-207`).
- Groups: `_TP`, `_ATTN_TP`, `_ATTN_CP`, `_DCP`, `_MOE_DP`, `_MOE_EP`,
  `_MOE_TP`, `_SHARED_EXPERTS_TP`, `_PP`
  (`python/sglang/srt/distributed/parallel_state.py:2855-3120`).
- Rank ownership tuple per process: `tp_rank`, `pp_rank`, `moe_ep_rank`,
  `moe_dp_rank`, `moe_tp_rank`, `attn_tp_rank`, `attn_cp_rank`, `dcp_rank`
  (`python/sglang/srt/arg_groups/fields/parallel.py:390-430`).

## 6. Cost Model

- TP: two all-reduces per block over `attn_tp`/`moe_tp`.
- PP: `(pp-1)` stage hand-offs per microbatch plus bubble.
- DP: routing metadata; lockstep all-reduce when EP spans DP.
- EP: dispatch+combine all-to-all over the EP group.
- CP: KV/query exchange per prefill layer; DCP: query+LSE merge per decode layer.

## 7. When It Helps / When It Does Not

Composition is unavoidable once a model exceeds one GPU and a workload needs
capacity and throughput. It pays when the axes shard disjoint dimensions: TP for
per-layer compute/weights, PP for layer capacity, DP for requests, EP for
experts, CP for sequence positions. It does not pay when two axes shard the same
small dimension (e.g. TP and DCP over KV heads), when a group crosses a slow
link for a latency-critical collective, or when PP stages are imbalanced.

## 8. vLLM Implementation

- The rank layout is `ExternalDP x DP x PP x PCP x TP`; each axis group is
  produced by transposing that dimension to the last position and reshaping
  (`vllm/distributed/parallel_state.py:2201-2235`).
- TP groups are built first; PCP, PP, DP, EP, and DCP groups are derived from
  the same layout tensor
  (`vllm/distributed/parallel_state.py:2311-2440`).
- DCP validation: without PCP, `tp % dcp == 0`; with PCP, DCP is 1, PCP, or
  `TP*PCP` (`vllm/config/parallel.py:765-778`).
- EP groups span `DP x PCP x TP`, one group per PP stage; EPLB reuses the same
  ranks in a separate group
  (`vllm/distributed/parallel_state.py:2410-2455`).
- Attention is TP-sharded inside a DP replica; EP replaces MoE TP when
  `--enable-expert-parallel` is set
  (`vllm/model_executor/layers/fused_moe/config.py:1188-1319`).
- Sequence-parallel MoE is enabled when TP attention, EP MoE, and DP>1 are
  combined; the token rows are sharded instead of replicated across TP
  (`vllm/config/parallel.py:988-1015`).
- DBO is opt-in (`--enable-dbo`, default off; `--ubatch-size` is the other
  entry). When enabled it picks `all-reduce-overlap` only for pure TP (TP>1,
  DP=1, no EP); every other composition uses `dispatch-combine-overlap`
  (`vllm/config/parallel.py:399-415,1403-1416`).
- The TP-attention + EP-MoE + DP composition was introduced by
  [72c62eae](https://github.com/vllm-project/vllm/commit/72c62eae5f010e45e027f51593d68798f84ee789);
  pure-TP DBO by
  [5e51c0ca](https://github.com/vllm-project/vllm/commit/5e51c0ca1041168de7aa9e096982aebaeebabd38).
- PCP was enabled with PP or DP by
  [2b009fc6](https://github.com/vllm-project/vllm/commit/2b009fc6d1493a9a1ad19f4d0c7230b7e6b7e63a);
  PCP+DCP decode-request sharding by
  [8486f1eb](https://github.com/vllm-project/vllm/commit/8486f1ebfe6e39a5513a8636e7f07ed9746f8be5).
- GQA/MQA DCP-vs-TP checks were narrowed to the case DCP>PCP by
  [631b64c5](https://github.com/vllm-project/vllm/commit/631b64c5e3a0a8fea7faeafe4031960b913d33f5).

## 9. SGLang Implementation

- `initialize_model_parallel` reads all widths from `get_parallel()` and builds
  groups in order: TP, DCP, attention CP, attention TP, shared-expert TP, MoE
  DP, MoE EP, MoE TP, PP
  (`python/sglang/srt/distributed/parallel_state.py:2735-3120`).
- The docstring gives a worked composition: `attn_cp=2, attn_tp=4,
  moe_dp=2, moe_ep=4, tp=8` produces one TP group, four attention-CP groups,
  two attention-TP groups, two MoE-EP groups, and four MoE-DP groups
  (`python/sglang/srt/distributed/parallel_state.py:2755-2795`).
- Derived-width formulas: `attn_tp_size = tp / (attn_dp * attn_cp)`,
  `moe_tp_size = tp / (ep * moe_dp)`
  (`python/sglang/srt/runtime_context.py:137-157`).
- Constraints enforced before group construction: `tp % attn_cp == 0`,
  `tp % (attn_dp*attn_cp) == 0`, `tp % moe_dp == 0`,
  `ep*moe_dp <= tp` (equality when `ep>1`), `pp==1` when `moe_dp>1`, and
  `attn_cp != moe_dp` only when `moe_dp==1`
  (`python/sglang/srt/arg_groups/parallel_hook.py:136-178`).
- Shared-expert TP must divide the attention replica size
  (`attn_tp * attn_cp`) and stays inside one attention-DP replica/PP stage
  (`python/sglang/srt/arg_groups/parallel_hook.py:181-230`).
- Group aliasing avoids duplicate communicators: `_ATTN_CP = _TP` when
  `attn_cp == tp`, `_ATTN_TP = _TP` when `attn_tp == tp`, `_MOE_EP = _TP` when
  `ep == tp` on non-NPU, `_MOE_DP = _ATTN_CP` when CP is wider than MoE DP
  (`python/sglang/srt/distributed/parallel_state.py:2910-3050`).
- The one-scheduler-per-attention-DP-group rule means the number of schedulers
  is `dp_size * attn_dp_size`
  (`python/sglang/srt/runtime_context.py:202-207`).
- Comprehensive hybrid-parallel support was added by
  [e879d8b7](https://github.com/sgl-project/sglang/commit/e879d8b7a83bd471f1123a54abe1856502d84dbf).
- `PP2+CP8+TP8` was validated by
  [289cbcf4](https://github.com/sgl-project/sglang/commit/289cbcf482f3704bc48975e8627646da566cc423).
- The attention-TP subgroup got its own PyNCCL communicator under attention DP
  [4f56795e](https://github.com/sgl-project/sglang/commit/4f56795ec5485b9bf1c72aea23dd153c3ee07e50).
- Layout identities are checked where the layout is written and groups are
  built at the published widths
  (`python/sglang/srt/distributed/parallel_state.py:2735-3120`).

## 10. Comparison

- Axis model: vLLM uses a fixed layout order with derived groups; SGLang has
  more first-class widths (attention DP/CP, MoE DP/EP/TP, shared-expert TP),
  so the same physical world can be factored differently per sublayer.
- EP placement: vLLM EP spans DP×PCP×TP and removes MoE TP; SGLang keeps a
  MoE-TP remainder, so an EP deployment can still tensor-shard experts.
- Attention: vLLM attention is TP-sharded inside a DP replica; SGLang attention
  can be DP/CP-sharded inside a TP group, with FFN/MoE across the full group.
- Validation: vLLM checks DCP/PCP/EP divisibility in `ParallelConfig`; SGLang
  checks all widths in `parallel_hook` before building groups.
- Both rely on group aliasing to avoid redundant communicators when a derived
  width equals the full width.

## 11. Configuration / Compatibility

- vLLM flags: `--tensor-parallel-size`, `--pipeline-parallel-size`,
  `--data-parallel-size`, `--prefill-context-parallel-size`,
  `--decode-context-parallel-size`, `--enable-expert-parallel`,
  `--enable-eplb`, `--all2all-backend`
  (`vllm/config/parallel.py:252-400`).
- SGLang flags: `--tp-size`, `--pp-size`, `--dp-size`, `--attn-dp-size`,
  `--attn-cp-size`, `--dcp-size`, `--ep-size`, `--moe-dp-size`,
  `--shared-experts-tp-size` (`python/sglang/srt/arg_groups/fields/parallel.py`).
- Feasibility rules are listed in section 9; a config that violates them is
  rejected before any process group is created.
- Phase-specific composition: PCP is prefill-only, DCP is decode-only; a PD
  deployment can use different widths on prefill and decode servers.

## 12. Failure Modes / Diagnostics

- Symptom: hang at the first collective. Cause: ranks disagree on group
  membership; print each rank's group ranks and widths at startup.
- Symptom: wrong reduction with TP+EP. Cause: a rank skipped an all-reduce
  because its layer was replicated or EP removed MoE TP.
- Symptom: one DP rank fast, others slow. Cause: EP lockstep or uneven attention
  DP groups; check `num_tokens_after_padding` and per-group queues.
- Symptom: PP+CP+TP deadlock. Cause: a stage skipped the CP collectives or the
  CP group crosses PP stages; check group construction.
- Symptom: OOM in one composition. Cause: DPA-replicated attention weights or
  redundant EPLB experts; compare per-rank weight bytes.

## 13. Performance Evidence

- Measured composition scaling and 提交口径 numbers for named GPU/dtype/shape:
  待验证; no pinned artifact carries the required
  `gpu/dtype/shape/metric/value/source` tuple.

## 14. Related Mechanisms

- composes: `tensor-parallelism.md`, `pipeline-parallelism.md`,
  `data-parallelism.md`, `attention-data-parallelism.md`,
  `expert-parallelism.md`, `prefill-context-parallelism.md`,
  `decode-context-parallelism.md`.
- requires: `topology-aware-parallelism.md` — rank order must match the fabric.
- measured_by / failure_mode: communication metrics and distributed hang
  diagnostics (not yet written).

## 15. Sources

- vLLM: `vllm/distributed/parallel_state.py`, `vllm/config/parallel.py`,
  `vllm/model_executor/layers/fused_moe/config.py`.
- SGLang: `python/sglang/srt/distributed/parallel_state.py`,
  `python/sglang/srt/runtime_context.py`,
  `python/sglang/srt/arg_groups/{fields/parallel,parallel_hook}.py`.
