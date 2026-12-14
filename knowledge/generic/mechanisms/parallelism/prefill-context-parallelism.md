---
id: mechanism.parallelism.pcp
type: mechanism
domain: parallelism
family: pcp
title: Prefill Context Parallelism
aliases: [PCP, Prefill Context Parallelism, 预填充上下文并行]
frameworks: [vllm, sglang]
phases: [prefill]
bottlenecks: [compute, network, hbm-capacity]
scope: [rank-group, engine]
model_patterns: [dense, gqa, mla, sparse, moe]
priority: P0
verified_at: '2026-12-02'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: Long prompts make prefill the dominant TTFT term, and attention's quadratic work plus the attention workspace do not fit comfortably on one rank.
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# Prefill Context Parallelism

## 1. Problem

Long prompts make prefill the dominant TTFT term, and attention's quadratic
work plus the attention workspace do not fit comfortably on one rank. Widening
TP helps compute but also widens every per-layer all-reduce and can violate KV
head divisibility. The operator sees TTFT growing with prompt length while
decode TPOT is already fine. PCP splits the prompt tokens across context-parallel
ranks and computes the prefill attention for a slice of the sequence per rank.

## 2. First Principles

For a prompt of `S` tokens, attention costs `O(S^2 * d)` per layer and the
workspace is `O(S * d)`. Splitting `S` across `P` CP ranks gives each rank
`S/P` query tokens and `1/P` of the query-side compute. Causality is the
complication: a late chunk's queries must see keys/values from all earlier
chunks, so the layout must keep local attention causal (contiguous chunks,
zigzag pairs, or interleaved positions) and KV must be exchanged or streamed
between ranks. Communication per layer is roughly the KV volume
`O(S * H_kv * dtype_bytes)` when KV is materialized on every rank, or
`O(S * H_kv)` streamed in a ring.

## 3. Mechanism

Partition the prefill token dimension, not the model dimension. Each CP rank
computes QKV for its chunk; KV is replicated (each rank materializes the full
prefix) or sharded with an exchange, and attention runs on local queries against
the full causal prefix. Query-side attention, MLP over the chunk, and workspace
shrink by `P`; weights are replicated or TP-sharded independently. Hidden states
are reordered to global token order and one rank samples.

## 4. Algorithm / Dataflow

vLLM DualChunkSwap:
1. The scheduler keeps the global batch; `PCPManager` rewrites the per-step
   `InputBatch` into rank-local rows.
2. For each prefill of length `L`, the sequence is cut into `2P` chunks; rank
   `r` receives chunk `r` (early) and chunk `2P-1-r` (late). Short prefills and
   decodes are replicated instead.
3. Each rank writes KV for its chunks into its local (replicated) cache using
   gathered slot mappings with a write mask (`PAD_SLOT_ID` for padding), then
   attends on local rows; the global view is restored for sampling.
4. With DCP disabled, decode requests may be sharded across PCP ranks; with DCP
   enabled, every decode request runs on every PCP rank.

SGLang CP strategies:
1. Zigzag (`--cp-strategy zigzag`): `2P` blocks, rank `r` owns block `r` and
   `2P-1-r`, balancing causal work.
2. Interleave: rank `r` owns token indices `i % P == r`.
3. Each rank builds CP metadata, shards hidden states/positions, gathers KV to
   materialize the full prefix, and runs backend-specific CP attention.
4. Hidden states are gathered/reordered before the next non-CP stage.

## 5. Data Structures / Tensor Layout

- vLLM `PCPBatchMetadata`: global token count, global query lengths, global seq
  lengths, and optional DCP-local seq lengths
  (`vllm/v1/worker/gpu/pcp_manager.py:30-52`).
- vLLM gather maps: `hidden_restore_idx` (gathered→global), `padded_gather_idx`
  (global→padded gathered), `gathered_kv_write_mask` (which rows are canonical
  KV writers) (`vllm/v1/worker/gpu/pcp_manager.py:336-420`).
- SGLang CP metadata: per-sequence block sizes, `split_list`, per-rank actual
  token counts, `cp_reverse_index`, `reverse_split_len`, and previous/next KV
  lengths (`python/sglang/srt/layers/cp/zigzag.py:215-370`).
- SGLang CP KV layout: replicated by default; `--cp-kv-layout` selects a sharded
  layout registered with the strategy (`python/sglang/srt/layers/cp/base.py:258-335`).

## 6. Cost Model

- Compute: query-side attention and MLP over the chunk are `1/P`; weights are
  replicated unless TP is also used.
- Memory: activations and attention workspace `1/P`; KV cache replicated `P`
  times unless a sharded layout is selected, so PCP does not increase KV
  capacity by itself.
- Communication: KV materialization `O(S * H_kv)` per layer, plus a hidden-state
  all-gather of `O(S * H)` at the end; with a sharded KV layout, exchange only
  the missing prefix.

## 7. When It Helps / When It Does Not

PCP pays for long-context prefill where the quadratic attention term and
workspace dominate. It is not a decode mechanism; vLLM either replicates KV
(PCP-only) or hands decode to DCP (`vllm/config/parallel.py:844-850`). It does
not reduce weight memory, so a model that does not fit still needs TP/PP.

## 8. vLLM Implementation

- `--prefill-context-parallel-size` is `ParallelConfig.prefill_context_parallel_size`
  (`vllm/config/parallel.py:256-258`).
- The PCP group is built by transposing the PCP and TP axes of the rank layout,
  so PCP groups contain the same TP position across PCP ranks
  (`vllm/distributed/parallel_state.py:2331-2348`).
- PCP basic support was introduced by
  [2fd893b4](https://github.com/vllm-project/vllm/commit/2fd893b4cec0975a2a8430077fd9b4f294eb3561).
- `PCPManager` is the MRV2 PC batch manager: it keeps the global batch and
  rewrites only the per-step `InputBatch` into rank-local DualChunkSwap rows
  (`vllm/v1/worker/gpu/pcp_manager.py:54-110`).
- The chunk mapping is `2P` chunks per prefill: rank `r` gets `(r, 2P-1-r)`;
  decodes and too-short prefills are replicated
  (`vllm/v1/worker/gpu/pcp_manager.py:250-311`).
- The batch layout example in the code: `PCP=2`, global `[A B C D E F G]`,
  rank 0 `[A B G]`, rank 1 `[C D E F]`, with `hidden_restore_idx` and
  `padded_gather_idx` maps (`vllm/v1/worker/gpu/pcp_manager.py:336-420`).
- KV is written through gathered slot mappings with a write mask, so replicated
  rows are written once and padded rows use `PAD_SLOT_ID`
  (`vllm/v1/worker/gpu/pcp_manager.py:780-826`).
- Hidden states are all-gathered and restored to global order before sampling
  (`vllm/v1/worker/gpu/pcp_manager.py:827-832`).
- Decode request sharding across PCP ranks is enabled only when DCP is off:
  `pcp_shard_decode_requests` is true for `PCP>1, DCP==1`
  (`vllm/config/parallel.py:844-850`), added by
  [8486f1eb](https://github.com/vllm-project/vllm/commit/8486f1ebfe6e39a5513a8636e7f07ed9746f8be5).
- MRV2 virtual-batch PCP for MLA was added by
  [b6ff8a2f](https://github.com/vllm-project/vllm/commit/b6ff8a2f509cc7ac9c58176f5115a836aa1e08bd).
- PCP with PP or DP was enabled by
  [2b009fc6](https://github.com/vllm-project/vllm/commit/2b009fc6d1493a9a1ad19f4d0c7230b7e6b7e63a)
  (`vllm/config/parallel.py:765-778`).

## 9. SGLang Implementation

- `--attention-context-parallel-size` sets `attn_cp_size`;
  `--enable-prefill-cp` turns the mechanism on and requires `--cp-strategy`
  (`python/sglang/srt/arg_groups/fields/parallel.py:108-115`, `:155-175`;
  `python/sglang/srt/arg_groups/parallel_hook.py:130-143`).
- Groups: `_ATTN_CP` is built over the TP axis; `attn_tp_size` is
  `tp_size / (attn_dp_size * attn_cp_size)`
  (`python/sglang/srt/distributed/parallel_state.py:2910-2945`;
  `python/sglang/srt/runtime_context.py:137-157`).
- `ContextParallelStrategy` is the common interface: `can_apply`,
  `build_metadata`, `shard_hidden_states`, `shard_position_ids`,
  `gather_hidden_states`, `gather_kv_cache`, `run_attention`,
  `materialize_full_kv` (`python/sglang/srt/layers/cp/base.py:99-247`), bound by
  `init_cp_strategy` (`:289-335`).
- Zigzag: `2P` blocks per sequence; rank `r` owns block `r` and block `2P-1-r`;
  `can_apply` requires at least `2 * cp_size` tokens and a context-parallel
  extend batch (`python/sglang/srt/layers/cp/zigzag.py:138-215`).
- KV is materialized by all-gathering the local KV and reordering it with the
  reverse split index; `materialize_full_kv` and `materialize_full_mla_kv`
  store the full prefix (`python/sglang/srt/layers/cp/zigzag.py:399-408`,
  `:496-533`).
- Interleave: rank `r` owns tokens `i % P == r`; it is a separate strategy with
  its own metadata and MoE padding mask
  (`python/sglang/srt/layers/cp/interleave.py:163-230`). The choice is
  model-gated: DeepSeek V3.2 requires `interleave`, while MiMo V2 accepts only
  `zigzag` (`python/sglang/srt/arg_groups/parallel_hook.py:102-127`).
- The strategy abstraction was introduced by
  [77f327cb](https://github.com/sgl-project/sglang/commit/77f327cb6e810d5a0f149f4d8727eb0558e5cf16);
  MLA prefill CP by
  [b0ce16d0](https://github.com/sgl-project/sglang/commit/b0ce16d0c577e127b3f7b82ada1739277d988687);
  the earlier DSA prefill-CP work by
  [d368c745](https://github.com/sgl-project/sglang/commit/d368c7451a48f2c58aa19e6f20a5725296094551).
- FlashInfer PCP support was added by
  [b3f5a7ec](https://github.com/sgl-project/sglang/commit/b3f5a7ecbd65db5790256ef9521038ee0bb60114).
- `--enable-cp-decode-attn-tp` slices attention linears during decode under CP,
  and `--enable-kv-cache-sharding` shards the at-rest KV page pool across CP
  ranks on PD prefill workers only
  (`python/sglang/srt/arg_groups/fields/parallel.py:191-215`).

## 10. Comparison

- Layout: vLLM's MRV2 PCP uses DualChunkSwap with `2P` chunks and a global
  batch kept private for restore; SGLang exposes zigzag (same early/late idea)
  and interleave (modulo ownership) as selectable strategies.
- KV: both replicate KV across PCP ranks by default. vLLM writes through a
  gathered slot mapping with a write mask; SGLang explicitly gathers and
  reorders local KV into a full prefix (`materialize_full_kv`). SGLang adds an
  optional sharded CP KV layout; vLLM's PCP-only decode can shard requests.
- Decode interaction: vLLM shards decode requests across PCP ranks only when
  DCP is off; SGLang keeps decode outside PCP by default and has a separate
  decode-attention-TP knob.
- Scheduling: vLLM keeps the scheduler global and partitions inside the model
  runner; SGLang carries CP metadata through `ForwardBatch` and the attention
  backend.

## 11. Configuration / Compatibility

- vLLM: `--prefill-context-parallel-size` (default 1). DCP and PCP sizes must
  be consistent: with PCP on, DCP must be 1, equal to PCP, or `TP*PCP`
  (`vllm/config/parallel.py:765-778`). PCP supports PP/DP since the commits
  above; short prefills are replicated.
- SGLang: `--attention-context-parallel-size`, `--enable-prefill-cp`,
  `--cp-strategy {zigzag,interleave}`, `--cp-kv-layout`
  (`python/sglang/srt/arg_groups/fields/parallel.py:108-175`).
- Constraints: `tp_size % attn_cp_size == 0` and
  `tp_size % (attn_dp_size * attn_cp_size) == 0`; CP is a prefill-only mode in
  SGLang and requires a backend that supports the chosen strategy
  (`python/sglang/srt/arg_groups/parallel_hook.py:136-143`;
  `python/sglang/srt/layers/cp/zigzag.py:174-215`).

## 12. Failure Modes / Diagnostics

- Symptom: PCP disabled for a long request. Cause: prompt shorter than `2P`
  tokens or a mixed short request; check `can_apply` and the replicated mask.
- Symptom: wrong tokens after prefill. Cause: hidden-restore or reverse-split
  index mismatch; compare rank-local order with global positions.
- Symptom: KV corruption. Cause: duplicate write of a replicated row or padding
  written to a real slot; check the write mask and `PAD_SLOT_ID`.
- Symptom: OOM during long prefill. Cause: KV replication plus the full-prefix
  buffer; try a sharded CP KV layout or reduce PCP.
- Symptom: PP+CP hang. Cause: a stage skipped the CP collectives; check that
  every stage enters with the same batch.

## 13. Performance Evidence

- Measured PCP TTFT and 提交口径 numbers for named GPU/dtype/shape: 待验证; no
  pinned artifact carries the required `gpu/dtype/shape/metric/value/source`.

## 14. Related Mechanisms

- part_of: `parallelism-composition.md`; alternative_to:
  `tensor-parallelism.md` when TP collectives or KV-head divisibility block
  widening.
- interacts_with: `decode-context-parallelism.md` (DCP reuses the CP ranks) and
  `attention-data-parallelism.md` (attention TP is narrowed by CP).
- uses: `mechanisms/communication/collective-algorithms.md` (not yet written).

## 15. Sources

- vLLM: `vllm/config/parallel.py`, `vllm/distributed/parallel_state.py`, and
  `vllm/v1/worker/gpu/pcp_manager.py` (+ PCP-aware MLA indexer paths).
- SGLang: `python/sglang/srt/layers/cp/`,
  `python/sglang/srt/distributed/parallel_state.py`,
  `python/sglang/srt/arg_groups/{fields/parallel,parallel_hook}.py`.
