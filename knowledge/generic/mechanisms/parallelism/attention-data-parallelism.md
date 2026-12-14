---
id: mechanism.parallelism.dpa
type: mechanism
domain: parallelism
family: attention-data-parallel
title: Attention Data Parallelism
aliases: [DPA, Attention Data Parallelism, Attention 数据并行, DP Attention]
frameworks: [vllm, sglang]
phases: [prefill, decode]
bottlenecks: [hbm-capacity, network, synchronization]
scope: [rank-group, engine]
model_patterns: [dense, mqa, gqa, mla, moe]
priority: P1
verified_at: '2026-12-02'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: Standard TP shards attention heads across the whole TP width.
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# Attention Data Parallelism

## 1. Problem

Standard TP shards attention heads across the whole TP width. For decode, that
is often a poor trade: attention is KV-bandwidth bound, each rank's head slice
is small, and the KV cache capacity is divided across all TP ranks even though
only a subset of requests is active on each scheduler. The operator sees low
decode arithmetic intensity, TP all-reduce latency per layer, and a KV pool that
caps concurrency. DPA keeps the FFN/MoE tensor-parallel across the full group
but splits attention (requests and KV) into `attn_dp_size` independent groups,
each with its own scheduler.

## 2. First Principles

Attention cost per token scales with context length and KV bytes; FFN cost per
token is weight-bandwidth bound and does not shrink with fewer tokens. Let the
TP group be split into `D` attention groups of width `T = tp/D`. Attention
collectives shrink from width `tp` to `T`; KV capacity grows by `D` because
requests are partitioned by group. The price is a token gather before the
shared FFN/MoE: every layer moves roughly `(D-1)/D * num_tokens * hidden *
dtype_bytes` across the attention-DP group. DPA wins when the decode attention
savings plus KV capacity outweigh that gather and the padding introduced to make
row counts equal.

With EP, the same split lets experts stay shared across the full TP group while
attention workers own disjoint request sets; this is the usual "TP attention +
EP MoE" decomposition.

## 3. Mechanism

Decouple the parallelism of attention from the parallelism of FFN/MoE. Attention
runs on `D` replicas, each with a scheduler and a local KV pool; the residual
stream of each replica's tokens is gathered into a global token order before
the FFN/MoE layer, computed with TP/EP across the full group, and scattered
back. The attention weights are replicated `D` times; the FFN/MoE weights are
not.

The invariant is that every token still sees the same FFN weights regardless of
which attention replica produced it; only ownership of the KV and the batch
changes.

## 4. Algorithm / Dataflow

1. Requests are dispatched to one attention-DP scheduler; that scheduler owns
   the request's KV cache.
2. Attention runs with width `attn_tp_size = tp / (attn_dp_size *
   attn_cp_size)`, over the local request batch.
3. Before the MoE/FFN layer, each replica publishes its token rows; ranks gather
   them into a global buffer (`dp_gather_partial` for local slices,
   `dp_gather_replicate` when every rank needs the full batch).
4. The shared FFN/MoE computes over the global token order with TP/EP.
5. Each replica slices its own rows back out and continues the residual stream.
6. With `--enable-dp-lm-head`, logits are gathered over the attention-TP group
   (or computed vocab-parallel across it) before sampling; otherwise they are
   gathered over the full TP group and scattered back to the DP rows, except
   that `--enable-tp-lm-head-all-to-all` (auto-enabled on decode-only PD nodes
   with pure attention DP) uses a TP-group all-to-all and skips the DP scatter
   (`python/sglang/srt/arg_groups/overrides.py:1778-1796`,
   `python/sglang/srt/arg_groups/fields/parallel.py:214-235`,
   `python/sglang/srt/layers/logits_processor.py:554,1283-1291,1622-1629`).

Synchronization points are the gather and scatter around each shared FFN/MoE
block; attention itself has no cross-DPA collective.

## 5. Data Structures / Tensor Layout

- `attn_dp_size`, `attn_tp_size`, `attn_cp_size`: derived widths; `attn_tp_size
  = tp_size / (attn_dp_size * attn_cp_size)`
  (`python/sglang/srt/runtime_context.py:137-157`).
- Gathered buffer: `_DpGatheredBufferWrapper` holds the gathered-buffer
  metadata (global/local lengths, hidden size, dtype, device, per-rank token
  counts, with allocation metadata on `flags.dp`); `get_global_dp_buffer` /
  `get_local_dp_buffer` allocate the buffers per forward inside the group's
  symmetric-memory window
  (`python/sglang/srt/layers/dp_attention.py:257-360`).
- Padding mode: `DpPaddingMode.MAX_LEN` pads every rank to the maximum local
  length; `SUM_LEN` pads to the total, with a CUDA-graph-specific default
  (`python/sglang/srt/layers/dp_attention.py:163-230`).
- Token metadata: `get_dp_global_num_tokens()` returns one entry per replica;
  `get_dp_local_info()` maps local rows into the global buffer
  (`python/sglang/srt/layers/dp_attention.py:424-470`, `:645-684`).
- Padded rows are masked in MoE top-k ids so they do not affect routing
  (`python/sglang/srt/layers/dp_attention.py:873-968`).

## 6. Cost Model

- Compute: attention FLOPs are divided across `D` groups, not across all TP
  ranks; each group still shards heads by `attn_tp_size`. FFN/MoE compute is
  unchanged across the full TP group.
- Memory: attention weights replicated `D` times; FFN/MoE weights unchanged;
  KV cache partitioned by request across `D` groups, so aggregate capacity is
  roughly `D` times the TP-only pool for the same per-rank allocation.
- Communication: one gather and one scatter of hidden states per shared
  FFN/MoE block, volume proportional to `(D-1)/D * tokens * hidden * bytes`,
  versus saving TP collectives inside attention.
- When it helps: decode-heavy, long-context, MoE models; enough requests to
  keep each attention replica busy; a fast intra-node fabric for the gather.
- When it does not: dense models where FFN is also TP and the gather adds a
  full extra collective; low concurrency where some replicas have zero tokens
  and padding dominates; prefill-heavy workloads where attention is compute
  bound.

## 7. When It Helps / When It Does Not

DPA pays on MoE models where the FFN can stay EP/TP-shared while attention is
replicated per request group, and on long-context decode where KV capacity is
the binding constraint. It does not pay when `attn_tp_size` would fall below the
minimum GEMM/attention tile, when the gather volume is large relative to the
attention saved, or when the scheduler cannot keep all replicas supplied.

## 8. vLLM Implementation

- vLLM has no separate intra-TP attention-DP group at the pin. A search for
  `attention_dp`, `attn_dp`, and `dp_attention` under `vllm/` returns no
  attention-DP group construction; the audited alternative is DP replicas plus
  an EP group that spans DP
  (`vllm/distributed/parallel_state.py:2225-2235`, `:2410-2428`).
- Each DP replica owns a full attention stack and its own KV cache; the TP
  group is built inside the replica
  (`vllm/distributed/parallel_state.py:2225-2235`).
- The EP group is built across `DP x PCP x TP`, so experts are shared by the DP
  replicas while each replica keeps local attention
  (`vllm/distributed/parallel_state.py:2410-2428`).
- `FusedMoEParallelConfig.make` documents the resulting layouts: with
  `TP=2, DP=2, EP=True` each device gets `TP={1,0}`, `DP={2,r}`, `EP={4,r}`;
  attention remains within each DP replica
  (`vllm/model_executor/layers/fused_moe/config.py:1188-1319`).
- The DP-attention composition was introduced for V1 by
  [72c62eae](https://github.com/vllm-project/vllm/commit/72c62eae5f010e45e027f51593d68798f84ee789)
  and later fixed for GPT-OSS attention DP + MoE TP weight loading by
  [aef368aa](https://github.com/vllm-project/vllm/commit/aef368aa08572505b820db01da82e2fbb3d43a72).
- Consequence: vLLM's "DP attention" is a deployment composition (DP replicas +
  EP MoE), not a distinct scheduler/attention group
  (`vllm/model_executor/layers/fused_moe/config.py:1188-1319`). Any claim of
  SGLang-style intra-TP attention DP in vLLM is `unknown` at this pin.

## 9. SGLang Implementation

- `attn_dp_size` groups live inside the TP group; attention TP is
  `tp_size / (attn_dp_size * attn_cp_size)` and the FFN/MoE stays TP/EP across
  the full group (`python/sglang/srt/arg_groups/fields/parallel.py:85-120`;
  `python/sglang/srt/runtime_context.py:137-157`).
- `initialize_model_parallel` builds `_ATTN_TP` as subgroups of `_TP`, and
  `_MOE_EP`/`_MOE_TP` over the full TP group; the docstring example is
  `attn_cp=2, attn_tp=4, moe_dp=2, moe_ep=4, tp=8`
  (`python/sglang/srt/distributed/parallel_state.py:2735-2800`, `:2949-3100`).
- Multi-node DP attention was introduced by
  [8b6ce52e](https://github.com/sgl-project/sglang/commit/8b6ce52e92ab390952e75e2fc68c90d4e3f7928c);
  the compute/communication reduction in the gather path by
  [3196999f](https://github.com/sgl-project/sglang/commit/3196999f63dcab1ddbe9af86183241ae0a2281b7)
  (`python/sglang/srt/layers/dp_attention.py:727-1240`).
- The scheduler owns a token batch per attention group; before the shared
  FFN/MoE the ranks gather local rows (`dp_gather_partial`) or replicate the
  full batch (`dp_gather_replicate`), and the gather can use all-gather,
  all-reduce, FP8, or gather-v (`python/sglang/srt/layers/dp_attention.py:727-1240`).
- Padding is explicit: `DpPaddingMode` chooses max-length or sum-length padding;
  MoE top-k masking removes padded rows
  (`python/sglang/srt/layers/dp_attention.py:163-230`, `:873-968`). The mode was
  corrected for cutlass MoE accuracy by
  [72dfa96a](https://github.com/sgl-project/sglang/commit/72dfa96aebcdcd3178687b94923974287057683c).
- Vocab-parallel LM head across attention-TP groups was added by
  [25c83fff](https://github.com/sgl-project/sglang/commit/25c83fff6a80d9e3d2749f2ead122f96fdc127e9);
  with `--enable-dp-lm-head`, the logits processor gathers over `attn_tp_size`
  instead of the full TP group, else over the full TP group before the DP
  scatter; `--enable-tp-lm-head-all-to-all` (auto-enabled on decode-only PD
  nodes with pure attention DP) instead all-to-alls over the TP group and skips
  the scatter (`python/sglang/srt/layers/logits_processor.py:553-573`,
  `:1279-1295`, `:1622-1645`,
  `python/sglang/srt/arg_groups/overrides.py:1778-1796`).
- The attention-TP subgroup gets its own PyNCCL communicator under attention DP
  [4f56795e](https://github.com/sgl-project/sglang/commit/4f56795ec5485b9bf1c72aea23dd153c3ee07e50).
- A dense FFN's input is gathered across attention DP and CP in one DP sum
  [cad9eaf2](https://github.com/sgl-project/sglang/commit/cad9eaf27d7468c07cd5e61b8c347e7881a3895a).
- `launch_dp_attention_schedulers` starts one scheduler per attention group
  inside a shared TP group
  (`python/sglang/srt/managers/data_parallel_controller.py:673-738`).
- `--enable-dp-attention` was removed in SGLang 1.0; `--attn-dp-size N`
  replaces `--dp-size N --enable-dp-attention`
  (`python/sglang/srt/server_args.py:225-241`). The resolved config still
  reports `enable_dp_attention = attn_dp_size > 1` for clients that read it
  from `/server_info` (`python/sglang/srt/server_args.py:344-354`).

## 10. Comparison

- SGLang DPA is a real intra-TP split: attention groups have their own
  schedulers and local KV, FFN/MoE spans the whole TP group, and token gathers
  bridge them.
- vLLM reaches a similar deployment via DP replicas + EP MoE: attention is
  replica-local, experts are DP-shared, and no intra-TP attention-DP subgroup
  exists; its gather is the EP all-to-all, not a hidden-state gather.
- KV ownership: SGLang partitions KV by request across attention groups; vLLM
  by DP replica. Both gain capacity but lose full-width attention.
- Padding: SGLang has max/sum modes; vLLM pads via `coordinate_batch_across_dp`.

## 11. Configuration / Compatibility

- SGLang: `--attention-data-parallel-size` (`attn_dp_size`), derived
  `attn_tp_size`; `--dcp-size`; `--attention-context-parallel-size`;
  `--disable-attn-tp-gather` for models that manage their own scatter/gather
  (`python/sglang/srt/arg_groups/fields/parallel.py:56-62`, `:85-120`, `:300-325`).
- Constraints: `tp_size` must be divisible by `attn_dp_size * attn_cp_size`;
  the FFN/MoE width is the remainder; DPA does not run inside replicas
  (`python/sglang/srt/arg_groups/parallel_hook.py:136-143`;
  `python/sglang/srt/runtime_context.py:202-207`).
- vLLM: use `--data-parallel-size` plus `--enable-expert-parallel` for the
  equivalent deployment; there is no attention-DP flag
  (`vllm/config/parallel.py:259-310`).

## 12. Failure Modes / Diagnostics

- Symptom: decode slows after enabling DPA. Cause: gather/scatter volume or
  padding dominates. Compare per-group token counts and gather kernel time.
- Symptom: MoE routes padded rows. Cause: missing top-k mask or wrong padding
  mode; check `DpPaddingMode` and `mask_dp_pad_moe_topk_ids`.
- Symptom: one attention group idle. Cause: DP scheduler imbalance; check the
  controller routing and per-group queue.
- Symptom: hang at the shared FFN. Cause: a zero-token group skipped the gather.
- Symptom: spec decode deadlock. Cause: the draft missed the DSA seed/token
  metadata; check its DP gather width.

## 13. Performance Evidence

- Measured DPA gains and 提交口径 numbers for named GPU/dtype/shape: 待验证; no
  pinned artifact carries the required
  `gpu/dtype/shape/metric/value/source` tuple.

## 14. Related Mechanisms

- extends: `data-parallelism.md` (DP inside the TP group).
- uses: `expert-parallelism.md` (shared FFN/MoE across the full group).
- conflicts_with: `tensor-parallelism.md` when `attn_tp_size` falls below the
  attention backend's minimum.
- interacts_with: `decode-context-parallelism.md`,
  `prefill-context-parallelism.md`.

## 15. Sources

- SGLang: `python/sglang/srt/layers/dp_attention.py`,
  `python/sglang/srt/distributed/parallel_state.py`,
  `python/sglang/srt/runtime_context.py`,
  `python/sglang/srt/arg_groups/fields/parallel.py`, and the DP controller.
- vLLM: `vllm/distributed/parallel_state.py`,
  `vllm/model_executor/layers/fused_moe/config.py`, `vllm/config/parallel.py`.
- Commits are inline above; line numbers are from the pins in frontmatter.
