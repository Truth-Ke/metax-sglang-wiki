---
id: mechanism.parallelism.tp
type: mechanism
domain: parallelism
family: tensor-parallel
title: Tensor Parallelism
aliases: [TP, Tensor Parallelism, 张量并行]
frameworks: [vllm, sglang]
phases: [prefill, decode]
bottlenecks: [compute, hbm-capacity, network]
scope: [layer, rank-group, engine]
model_patterns: [dense, gqa, mqa, mla, moe]
priority: P0
verified_at: '2026-12-02'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: One layer's weights do not fit on one GPU, or one GPU cannot sustain the per-token compute at the target batch/latency.
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# Tensor Parallelism

## 1. Problem

One layer's weights do not fit on one GPU, or one GPU cannot sustain the
per-token compute at the target batch/latency. The operator sees OOM at model
load, or decode TPOT that stays flat as concurrency rises because each step is
a small GEMM/GEMV bound by weight streaming. The mechanism being removed is the
per-GPU weight and compute footprint: TP splits every sharded operator across
ranks and pays a collective at each split boundary.

## 2. First Principles

For `Y = XA`, two partitions are useful:

- Column split: `A = [A_1, ..., A_p]`, each rank computes `Y_i = X A_i`.
  Compute per rank is `1/p`; `X` is replicated; the output is sharded.
- Row split: `A = [A_1; ...; A_p]`, each rank computes `Y_i = X_i A_i`.
  The partial outputs must be summed: one all-reduce of `M x H` activations.

For an all-reduce over `p` ranks, a ring moves `2(p-1)/p * M * H * dtype_bytes`
per rank; latency is `2(p-1) * alpha + bytes/beta`. Per-layer critical path is
therefore `GEMM(p) + AR(p)`. Let `T_gemm` scale as `1/p` while the collective
grows with `p`; TP helps while `T_gemm(1)/p >> T_ar(p)`, i.e. large GEMMs
(prefill, large batch). In decode, `M` is the batch of active requests; when
`M` is small the GEMM is weight-bandwidth bound and the all-reduce latency is a
larger fraction of the step.

## 3. Mechanism

Partition each weight matrix along one dimension, keep the residual stream and
normalization replicated, and insert exactly one collective where a row-split
operator needs the full sum. Attention heads are partitioned the same way: each
rank owns a subset of query heads and (when there are enough) KV heads. The
model's numerical function is unchanged; only ownership and the reduction
points change.

A second variant shards activations along the sequence dimension inside a TP
group (sequence parallelism), so LayerNorm/dropout/residual work is divided
instead of replicated; it adds an all-gather before attention and a
reduce-scatter after the row-parallel output.

## 4. Algorithm / Dataflow

1. Embedding lookup: vocab rows are sharded; each rank masks token ids outside
   its vocab shard and computes a partial embedding; an all-reduce restores the
   full hidden state.
2. QKV projection: output features are column-sharded. Q heads split evenly;
   KV heads split when `tp_size <= num_kv_heads`, otherwise KV weights are
   replicated across `tp_size / num_kv_heads` ranks.
3. Attention: each rank runs attention for its local heads over its local KV
   cache shard. No collective inside attention for plain TP.
4. Output projection: row-split; one all-reduce produces the full attention
   output.
5. MLP: gate/up are column-split, down is row-split; one all-reduce after down.
6. LM head: vocab-parallel logits; sampling is either vocab-parallel (each rank
   reduces its local max/top-k) or logits are gathered to one rank. The
   parallel/serial boundary is the per-layer all-reduce; every rank then runs
   the same residual/norm path.

## 5. Data Structures / Tensor Layout

- Weight shards: column-parallel weight `[output/p, input]`; row-parallel weight
  `[output, input/p]`.
- QKV packed weight: `output_sizes = [q, k, v]`; each is divided by `tp_size`,
  and K/V are replicated when `tp_size > total_num_kv_heads`
  (`vllm/model_executor/layers/linear.py:1144-1155`,
  `python/sglang/srt/layers/linear.py:1126-1144`).
- Vocab shard: `org_vocab_start_index/end_index` plus padded ranges
  (`vllm/model_executor/layers/vocab_parallel_embedding.py:125-176`,
  `python/sglang/srt/layers/vocab_parallel_embedding.py:75-120`).
- Logits: `[num_tokens, vocab_size]` logically; each rank holds
  `[num_tokens, vocab_size/p]` until gather/reduction
  (`vllm/model_executor/layers/logits_processor.py:197-251`,
  `python/sglang/srt/layers/logits_processor.py:545-635`).
- Sequence-parallel activation: `[num_tokens/p, hidden]` inside the SP region,
  restored to `[num_tokens, hidden]` at the region boundary.

## 6. Cost Model

- Compute: per sharded GEMM `1/p` of the original FLOPs; attention `1/p` when
  heads divide evenly.
- Memory: weights `1/p` (plus replicated norms/embeddings when applicable);
  KV cache `1/p` when KV heads divide, otherwise replicated per KV-head group.
- Communication: two all-reduces per transformer block for the standard
  column→row pattern (attention out and MLP down), each `M x H`; with sequence
  parallel, all-gather + reduce-scatter of the same volume.
- When it helps: large GEMMs, hidden size divisible by `p`, KV heads >= `p`,
  intra-node NVLink/NVSwitch.
- When it does not: decode at tiny batch where collective latency dominates;
  `p` larger than KV heads; hidden/intermediate dimensions too small for the
  local GEMM tile; inter-node TP without a fast fabric.

## 7. When It Helps / When It Does Not

Concrete conditions: hidden size and intermediate size divisible by TP; GQA/MQA
with `num_kv_heads >= tp_size`; MLA where latent KV is replicated and only
heads/weights shard; prefill-heavy workloads; single-node deployments. It stops
helping when TP crosses a slow link, when the attention backend rejects the
local head count, or when DP/EP would keep attention local and avoid per-layer
collectives.

## 8. vLLM Implementation

- `ColumnParallelLinear` divides the output dimension and leaves the output
  sharded; `RowParallelLinear` divides the input dimension and all-reduces when
  `reduce_results` is set (`vllm/model_executor/layers/linear.py:447-520`,
  `:1722-1790`, `:1868-1889`).
- `QKVParallelLinear` packs Q/K/V and maps heads to ranks; when
  `tp_size >= total_num_kv_heads` it sets `num_kv_heads=1` and replicates K/V
  across `tp_size / total_num_kv_heads` ranks
  (`vllm/model_executor/layers/linear.py:1093-1160`).
- `VocabParallelEmbedding` masks ids outside the rank's vocab shard and reduces
  the partial embedding; the same shard indices feed the logits processor
  (`vllm/model_executor/layers/vocab_parallel_embedding.py:213-260`,
  `vllm/model_executor/layers/logits_processor.py:98-251`).
- All TP collectives go through `GroupCoordinator`, which wraps the NCCL group
  and a device communicator that picks the all-reduce per tensor. The per-tensor
  order is NCCL symmetric memory (only when enabled, and skipped when the
  FlashInfer-AR predicate accepts) → QuickReduce (ROCm) → FlashInfer PCIe IPC
  (opt-in) → FlashInfer all-reduce (`VLLM_ALLREDUCE_USE_FLASHINFER=1`) → AITER
  (ROCm) → custom all-reduce → batch-invariant (ROCm) → torch symmetric memory
  (`VLLM_ALLREDUCE_USE_SYMM_MEM=1`) → PyNCCL/NCCL. If NCCL symmetric memory is
  enabled (`VLLM_USE_NCCL_SYMM_MEM=0` by default), it takes small (≤16K) and
  large sizes while custom all-reduce keeps the measured mid-size band
  (`vllm/distributed/device_communicators/all_reduce_utils.py:96-156`).
  The path is CUDA-graph-safe and out-of-place
  (`vllm/distributed/device_communicators/cuda_communicator.py:399-483`,
  `vllm/envs.py:297-299,324`,
  `vllm/distributed/parallel_state.py:730-771`,
  `vllm/distributed/communication_op.py:12-26`).
- Custom all-reduce remains the mid-size low-latency path, introduced by
  [380170038e05](https://github.com/vllm-project/vllm/commit/380170038e05cf81953c29d7e8ed789e048b6434);
  `--disable-custom-all-reduce` falls back to NCCL
  (`vllm/config/parallel.py:382-383`).
- Under pure TP, the dual-batch-overlap scheduler runs each TP all-reduce on a
  comm stream while the other microbatch computes; the hand-off is inside
  `_all_reduce_out_place` [5e51c0ca](https://github.com/vllm-project/vllm/commit/5e51c0ca1041168de7aa9e096982aebaeebabd38)
  `vllm/distributed/parallel_state.py:753-771`.
- Sequence-parallel MoE (`use_sequence_parallel_moe`) shards token rows across
  TP when TP attention is paired with EP MoE and DP>1; `sequence_parallel_chunk`
  pads and narrows the token dimension (`vllm/config/parallel.py:988-1007`,
  `vllm/model_executor/models/utils.py:1317-1339`), extended to PP by
  [1077638](https://github.com/vllm-project/vllm/commit/1077638523987ce80e468b1017dc9fb054b735fc).

## 9. SGLang Implementation

- `ColumnParallelLinear`, `MergedColumnParallelLinear`, `QKVParallelLinear`,
  and `RowParallelLinear` mirror the same split; `RowParallelLinear.forward`
  chooses the group reduce (attention-TP group or full TP group) and supports a
  decode-attention-TP reduction mode
  (`python/sglang/srt/layers/linear.py:390-470`, `:647-700`, `:1074-1160`,
  `:1544-1600`, `:1737-1830`).
- Linear layers can select TP, attention TP, or an unsharded partition through
  `parallel_group`; `_resolve_linear_group` maps the logical choice to a
  process group, which is what lets attention shard differently from FFN
  (`python/sglang/srt/layers/linear.py:61-156`), introduced by
  [4c5130ac](https://github.com/sgl-project/sglang/commit/4c5130ac5ab9ff8446cddd9fbaddfa4b45153206).
- `QKVParallelLinear` replicates K/V when `tp_size > total_num_kv_heads`
  (`python/sglang/srt/layers/linear.py:1126-1144`).
- Vocab-parallel embedding and logits keep per-rank shard indices; with
  `--enable-dp-lm-head` the logits processor gathers over the attention-TP group
  under attention DP, else over the full TP group, except that
  `--enable-tp-lm-head-all-to-all` (auto-enabled on decode-only PD nodes with
  pure attention DP) all-to-alls over the TP group and skips the DP scatter
  (`python/sglang/srt/layers/vocab_parallel_embedding.py:183-260`,
  `python/sglang/srt/layers/logits_processor.py:537-635`,
  `python/sglang/srt/arg_groups/overrides.py:1778-1796`).
- Vocab-parallel LM head across attention-TP groups was added by
  [25c83fff](https://github.com/sgl-project/sglang/commit/25c83fff6a80d9e3d2749f2ead122f96fdc127e9).
- Megatron-style LayerNorm sequence parallelism (`--enable-layernorm-sp`)
  scatters token rows on entry, runs norm/residual sharded, and gathers on exit
  or reduce-scatters via the row-parallel "g-bar" path
  (`python/sglang/srt/layers/layernorm_sp.py:74-120`, `:230-270`, `:408-465`),
  introduced by [562b661e](https://github.com/sgl-project/sglang/commit/562b661e0e7bd1d255a114a3fa09022538c1e352).
- Replicated outputs are kept out of the TP symmetric-memory window, which
  avoids allocating a collective buffer for modules that do not reduce
  [009b167f](https://github.com/sgl-project/sglang/commit/009b167f109a396edaf6af801034b99f5010afca)
  `python/sglang/srt/layers/linear.py:1769-1790`.

## 10. Comparison

- Weight layout is the same column/row convention; vLLM splits lazily via
  `input_is_parallel`, SGLang selects an explicit `parallel_group` and a
  `skip_all_reduce` override.
- vLLM routes TP through one `GroupCoordinator` plus a device communicator
  that selects FlashInfer, custom, NCCL/torch symmetric-memory, or vendor
  all-reduce per tensor;
  SGLang adds attention-TP, MoE-TP, and shared-expert-TP groups.
- vLLM's sequence parallelism is mainly MoE token rows and PP integration;
  SGLang adds a Megatron-style LayerNorm region behind a separate flag.
- Both replicate K/V once `tp_size` exceeds the KV head count.

## 11. Configuration / Compatibility

- vLLM: `--tensor-parallel-size` (`ParallelConfig.tensor_parallel_size`), plus
  `--disable-custom-all-reduce` and the DBO overlap switches
  (`vllm/config/parallel.py:252-310`, `:1390-1420`).
- SGLang: `--tp-size` / `--tensor-parallel-size`, `--enable-layernorm-sp`,
  `--attention-data-parallel-size`, `--attention-context-parallel-size`;
  attention TP is derived as `tp_size / (attn_dp_size * attn_cp_size)`
  (`python/sglang/srt/arg_groups/fields/parallel.py:49-120`,
  `:262-270`; `python/sglang/srt/runtime_context.py:137-157`).
- Constraints: `tp_size` must divide the model's head/intermediate dimensions;
  the attention backend must support the per-rank head count; `tp_size` must be
  a multiple of `attn_dp_size * attn_cp_size` in SGLang
  (`python/sglang/srt/arg_groups/parallel_hook.py:136-143`).

## 12. Failure Modes / Diagnostics

- Symptom: OOM after raising TP. Cause: `tp_size` exceeds KV heads, so K/V
  weights and cache replicate. Compare `num_kv_head_replicas` with `tp_size`.
- Symptom: decode TPOT worsens as TP grows. Cause: all-reduce latency dominates
  small-M GEMMs. Compare NCCL kernel duration with GEMM time; try DP/EP.
- Symptom: hang at first forward. Cause: ranks disagree on group membership or
  on the collective sequence. Log per-rank group ranks and shard metadata.
- Symptom: wrong logits with vocab padding. Cause: padded rows not masked;
  check `org_vocab_size` and `num_org_vocab_padding`.

## 13. Performance Evidence

- 提交口径: replacing the MoE all-reduce with reduce-scatter in GLM-5.2 gave
  "3.1%~3.2% E2E throughput improvement" in the submit message
  [5c91039c](https://github.com/vllm-project/vllm/commit/5c91039c41bc0b6a4a4ab2dc5f62115946e38a30);
  no GPU/dtype/shape grid accompanies it, so it is not a measured entry.
- Measured TP scaling on a named GPU/dtype/shape: 待验证; no pinned benchmark
  artifact carries the required `gpu/dtype/shape/metric/value/source` tuple.

## 14. Related Mechanisms

- part_of: `parallelism-composition.md`.
- uses: `attention-data-parallelism.md` — attention-TP is the remaining subgroup.
- conflicts_with: `decode-context-parallelism.md` when DCP reuses TP ranks.
- measured_by: `mechanisms/observability/communication-metrics.md` (not yet written).

## 15. Sources

- vLLM: `vllm/distributed/parallel_state.py`, `vllm/distributed/communication_op.py`,
  `vllm/model_executor/layers/linear.py`,
  `vllm/model_executor/layers/vocab_parallel_embedding.py`,
  `vllm/model_executor/layers/logits_processor.py`, `vllm/config/parallel.py`.
- SGLang: `python/sglang/srt/layers/linear.py`,
  `python/sglang/srt/layers/vocab_parallel_embedding.py`,
  `python/sglang/srt/layers/logits_processor.py`,
  `python/sglang/srt/layers/layernorm_sp.py`,
  `python/sglang/srt/distributed/parallel_state.py`,
  `python/sglang/srt/arg_groups/fields/parallel.py`.
- Commits are inline above; line numbers are from the pins in frontmatter.
