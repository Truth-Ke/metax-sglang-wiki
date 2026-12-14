---
id: mechanism.parallelism.dcp
type: mechanism
domain: parallelism
family: dcp
title: Decode Context Parallelism
aliases: [DCP, Decode Context Parallelism, 解码上下文并行]
frameworks: [vllm, sglang]
phases: [decode]
bottlenecks: [hbm-bandwidth, network, synchronization]
scope: [rank-group, engine]
model_patterns: [dense, gqa, mqa, mla, sparse, moe]
priority: P0
verified_at: '2026-12-02'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: 'Decode attention is KV-bandwidth bound: each step reads the request''s whole KV cache, and a single GPU''s HBM bandwidth caps tokens/s.'
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# Decode Context Parallelism

## 1. Problem

Decode attention is KV-bandwidth bound: each step reads the request's whole KV
cache, and a single GPU's HBM bandwidth caps tokens/s. TP shards KV by heads,
but the per-rank KV slice is still large and every rank reads a disjoint shard;
the arithmetic intensity stays low. DCP instead shards the KV cache by token
position across ranks, so each rank reads only `1/N` of the context, computes a
partial attention result over its local positions, and merges partial outputs
with log-sum-exp (LSE). The operator sees decode latency dominated by KV reads
and underused bandwidth per GPU.

## 2. First Principles

For one decode token, attention reads `S * H_kv * d * dtype_bytes` of KV.
Splitting positions across `N` ranks gives each rank `S/N` rows and `1/N` of
the read time, but attention softmax is a global reduction: the exact merge is

`out = sum_i softmax_i * out_i`, with `softmax_i` reweighted by
`exp(lse_i - lse_global)` and `lse_global = logsumexp_i(lse_i)`.

The query must be available to every rank that owns a KV shard, so a DCP step
either all-gathers the query (or replicates its projection) and exchanges
partial outputs+LSE. Per layer communication is
`O(N-1)/N * B * H * d` for query gather plus the same for the merged output,
plus LSE; it is worthwhile when KV read time saved exceeds this exchange.

## 3. Mechanism

Shard the KV cache along the token axis within a TP-sized group. Every rank
holds the full request metadata but only its position slice of KV; each rank
computes partial attention over its slice, and the partial outputs are merged
exactly with LSE. The query projection is either gathered across DCP ranks or
replicated so each rank can compute the full query locally. This is the decode
counterpart of PCP: PCP splits prefill queries, DCP splits decode KV.

## 4. Algorithm / Dataflow

1. KV cache write: token at global position `p` is stored on rank
   `p // interleave_size % N`; `interleave_size=1` is token round-robin,
   block-size interleave stores runs of tokens per rank.
2. At each decode step, every DCP rank receives the request; local sequence
   lengths are recomputed for the rank's slice.
3. Query: all-gather the query across DCP ranks (head dimension), or compute the
   replicated projection locally and skip the gather.
4. Each rank runs attention over its local KV slice to produce `out_i, lse_i`;
   merge by all-gathering LSE, rescaling with `exp(lse_i - lse_global)`, then
   sum/reduce-scatter and head-slice (or exchange output+LSE in one all-to-all).
5. Continue with the output projection; the residual stream is replicated.

## 5. Data Structures / Tensor Layout

- vLLM config: `decode_context_parallel_size`, `cp_kv_cache_interleave_size`,
  `dcp_comm_backend`, `dcp_q_replicate` (`vllm/config/parallel.py:557-610`).
- vLLM DCP group: transposes the last two rank axes and sorts members so
  `rank_in_group` agrees with NCCL ordering
  (`vllm/distributed/parallel_state.py:2311-2329`).
- vLLM local seq lengths: `prepare_dcp_local_seq_lens` computes each rank's
  owned KV length (`vllm/v1/worker/gpu/cp_utils.py:8-60`); `MLADCPManager` owns
  query gather, combine, and symmetric-memory workspaces
  (`vllm/v1/attention/ops/dcp.py:1667-1760`).
- SGLang metadata: `DecodeContextParallelMetadata` carries kv indptr/buffer/
  indices, local prefix indices, and DSA page tables
  (`python/sglang/srt/layers/dcp/metadata.py:31-48`).
- SGLang layout helpers (`get_dcp_lens`, `localize_dcp_indices`,
  `filter_dcp_local_kv_indices`) implement interleave rotation and compaction
  (`python/sglang/srt/layers/dcp/layout.py:65-160`).

## 6. Cost Model

- Compute: attention over `1/N` of the KV per rank; the merge adds
  `O(B * H * d)` per layer.
- Memory: KV cache `1/N` per rank, so aggregate capacity is unchanged but the
  per-rank read working set shrinks; this is the main decode win.
- Communication: query gather `O(B*H*d)` (or zero with replicated projection)
  plus output/LSE merge `O(B*H*d + B*H)` per layer; `ag_rs` uses two collectives,
  `a2a` packs output+LSE into one all-to-all.

## 7. When It Helps / When It Does Not

DCP pays on long-context decode where each step streams a large KV and the LSE
merge is cheap relative to the saved HBM reads. It does not reduce prefill
compute or increase aggregate KV capacity, and it does not pay at short context,
very small batch, or with an inter-node exchange per layer.

## 8. vLLM Implementation

- DCP was introduced for MLA by
  [ac201a0e](https://github.com/vllm-project/vllm/commit/ac201a0eaf2af032779db3e7ac96f857cbaa5b7a);
  validation lives in `ParallelConfig`
  ([d334dd26](https://github.com/vllm-project/vllm/commit/d334dd26c4972312d9dc4f04dc7c93cdcacbd5a4)).
- DCP does not expand the process world: without PCP it reuses TP ranks; with
  PCP it spans either the PCP axis or the full `TP x PCP` block
  (`vllm/config/parallel.py:557-566`, `:765-778`).
- KV interleave: `cp_kv_cache_interleave_size` defaults to 1 (token
  round-robin); block-size interleave stores runs of tokens on a rank and
  requires the block size to be divisible by the interleave size
  (`vllm/config/parallel.py:586-610`).
- Local KV lengths are computed by `prepare_dcp_local_seq_lens` and fed to the
  attention metadata (`vllm/v1/worker/gpu/cp_utils.py:8-60`).
- MLA decode path: `_forward_dcp_decode` gathers the query through
  `dcp_manager.query_gather`, runs `forward_mqa` on the local KV shard, and
  calls `dcp_manager.combine` with the partial LSE
  (`vllm/model_executor/layers/attention/mla_attention.py:1387-1408`).
- Combine backends: `ag_rs` all-gathers LSE, rescales, all-reduces/slices;
  `a2a` packs output+LSE into one all-to-all; direct symmetric-memory paths
  avoid NCCL for the query gather and the combine
  (`vllm/v1/attention/ops/dcp.py:1764-1800`, `:1840-1890`).
- `ag_rs` is the global default; `a2a` is the model default where measured
  better (Mistral Large 4, and GLM MoE DSA with `q_replicate`), so `ag_rs`
  remains the fallback for models that do not opt in
  (`vllm/config/parallel.py:569-578`,
  `vllm/model_executor/models/config.py:156-160,203-207`).
- The all-to-all DCP backend was added by
  [6cb90109](https://github.com/vllm-project/vllm/commit/6cb901093f3df8e26cbc0a8a0e1a884f4dbaa5ea).
- Query replication (`dcp_q_replicate`) replicates the MLA query projection so
  each rank skips the per-layer query all-gather at the cost of redundant GEMM;
  it was added by
  [2396a611](https://github.com/vllm-project/vllm/commit/2396a611085d7bc78c0f7c41ab45eccbbc7ec0a7)
  and made the default for GLM sparse attention by
  [72aedcc4](https://github.com/vllm-project/vllm/commit/72aedcc426c23efe01e2484cadb76074330a10a9)
  (`vllm/config/parallel.py:569-585`).
- GQA/MQA DCP TP checks apply only when DCP is wider than PCP
  [631b64c5](https://github.com/vllm-project/vllm/commit/631b64c5e3a0a8fea7faeafe4031960b913d33f5).
- PCP+DCP interaction: when DCP is enabled every decode request runs on every
  participating DCP rank, so `pcp_shard_decode_requests` is false
  (`vllm/config/parallel.py:844-850`).

## 9. SGLang Implementation

- `--dcp-size` / `--decode-context-parallel-size`; DCP groups are built inside
  each TP group as contiguous `dcp_size` slices
  (`python/sglang/srt/arg_groups/fields/parallel.py:56-62`;
  `python/sglang/srt/distributed/parallel_state.py:2866-2935`).
- DCP requires `tp_size % dcp_size == 0` and is gated to supported platforms
  (`python/sglang/srt/distributed/parallel_state.py:2820-2865`).
- KV layout: `get_dcp_lens` counts the positions owned by a rank for
  `interleave_size` runs; `localize_dcp_indices` returns local rows or `-1`;
  `filter_dcp_local_kv_indices` compacts the local prefix
  (`python/sglang/srt/layers/dcp/layout.py:65-160`).
- Decode metadata planning shards `kv_indices` in place and rewrites
  `kv_lens`/`kv_indptr` to per-rank lengths
  (`python/sglang/srt/layers/dcp/planner.py:161-221`).
- Merge path: `cp_lse_ag_out_rs_mha` all-gathers LSE, computes
  `logsumexp`, rescales the local output, all-reduces, and slices the local
  heads; `cp_lse_ag_out_rs_mla` uses a Triton `correct_attn_out` kernel and a
  reduce-scatter along heads (`python/sglang/srt/layers/dcp/comm.py:55-134`).
- LSE base matters: FlashInfer MLA returns base-2 LSE while FlashMLA returns
  natural-log LSE; the correction kernel must use the matching exp/log pair
  (`python/sglang/srt/layers/dcp/comm.py:95-130`).
- A2A path: `dcp_a2a_lse_reduce` packs output and fp32 LSE into one all-to-all
  and combines locally, replacing two NCCL calls per layer with one; `fi_a2a`
  delegates the exchange to FlashInfer's MNNVL kernel
  (`python/sglang/srt/layers/dcp/comm.py:627-700`).
- Direct peer write: `dcp_push_combine` writes partials into symmetric memory
  and combines without a full all-to-all
  (`python/sglang/srt/layers/dcp/comm.py:551-625`).
- Query gather for MLA decode is `all_gather_q_for_mla_decode`; with
  `--dcp-replicate-q-proj` the projection is replicated and the gather is
  skipped (`python/sglang/srt/layers/dcp/comm.py:282-314`;
  `python/sglang/srt/arg_groups/fields/parallel.py:144-153`).
- The communication backend defaults by hardware: `fi_a2a` where the DCP group
  fits one MNNVL domain, else `a2a` on CUDA/ROCm/XPU, else `ag_rs` as the
  portable fallback (`python/sglang/srt/arg_groups/overrides.py:1752-1774`;
  `python/sglang/srt/arg_groups/parallel_hook.py:305-340`). `ag_rs` also
  rejects `--dcp-replicate-q-proj`, which is default-on for DeepSeek DSA and
  Kimi K3 when the backend is a2a/fi_a2a
  (`python/sglang/srt/arg_groups/model_overrides/deepseek_v2.py:41-42`,
  `.../kimi_k3.py:122-127`).
- DCP for DeepSeek-V2 was implemented by
  [ea8f4e9f](https://github.com/sgl-project/sglang/commit/ea8f4e9f3fc8331de2471ae67f040ce82910436e);
  helpers now live in `python/sglang/srt/layers/dcp/`, with DSA/MTP and PD
  `prefill_complete` paths extending the same mechanism
  (`python/sglang/srt/layers/dcp/planner.py:161-221`).
- A2A + FlashInfer-MNNVL backends and q-replicate were added by
  [35e25f53](https://github.com/sgl-project/sglang/commit/35e25f53567c3290f3d96aebc21019b87ced710f).
- Supported-platform gate: HIP, CUDA, NPU, and XPU
  (`python/sglang/srt/distributed/parallel_state.py:2825-2842`).

## 10. Comparison

- Rank reuse: vLLM DCP adds no processes and reuses TP ranks when PCP is off;
  SGLang builds subgroups inside each TP group. Both require TP % DCP == 0.
- KV layout: both default to token interleave; vLLM exposes block-size
  interleave, SGLang passes interleave size through `get_dcp_lens`.
- Merge: vLLM's `ag_rs`/`a2a` mirror SGLang's `cp_lse_ag_out_rs_*`/
  `dcp_a2a_lse_reduce`; both add direct symmetric-memory paths.
- Query: both support replicated projection (`dcp_q_replicate` /
  `--dcp-replicate-q-proj`).
- Sparse attention: both extend DCP to DSA with framework-specific index
  remapping and top-k merge.

## 11. Configuration / Compatibility

- vLLM: `--decode-context-parallel-size`, `--dcp-comm-backend {ag_rs,a2a}`,
  `--dcp-q-replicate/--no-dcp-q-replicate`,
  `--cp-kv-cache-interleave-size` (`vllm/config/parallel.py:557-610`).
- SGLang: `--dcp-size`, `--dcp-comm-backend {ag_rs,a2a,fi_a2a}`,
  `--dcp-replicate-q-proj` (`python/sglang/srt/arg_groups/fields/parallel.py:56-153`).
- Constraints: `tp_size % dcp_size == 0`; with PCP on, DCP must be 1, PCP, or
  `TP*PCP` (vLLM); SGLang requires the platform gate and a compatible attention
  backend. DCP does not increase KV capacity, only per-rank bandwidth.

## 12. Failure Modes / Diagnostics

- Symptom: wrong outputs. Cause: LSE base mismatch (base-2 vs natural log) or a
  missing head-slice; check `is_lse_base_on_e`.
- Symptom: attention reads wrong KV rows. Cause: interleave/rank mapping error;
  compare global position→rank with `get_dcp_lens`.
- Symptom: no speedup. Cause: merge cost exceeds the KV read saved or context is
  short; profile the merge kernels and the KV read.
- Symptom: PCP+DCP hang. Cause: only some DCP ranks execute the decode
  collectives; ensure every participating rank runs the request.
- Symptom: sparse MLA accuracy drop. Cause: index remapping or top-k merge
  across shards; check the DSA page table and local filter.

## 13. Performance Evidence

- Measured DCP speedup and 提交口径 numbers for named GPU/dtype/shape: 待验证;
  no pinned artifact carries the required
  `gpu/dtype/shape/metric/value/source` tuple.

## 14. Related Mechanisms

- part_of: `parallelism-composition.md`; counterpart:
  `prefill-context-parallelism.md` (PCP splits prefill queries, DCP decode KV).
- uses: `tensor-parallelism.md` ranks and the paged KV layout (not yet written).
- interacts_with: `attention-data-parallelism.md`, `expert-parallelism.md`, and
  speculative verification (not yet written).
- measured_by: decode TPOT and HBM bandwidth counters (not yet written).

## 15. Sources

- vLLM: `vllm/config/parallel.py`, `vllm/distributed/parallel_state.py`,
  `vllm/v1/worker/gpu/cp_utils.py`, `vllm/v1/attention/ops/dcp.py`,
  `vllm/model_executor/layers/attention/mla_attention.py`.
- SGLang: `.../layers/dcp/`, `.../distributed/parallel_state.py`,
  `.../arg_groups/fields/parallel.py`.