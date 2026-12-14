---
id: mechanism.attention.algorithms
type: mechanism
domain: attention
family: attention-algorithm
title: Attention Algorithms
aliases: [online softmax, FlashAttention, FlashDecoding, split-KV, cascade attention, paged attention, LSE merge]
frameworks: [vllm, sglang]
phases: [prefill, decode]
bottlenecks: [hbm-bandwidth, compute, kernel-launch]
scope: [operator, layer]
model_patterns: [dense, gqa, mqa, mla, sparse, hybrid]
priority: P0
verified_at: '2026-12-03'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: Attention is the only operator whose work grows with context length on every decode step.
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# Attention Algorithms

## 1. Problem

Attention is the only operator whose work grows with context length on every decode step. Materializing the `L × L` score matrix costs `O(L²)` HBM traffic and capacity; a single-block decode kernel exposes one workgroup per request, so long-context decode leaves most SMs idle. Operators see TTFT rise superlinearly with prompt length, decode throughput collapse at long context and small batch, or an `L × L` matrix OOM before the model does.

## 2. First Principles

For query tile `Q` (`Bq` rows) and key tile `K` (`Bk` rows):

```
S = Q Kᵀ · scale;  m_new = max(m_old, rowmax(S));  P = exp(S - m_new)
l_new = l_old·exp(m_old - m_new) + rowsum(P)
O_new = (O_old·l_old·exp(m_old - m_new) + P V) / l_new
```

This online-softmax recurrence streams K/V in tiles without holding a full score row. The IO-optimal tiling keeps `Bq × d` and `Bk × d` in SRAM, writing only `O(Bq × d)` and `(m,l)`.

Decode is bandwidth-bound when `B · 2 · n_kv · d · L · b > FLOPs_peak / arithmetic_intensity`. Splitting the KV range into `S` chunks multiplies parallelism by `S`, at the cost of `O(S · B · n_h · d)` partial outputs and LSE values.

## 3. Mechanism

Three invariants underlie production kernels: (1) probabilities are never normalized until the end — the running max and sum are rescaled per tile; (2) K/V live in fixed-size pages addressed by a per-request block table, with ragged batches described by `query_start_loc`/`seq_lens`; (3) whenever work is split (prefix/suffix, split-KV, context parallel, cascade), each part emits `(O, LSE)` and a merge kernel combines them with the log-sum-exp identity.

## 4. Algorithm / Dataflow

**Prefill/extend:** per query tile, walk prefix KV blocks and new tokens; implementations use a prefix kernel + suffix kernel and merge, or one kernel treating cached and new tokens as one logical KV. Causality, sliding-window, and local-chunk masks clamp the key range.

**Decode:** one query row (or `1+k` under verification) per request. Stage 1 splits KV into `S` chunks and writes partial `O`/LSE; stage 2 reduces the `S` partials per (token, head). `S` is chosen from sequence length, batch, head count, and SM count.

**Split-KV scheduling:** a device or host heuristic sizes `batch × heads × splits` to fill the device without making each split shorter than fixed overhead. For CUDA graphs the split count must be bounded at capture time.

**Cascade/prefix-suffix:** stage one attends a shared prefix and returns `(O, LSE)`; stage two attends each query's unique suffix; a merge combines them, avoiding a re-read of the prefix per tree node.

**Paged/ragged:** the block table maps logical positions to physical pages; `slot_mapping` gives write locations; variable-length batches are flattened to one token axis.

## 5. Data Structures / Tensor Layout

- `block_table` `[num_reqs, max_blocks]` int32; `slot_mapping` `[num_tokens]` int64; `query_start_loc` `[num_reqs+1]` int32; `seq_lens` `[num_reqs]` int32.
- Split-KV partials: `O_partial [S, tokens, heads, dim]`, `LSE [S, heads, tokens]`.
- FlashInfer metadata: `qo_indptr`, `paged_kv_indptr`, `paged_kv_indices`, `paged_kv_last_page_len`.
- Merge inputs: `prefix_output`, `prefix_lse`, `suffix_output`, `suffix_lse`.

## 6. Cost Model

- **Compute:** `4 · L · d` FLOPs per query per head (QK and PV); tiling changes traffic, not FLOPs.
- **Memory:** ideal `O(L·d)` reads per query; split-KV adds `S · O(tokens·n_h·d)` partial writes plus the same reads in stage 2.
- **Communication:** CP adds an all-gather/reduce of `(O, LSE)`; cascade adds none.
- **Helps:** split-KV when `L` is large and batch × heads is small; cascade when a long prefix is shared; paged attention when sequences are ragged or prefix caching is on.
- **Does not:** split-KV when KV per split falls below fixed cost or partial traffic exceeds saved latency; cascade when prefixes are not shared.

## 7. When It Helps / When It Does Not

- Long-context decode (`L` in tens of thousands, batch 1-8): split-KV is the main lever; split count should track SM count.
- Short context (`L < 1-2k`): an unsplit kernel avoids partial buffers and a second launch.
- Speculative verification with a tree and long shared prefix: cascade wins; short prefix or SWA makes per-node expansion cheap enough.
- Chunked prefill: the prefix/suffix split must align with scheduler chunk boundaries.
- CUDA graphs: dynamic split counts are not capturable; fix an upper bound or disable split-KV in the graph.

## 8. vLLM Implementation
- **ROCm's attention backend handles chunked prefill and paged decode in one kernel.** `chunked_prefill_paged_decode` takes `query_start_loc`, `seq_lens`, `block_table`, optional sliding window/sinks, and is imported/called only by the ROCm backend `vllm/v1/attention/ops/chunked_prefill_paged_decode.py:299-323`, `vllm/v1/attention/backends/rocm_attn.py:31-32,451`; the portable Triton backend uses `unified_attention` (`vllm/v1/attention/backends/triton_attn.py:714`). Vendor backends (FlashAttention/FlashInfer) use their own prefill kernels and are selected ahead of Triton (`vllm/platforms/cuda.py:154-176`).
- **Prefix attention is a separate paged Triton kernel.** `context_attention_fwd` computes attention over cached prefix blocks with block table, per-request starts, ALiBi, sliding window, and sinks `vllm/v1/attention/ops/prefix_prefill.py:832-856`.
- **Decode split-KV is two-stage Triton.** `_fwd_kernel_stage1` writes partial O/LSE per split; `_fwd_grouped_kernel_stage1` amortizes K/V loads across GQA head groups; `_fwd_kernel_stage2` reduces; `decode_attention_fwd` selects normal vs grouped launch `vllm/v1/attention/ops/triton_decode_attention.py:81-226,298-514,691-760,910`. Originated in MLA decode optimization [cabaf4e](https://github.com/vllm-project/vllm/commit/cabaf4eff3c7df30d785769d5a0a1fa1a1c48a8a).
- **LSE merge is an explicit op.** `merge_attn_states` combines prefix/suffix partials with native CUDA and Triton implementations `vllm/v1/attention/ops/merge_attn_states.py:71-110`. The CUDA merge kernel landed in [e9528f6](https://github.com/vllm-project/vllm/commit/e9528f6dc614879952aa871fae8df296adcfc559); its submit message claims 3× kernel speedup — a 提交口径 number, not an end-to-end measurement.
- **FA4 compile keys carry split counts.** Dispatch keys on `num_splits` and compiles a SplitKV combine for `head_dim=512` `vllm/v1/attention/backends/flash_attn.py:100-180,295-307,357-376`. Serving passes `num_splits=0` (auto); CUDA graphs bound it via `flash_attn_max_num_splits_for_cuda_graph` / `tq_max_kv_splits_for_cuda_graph`, both default 32 `vllm/config/attention.py:67-75`, `vllm/v1/attention/backends/flash_attn.py:860-870`.
- **Only the sliding window is split for one Triton path** — a dedicated change splits the window, not the whole context, into decode segments [77d76a8](https://github.com/vllm-project/vllm/commit/77d76a89bf808fdf79287d7662b823a1be52a78e).
- **DCP splits context across ranks.** FA2/DCP splits queries, runs context attention per rank, and reduces LSE via `dcp_a2a_lse_reduce` `vllm/v1/attention/backends/flash_attn.py:754-886,1560-1710`.
- **Cascade attention is not implemented in vLLM at this pin.** Searching `cascade` under `vllm/v1/attention/` finds no attention path (only KV-offload tiering); vLLM expresses the idea as prefix/suffix kernels plus `merge_attn_states`.

## 9. SGLang Implementation
- **Triton prefill (the portable fallback) supports paged KV and extend.** `extend_attention_fwd` accepts a `page_size` (default 1) and prefill over an existing cache; block sizes are selected per `(Lq, Lv)`; a unified variant serves the Triton backend's contiguous/paged extend path `python/sglang/kernels/ops/attention/extend_attention.py:69-180,945-960,1623`.
- **Triton decode (the portable fallback) is split-KV with a scheduler kernel.** `decode_attention_fwd` has normal and grouped-head paths; stage 1 writes partials and stage 2 reduces `python/sglang/kernels/ops/attention/decode_attention.py:449,845,1140,1213,1272,1340`. Per-request splits are computed on device by `get_num_kv_splits_triton`, growing with sequence length to fill the device `python/sglang/kernels/ops/attention/metadata.py:74-120`, `python/sglang/srt/layers/attention/triton_backend.py:377,626-636`.
- **The MLA gfx950 path retunes splits batch-wide.** `_mla_kv_splits` budgets from SM count and head tiles, keeps scheduler splits for deterministic inference, and caps at `--triton-attention-num-kv-splits` `python/sglang/kernels/ops/attention/decode_attention.py:110-230`.
- **Merge state is a shared utility.** `merge_state` prefers `sgl_kernel.merge_state_v2` on CUDA when dtype/head dim fit, else Triton; used by cascade and CP/DCP merges `python/sglang/srt/layers/attention/merge_state.py:1-56`.
- **Cascade runs on FlashAttention for target verify.** Stage one attends the common prefix with `causal=False` and returns LSE; stage two attends the suffix tree; merge via `merge_state_v2` or a fused suffix-attention merge `python/sglang/srt/layers/attention/flashattention_backend.py:1824-1835,2177-2242`; introduced with EAGLE3 top-k > 1 in [188f095](https://github.com/sgl-project/sglang/commit/188f0955fa2977d2f3e3a37a574e1c13a22e8547).
- **FlashInfer disables KV split for graph decode.** With deterministic inference it fixes split tile sizes and sets `disable_cuda_graph_kv_split=True`; the decode plan receives `disable_split_kv=True` `python/sglang/srt/layers/attention/flashinfer_backend.py:474-492,905-916`.
- **Chunked local attention is virtual-batch tiling.** Llama4 iRoPE layers split sequences into `attention_chunk_size` blocks exposed as virtual batch items with their own block table and `cu_seqlens` `python/sglang/srt/layers/attention/local_attention.py:1-90`.
- **Graph variants keep split/shape choices capturable.** DSA dense/sparse and sequence-length buckets select a pre-captured variant at replay `python/sglang/srt/layers/attention/graph_variants.py:19-70`.

## 10. Comparison

vLLM favors a compact generic Triton set (`chunked_prefill_paged_decode`, `prefix_prefill`, two-stage decode, `merge_attn_states`) plus vendor kernels behind backends; SGLang keeps a richer Triton prefill/decode pair with a device-side split scheduler and a separate cascade stage in the FlashAttention backend. Both merge partials with the same LSE identity. For CUDA graphs, vLLM bounds splits through configuration and pre-allocated buffers; SGLang disables split-KV under FlashInfer graphs, keeps scheduler splits for determinism, or pre-captures graph variants. vLLM has no cascade path at this pin; SGLang uses cascade only for target verify with top-k > 1.

## 11. Configuration / Compatibility

- vLLM: `--attention-backend`, `--max-num-batched-tokens`, `AttentionConfig.flash_attn_max_num_splits_for_cuda_graph`, `tq_max_kv_splits_for_cuda_graph`, `tokenspeed_mla_min_split_kv` `vllm/config/attention.py:63-80`.
- SGLang: `--triton-attention-num-kv-splits`, deterministic inference fixes per-request splits, `SGLANG_TRITON_DECODE_ATTN_STATIC_KV_SPLITS`, `SGLANG_FLASHINFER_{PREFILL,DECODE}_SPLIT_TILE_SIZE` `python/sglang/srt/layers/attention/triton_backend.py:377`, `python/sglang/srt/layers/attention/flashinfer_backend.py:479-492`.
- Kernel choice depends on page size: FlashInfer wrappers fix it; FlashMLA requires 64; Triton supports arbitrary page sizes.
- Sliding-window/local attention require backend support; cascade requires LSE-returning kernels.

## 12. Failure Modes / Diagnostics

| Symptom | Likely cause | Cheapest check |
|---|---|---|
| Decode latency flat as context doubles | Split-KV disabled or split count clamped to 1 | Inspect per-request `num_kv_splits`; check graph split cap |
| Capture OOM after enabling split-KV | Partial buffers sized for unbounded splits | Set the graph split cap; confirm pre-allocation |
| Accuracy drift after merge | LSE layout or aliasing wrong | Compare against an unsplit kernel on the same batch |
| Cascade gives no speedup | Prefix not shared or SWA forced cascade | Check queries per prefix; disable cascade for SWA |
| Ragged batch reads another request's KV | `query_start_loc`/block table mismatch | Validate prefix sums and max block index |
| Chunked prefill double-counts tokens | Prefix/suffix split not aligned with chunk | Compare processed tokens with scheduler output |

## 13. Performance Evidence

No measured numbers were captured. Split-KV, cascade, and tiling gains are analytic (`待验证` for a concrete GPU/model/shape). The only source number is the 3× kernel speedup in `merge_attn_states`' submit message ([e9528f6](https://github.com/vllm-project/vllm/commit/e9528f6dc614879952aa871fae8df296adcfc559)), a 提交口径 value.

## 14. Related Mechanisms

- implements: `mechanisms/attention/attention-kernels.md`
- requires: `mechanisms/kv-cache-state/paged-kv-allocation.md`
- requires: `mechanisms/kv-cache-state/kv-layout-addressing.md`
- uses: `mechanisms/attention/attention-data-layout.md`
- extends: `mechanisms/parallelism/decode-context-parallelism.md`
- extends: `mechanisms/parallelism/prefill-context-parallelism.md`
- measured_by: `mechanisms/observability/gpu-kernel-metrics.md`
- failure_mode: `mechanisms/attention/attention-backend-dispatch.md`

## 15. Sources

- vLLM: `vllm/v1/attention/ops/chunked_prefill_paged_decode.py`, `.../prefix_prefill.py`, `.../triton_decode_attention.py`, `.../merge_attn_states.py`, `vllm/v1/attention/backends/flash_attn.py`, `vllm/config/attention.py`.
- SGLang: `python/sglang/kernels/ops/attention/decode_attention.py`, `.../extend_attention.py`, `.../metadata.py`, `python/sglang/srt/layers/attention/merge_state.py`, `.../flashattention_backend.py`, `.../flashinfer_backend.py`, `.../local_attention.py`, `.../graph_variants.py`.
