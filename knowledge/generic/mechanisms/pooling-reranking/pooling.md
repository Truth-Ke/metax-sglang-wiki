---
id: mechanism.pooling-reranking.pooling
type: mechanism
domain: pooling-reranking
family: pooling
title: Pooling
aliases: [sequence pooling, CLS pooling, mean pooling, last-token pooling]
frameworks: [vllm, sglang]
phases: [prefill, postprocess]
bottlenecks: [compute, hbm-bandwidth, kernel-launch]
scope: [operator, layer, engine]
model_patterns: [dense, multimodal]
priority: P1
verified_at: '2026-12-03'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: Embedding and reranking models produce one vector per sequence, but the engine holds a flat `[total_tokens, hidden]` buffer from a variable-length batch.
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# Pooling

## 1. Problem

Embedding and reranking models produce one vector per sequence, but the engine
holds a flat `[total_tokens, hidden]` buffer from a variable-length batch. A
naive per-request loop launches `B` tiny kernels; a naive reshape assumes equal
lengths and reads another request's tokens. The operator sees embedding
throughput far below prefill throughput and wrong vectors when requests have
different lengths. Pooling maps token rows to sequence rows correctly and
cheaply.

## 2. First Principles

Given segment lengths `l_1..l_B` and a flat hidden buffer, LAST reads row
`cumsum(l)-1`, CLS reads row `cumsum(l-1)`, and MEAN computes
`sum(rows in segment)/l`. All three are O(total_tokens * d) memory traffic; the
only algorithmic choice is whether the reduction is one gather (LAST/CLS) or a
segmented sum (MEAN). MEAN in fp16/bf16 can overflow the accumulator or swamp a
short request after a long one, so the sum must be fp32. Padding to the longest
sequence wastes `B*max_len - total_tokens` rows; offsets avoid it entirely.

## 3. Mechanism

Carry per-request sequence lengths (or cumulative offsets) with the batch. Use
the offsets to index LAST/CLS, or `repeat_interleave` segment ids plus an
`index_add_` in fp32 for MEAN, chunked to bound the temporary. Apply the task
head (projector or classifier), optional Matryoshka truncation, and optional L2
normalization. The invariant: pooling never pads and never syncs to the host on
the hot path; all index tensors are already on the device.

## 4. Algorithm / Dataflow

1. Scheduler records `extend_seq_lens` (prefill) or per-request output positions.
2. Build device index tensors: last indices, first indices, or segment ids.
3. Pool: gather for LAST/CLS; segmented fp32 reduction for MEAN.
4. Apply the head: identity/projector for embeddings, classifier for logits.
5. Truncate to `dimensions` if Matryoshka is requested.
6. Normalize with `p=2` unless disabled.
7. Return `[B, d]` (or a list when per-request dims differ).

Steps 2-3 are per layer output; 4-6 are per request but vectorized.

## 5. Data Structures / Tensor Layout

- vLLM `PoolingMetadata` and `PoolingCursor`: `first_token_indices_gpu`,
  `last_token_indices_gpu`, `prompt_lens_cpu`, `is_partial_prefill()`. `vllm/v1/pool/metadata.py:13-19,38-39,58-98,127-176`
- vLLM `PoolingTask = embed | classify | token_embed | token_classify |
  plugin | embed&token_classify` (`plugin` and `embed&token_classify` are
  IO-processor-plugin contracts, not generic tasks); sequence types
  `CLS | LAST | MEAN`; token types `ALL | STEP`.
  `vllm/tasks.py:10-18` `vllm/config/pooler.py:15-18`
  `vllm/model_executor/layers/pooler/special.py:158-160,225-251`
- SGLang `PoolingType(IntEnum)`: LAST=0, CLS=1, MEAN=2. `python/sglang/srt/layers/pooler.py:20-23`
- SGLang batch lengths: `ForwardBatch.extend_seq_lens` (GPU) and
  `extend_seq_lens_cpu`. `python/sglang/srt/layers/pooler.py:92-148`
- Output: `EmbeddingPoolerOutput(embeddings, pooled_hidden_states)`, where
  `embeddings` may be a list when per-request dims differ. `python/sglang/srt/layers/pooler.py:26-45`

## 6. Cost Model

- Compute: O(total_tokens * d) for all methods; MEAN adds one fp32 accumulator `[B, d]`.
- Memory: MEAN temporary chunked at 16 MiB in vLLM; LAST/CLS need only indices.
- Communication: output `B*d*bytes`; Matryoshka truncation reduces it.
- When it helps: variable-length batches and large `B`; a per-request loop collapses to kernel-launch overhead.
- When it does not: `B=1` or equal lengths, where padding and padding-free are equivalent.

## 7. When It Helps / When It Does Not

- Helps when sequence lengths vary widely and `B` is large: offset-based
  pooling avoids padding and one kernel handles the batch.
- Does not help when the model needs the full token matrix anyway (token
  classification), or when the head dominates the reduction.
- MEAN is the most expensive; LAST/CLS are a single gather.

## 8. vLLM Implementation

- `CLSPool` gathers `hidden_states[first_token_indices_gpu]` and rejects partial
  prefill; `LastPool` gathers `last_token_indices_gpu` and works under partial
  prefill (it returns the last scheduled token); `MeanPool` also rejects partial
  prefill, builds segment ids with `repeat_interleave`, accumulates with
  `index_add_` in fp32, chunks at 16 MiB, and returns fp32.
  [eeec9e3390](https://github.com/vllm-project/vllm/commit/eeec9e339005d887e0064f7b3e7771295ecd68e7)
  [7b01d97a22](https://github.com/vllm-project/vllm/commit/7b01d97a22c977aaad2f38fa03cd11742d2893e8)
  `vllm/model_executor/layers/pooler/seqwise/methods.py:38-113`
- Under `VLLM_BATCH_INVARIANT`, MeanPool reduces each sequence alone with
  `torch.stack([s.sum(...)])` because `index_add_` is nondeterministic on GPUs.
  [3bc0f43088](https://github.com/vllm-project/vllm/commit/3bc0f430883c575d4076280d8d10d77cd4bfc07c)
  `vllm/model_executor/layers/pooler/seqwise/methods.py:82-86`
- `get_seq_pooling_method` maps `CLS/LAST/MEAN` to the classes and raises on an
  unknown type. `vllm/model_executor/layers/pooler/seqwise/methods.py:116-126`
- `SequencePooler.forward` runs the pooling method, then the head; heads declare
  supported tasks (`embed`, `classify`) and the pooler intersects them, so an
  unsupported task is rejected before execution. `vllm/model_executor/layers/pooler/seqwise/poolers.py:44-120`
  `vllm/model_executor/layers/pooler/seqwise/heads.py:33-120`
- `pooler_for_embed` builds a `SequencePooler` with `PoolerNormalize`; the
  embedding head applies the ST projector, Matryoshka `dimensions` truncation, and per-request activation flags.
  `vllm/model_executor/layers/pooler/seqwise/poolers.py:98-130`
- `pooler_for_classify` builds a `ClassifierPoolerHead` with classifier, `logit_mean`, `logit_sigma`, and activation.
  `vllm/model_executor/layers/pooler/seqwise/heads.py:120-160`
- Special poolers cover BGE-M3 (dense + sparse + ColBERT), BOS/EOS filtering,
  and identity dispatch; `DispatchPooler` selects by task per request.
  `vllm/model_executor/layers/pooler/special.py:25-260`
- Token-wise pooling (`ALL`/`STEP`) produces per-token outputs for token
  embeddings and token classification, with a separate head.
  `vllm/model_executor/layers/pooler/tokwise/methods.py:20-152`
- Late-interaction scoring batches token heads over requests instead of looping per query-document pair.
  [1633271451](https://github.com/vllm-project/vllm/commit/16332714512d30a134f8a14840352c4856367b2a) `vllm/model_executor/layers/pooler/tokwise/heads.py:33-120`

## 9. SGLang Implementation

- `pool_hidden_states` implements all three from `extend_seq_lens`: LAST uses
  `cumsum(lens)-1`; CLS uses the previous cumsum as first indices; MEAN uses a
  whole-batch `cumsum` in fp32 and subtracts the preceding prefix sum, then
  casts back, because a bf16 batch-wide cumsum swamps short requests after long ones.
  [6d0d305f19](https://github.com/sgl-project/sglang/commit/6d0d305f198088227d258a470e54aaf5e5b95263) `python/sglang/srt/layers/pooler.py:47-80`
- `Pooler.forward` applies optional Matryoshka truncation (uniform or per
  request) and L2 normalization; normalization can be disabled by `--disable-normalize-embedding`.
  `python/sglang/srt/layers/pooler.py:248-290`
- `CrossEncodingPooler` handles sentence-pair scoring: it slices each request's
  rows, optionally runs the pooler, stacks, applies the classifier once on the
  full batch, then the cross-encoder activation and squeeze. `python/sglang/srt/layers/pooler.py:293-343`
- Score/rerank pooling supports multi-item scoring (MIS): `score_and_pool`
  pools at pre-delimiter positions and scores only those rows, and a setwise path pools at caller-specified positions.
  [a8e3a534a4](https://github.com/sgl-project/sglang/commit/a8e3a534a47b8748627cccf8b4c3ef1d8f07dfd6)
   `python/sglang/srt/layers/pooler.py:84-230`
- `pool_at_positions` and `pool_at_delimiter_positions` move CPU index tensors
  to the device with `non_blocking=True` to avoid a sync, then split per
  request. `python/sglang/srt/layers/pooler.py:84-155`
- Raw pooled hidden states can be returned before the task head
  (`return_pooled_hidden_states`), which sequence-classification and reward
  models use. 
  `python/sglang/srt/layers/pooler.py:157-230`
- The pooling strategy is resolved from the model spec
  (`EmbeddingModelSpec.pooling`: `model_defined|cls|last|mean`) and the model family, not guessed per request.
  `python/sglang/srt/configs/embedding_model_spec.py:17-25,60-90`
- Matryoshka embeddings truncate to the requested dimension before
  normalization, with a list output when requests ask for different dims.
  [9fc3e8aac7](https://github.com/sgl-project/sglang/commit/9fc3e8aac7422826a7fad3477ddafe74e03e6420) `python/sglang/srt/layers/pooler.py:248-280`
- Embedding models whose spec sets `BCGPrefillPolicy.FULL_ENCODER` opt into
  breakable-CUDA-graph (BCG) prefill; BCG captures the transformer body and
  runs the pooler as an eager tail, outside the captured forward
  (`python/sglang/srt/models/gemma3_causal.py:860-862,914-931`).
  `python/sglang/srt/configs/embedding_model_spec.py:28-45,220-236`
  `python/sglang/srt/arg_groups/model_hook.py:806-924`

## 10. Comparison

vLLM composes a pooling method with a task head and dispatches per task; MEAN
is a chunked fp32 segmented reduction, and batch-invariant mode has an explicit
deterministic path. SGLang implements the same three methods in one function
using a batch-wide fp32 cumsum, applies truncation and normalization in the
pooler, and layers MIS/setwise position pooling on top for scoring. vLLM has
token-wise heads and special multi-vector poolers; SGLang has cross-encoder and
multi-item scoring paths.

## 11. Configuration / Compatibility

- vLLM: `PoolerConfig.task`, `pooling_type`, `seq_pooling_type`, `tok_pooling_type`, `use_activation`, `dimensions`,
  `enable_chunked_processing`, `enable_flash_late_interaction` (True; turn off with `--disable-flash-late-interaction`); `VLLM_BATCH_INVARIANT` selects deterministic MEAN.
  `vllm/config/pooler.py:15-71` `vllm/envs.py:95`
- SGLang: `--is-embedding`, `--disable-normalize-embedding`, and per-request
  `dimensions`; the pooling strategy comes from the `EmbeddingModelSpec`
  resolved from the checkpoint architecture (there is no `--embedding-model-spec`
  flag); scoring uses `--is-embedding` plus a score head.
  `python/sglang/srt/configs/embedding_model_spec.py:150-190`
  `python/sglang/srt/arg_groups/fields/model.py:117-123`
- Compatibility: partial prefill is unsupported for CLS and MEAN in vLLM;
  token-wise tasks require the token head and a token pooler. Matryoshka
  requires a model trained for it and a dimension within range.

## 12. Failure Modes / Diagnostics

- Wrong vectors with mixed lengths: offsets are stale or a padded reshape is
  used; compare per-request LAST index against `cumsum(lens)-1`.
- MEAN drifts in bf16: accumulation is not fp32; check the dtype of the sum.
- `partial prefill is not supported` error: chunked prefill is on for a CLS or
  MEAN pooling model; disable it for that model.
- Non-deterministic embeddings: `index_add_` atomics; enable batch-invariant mode or a deterministic reduction.
- Output dimension mismatch: Matryoshka truncation applied after normalization or not applied at all; truncate first.

## 13. Performance Evidence

- SGLang CI bound, `Alibaba-NLP/gte-Qwen2-1.5B-instruct`, 500-token inputs,
  1000 requests, CUDA `1-gpu-large`, dtype not pinned: batch 1 average latency
  <= 23 ms, p95 <= 34 ms, throughput >= 45 req/s; batch 50 <= 126/200 ms.
  `test/registered/basic_perf/test_embeddings_api.py:24-57`
- vLLM commit subjects claim 5.9% E2E throughput for chunked `index_add_` mean
  pooling ([7b01d97a22](https://github.com/vllm-project/vllm/commit/7b01d97a22c977aaad2f38fa03cd11742d2893e8))
  and up to 3.13% for BGE-M3 sync pooling
  ([79bb395eea](https://github.com/vllm-project/vllm/commit/79bb395eea64dbfef99a55f010d2854db71f8571)),
  without gpu/dtype/shape: 提交口径. The 16 MiB chunk and fp32 accumulation are
  design constants.
- No standalone pooling-kernel microbenchmark with a full gpu/dtype/shape tuple was found: 待验证 for kernel-level gains.

## 14. Related Mechanisms

- used_by: `non-generation-serving.md`.
- extends: `mechanisms/kernel-gpu/gemm-gemv.md` and reduction kernels.
- requires: `mechanisms/scheduling/continuous-batching.md` for variable-length batches.
- measured_by: `mechanisms/observability/end-to-end-metrics.md`.

## 15. Sources

- vLLM: `vllm/model_executor/layers/pooler/{abstract,special,activations}.py`,
  `vllm/model_executor/layers/pooler/{seqwise,tokwise}/*.py`,
  `vllm/config/pooler.py`, `vllm/tasks.py`, `vllm/v1/pool/metadata.py`.
- SGLang: `python/sglang/srt/layers/pooler.py`, `python/sglang/srt/configs/embedding_model_spec.py`,
  `python/sglang/srt/entrypoints/openai/serving_score.py`.
- Commits are linked inline in sections 8 and 9.
