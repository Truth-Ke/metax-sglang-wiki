---
id: mechanism.pooling-reranking.non-generation
type: mechanism
domain: pooling-reranking
family: reranking
title: Non-generation Serving
aliases: [embedding serving, reranker serving, encoder-only serving]
frameworks: [vllm, sglang]
phases: [prefill, postprocess]
bottlenecks: [compute, cpu, hbm-bandwidth, queueing]
scope: [engine, replica, frontend]
model_patterns: [dense, multimodal]
priority: P2
verified_at: '2026-12-03'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: Embedding, classification, scoring, and reranking models do not generate.
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# Non-generation Serving

## 1. Problem

Embedding, classification, scoring, and reranking models do not generate. The
operator nevertheless runs them on a generation engine and sees wasted KV
cache, a decode loop that never runs, chunked-prefill settings that break
bidirectional attention, and a `score` pooling-task name that is rejected.
Serving
non-generation tasks well means changing the runner, the scheduler's cache
assumptions, the attention pattern, and the output path.

## 2. First Principles

A non-generation request is one prefill forward and one pooled output. Work is
`O(L^2 d)` for a bidirectional encoder and `O(L d^2)` for a decoder used as an
embedder; there is no autoregressive loop. KV cache is unnecessary for an
encoder-only model and can be disabled; a decoder-pooling model still computes
hidden states but never reuses them across requests unless prefix caching is
explicitly safe. A cross-encoder reranker scores a pair in one forward, so cost
scales with `num_pairs * pair_len^2`; a bi-encoder scores by dot product and
decouples document encoding from query time.

## 3. Mechanism

Resolve the model's task and execution path before the engine starts. Select a
pooling runner, set the attention pattern (bidirectional for encoders, causal
for decoder embedders), disable KV/radix/chunked prefill only when the model
spec says it is safe, and route requests to a task-specific endpoint. Pool the
hidden states, apply the head, normalize, and return a vector or score. Batch
pairs and variable lengths without padding.

## 4. Algorithm / Dataflow

1. Resolve architecture -> task (`embed`, `classify`, `token_*`, plus the
   scoring endpoint) and
   execution (`encoder_only`, `decoder_pooling`, `multimodal`, `classification`).
2. Configure the engine: runner type, attention pattern, KV/radix/chunked prefill flags.
3. Tokenize; for rerank, render the pair with the model's template.
4. Prefill once; no sampling.
5. Pool (LAST/CLS/MEAN), apply head, optional dimension truncation, normalize.
6. Return embeddings, logits, or scores; stream only for generation tasks.
7. For multi-item scoring, pool at delimiter positions and score each item.

Steps 1-2 are startup-time; 3-6 are per request and have no decode phase.

## 5. Data Structures / Tensor Layout

- vLLM `PoolingTask = embed | classify | token_embed | token_classify |
  plugin | embed&token_classify`; `plugin` is the IO-processor-plugin task and
  `embed&token_classify` is the BGE-M3 plugin's internal execution contract, not
  a generic task; `score` and `encode` are explicitly removed with migration
  messages. `vllm/tasks.py:10-30`
  `vllm/model_executor/layers/pooler/special.py:158-160,225-251`
  `docs/models/pooling_models/specific_models.md:451-485`
- vLLM runner type: `generate | pooling | draft | auto`; `--runner pooling`
  requires a pooling-capable model. `vllm/config/model.py:748-780`
- vLLM `PoolingRunner` owns the pooling path in the GPU worker. `vllm/v1/worker/gpu/pool/pooling_runner.py:25`
- SGLang `EmbeddingTask` (`none|embed|classify|token_classify`),
  `EmbeddingExecution` (`none|encoder_only|decoder_pooling|multimodal|
  classification`), `AttentionPattern` (`none|bidirectional|causal`).
  `python/sglang/srt/configs/embedding_model_spec.py:10-56`
- SGLang `EmbeddingModelSpec`: pooling, normalize, postprocessor, dimension and
  token-embedding support, `safe_disable_kv_cache`, `safe_disable_radix_cache`, `safe_disable_chunked_prefill`,
  `encoder_only_attention`. `python/sglang/srt/configs/embedding_model_spec.py:60-120`

## 6. Cost Model

- Compute: encoder `O(L^2 d)`; decoder embedder `O(L d^2)`; cross-encoder
  `O(pairs * L^2 d)`; bi-encoder query `O(L_q d^2)` plus dot products.
- Memory: no KV for encoder-only; decoder pooling may allocate KV it never reuses; output `B*d*bytes`.
- Communication: one response per request; no token streaming.
- When it helps: embedding/rerank workloads, where skipping decode and KV
  removes most of the engine's per-request state.
- When it does not: a model that needs generation (`generate` runner) or a
  decoder embedder whose bidirectional attention is not supported.

## 7. When It Helps / When It Does Not

- Helps when the task is prefill-only: disabling KV and chunked prefill frees
  memory and removes scheduler constraints.
- Does not help when the model is architecturally causal and trained for
  embeddings: disabling KV is unsafe, and `decoder_pooling` keeps a causal attention pattern.
- Cross-encoder reranking helps quality but costs a forward per pair; bi-encoder
  retrieval plus a small cross-encoder rerank is the usual compromise.

## 8. vLLM Implementation

- `--runner pooling` selects the pooling path and is validated against the
  model's capability; a generation-only model is rejected, and embedding models
  reject `generate`. `vllm/config/model.py:748-780`
- Supported tasks come from the model runner, not a static model config, so a
  custom pooling model advertises exactly what it implements.
  [46d81d6951](https://github.com/vllm-project/vllm/commit/46d81d69511ac11f27d19af80d19dd7b2cce8613)
  `vllm/v1/worker/gpu/pool/pooling_runner.py:25`
- One pooling task is selected per engine: `pooler_config.task` is validated
  against the model's supported tasks, and an unsupported selection errors
  against that selected task rather than serving several tasks at once.
  `vllm/config/model.py:2167-2198`
- The task vocabulary is explicit: `score` was removed in favor of `classify`,
  and `encode` in favor of `token_embed`/`token_classify`, with validation
  errors naming the replacement. `vllm/tasks.py:10-30`
- Endpoints are split by task under `vllm/entrypoints/pooling/`: `embed`
  (`/v1/embeddings`, `/v2/embed`), `classify` (`/classify`), `token_embed`
  (tokenwise `/v1/embeddings`), `scoring` (`/score`, `/rerank`, `/v2/rerank`;
  `/v1/score` and `/v1/rerank` are deprecated aliases), and a generic
  `pooling` endpoint; each serves the corresponding `PoolingTask`.
  `vllm/entrypoints/pooling/{embed,classify,token_embed,scoring,pooling}/`
- `DispatchPooler` groups requests by task and bypasses grouping when the batch
  is homogeneous. [271941177d](https://github.com/vllm-project/vllm/commit/271941177dba39fbb1c6f8dc2d386d5b69e63a95)
  `vllm/model_executor/layers/pooler/special.py:25-160`
- Batched token heads speed up ColBERT-style late-interaction reranking by
  scoring all query-document token pairs in batched kernels instead of a
  per-pair loop. [1633271451](https://github.com/vllm-project/vllm/commit/16332714512d30a134f8a14840352c4856367b2a)
  `vllm/model_executor/layers/pooler/tokwise/heads.py:33-120`
- Chunked embedding processing rejects multimodal inputs
  [65a886c69f](https://github.com/vllm-project/vllm/commit/65a886c69f44cf446d6afa03315f39590ccd843e);
  offline fixed-length late chunking for long documents is
  [e6e84f350c](https://github.com/vllm-project/vllm/commit/e6e84f350c647c6e76dad2e39b08cb85e17f1272).
  `vllm/config/pooler.py:70-90`
- Late-interaction scoring uses a fused flash-maxsim Triton kernel by default;
  `--disable-flash-late-interaction` turns it off in both the API-server scorer
  and the engine-side reference MaxSim path. `vllm/config/pooler.py:65-71`
  `vllm/entrypoints/common/cli_args.py:397-404,623-638`

## 9. SGLang Implementation

- The embedding spec is a declarative capability matrix resolved from the
  architecture: BERT is encoder-only CLS, Llama/Mistral embedding models are
  decoder pooling LAST, CLIP is multimodal LAST, Contriever is model-defined;
  classification architectures are listed separately.
  [22faf9fef8](https://github.com/sgl-project/sglang/commit/22faf9fef8048731863fb64c68cae2ab42b9fa4f)
  `python/sglang/srt/configs/embedding_model_spec.py:125-190`
- `auto_enable_embedding` is true only for checkpoints that unambiguously
  declare a pooling-only architecture; decoder checkpoints trained for
  embeddings still require explicit `--is-embedding`. `python/sglang/srt/configs/embedding_model_spec.py:60-90`
- Safe flags are model-spec assertions, not user guesses:
  `safe_disable_kv_cache` plus `encoder_only_attention` lets the FA prefill
  backend run without a KV pool; `safe_disable_radix_cache` and
  `safe_disable_chunked_prefill` remove caches that would be incorrect.
  `python/sglang/srt/configs/embedding_model_spec.py:86-90,233-257`
- The server hook applies those flags at startup, so an encoder-only model does
  not allocate a token pool it never uses. `python/sglang/srt/arg_groups/model_hook.py:758-810`
- Scoring is `/v1/score` and cross-encoder reranking is `/v1/rerank` (neither
  is an official OpenAI route); `/v1/score` calls `score_request` with an
  optional `score_extraction_token` and returns per-item scores.
  `python/sglang/srt/entrypoints/openai/serving_score.py:20-110`
  `python/sglang/srt/entrypoints/openai/serving_rerank.py:206-219`
  `python/sglang/srt/entrypoints/http_server.py:2166-2172`
- Multi-item scoring pools at pre-computed delimiter indices and scores only
  those rows; setwise scoring pools at caller-specified positions.
  
   `python/sglang/srt/layers/pooler.py:84-230`
- Token classifiers return per-token predictions through the same spec-driven
  task path. [6218bc1349](https://github.com/sgl-project/sglang/commit/6218bc134965f537be351c60c758995ea1be0aa7)
  `python/sglang/srt/configs/embedding_model_spec.py:127-190`
- Sequence-classification/reward models can return pooled hidden states before
  the head, which downstream calibration uses. 
  `python/sglang/srt/layers/pooler.py:157-230`
- Cross-encoder scoring slices each pair, optionally pools, stacks, applies the
  classifier once, and activates to a scalar per pair. `python/sglang/srt/layers/pooler.py:293-343`
- Matryoshka embeddings are supported (dimension truncation precedes
  normalization), and embedding models whose spec sets
  `BCGPrefillPolicy.FULL_ENCODER` get breakable-CUDA-graph prefill.
  `python/sglang/srt/layers/pooler.py:248-290`
  `python/sglang/srt/configs/embedding_model_spec.py:28-45,220-236`

## 10. Comparison

vLLM selects a pooling runner and composes task-specific endpoints and poolers;
its task vocabulary is centralized and explicit about removals, and its
late-interaction path is kernel-accelerated. SGLang resolves a per-architecture
capability spec that also controls attention, KV, radix, and chunked-prefill
safety, and exposes scoring through `/v1/score` and cross-encoder reranking
through `/v1/rerank`, with MIS and setwise modes. vLLM leans on runner/pooler
composition; SGLang leans on a declarative spec applied by server hooks.

## 11. Configuration / Compatibility

- vLLM: `--runner auto|generate|pooling|draft` (default `auto`), `--convert
  none|embed|classify`, and `--pooler-config.task` (there is no `--task` CLI);
  `PoolerConfig` carries `pooling_type`, `dimensions`, `use_activation`,
  `enable_chunked_processing`, `enable_flash_late_interaction` (True).
  `vllm/config/model.py:174-180,748-780` `vllm/config/pooler.py:15-80`
- SGLang: `--is-embedding`, `--disable-normalize-embedding`,
  `--prefill-only-disable-kv-cache`, `--enable-mis` (requires flashinfer;
  disables radix cache, CUDA graph, and chunked prefill), `/v1/score` and
  `/v1/rerank` for scoring/reranking; token classification is spec-driven.
  `python/sglang/srt/arg_groups/fields/model.py:117-123`
  `python/sglang/srt/arg_groups/attention_hook.py:561-603` `python/sglang/srt/configs/embedding_model_spec.py`
- Compatibility: `score` and `encode` are removed vLLM tasks; an encoder-only
  model must not enable chunked prefill or radix cache unless the spec says it
  is safe; a decoder embedder must keep causal attention.

## 12. Failure Modes / Diagnostics

- KV cache allocated for an encoder-only model: the spec did not set
  `safe_disable_kv_cache`/`encoder_only_attention`; check startup flags.
- Garbage embeddings from chunked prefill: bidirectional attention over a chunk
  boundary; disable chunked prefill for that model.
- `score` task 400: the `score` pooling task was removed; use `classify`.
- Padding waste in reranking: pairs are padded to a common length; batch by length bucket or use unpadded offsets.
- Wrong rerank order after a model update: the score head or template changed; compare against a reference pair.

## 13. Performance Evidence

- SGLang CI bound, `Alibaba-NLP/gte-Qwen2-1.5B-instruct`, 500-token inputs,
  1000 requests, CUDA `1-gpu-large` (GPU model runner-specific, dtype not
  pinned): batch 1 average latency
  <= 23 ms, p95 <= 34 ms, throughput >= 45 req/s; batch 10 <= 44/52 ms, batch
  25 <= 72/101 ms, batch 50 <= 126/200 ms. AMD MI300X bounds are looser.
  `test/registered/basic_perf/test_embeddings_api.py:24-57`
- vLLM commit subjects claim 5.9% E2E throughput for chunked mean pooling
  ([7b01d97a22](https://github.com/vllm-project/vllm/commit/7b01d97a22c977aaad2f38fa03cd11742d2893e8))
  and up to 3.13% for BGE-M3 sync pooling
  ([79bb395eea](https://github.com/vllm-project/vllm/commit/79bb395eea64dbfef99a55f010d2854db71f8571)),
  without gpu/dtype/shape: 提交口径.
- No text-embedding result cache exists in either pinned tree; the only caches
  are multimodal/encoder-output caches. 待验证 for any caching claim.

## 14. Related Mechanisms

- uses: `pooling.md`, `mechanisms/request-frontend/chat-template-tokenization.md`.
- alternative_to: generation serving for retrieval and ranking tasks.
- requires: `mechanisms/scheduling/continuous-batching.md` for pair batching.
- measured_by: `mechanisms/observability/end-to-end-metrics.md`.

## 15. Sources

- vLLM: `vllm/tasks.py`, `vllm/config/{model,pooler}.py`, `vllm/v1/worker/gpu/pool/pooling_runner.py`,
  `vllm/entrypoints/pooling/`, `vllm/model_executor/layers/pooler/{special,seqwise,tokwise}/`.
- SGLang: `python/sglang/srt/configs/embedding_model_spec.py`, `python/sglang/srt/layers/pooler.py`,
  `python/sglang/srt/entrypoints/openai/serving_score.py`,
  `python/sglang/srt/arg_groups/{model_hook.py,fields/model.py}`.
- Commits are linked inline in sections 8 and 9.
