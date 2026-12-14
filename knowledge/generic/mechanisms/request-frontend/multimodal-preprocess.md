---
id: mechanism.request-frontend.multimodal-preprocess
type: mechanism
domain: request-frontend
family: multimodal-preprocess
title: Multimodal Preprocessing
aliases: [image/video/audio preprocessing, MM processor, media budget, MM cache]
frameworks: [vllm, sglang]
phases: [frontend, prefill]
bottlenecks: [cpu, hbm-capacity, hbm-bandwidth, cache-miss]
scope: [frontend, gpu, engine]
model_patterns: [multimodal, dense, moe]
priority: P2
verified_at: '2026-12-02'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: An operator serving a VLM sees TTFT dominated by time before the LLM prefill, host CPU saturated by image decode/resize, GPU memory spikes from encoder activations, and repeated requests for the same
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# Multimodal Preprocessing

## 1. Problem

An operator serving a VLM sees TTFT dominated by time before the LLM prefill, host CPU saturated by image decode/resize, GPU memory spikes from encoder activations, and repeated requests for the same image re-running the encoder. The multimodal path has its own pipeline: download/decode, resize/crop/tile, patch extraction, processor transforms, encoder forward, embedding insertion. Each stage can be the bottleneck, and the placement (CPU frontend vs GPU worker) decides whether it competes with the engine.

## 2. First Principles

For a request with `I` image items, each of `P_i` pixels:

- Decode/resize CPU work: `O(sum(P_i))`; JPEG decode is not vectorized on the GPU and is usually faster on a CPU thread pool.
- Patch generation: `n_patches = (H/p) * (W/p)`; the encoder forward is `O(n_patches^2 * d)` for full attention, so high-resolution tiling can dominate prefill.
- Embedding tokens: `n_mm_tokens` replaces placeholder tokens in the prompt; they consume KV and prefill compute like text tokens.
- Cache: identical media can be keyed by a content hash; a hit skips decode+transform+encoder and reuses the embedding tensor.

The main crossover is **cache hit vs recompute**: recompute costs `decode + transform + encoder`; a hit costs `hash + lookup + embedding copy` (and possibly an IPC transfer). The second crossover is **CPU vs GPU placement**: CPU keeps the GPU free for LLM work but adds host latency and pinned-memory copies; GPU speeds preprocessing but competes with the model.

## 3. Mechanism

The invariant idea is a **media pipeline with content-addressed caching and a declared budget**:

- Normalize each media item into a canonical form and compute a stable hash over the original bytes plus transform config.
- Look up the hash in a processor cache; on a hit, reuse the prompt updates and (optionally) the encoder embeddings.
- On a miss, run decode/transform on a bounded worker pool, then the encoder, and insert the result into the cache if it fits.
- Enforce per-request and global byte/token budgets so a single large video cannot OOM the host or monopolize the encoder.
- Insert embeddings at placeholder positions; the LLM sees a normal token sequence plus an embedding tensor.

## 4. Algorithm / Dataflow

1. Parse the request's media references (URL, base64, local path).
2. Charge bytes against the media budget; reject or defer when exceeded.
3. Normalize and decode; compute the cache key from bytes + io config.
4. Cache lookup: on hit, skip to step 7.
5. Transform (resize/crop/tile/patch) and run the model processor.
6. Run the vision/audio encoder; produce embeddings and token counts.
7. Expand placeholders in the prompt ids; record item offsets.
8. Insert the cache entry if the result fits the configured capacity.
9. Hand the prompt ids + embeddings to the scheduler; encoder work may be budgeted separately from LLM prefill.

The synchronization points are cache publish (after the encoder output is complete) and embedding availability before the LLM forward reads the placeholder positions.

## 5. Data Structures / Tensor Layout

- vLLM `MultiModalFeatureSpec` carries `data`, `modality`, `identifier`, `mm_position`, `mm_hash`, `skip_mm_cache`, and `is_metadata_only` per item. `vllm/multimodal/inputs.py:344-390`
- vLLM `MultiModalHasher` produces framed chunks (length + kind prefix) so distinct inputs cannot collide; images with an ID use the ID bytes, else mode/palette/pixel bytes. `vllm/multimodal/hasher.py:85-160`
- vLLM `BaseMultiModalProcessorCache` (P0/sender) and `BaseMultiModalReceiverCache` (P1/receiver) separate metadata-only caching from full data caching. `vllm/multimodal/cache/base.py:296,444`
- vLLM `LruKeyReplicatedSenderCache` stores metadata on P0, including the prompt updates that must stay on the sender; the P1 receiver cache stores the processed tensor data/encoder outputs. `vllm/multimodal/cache/lru.py:30-95`, `vllm/multimodal/cache/base.py:76-98,444`
- vLLM `MultiModalBudget` computes encoder compute budget, cache size, and per-item token limits from model config. `vllm/multimodal/encoder_budget.py:44-80`
- SGLang `MultimodalFeatureTransport` moves prepared media features between tokenizer and scheduler; `BaseMultimodalProcessor` owns the worker pool, transport mode, and preprocess cache size. `python/sglang/srt/multimodal/transport/feature_transport.py:25`, `python/sglang/srt/multimodal/processors/base_processor.py:229-270`
- SGLang `ByteBudget` / `media_budget()` charges bytes for base64/data and caps a request's media; `MediaThreadPool` limits concurrent decode. `python/sglang/srt/multimodal/media_budget.py:16-83`
- SGLang `mm_schedule` keeps a global static embedding cache and extracts the chunk overlapping the current prefill range. `python/sglang/srt/managers/mm_schedule.py:28-60`

## 6. Cost Model

- CPU: decode `O(pixels)`, transform `O(pixels)`, hash `O(bytes)`.
- GPU: encoder `O(n_patches^2 * d)` for full attention; embedding write `n_mm_tokens * d * bytes`.
- Memory: encoder activations can exceed the LLM activation footprint for high-resolution images; vLLM budgets them separately (`max_num_encoder_input_tokens`, `encoder_cache_size`).
- Cache: hit ratio `h` gives expected cost `(1-h)*recompute + h*copy`; a processor cache hit skips CPU work, an embedding cache hit also skips the encoder.
- When it helps: repeated images/videos, high-resolution inputs, and multiple items per request.
- When it does not: unique media (no hits), tiny images (hash/copy overhead dominates), and audio/video where decode dominates and cannot be cached.

## 7. When It Helps / When It Does Not

Preprocessing offload helps when the GPU would otherwise idle waiting for media, and when the CPU can decode in parallel with LLM prefill. It hurts when the media is small enough that IPC and scheduling dominate, or when the processor pool competes with the tokenizer for the same CPU cores. Caching helps when requests repeat media; it does not help when every request carries a fresh screenshot or frame.

## 8. vLLM Implementation

- `MultiModalRegistry.create_processor` builds a per-model processor from the model class's `_processor_factory`. `vllm/multimodal/registry.py:150-167`
- `InputProcessor` converts rendered multimodal input into `MultiModalFeatureSpec` items, sorts them by prompt position, and carries `mm_hash`/`skip_mm_cache` into the engine request. `vllm/v1/engine/input_processor.py:545-600`
- `BaseMultiModalProcessor` implements the processor interface; `_call_hf_processor` is the HF-processor bridge. `vllm/multimodal/processing/processor.py:1040,1362`
- `MultiModalBudget` is used by the scheduler to size encoder compute and cache: `max_num_encoder_input_tokens` and `encoder_cache_size`. `vllm/v1/core/sched/scheduler.py:300-345`, `vllm/multimodal/encoder_budget.py:44-80`
- The processor cache is split into a P0 sender cache and a P1 receiver cache; the sender stores metadata only to avoid duplicating data. `vllm/multimodal/cache/base.py:296,444`, `vllm/multimodal/cache/lru.py:30-95`
- Hashing over original image bytes (rather than decoded pixels) makes the cache key stable across decode settings and cheaper to compute. [60c3d413](https://github.com/vllm-project/vllm/commit/60c3d413afccab6a1f9a18cf3cd1fe11019c1040)
- Multimodal processing code was reorganized into `processing/`, separating the processor, the processing context, and the dummy-input helpers into their own modules. [9ea07b41](https://github.com/vllm-project/vllm/commit/9ea07b41da169f727a2eb7302adec4c724319522)
- Cache inserts larger than the configured capacity are skipped instead of evicting the whole cache. [de216b6e](https://github.com/vllm-project/vllm/commit/de216b6e6487b8b452805b582b242616ee616682)
- The `cache/` package and `supports_multimodal_inputs` were moved out of the registry, separating model capability from cache state. [c8824a1e](https://github.com/vllm-project/vllm/commit/c8824a1e42bbd674751f808d657d58024c68fb0f)

## 9. SGLang Implementation

- `BaseMultimodalProcessor` owns the feature transport, processor config, worker count, and optional preprocess cache; model processors subclass it. `python/sglang/srt/multimodal/processors/base_processor.py:229-300`
- `process_mm_data` / `process_mm_data_async` run model-specific preprocessing; `process_and_combine_mm_data_async` builds the combined prompt ids and embeddings. `python/sglang/srt/multimodal/processors/base_processor.py:664,761,1591`
- Media I/O (`load_image`) and the HTTP media pool handle URL/base64 fetch and decode; `media_budget` caps per-request bytes and concurrent decode. `python/sglang/srt/multimodal/media_io.py:943`, `python/sglang/srt/multimodal/media_budget.py:16-83`
- `mm_schedule` owns the global embedding cache and the chunk extraction that maps a prefill range onto cached embeddings. `python/sglang/srt/managers/mm_schedule.py:28-60,311-383`
- `MultimodalPreprocessCache` is the preprocess cache abstraction, with identity/digest helpers for cache keys. `python/sglang/srt/multimodal/cache/preprocess_cache.py:121`
- Feature transport and preprocessing placement were split out of the base processor, allowing CPU/GPU placement to change without touching model processors. [04eece19](https://github.com/sgl-project/sglang/commit/04eece19ada1bf2fee46ab52f19e570f581f2118)
- A shared multimodal processor mixin was extracted, reducing duplicated worker/budget logic across model processors. [6317e8ed](https://github.com/sgl-project/sglang/commit/6317e8ed4b69996d39a59cddeb68177a7fcc7489)
- Processors are initialized from a processor config, making worker count and cache size explicit rather than hard-coded per model. [1b2870d3](https://github.com/sgl-project/sglang/commit/1b2870d33de7b5f31844fd74e97eea6d7896c53a)
- Token-space processors can run behind an explicit flag, separating processors that emit token ids from those that emit embeddings. [22e1cb6d](https://github.com/sgl-project/sglang/commit/22e1cb6d98476a936dad7e7e336b0d59f5055cbe)

## 10. Comparison

vLLM models the pipeline as P0 (processor/sender) and P1 (receiver) caches with metadata-only entries on the sender; SGLang keeps the cache in the tokenizer/scheduler process and moves prepared features through a feature transport. vLLM hashes the original media bytes and config; SGLang's identity module provides digest/identity helpers and a `MultimodalPreprocessCache`. vLLM's encoder budget is computed by `MultiModalBudget` and consumed by the scheduler; SGLang uses a media byte budget for admission plus an embedding cache in `mm_schedule`. Both place model-specific transforms in per-model processor classes and both support a token-space processor that bypasses HF processor output.

## 11. Configuration / Compatibility

- vLLM: `mm_processor_cache_gb`, `mm_processor_kwargs`, `max_num_encoder_input_tokens`, `encoder_cache_size`; `ObservabilityConfig.enable_mm_processor_stats` is a config field, not a CLI flag (`vllm/config/observability.py:96`). `vllm/config/model.py`, `vllm/multimodal/encoder_budget.py:44`
- SGLang: `--mm-process-config`, `--mm-processor-worker-num`, `--mm-preprocess-cache-size-mb`, image processor backend, feature transport mode. `python/sglang/srt/arg_groups/fields/mm.py:74,89,142`
- Model constraints: the processor class is selected by HF config; unsupported modalities are rejected before scheduling. High-resolution tiling may be capped by `max_num_encoder_input_tokens`/media budget.
- Cache keys must include the transform config; changing resize/crop without changing the key returns embeddings for the wrong transform.

## 12. Failure Modes / Diagnostics

- **TTFT high before LLM prefill** → media decode/transform or encoder is the bottleneck; separate CPU time, encoder time, and LLM prefill time.
- **Host OOM on a large video** → media budget not enforced or too high; check base64 expansion and decoded-frame retention.
- **Cache never hits** → key includes a non-stable field (path, request id, timestamp) or the transform config changes per request.
- **Wrong image/embedding pairing** → placeholder expansion and item sort by position is inconsistent; inspect `mm_position` ordering and item offsets.

## 13. Performance Evidence

No measured preprocessing or cache-hit number is asserted at these pins; concrete values are 待验证. Report `gpu`, media type/resolution, item count, cache hit rate, and metric (decode ms, transform ms, encoder ms, TTFT). A cache claim must state the key (bytes vs pixels) and the cache capacity.

## 14. Related Mechanisms

- extends: [chat-template-tokenization](chat-template-tokenization.md)
- requires: [cpu-scheduler-path](cpu-scheduler-path.md)
- uses: [vision-serving](../multimodal/vision-serving.md)
- uses: [multimodal-runtime](../multimodal/multimodal-runtime.md)
- constrained_by: [memory-hierarchy](../../concepts/memory-hierarchy.md)
- measured_by: [latency-throughput-goodput](../../concepts/latency-throughput-goodput.md)

## 15. Sources

- vLLM: `vllm/multimodal/registry.py`, `vllm/multimodal/processing/processor.py`, `vllm/multimodal/cache/base.py`, `vllm/multimodal/cache/lru.py`, `vllm/multimodal/hasher.py`, `vllm/multimodal/encoder_budget.py`, `vllm/v1/engine/input_processor.py`.
- SGLang: `python/sglang/srt/multimodal/processors/base_processor.py`, `python/sglang/srt/multimodal/media_io.py`, `python/sglang/srt/multimodal/media_budget.py`, `python/sglang/srt/managers/mm_schedule.py`, `python/sglang/srt/multimodal/cache/preprocess_cache.py`.
- Commits are inline in sections 8 and 9; pins in frontmatter.
