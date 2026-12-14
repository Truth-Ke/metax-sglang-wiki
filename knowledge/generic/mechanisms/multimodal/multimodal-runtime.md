---
id: mechanism.multimodal.runtime
type: mechanism
domain: multimodal
family: multimodal-preprocess
title: Multimodal Runtime
aliases: [multimodal scheduling, encoder-prefill-decode, EPD]
frameworks: [vllm, sglang]
phases: [cross-phase, prefill]
bottlenecks: [compute, network, queueing, synchronization, hbm-capacity]
scope: [engine, replica, cluster, gpu]
model_patterns: [multimodal, multi-stage]
priority: P1
verified_at: '2026-12-03'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: 'A multimodal model has three stages with different scaling laws: media preprocessing (CPU/IO), the encoder (GPU compute), and the language model (prefill/decode).'
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# Multimodal Runtime

## 1. Problem

A multimodal model has three stages with different scaling laws: media
preprocessing (CPU/IO), the encoder (GPU compute), and the language model
(prefill/decode). Running them in one process makes the encoder block decode
steps and forces one GPU shape for two workloads. The operator sees TTFT
dominated by the tower, idle language GPUs during image bursts, and duplicated
encoder work when the same image is sent again. The runtime must batch by
modality, decouple the encoder when it pays, and move embeddings without
re-encoding.

## 2. First Principles

Let encoder work per request be `E`, LLM prefill `P`, and decode `D`. In a
monolithic engine the step time is `max(E + P, D)` per batch; decoupling gives
`E/R_enc` on one pool and `P + D` on another, profitable when
`E/R_enc + transfer(E_emb) < E/R_llm`. The embedding size is `tokens * d *
bytes`, often much smaller than the media bytes, so the transfer is cheap
relative to re-encoding. The cost of decoupling is an extra failure domain and
a cache-coherence problem: the consumer must know which embeddings exist.

## 3. Mechanism

Classify each input by modality, batch compatible items together, and schedule
encoder work against an explicit compute and cache budget. In disaggregated
mode, run the encoder on dedicated ranks that load only the tower, publish
embeddings under content-addressed keys, and let the language-only server
request the missing ones. A modality-specific cache key (modality, content
digest, processor fingerprint, kwargs) prevents cross-modal and cross-processor
collisions. CUDA graphs and feature transport are optimizations on top; the
invariant is that an embedding is identified before it is produced.

## 4. Algorithm / Dataflow

1. Parse the request; group items by modality and shape compatibility.
2. Compute or look up each item's identity hash.
3. Encoder-local: batch misses, run the tower (graph or eager), store embeddings in a byte-bounded cache.
4. Disaggregated: language server posts missing item identities to encoder
   ranks; encoder decodes/preprocesses, encodes, and returns embeddings plus token counts.
5. Consumer scatters embeddings into placeholders and prefills.
6. Publish cache events so other consumers can reuse embeddings; evict on budget.
7. Stream output tokens (and transcription deltas for ASR) as they are produced.

Steps 3-4 synchronize on the embedding payload; steps 1-2 and 5-7 are
per-request.

## 5. Data Structures / Tensor Layout

- `Modality` enum IMAGE/VIDEO/AUDIO and `MultimodalInputFormat` NORMAL/PROCESSOR_OUTPUT/PRECOMPUTED_EMBEDDING.
  `python/sglang/srt/multimodal/modality.py:4-26`
- Embedding payload: per-item grid + tensor; SGLang `EmbeddingData` and
  `MultiModalEmbeddingData` aggregate per-part embeddings and support `copy_without_embedding`.
  `python/sglang/srt/disaggregation/encoder/receiver.py:453-744`
- vLLM `ECTransferConfig`: `ec_connector`, `ec_role`, `ec_buffer_device`
  (`cuda`), `ec_buffer_size` (1e9), `ec_ip`, `ec_port` (14579). `vllm/config/ec_transfer.py:15-50`
- Cache key: vLLM `MultiModalHasher` frames chunks with length + tag; SGLang
  `build_artifact_key(content_digest, modality, processor_fingerprint, preprocess_kwargs)`.
  `vllm/multimodal/hasher.py:72-120` `python/sglang/srt/multimodal/cache/identity.py:328-430`

## 6. Cost Model

- Compute: encoder `E` vs LLM `P+D`; decoupling wins when tower utilization and
  LLM utilization cannot overlap in one batch.
- Memory: embeddings `tokens*d*bytes` in the cache; GPU IPC buffers if tensors move zero-copy.
- Communication: embedding bytes over the encoder link; media bytes once.
- When it helps: image/video-heavy traffic, multiple images per request, and a
  language model whose decode would otherwise wait on the tower.
- When it does not: text-only traffic (encoder pool idles), tiny images where
  transfer exceeds encoding, or a single-node deployment with spare compute.

## 7. When It Helps / When It Does Not

- Helps when the encoder and LLM have different optimal batch shapes, when
  encoder work is bursty, and when cross-request embedding reuse is high.
- Does not help when the model is early-fusion (embeddings must be computed
  inside the LM), or when the interconnect makes embedding transfer slower than re-encoding.
- Streaming output is orthogonal: it improves perceived latency but not throughput.

## 8. vLLM Implementation

- Modality-aware batching: the encoder runner stable-sorts items by modality,
  groups compatible items (matching keys, field types, shared values), runs one
  graph replay or `embed_multimodal` per group, and restores input order.
  [702ce313f4](https://github.com/vllm-project/vllm/commit/702ce313f4f85f5f2e76b7796aa5cdc80f3595a1)
  `vllm/v1/worker/gpu/mm/encoder_runner.py:185-210` `vllm/multimodal/utils.py:184-343`
- The scheduler constructs `MultiModalBudget`, sets `max_num_encoder_input_tokens = encoder_compute_budget` and
  `encoder_cache_size`, picks the cache manager (plain or encoder-decoder), and
  admits encoder inputs per step against both budgets. `vllm/v1/core/sched/scheduler.py:302-345,2162-2370`
- EPD roles: `--mm-encoder-only` skips the language model;
  `allow_missing_mm_embeddings` is derived True on EC consumers and KV
  consumers (except a language-model-only KV consumer unless
  `--enable-mm-embeds`), so metadata-only requests can size placeholders; it
  stays False elsewhere to fail fast. `vllm/config/vllm.py:3160-3175`
  `vllm/config/multimodal.py:479-492`
- `ECTransferConfig` plus `--ec-events-config` publishes `ECStored`/`ECRemoved`
  events on ZMQ (default `tcp://*:6558`, 1000 ports above KV events); EPD
  design separates encoder scaling from LLM scaling.
  `vllm/config/ec_transfer.py:15-50` `vllm/config/ec_events.py:10-29`
  `docs/features/disagg_encoder.md:98-126`
- Embedding transport is `--mm-tensor-ipc direct_rpc` (msgspec) or `torch_shm`
  (shared memory zero-copy); `--mm-ipc-gpu-memory-gb` carves a GPU budget in the
  frontend for multimodal work such as hardware video decode. `vllm/config/multimodal.py:474-499`
- Encoder CUDA graphs capture per token budget, shard items across TP ranks
  when `--mm-encoder-tp-mode data` (`_dp_shard`/`_dp_gather`), and share buffers
  largest-first. `vllm/v1/worker/encoder_cudagraph.py:77-219,732-861`
- KV identity: each prefix block intersecting an MM feature includes
  `("mm", identifier, offset)`, so the same text after different media cannot
  share KV; hasher framing prevents field-boundary collisions. `vllm/v1/core/kv_cache_utils.py:599-627,694-715`
  `vllm/multimodal/hasher.py:72-120`
- DCP/EPD metadata-only image and video support lets a consumer receive only
  features and KV; a KV-only decode path is allowed through Generate.
  [341b2b31f3](https://github.com/vllm-project/vllm/commit/341b2b31f3219701e6f309426b481e5e13a6ad7e)
  [e0e519327b](https://github.com/vllm-project/vllm/commit/e0e519327bd76b8838d1da95d4588346c84e02c7)
  `vllm/multimodal/inputs.py:121-178`

## 9. SGLang Implementation

- `Modality.from_str` and `Modality.all()` drive per-modality embedding loops;
  `mm_utils` selects the embedder per modality, builds per-request sizes and
  offsets, and scatters embeddings, masks, and deepstack tensors. `python/sglang/srt/multimodal/modality.py:4-26`
  `python/sglang/srt/managers/mm_utils.py:420-467`
- EPD flags: `--encoder-only`, `--language-only`, `--language-model-only`
  (standalone, rejects MM), `--encoder-transfer-backend
  auto|zmq_to_scheduler|zmq_to_tokenizer|mooncake` (`auto` is the default and
  selects a model- and TP-aware backend), `--encoder-urls`,
  `--encoder-bootstrap-port` (8997), `--enable-adaptive-dispatch-to-encoder`
  (multi-image to encoder, single image local). `python/sglang/srt/arg_groups/fields/disagg.py:156-192`
- A language-only server sets `mm_needs_remote_encoder`, starts the encoder
  bootstrap server, creates an `mm_receiver`, and awaits `recv_mm_data` when the
  request must wait for remote embeddings. `python/sglang/srt/managers/tokenizer_manager.py:1029-1062,1503-1509`
- `MMEncoder` runs a separate distributed world with TP/attention-CP only
  (PP=1, DP=1, EP=1), loads only the encoder, builds the preprocessor and a
  `MultiModalStaticCache` (default 4096 MiB in EPD), and chooses Mooncake or ZMQ
  delivery; an optional global embedding cache controller adds cross-replica
  reuse. [8a123cbd0e](https://github.com/sgl-project/sglang/commit/8a123cbd0e1c1ca735615a071d46879b72f6235d)
  `python/sglang/srt/disaggregation/encoder/server.py:537-760`
- `EncoderScheduler` coalesces concurrent `/encode` requests into bounded
  batches, forces same-turn coalescing for Kimi-K3, drains up to
  `max_batch_size`, and groups by modality before dispatch.
  [8a123cbd0e](https://github.com/sgl-project/sglang/commit/8a123cbd0e1c1ca735615a071d46879b72f6235d)
  `python/sglang/srt/disaggregation/encoder/runtime.py:130-241`
- EPD prefix MM cache is used only with `--enable-prefix-mm-cache`, one request
  in context, and not `keep_on_gpu`; the key is the ordered item-hash tuple, and
  a validation failure evicts a poisoned hit. `python/sglang/srt/disaggregation/encoder/server.py:1750-1821`
- Cross-stage payloads: `EmbeddingData` carries grid + embedding and
  `copy_without_embedding`; `MultiModalEmbeddingData` aggregates per-part
  embeddings and splits by modality part; part request ids encode multi-part video/audio.
  `python/sglang/srt/disaggregation/encoder/receiver.py:453-744`
- Identity: `build_artifact_key` hashes canonical JSON of content digest,
  modality, processor fingerprint, and kwargs; `resolve_multimodal_item_identity`
  hashes the full item descriptor (or randomizes under `SGLANG_MM_SKIP_COMPUTE_HASH`).
  `python/sglang/srt/multimodal/cache/identity.py:328-430`
- Multimodal CUDA graphs: `ViTCudaGraphRunner` introduced the runner
  [3b8a824b8b](https://github.com/sgl-project/sglang/commit/3b8a824b8b2ed140e0ed97f7227eda2349818576);
  the current per-shape key/workspace behavior is from
  [e6a6492057](https://github.com/sgl-project/sglang/commit/e6a64920572a5d93f7480c68bd78120c94f73ab0).
  `SGLANG_VIT_ENABLE_CUDA_GRAPH` gates model use; per-model runners exist for
  InternVL and Kimi-K3. `python/sglang/srt/multimodal/vit_cuda_graph_runner.py:30-171`
- Feature transport defaults to CPU. `cuda_ipc` is single-node and opt-in at
  the flag level, but the profiled Qwen3-VL defaults on large Hopper auto-select
  it when cache retention is off; multi-node GB200/GB300 MNNVL with an IMEX
  channel auto-selects `cuda_vmm` for model families that opt in.
  `--mm-feature-transport cpu|cuda_ipc|cuda_vmm` overrides; encoder-only serving
  ignores it in favor of `--encoder-transfer-backend`. GPU transports reserve
  `SGLANG_MM_FEATURE_CACHE_MB` (1024) and fall back to CPU on exhaustion.
  `python/sglang/srt/arg_groups/serving_hook.py:698-817`
  `python/sglang/srt/arg_groups/model_overrides/qwen3_vl.py:85-120`
  `python/sglang/srt/arg_groups/fields/mm.py:184-198`
- Streaming output for ASR emits word-level transcription deltas with
  punctuation-aware spacing over SSE or WebSocket; image/video requests stream text tokens only.
  `python/sglang/srt/entrypoints/openai/realtime/session.py:636-663`

## 10. Comparison

vLLM ties encoder budgeting to the language scheduler and treats EPD as an
encoder-cache connector (`ECTransferConfig`, EC events, `torch_shm`/RPC
transport). SGLang moves the encoder into a separate service with its own
batching scheduler, bootstrap server, Mooncake/ZMQ delivery, and a prefix MM
cache; the language-only server is a first-class role. vLLM's cache identity
enters the KV block hash; SGLang also carries it in placeholder token ids and
radix keys.

## 11. Configuration / Compatibility

- vLLM: `--mm-encoder-only`, `--mm-encoder-tp-mode weights|data`,
  `--mm-tensor-ipc direct_rpc|torch_shm`, `--mm-ipc-gpu-memory-gb`,
  `--encoder-cache-size`, `--ec-transfer-config`, `--ec-events-config`;
  encoder graphs are enabled through
  `--compilation-config '{"cudagraph_mm_encoder": true}'`. The
  `allow_missing_mm_embeddings` multimodal config field is derived, not a CLI
  flag. `vllm/config/multimodal.py:413-499` `vllm/config/ec_transfer.py:15-50`
  `vllm/config/vllm.py:3160-3175`
- SGLang: `--encoder-only`, `--language-only`, `--language-model-only`,
  `--encoder-transfer-backend` (`auto` default; `zmq_to_scheduler`,
  `zmq_to_tokenizer`, `mooncake`), `--encoder-urls`, `--encoder-bootstrap-port`, `--encoder-register-urls`,
  `--enable-adaptive-dispatch-to-encoder`, `--enable-prefix-mm-cache`,
  `--mm-enable-dp-encoder`, `--mm-feature-transport cpu|cuda_ipc|cuda_vmm`; encoder envs
  `SGLANG_ENCODER_MM_RECEIVER_MODE` (`http`), `SGLANG_ENCODER_MAX_BATCH_SIZE`
  (8), `SGLANG_ENCODER_HTTP_TIMEOUT` (1800), `SGLANG_EMBEDDING_POOL_SIZE_MB` (4096).
  `python/sglang/srt/arg_groups/fields/disagg.py:156-192` `python/sglang/srt/environ.py:2161-2182`
- Compatibility: an encoder-only server must load exactly the tower; the
  consumer's placeholder length must match the encoder's token count, and the
  cache key must include processor fingerprint or a version bump silently reuses stale embeddings.

## 12. Failure Modes / Diagnostics

- Encoder pool idle while TTFT is high: adaptive dispatch is off, or all
  requests are single-image and routed locally; check the EPD dispatch metric.
- Embedding length mismatch: consumer placeholder count differs from encoder
  output; the failure is raised at splice time.
- Stale embeddings after a model/processor upgrade: the identity key omits the
  processor fingerprint or a version; invalidate the cache on deploy.
- Cache miss storm after restart: the embedding cache is in-process; enable a
  global/remote cache or accept the cold start.
- GPU IPC pressure: feature transport reserves a fixed pool; exhaustion falls back to CPU and raises latency.

## 13. Performance Evidence

vLLM encoder CUDA graphs on GB200, Qwen3-VL-30B-A3B, 3000 prompts, dtype not
recorded, mean/P99 encoder latency: FLASH_ATTN +11.8% (5.13->4.52 ms), +31.6%
P99 (9.16->6.26 ms); FLASHINFER +19.6%, +40.3%. 4x GB200 TP=4/DP=4,
Qwen3-VL-32B, 20 images at 336x336: FLASH_ATTN +18.4%/+14.0%; FLASHINFER
+44.4%/+84.9%. `docs/design/cuda_graphs_multimodal.md:283-315`. No measured EPD
throughput or transfer number: 待验证. `docs/features/disagg_encoder.md:5-25`

## 14. Related Mechanisms

- uses: `vision-serving.md`, `video-serving.md`, `audio-serving.md`.
- implements: `mechanisms/disaggregation/epd.md`.
- requires: `mechanisms/kv-cache-state/prefix-cache.md` for identity keys,
  `mechanisms/communication/communication-primitives.md` for transfer.
- measured_by: `mechanisms/observability/gpu-kernel-metrics.md`.

## 15. Sources

- vLLM: `vllm/v1/worker/gpu/mm/encoder_runner.py`,
  `vllm/v1/core/sched/scheduler.py`, `vllm/config/{multimodal,ec_transfer}.py`,
  `vllm/multimodal/{utils,hasher,inputs}.py`, `vllm/v1/worker/encoder_cudagraph.py`,
  `docs/{features/disagg_encoder.md,design/cuda_graphs_multimodal.md}`.
- SGLang: `python/sglang/srt/multimodal/{modality.py,cache/identity.py,transport/__init__.py,vit_cuda_graph_runner.py}`,
  `python/sglang/srt/managers/{mm_utils.py,tokenizer_manager.py}`,
  `python/sglang/srt/disaggregation/encoder/{server.py,runtime.py,receiver.py,preprocessor.py}`,
  `python/sglang/srt/arg_groups/fields/{disagg,mm}.py`; commits inline above.
