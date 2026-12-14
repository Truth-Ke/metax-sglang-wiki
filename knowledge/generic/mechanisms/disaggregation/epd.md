---
id: mechanism.disaggregation.epd
type: mechanism
domain: disaggregation
family: epd
title: Encoder-Prefill-Decode Disaggregation
aliases: [EPD, disaggregated encoder, EC transfer, encoder disaggregation]
frameworks: [vllm, sglang]
phases: [prefill, decode]
bottlenecks: [compute, network, hbm-capacity]
scope: [engine, replica, cluster]
model_patterns: [multimodal, dense, moe]
priority: P2
verified_at: '2026-12-03'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: A multimodal request runs a vision/audio encoder, then prefill, then decode.
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# Encoder-Prefill-Decode Disaggregation

## 1. Problem

A multimodal request runs a vision/audio encoder, then prefill, then decode.
The encoder is compute-heavy but runs once per media item; prefill and decode
scale with text tokens. Colocating them couples encoder queueing to LLM
batching: an image burst raises TTFT for text requests, and encoder replicas
cannot be scaled independently. EPD separates the encoder into its own worker
pool and ships embeddings (or encoder cache) to the prefill/decode pool.

## 2. First Principles

For a media item producing `E` embedding tokens of hidden size `h` in `d`
bytes, and `V` vision tokens processed by the encoder:

```
Encoder compute ≈ f(V)                  (ViT/audio tower)
Embedding bytes = E · h · d
Transfer time   = Embedding bytes / B + handoff
```

Compare EPD against colocated:

- EPD wins when encoder compute is bursty, when encoders need a different
  parallel degree than the LLM, or when embeddings are reused across requests.
- EPD loses when `E·h·d/B` exceeds the encoder time saved, or when the media is
  tiny and the handoff RTT dominates.
- Encoder cache reuse changes the trade: a hit skips `f(V)` and may skip the
  transfer if the consumer has the embedding.

## 3. Mechanism

Three roles: an encoder worker that preprocesses media and runs the tower, a
prefill worker that consumes embeddings as if they were prompt embeddings, and
a decode worker. The contract is an **encoder cache (EC)** keyed by a
multimodal hash (`mm_hash`): the encoder stores embeddings under the hash, the
consumer looks them up, and a connector moves them if the consumer does not
have them locally. EPD composes with PD: the same request can be
encoder → prefill → decode, or encoder → a combined PD instance.

## 4. Algorithm / Dataflow

1. Client sends media + text to a proxy.
2. Proxy sends the media to an encoder worker (or the encoder is colocated).
3. Encoder preprocesses, runs the tower, and stores the embedding under
   `mm_hash`; the EC connector exposes it to consumers.
4. Proxy sends the text plus an embedding reference to the prefill worker.
5. Prefill loads the embedding (local hit, connector fetch, or recompute on
   miss) and computes the prompt KV.
6. Decode pulls KV as in plain PD.
7. Text-only requests bypass the encoder entirely.

## 5. Data Structures / Tensor Layout

- vLLM `ECTransferConfig`: `ec_connector`, `ec_role`
  (`ec_producer`/`ec_consumer`/`ec_both`), `ec_connector_extra_config`.
  `vllm/config/ec_transfer.py:9-11`, `:15-60`
- vLLM `ECConnectorBase` API: `register_caches`, `start_load_caches`,
  `save_caches`, `get_finished`, `has_cache_item`, `ensure_cache_available`,
  `build_connector_meta`, `request_finished`.
  `vllm/distributed/ec_transfer/ec_connector/base.py:85-410`
- vLLM EC cache events are keyed by `mm_hash` and published on a ZMQ topic
  (default `tcp://*:6558`, offset above the KV-event block).
  `docs/features/disagg_encoder.md:98-125`
- SGLang encoder args: `--encoder-only`, `--language-only`,
  `--encoder-urls`, `--encoder-bootstrap-port` (8997),
  `--encoder-transfer-backend` (`auto`/`zmq_to_scheduler`/`zmq_to_tokenizer`/`mooncake`).
  `python/sglang/srt/arg_groups/fields/disagg.py:156-186`
- SGLang `resolve_encoder_transfer_backend` picks `zmq_to_tokenizer` for
  Kimi-K3/Kimi-K3.1 with TP > 1, else `zmq_to_scheduler`.
  `python/sglang/srt/server_args.py:575-586`

## 6. Cost Model

- Compute: encoder `f(V)` on the E pool; prefill `P` tokens on P; decode `G`
  steps on D.
- Memory: encoder weights live only on E; EC embeddings live on E and,
  optionally, in a consumer-side cache or shared store.
- Communication: `E·h·d/B` plus handoff; an EC cache hit avoids both recompute
  and transfer.
- When it helps: image/video-heavy traffic, large ViT, repeated media, text
  and multimodal traffic that should not share a queue.
- When it does not: short text-like media, tiny embeddings, no reuse, or a
  slow link between E and P.

## 7. When It Helps / When It Does Not

- Helps: independent encoder scaling; text-only requests bypassing the tower;
  cross-request encoder cache reuse; isolating encoder bursts from LLM batching.
- Does not help: a single-image workload at low concurrency where the extra hop
  dominates; models whose encoder is cheap relative to the LLM.
- Model dependence: ViT-heavy VLMs and audio/omni models benefit most; video
  with many frames multiplies `V` and makes EPD more attractive; models with
  early fusion may not expose a clean embedding boundary.

## 8. vLLM Implementation

- Encoder separation was introduced as a distinct E/P/D capability, with its
  own transfer config and connector role.
  [4ccffe561f0](https://github.com/vllm-project/vllm/commit/4ccffe561f0bc9fe007fdaafe8342171592db7db)
  `vllm/config/ec_transfer.py:15-60`
- Encoder instances run the tower only (`--mm-encoder-only` optional) and are
  documented as requiring `--enforce-eager` and `--disable-prefix-caching`.
  `docs/features/disagg_encoder.md:1-60`,
  `examples/disaggregated/disaggregated_encoder/README.md:20-40`
- `ECMooncakeConnector` is the production EC transport (RDMA/TCP);
  `ECExampleConnector` is the disk/shared-filesystem alternative (not the
  production RDMA path). `ECCPUConnector` and `ECTieringConnector` add optional
  CPU/filesystem cache tiers over the EC cache, not a different transport.
  `vllm/config/ec_transfer.py:15-34`,
  `examples/disaggregated/disaggregated_encoder/README.md:55-90`
- `ECCPUConnector` adds a CPU region and reports `ECStored`/`ECRemoved`.
  [43c8cbf79b7](https://github.com/vllm-project/vllm/commit/43c8cbf79b75a583ef870b13e82dd33e68cf32b1)
  `vllm/distributed/ec_transfer/ec_connector/cpu/connector.py:36-120`
- `ECTieringConnector` adds a filesystem tier over the EC cache.
  [8700cc9ba00](https://github.com/vllm-project/vllm/commit/8700cc9ba0016bf14d8f2756f3b673e93fbcf2fd)
  `vllm/distributed/ec_transfer/ec_connector/tiering/connector.py:1-55`
- Model Runner v2 added E/P/D support, so the encoder role can run the same
  runner stack as prefill/decode.
  [4f819f801b7](https://github.com/vllm-project/vllm/commit/4f819f801b7702e39d9588cc9f2ecd28560b31f5)
  `vllm/v1/worker/gpu/ec_connector.py`
- Multimodal metadata needed by decode (placeholder counts, feature lengths,
  M-RoPE positions) is forwarded with the prefill response so the consumer does
  not re-parse media (`docs/features/disagg_encoder.md:60-90`).
- The EPD proxy demonstrates 1E1P1D and 1E1PD; the encoder returns embeddings
  through the EC connector, not through the OpenAI response.
  `examples/disaggregated/disaggregated_encoder/disagg_epd_proxy.py:1-80`
- EC events let a router tell which instance already holds an embedding for a
  given `mm_hash`, mirroring KV events.
  `docs/features/disagg_encoder.md:98-140`

## 9. SGLang Implementation

- EPD is a first-class mode: `--encoder-only` runs the tower, `--language-only`
  runs the LLM and fetches embeddings from `--encoder-urls`.
  [9acb21ae27](https://github.com/sgl-project/sglang/commit/9acb21ae27be7f930a68da2dee5085c2da86f491)
  `python/sglang/srt/arg_groups/fields/disagg.py:156-178`
- Encoder transfer backends: `auto` (default) resolves to `zmq_to_tokenizer`
  for Kimi-K3/Kimi-K3.1 with TP > 1 and to `zmq_to_scheduler` otherwise;
  `mooncake` is the opt-in GPU-to-GPU transport.
  [abddb1c7e9d](https://github.com/sgl-project/sglang/commit/abddb1c7e9d61ddddeaf016d885c2f20aab426e8)
  `python/sglang/srt/server_args.py:575-586`,
  `python/sglang/srt/arg_groups/fields/disagg.py:173-180`
- `--encoder-bootstrap-port` (8997) hosts the `EncoderBootstrapServer` in the
  language-only tokenizer manager; encoders register their URLs and receivers
  fetch the current list, enabling dynamic encoder discovery.
  `python/sglang/srt/arg_groups/fields/disagg.py:181-190`
- The encoder role preprocesses media and runs the tower in
  `encoder/server.py`; the receiver in `encoder/receiver.py` loads embeddings
  into the prefill path.
  `python/sglang/srt/disaggregation/encoder/server.py:553-710`,
  `python/sglang/srt/disaggregation/encoder/receiver.py:1904-1990`
- Mooncake backend transfers embeddings GPU-to-GPU (TENT on Intel XPU uses
  Level-Zero IPC instead of RDMA).
  [5a0e808c59b](https://github.com/sgl-project/sglang/commit/5a0e808c59b82eb7d435bcef63a7cf9c1b4bc2c9)
  `docs/docs/advanced_features/epd_disaggregation.mdx:35-75`
- `--enable-adaptive-dispatch-to-encoder` routes multi-image requests to the
  encoder while single-image requests are processed locally.
  `python/sglang/srt/arg_groups/fields/disagg.py:189-192`
- `--language-model-only` skips the encoder entirely and rejects multimodal
  requests; this is a standalone mode, not EPD.
  `python/sglang/srt/arg_groups/fields/disagg.py:160-170`
- `--enable-mm-global-cache` adds a Mooncake-backed global embedding cache on
  encoder servers, separable from the transfer backend.
  `docs/docs/advanced_features/epd_disaggregation.mdx:105-135`

## 10. Comparison

vLLM models the encoder as an EC connector with producer/consumer/both roles
and a shared `mm_hash` namespace; its production transport is Mooncake, with
disk/CPU/tiering connectors for testing or cache tiers. Its EPD proxy is an
example, not an engine mode.
SGLang models the encoder as a server role with a bootstrap registry and three
transfer backends, defaults to `auto` ZMQ handoff, and integrates with its PD
mode and router. SGLang's encoder discovery and adaptive dispatch are more
integrated. Both compose EPD with PD through the same request lifecycle.

## 11. Configuration / Compatibility

- vLLM: `--ec-transfer-config '{"ec_connector":"ECMooncakeConnector",
  "ec_role":"ec_producer"}'` on the encoder and `ec_consumer` on the PD side;
  encoder requires `--enforce-eager` and `--disable-prefix-caching`.
  `examples/disaggregated/disaggregated_encoder/README.md:20-90`
- vLLM: `--ec-events-config` enables EC events for cache-aware routing.
  `docs/features/disagg_encoder.md:98-140`
- SGLang: `--encoder-only` / `--language-only` / `--encoder-urls`,
  `--encoder-transfer-backend`, `--encoder-bootstrap-port`,
  `--encoder-register-urls`.
  `python/sglang/srt/arg_groups/fields/disagg.py:156-197`
- SGLang: encoder preprocessing defaults to CPU, which can produce slightly
  different embeddings than a colocated device preprocessor; set
  `SGLANG_ENCODER_IMAGE_PROCESSOR_USE_GPU=1` for parity.
  `docs/docs/advanced_features/epd_disaggregation.mdx:86`

## 12. Failure Modes / Diagnostics

- Consumer recomputes the encoder: check `mm_hash` agreement and connector
  lookup; a different preprocessing path changes the hash.
  `vllm/distributed/ec_transfer/ec_connector/base.py:277-320`
- Embedding transfer over TCP instead of RDMA: check the EC backend and NIC
  mapping. `docs/features/disagg_encoder.md:55-90`
- Encoder burst raises text TTFT: verify text-only requests bypass the encoder
  and that the proxy routes by modality.
  `docs/docs/advanced_features/epd_disaggregation.mdx:1-25`
- Encoder output differs from colocated: CPU vs GPU preprocessing.
  `docs/docs/advanced_features/epd_disaggregation.mdx:86`

## 13. Performance Evidence

- vLLM documents EPD as improving TTFT and independent scaling but publishes
  no number. gpu/dtype/shape: 未注明; metric/value: 待验证; source:
  `docs/features/disagg_encoder.md:5-16`（文档口径）。
- SGLang documents the same qualitative benefits; no measured value in the
  EPD page. `docs/docs/advanced_features/epd_disaggregation.mdx:1-25`。

## 14. Related Mechanisms

- extends: [P/D Disaggregation](pd-disaggregation.md)
- uses: [Multimodal Preprocessing](../request-frontend/multimodal-preprocess.md),
  [Vision Serving](../multimodal/vision-serving.md)
- requires: [KV Handoff](kv-handoff.md)（PD 组合时）
- alternative_to: [Multimodal Runtime](../multimodal/multimodal-runtime.md) 的
  colocized 路径
- measured_by: [End-to-end Metrics](../observability/end-to-end-metrics.md)
- failure_mode: [Multimodal Runtime](../multimodal/multimodal-runtime.md)

## 15. Sources

- vLLM: `vllm/config/ec_transfer.py`, `vllm/distributed/ec_transfer/`,
  `docs/features/disagg_encoder.md`, `examples/disaggregated/disaggregated_encoder/`.
- SGLang: `python/sglang/srt/disaggregation/encoder/`,
  `python/sglang/srt/arg_groups/fields/disagg.py`,
  `docs/docs/advanced_features/epd_disaggregation.mdx`.
- Commits are inline above.
