---
id: mechanism.disaggregation.frontend
type: mechanism
domain: disaggregation
family: frontend-disaggregation
title: Frontend Disaggregation
aliases: [render tier, derender tier, token-in token-out, CPU frontend]
frameworks: [vllm, sglang]
phases: [frontend, postprocess]
bottlenecks: [cpu, queueing]
scope: [frontend, engine, cluster]
model_patterns: [dense, multimodal]
priority: P2
verified_at: '2026-12-03'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: The CPU frontend does chat templating, tokenization, multimodal preprocessing, JSON-schema/tool parsing and detokenization.
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# Frontend Disaggregation

## 1. Problem

The CPU frontend does chat templating, tokenization, multimodal preprocessing,
JSON-schema/tool parsing and detokenization. On a busy engine it competes with
the scheduler and the tokenizer for CPU, and a slow template or image
preprocessor delays tokenization for every request. The symptom is a CPU-bound
`--num-workers` plateau, TTFT that grows with prompt count but not GPU
utilization, or a frontend restart that takes the model down. Frontend
disaggregation moves render/derender work to CPU-only services that scale
independently of the GPU engines.

## 2. First Principles

For a request with render cost `R` (template + tokenize + media preprocess),
GPU prefill `P`, decode `G`, and derender cost `D` (detokenize + parse):

- Colocated: frontend and engine share CPU; at high QPS the scheduler's
  per-step CPU work is delayed by `R` and `D`.
- Split: render/derender run on CPU-only replicas; the engine receives tokens
  and returns tokens, so its CPU path is reduced to scheduling.

The interface must be **token-in / token-out**: the engine must not re-render
or re-tokenize, otherwise the split duplicates work. The cost is a network hop
and a serialization format for tokens plus multimodal features.

## 3. Mechanism

Three tiers: a **render** tier that turns an OpenAI/Anthropic request into a
`GenerateRequest` (prompt token ids, sampling params, multimodal feature
references, parse context); a **generate** tier (the GPU engine) that runs
tokens in and tokens out; and a **derender** tier that turns output tokens,
logprobs and stop strings into text/tool calls. The render tier can be
CPU-only; the generate tier exposes a token-level endpoint; the derender tier
is optional when the client can consume tokens.

## 4. Algorithm / Dataflow

1. Client posts a chat/completion request to the render tier.
2. Render applies the chat template, tokenizes, extracts multimodal features
   (or references), validates sampling params, and returns `GenerateRequest`.
3. A router sends `GenerateRequest` to a generate replica over
   `/inference/v1/generate`.
4. The engine schedules token ids, streams token ids/logprobs and a finish
   reason.
5. Derender detokenizes, applies stop/parser logic, and assembles the response
   (streaming or one-shot).
6. Abort is a separate token-level call keyed by request id.

## 5. Data Structures / Tensor Layout

- vLLM `GenerateRequest`: prompt token ids, `sampling_params`,
  `output_mode` (`tokens`/`text`/`derender`), `MultiModalFeatures` (tensor
  references, e.g. S3), `ParseContext`.
  `vllm/entrypoints/scale_out/token_in_token_out/protocol.py:133-180`,
  `:280-380`
- vLLM `RenderedGenerateRequest` is the render response; `kv_transfer_params`
  and `ec_transfer_params` are hoisted to top-level fields and copied back into
  `extra_args` by generate.
  `vllm/entrypoints/scale_out/render/serving.py:55-72`
- SGLang `BatchTokenIDOutput` / `BatchStrOutput` distinguish token-level and
  string-level outputs on the internal ZMQ path.
  `python/sglang/srt/managers/io_struct.py:1860-1975`
- SGLang `--skip-tokenizer-init` makes `/generate` accept `input_ids`
  directly; the engine then never tokenizes.
  `python/sglang/srt/arg_groups/fields/serving.py:58-60`,
  `python/sglang/srt/entrypoints/http_server.py:2322-2330`

## 6. Cost Model

- Compute: render `R` and derender `D` are CPU-only; GPU cost unchanged.
- Memory: CPU replicas hold tokenizer/processor state, not weights; the engine
  frees its frontend memory.
- Communication: one hop of token ids plus multimodal feature references per
  request; output tokens per step. Token ids are small; images can be large, so
  features are passed by reference (S3/URL) or shared memory.
- When it helps: high QPS, long prompts, heavy chat templates/tool parsers,
  multimodal preprocessing, independent frontend scaling.
- When it does not: low QPS where the extra hop dominates; clients that already
  send token ids; engines with spare CPU.

## 7. When It Helps / When It Does Not

- Helps: many small requests, CPU-bound tokenization, strict engine isolation,
  separate autoscaling of frontend and GPU pools.
- Does not help: single-request latency, a fast template with idle CPU, or a
  workload dominated by GPU time.

## 8. vLLM Implementation

- `vllm launch render` starts a GPU-less rendering server for preprocessing and
  postprocessing only.
  [bc6be89d16c](https://github.com/vllm-project/vllm/commit/bc6be89d16c6a0b3763a3fdc2623b90a9f7da8f1)
  `vllm/entrypoints/cli/launch.py:47-70`,
  `vllm/entrypoints/launchers/render/entry.py:22-70`
- The scale-out endpoints are opt-in (`--enable-scale-out`, default tied to
  `VLLM_SERVER_DEV_MODE`) and are always registered in dedicated render or
  `--tokens-only` mode.
  [c00091e0267](https://github.com/vllm-project/vllm/commit/c00091e026709b149d80246a18928f514871c160),
  [934b1fcbcbb](https://github.com/vllm-project/vllm/commit/934b1fcbcbbac6e68da7a4246928ac797fe54690)
  `vllm/entrypoints/scale_out/factories.py:91-142`
- Render endpoints: `/v1/chat/completions/render`, `/v1/messages/render`,
  `/v1/completions/render`, `/v1/responses/render`; each returns
  `GenerateRequest`.
  `vllm/entrypoints/scale_out/render/api_router.py:30-110`
- Generate endpoint: `/inference/v1/generate` streams token ids; abort is
  `/inference/v1/abort_requests` (authenticated) plus a legacy path for
  `--tokens-only`. `vllm/entrypoints/scale_out/token_in_token_out/api_router.py:58-139`
- Derender endpoints: `/v1/chat/completions/derender` and
  `/v1/completions/derender`.
  [0a31372e5fe](https://github.com/vllm-project/vllm/commit/0a31372e5fe7cc8bbaf96df0a3e88db9040cf8d5)
  `vllm/entrypoints/scale_out/derender/api_router.py:31-90`
- The decode chat path can reuse prefill token ids across the P/D boundary, so
  the frontend does not re-tokenize the prompt.
  [6370e53f246](https://github.com/vllm-project/vllm/commit/6370e53f246c97649615ccd7fca5366ee73f54aa)
  `vllm/renderers/online_renderer.py:121`
- `GenerateResponse` exposes usage so a derender tier can report token counts
  without recomputing them.
  [024b06b0dc0](https://github.com/vllm-project/vllm/commit/024b06b0dc0c0a6e5ec45bcdea21d35e43fcc23f)
  `vllm/entrypoints/scale_out/token_in_token_out/protocol.py`
- Proxy examples must return `text/event-stream` for streaming requests, or
  clients cannot consume the token stream.
  [5916cef98ee](https://github.com/vllm-project/vllm/commit/5916cef98eed2152b232ed4712ac468402be849b)
  `examples/disaggregated/disaggregated_serving/disagg_proxy_pushconnector_demo.py:281`
- The scale-out render routes can also be served on the main server, so a
  CPU-only renderer and a full engine can share one binary.
  [ae9faa8472a](https://github.com/vllm-project/vllm/commit/ae9faa8472af20e19586a88b03ed406f39ad39c6)
  `rust/src/server/src/routes/render.rs:1-40`

## 9. SGLang Implementation

- Multiple tokenizer workers were introduced to reduce Python/HTTP overhead:
  each worker handles requests and tokenization, and they share the scheduler
  input over ZMQ.
  [5f77e1292df](https://github.com/sgl-project/sglang/commit/5f77e1292dff79ec7ee7b7768e10182eb58b973b)
  `python/sglang/srt/managers/multi_tokenizer_mixin.py:16-30`
- `--tokenizer-worker-num > 1` runs Granian with that many HTTP workers and a
  per-worker IPC name; a single worker uses the embedded server.
  [ef01618dfb6](https://github.com/sgl-project/sglang/commit/ef01618dfb6d64d3a9f0e615e412fb530c4b32cc)
  `python/sglang/srt/entrypoints/http_server.py:2943-3000`,
  `python/sglang/srt/server_args.py:863-868`
- `--detokenizer-worker-num > 1` launches one detokenizer process per worker,
  each with a private IPC socket; a `MultiDetokenizerRouter` fans out from the
  original IPC name.
  `python/sglang/srt/entrypoints/engine.py:1080-1125`,
  `python/sglang/srt/arg_groups/fields/serving.py:54-57`
- The engine always runs the tokenizer/detokenizer as separate processes from
  the scheduler TP workers, so the frontend can be restarted or scaled without
  reloading weights.
  `python/sglang/srt/entrypoints/engine.py:1271-1390`
- Token-in is supported through `--skip-tokenizer-init` plus `input_ids` on
  `/generate`; multimodal features can travel through shared memory with the
  tokenizer workers.
  `python/sglang/srt/entrypoints/http_server.py:2322-2330`,
  `python/sglang/srt/managers/multi_tokenizer_mixin.py:30-60`
- The Rust `sgl-router` is a separate gateway tier for routing; it is not the
  in-engine tokenizer/detokenizer split. See
  [Request Routing](../routing-control-plane/request-routing.md).
  `docs/docs/advanced_features/pd_disaggregation.mdx:92-120`

## 10. Comparison

vLLM exposes an opt-in three-tier protocol (render / generate / derender) with
a token-level `GenerateRequest` and scale-out endpoints; it can run the render
tier as a separate GPU-less process. SGLang keeps the split inside one engine
process tree: N tokenizer workers, M detokenizer workers, and a scheduler,
connected by ZMQ IPC; it offers token-in via `--skip-tokenizer-init` but no
separate render/derender HTTP protocol. vLLM's split is network-oriented
(scale out), SGLang's is process-oriented (scale up on one host).

## 11. Configuration / Compatibility

- vLLM: `--enable-scale-out`, `--tokens-only`, `vllm launch render <model>
  --port ...`; render mode registers the render/derender/token routers
  automatically. `vllm/entrypoints/scale_out/factories.py:91-142`,
  `vllm/entrypoints/cli/launch.py:47-70`
- vLLM: `output_mode` must be consistent with detokenization; `tokens` mode
  requires a client that can derender.
  `vllm/entrypoints/scale_out/token_in_token_out/protocol.py:455-480`
- SGLang: `--tokenizer-worker-num` (default 1), `--detokenizer-worker-num`
  (default 1), `--skip-tokenizer-init`.
  `python/sglang/srt/arg_groups/fields/serving.py:50-60`
- SGLang: with `tokenizer_worker_num > 1` the HTTP layer runs Granian instead of
  the embedded server, and requests are fanned in over a shared IPC name.
  `python/sglang/srt/entrypoints/http_server.py:2967-2995`

## 12. Failure Modes / Diagnostics

- Engine CPU still saturated after splitting: verify the engine is not
  re-rendering or re-tokenizing; check that it receives token ids and that
  `--skip-tokenizer-init`/`output_mode` are set.
  `python/sglang/srt/arg_groups/fields/serving.py:58-60`
- Render and generate disagree on sampling params: check that render emits
  top-level transfer params and generate copies them into `extra_args`.
  `vllm/entrypoints/scale_out/render/serving.py:55-72`
- Streaming output stalls through a proxy: ensure `text/event-stream` is
  preserved. [5916cef98ee](https://github.com/vllm-project/vllm/commit/5916cef98eed2152b232ed4712ac468402be849b)

## 13. Performance Evidence

- vLLM documents the render tier as GPU-less and independently scalable; no
  measured throughput number is published. gpu: 无（CPU）; dtype/shape: 未注明;
  metric/value: 待验证; source:
  `vllm/entrypoints/cli/launch.py:47-55`（文档口径）。
- SGLang documents multi-process tokenizer as reducing Python/HTTP overhead;
  no measured number in the field help.
  `python/sglang/srt/arg_groups/fields/serving.py:50-57`
- 端到端收益：待验证（本次未运行 benchmark）。

## 14. Related Mechanisms

- alternative_to: [CPU Scheduler Critical Path](../request-frontend/cpu-scheduler-path.md)
  的进程内优化
- uses: [Chat Template and Tokenization](../request-frontend/chat-template-tokenization.md),
  [Detokenization and Postprocess](../request-frontend/postprocess-parsing.md)
- requires: [Request Routing](../routing-control-plane/request-routing.md)
- measured_by: [End-to-end Metrics](../observability/end-to-end-metrics.md)
- failure_mode: [Multimodal Preprocessing](../request-frontend/multimodal-preprocess.md)

## 15. Sources

- vLLM: `vllm/entrypoints/scale_out/`,
  `vllm/entrypoints/cli/launch.py`,
  `vllm/entrypoints/launchers/render/entry.py`.
- SGLang: `python/sglang/srt/managers/multi_tokenizer_mixin.py`,
  `python/sglang/srt/entrypoints/{http_server,engine}.py`,
  `python/sglang/srt/arg_groups/fields/serving.py`.
- Commits are inline above.
