---
id: mechanism.fundamentals.request-lifecycle
type: mechanism
domain: fundamentals
family: request-lifecycle
title: Inference Request Lifecycle
aliases: [request path, end-to-end request path, frontend-to-engine path]
frameworks: [vllm, sglang]
phases: [prefill, decode, frontend, postprocess]
bottlenecks: [cpu, queueing, synchronization]
scope: [frontend, engine]
model_patterns: [dense, moe, multimodal]
priority: P0
verified_at: '2026-12-02'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: An operator sees TTFT rise while GPU utilization falls, or throughput plateau long before the GPU is saturated.
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# Inference Request Lifecycle

## 1. Problem

An operator sees TTFT rise while GPU utilization falls, or throughput plateau long before the GPU is saturated. The request path — HTTP validation, chat rendering, tokenization, IPC to the engine, admission, KV allocation, forward, sampling, detokenization, parsing, streaming — has many stages, and the slow one is often outside the model. The symptom is a gap between request arrival and the first engine step, or between the last token and the client-visible chunk. This page fixes the vocabulary and the ownership boundaries that the rest of the wiki assumes.

## 2. First Principles

End-to-end latency decomposes additively along the path:

```
E2E = t_ingress + t_render + t_tokenize + t_ipc_in + t_queue
    + t_prefill + (n_out - 1) * t_decode_step
    + t_detok + t_parse + t_ipc_out + t_network
```

Two invariants dominate design:

- **Little's law**: `concurrency = arrival_rate * latency`. A frontend that adds 20 ms to every request lowers sustainable rate proportionally at fixed concurrency, even if the GPU step is unchanged.
- **Single ownership**: each state item (prompt token ids, request metadata, KV blocks, output offset) has exactly one writer at a time. Crossing a process boundary transfers ownership; a copy that is not explicitly handed over is a latent double-write or leak.

The expensive boundary is not the HTTP hop but the per-request and per-output serialization between the frontend and the engine loop. A per-token IPC message costs O(1) syscalls plus Python object work; at high concurrency it competes with scheduling for the same CPU cores.

## 3. Mechanism

A request is normalized once at ingress, rendered and tokenized once, then becomes an engine-owned object that the scheduler admits, batches, and steps. Output flows back as token ids, is detokenized incrementally, optionally parsed into reasoning/tool-call channels, and streamed in chunks.

The invariant idea is a **directed pipeline with backpressure**: the frontend may queue requests but must never block the engine loop on tokenization; the engine may produce tokens faster than the client consumes but must bound the output queue; and every terminal path (finish, abort, error, disconnect) must release KV and unregister request state exactly once.

## 4. Algorithm / Dataflow

1. **Ingress**: parse and validate the OpenAI request; reject malformed sampling parameters before any tokenizer work.
2. **Render**: apply the chat template, producing a prompt string or token ids. This is the boundary where multimodal placeholders are inserted.
3. **Tokenize**: encode prompt text; may run in a thread pool or a batching queue. Synchronization point: the request is not dispatched until ids exist.
4. **Dispatch**: serialize the tokenized request and send it to the engine process over IPC. Ownership of the request object moves to the engine.
5. **Admission**: the scheduler inserts the request into a waiting queue and checks token/KV budgets. A rejected request terminates here.
6. **Prefill**: allocate KV slots, run one or more prefill chunks, sample the first token.
7. **Decode loop**: each iteration schedules running requests, appends KV, samples one token per request, and emits an output record.
8. **Output transfer**: token ids (not strings) cross back to the frontend; detokenization is incremental and offset-based.
9. **Postprocess and stream**: reasoning/tool parsers split the text channels; the response is chunked, and the final chunk carries finish reason and usage.
10. **Terminal cleanup**: finish, abort, timeout, or disconnect removes the request from running/waiting structures and frees KV blocks.

The only hard synchronous barriers are (a) ids ready before dispatch, (b) KV allocated before the prefill forward reads/writes it, and (c) the engine's step boundary where sampled ids become the next step's inputs.

## 5. Data Structures / Tensor Layout

The request object changes shape at each boundary; naming the structure makes the ownership transfer explicit.

- vLLM frontend → engine: `EngineCoreRequest` carries token ids, sampling params, and multimodal features. `vllm/v1/engine/__init__.py:186`
- vLLM engine-side per-request state: `RequestState` in the frontend output processor, holding output token ids and stream offsets. `vllm/v1/engine/output_processor.py:185`
- vLLM scheduler output: `SchedulerOutput` maps `req_id -> num_scheduled_tokens` plus KV block ids for the step. `vllm/v1/core/sched/output.py:245-260`
- vLLM engine output: `EngineCoreOutputs` wraps per-request `EngineCoreOutput` (new token ids, finish reason, stop reason). `vllm/v1/engine/__init__.py:354`
- SGLang ingress: `GenerateReqInput` is normalized in place, then becomes `TokenizedGenerateReqInput` for the scheduler. `python/sglang/srt/managers/tokenizer_manager.py:1127`
- SGLang scheduler-side request: `Req` in `python/sglang/srt/managers/req.py:296`; the batch that carries it is `ScheduleBatch` in `python/sglang/srt/managers/schedule_batch.py:389`.
- SGLang output: `BatchTokenIDOutput` and `BatchStrOutput` are defined in `python/sglang/srt/managers/io_struct.py:1860,1970`; the detokenizer dispatches on them at `python/sglang/srt/managers/detokenizer_manager.py:154-160`.

## 6. Cost Model

- Compute: rendering and tokenization are O(prompt characters) on CPU; detokenization is O(new tokens) per chunk. Neither touches tensor cores.
- Memory: the request object is small (token id list + params), but the token-id list is O(prompt length) and is copied at each boundary if not zero-copy.
- Communication: one request message in, one output message per step (or per stream interval) out. Message count, not bytes, dominates at small batch.
- Queueing: waiting-queue delay is the dominant TTFT term under load; it is controlled by admission and batch budgets, not by faster kernels.
- When it helps: long prompts and high concurrency make tokenization and IPC visible; streaming and tool parsing make the output path visible.
- When it does not: single-request, short-prompt, non-streaming workloads are dominated by prefill/decode, and lifecycle overhead is in the noise.

## 7. When It Helps / When It Does Not

Lifecycle optimization matters when the GPU is idle between steps because the CPU has not produced the next batch, or when TTFT is dominated by time spent before the first forward. It matters less when the model step itself is long (large batch, long context) and the frontend is already pipelined. It matters most for multi-tenant OpenAI servers with bursty arrivals, streaming clients, and abort-heavy workloads.

## 8. vLLM Implementation

- HTTP chat/completion handlers enter through the OpenAI router; the router calls the serving class, which calls `AsyncLLM.add_request`. `vllm/entrypoints/openai/chat_completion/api_router.py:59`, `vllm/entrypoints/openai/chat_completion/serving.py:290`, `vllm/v1/engine/async_llm.py:424`
- `InputProcessor.process_inputs` converts a rendered prompt into an `EngineCoreRequest`; it is the frontend-side tokenization/validation stage. `vllm/v1/engine/input_processor.py:394`
- `AsyncLLM.generate` awaits the request collector and streams deltas through `output_handler`, so the API task never blocks on a full engine step. `vllm/v1/engine/async_llm.py:753-930`
- `EngineCore.step` is the engine loop: get scheduler output, execute the model, sample, and return `EngineCoreOutputs`. With a batch queue, `step_with_batch_queue` overlaps the CPU schedule of step N+1 with the GPU execution of step N. `vllm/v1/engine/core.py:710,772`
- `Scheduler.schedule` maintains separate waiting/running structures and emits a `SchedulerOutput`; admission and preemption happen here, not in the worker. `vllm/v1/core/sched/scheduler.py:735`
- `OutputProcessor.process_outputs` maps engine outputs to `RequestOutput`, applies stop-string trimming, and returns requests to abort. `vllm/v1/engine/output_processor.py:764`
- The V1 engine introduced the scheduler/worker split and per-request state. [6c5af09b](https://github.com/vllm-project/vllm/commit/6c5af09b3969721da2e3a32d612a0fdd5cb077d6)
- The async frontend (`AsyncLLM`) and its output-handler task followed. [6ace6fba](https://github.com/vllm-project/vllm/commit/6ace6fba2ca42b79a948a9b47af00487b5f73868)
- The output processor was factored out so request-state bookkeeping is independent of the engine loop. [619ae268](https://github.com/vllm-project/vllm/commit/619ae268c3dc848a9b2f04579ea78ac5655f190f)
- The scheduler interface was introduced to separate scheduling policy from engine-core plumbing. [0c6f5023](https://github.com/vllm-project/vllm/commit/0c6f5023c390075e842bb7c70bb8f5aa433c584c)
- A stopped engine core is distinguished from a dead one during shutdown so in-flight requests fail deterministically instead of hanging. [a6cf455a](https://github.com/vllm-project/vllm/commit/a6cf455ad952504e97fdbede65360c21ac0dddc7)
- The client can be in-process or multi-process; the same lifecycle runs over either transport. `vllm/v1/engine/core_client.py:112,399,637`

## 9. SGLang Implementation

- The HTTP entry `generate_request` forwards to `TokenizerManager.generate_request`, which normalizes batch arguments, applies priority, validates LoRA/DP routing, and creates per-request state. `python/sglang/srt/entrypoints/http_server.py:965`, `python/sglang/srt/managers/tokenizer_manager.py:1127`
- Tokenization happens in `_tokenize_one_request`; with the opt-in `--enable-dynamic-batch-tokenizer` (default off), single-string prompts use `AsyncDynamicbatchTokenizer`, which batches pending encode calls with a small wait window. `python/sglang/srt/managers/tokenizer_manager.py:1366`, `python/sglang/srt/managers/async_dynamic_batch_tokenizer.py:17-33`, `python/sglang/srt/arg_groups/fields/serving.py:297-300`
- `_send_one_request` hands the tokenized object to the scheduler over a ZMQ PUSH socket; the tokenizer manager owns the send future and marks dispatch only after the send completes. `python/sglang/srt/managers/tokenizer_manager.py:2373`, `python/sglang/srt/managers/tokenizer_manager.py:882-895`
- The scheduler loop is `event_loop_overlap` by default (schedule next batch while the GPU runs the previous one); `event_loop_normal` (process last batch, then schedule) is the `--disable-overlap-schedule` fallback. `python/sglang/srt/managers/scheduler.py:2279,2316`, `python/sglang/srt/arg_groups/fields/schedule.py:230-236`
- `ingest_requests` drains the IPC queue; `get_next_batch_to_run` builds the prefill/decode plan; `run_batch` launches the forward; `process_batch_result` updates request state and emits output. `python/sglang/srt/managers/scheduler.py:2424,4492,5618,6117`
- A dedicated `DetokenizerManager` decodes ids into strings and sends `BatchStrOutput` back to the tokenizer manager, so detokenization never runs on the scheduler loop. `python/sglang/srt/managers/detokenizer_manager.py:80,164`
- `_wait_one_response` streams chunks to the client and polls for disconnect while the request is queued, aborting it if the client is gone. `python/sglang/srt/managers/tokenizer_manager.py:2727-2790`
- `Req` was moved out of the scheduler module into `managers/req.py` to make the request object a shared, import-light structure. [57d58964](https://github.com/sgl-project/sglang/commit/57d58964020fb0d0eed525d459e0e8cb526c12c5)
- The scheduler can run on the forward stream when it does not run ahead of forwards, removing a host-side hand-off from the critical path. [b0d8a036](https://github.com/sgl-project/sglang/commit/b0d8a0361b76ffb9f3c79f817d2ce50913f345f3)
- `TokenizerWorker` was folded into `TokenizerManager`, shrinking the number of processes on the ingress path. [4e5057ae](https://github.com/sgl-project/sglang/commit/4e5057aef9a9b1277be2c85a328acb246300d3bc)

## 10. Comparison

By default, vLLM colocates render/tokenize and detokenize in the API frontend process and splits only the engine core; `InprocClient` and `MPClient` share one lifecycle contract (`vllm/v1/engine/core_client.py:112`), and an opt-in scale-out render/derender path exists under `vllm/entrypoints/scale_out/` (`--enable-scale-out`, `vllm/entrypoints/scale_out/factories.py:101-107`). SGLang always separates three roles — `TokenizerManager`, `Scheduler`, `DetokenizerManager` — even on one node, so a slow tokenizer cannot stall the scheduler loop but the cluster pays two extra IPC hops per request. vLLM's `OutputProcessor` owns stop-string trimming in the frontend; SGLang's `DetokenizerManager` owns stop trimming and returns already-trimmed strings (`python/sglang/srt/managers/detokenizer_manager.py:173-215`). Both stream token ids across the process boundary rather than strings, which keeps the engine independent of the tokenizer.

## 11. Configuration / Compatibility

- vLLM `SchedulerConfig.async_scheduling` enables scheduling step N+1 while step N executes; `async_scheduling_depth` controls how far ahead. `vllm/config/scheduler.py:275-282`
- vLLM `SchedulerConfig.stream_interval` sets how many steps are aggregated per streamed output. `vllm/config/scheduler.py:289`
- SGLang has `--tokenizer-worker-num` and `--detokenizer-worker-num`; the scheduler and detokenizer are separate processes by construction. `python/sglang/srt/arg_groups/fields/serving.py:50-54`
- `skip_tokenizer_init` / token-id input paths bypass text tokenization and require callers to supply ids; the engine path is otherwise identical. `python/sglang/srt/managers/tokenizer_manager.py:1403`

## 12. Failure Modes / Diagnostics

- **GPU idle while requests queue** → tokenization or IPC is the bottleneck. Check frontend CPU, tokenizer queue depth, and the gap between request arrival and first `SchedulerOutput`.
- **TTFT high, TPOT normal** → time is spent before the first forward (render/tokenize/queue/KV restore), not in decode.
- **TPOT high, TTFT normal** → per-step path: scheduler, sampling, detokenizer, or output IPC.
- **Memory grows after aborts** → terminal cleanup did not release `ReqState` or KV blocks; inspect abort/disconnect handling at `python/sglang/srt/managers/tokenizer_manager.py:1127-1200` and `vllm/v1/engine/output_processor.py:764`.
- **Duplicate or missing stream chunks** → detokenizer offset bookkeeping; compare `sent_offset` semantics in `python/sglang/srt/managers/incremental_detokenize.py:123-246`.

## 13. Performance Evidence

No end-to-end lifecycle measurement was captured at these pins; concrete numbers are 待验证. The measurable quantities are: (a) arrival-to-dispatch latency, (b) dispatch-to-first-step latency, (c) per-step engine time, and (d) detokenize-to-client latency. Measure with a fixed workload (`gpu`, `dtype`, `shape`, concurrency) and report p50/p99 separately; aggregate throughput alone hides queueing. Source for the decomposition: the request-timing fields in `python/sglang/srt/observability/req_time_stats.py:87-130` and the vLLM iteration stats in `vllm/v1/metrics/stats.py:500-590`.

## 14. Related Mechanisms

- uses: [chat-template-tokenization](../mechanisms/request-frontend/chat-template-tokenization.md)
- uses: [postprocess-parsing](../mechanisms/request-frontend/postprocess-parsing.md)
- requires: [cpu-scheduler-path](../mechanisms/request-frontend/cpu-scheduler-path.md)
- requires: [prefill-vs-decode](prefill-vs-decode.md)
- measured_by: [latency-throughput-goodput](latency-throughput-goodput.md)
- failure_mode: [memory-hierarchy](memory-hierarchy.md)

## 15. Sources

- vLLM: `vllm/v1/engine/async_llm.py`, `vllm/v1/engine/llm_engine.py`, `vllm/v1/engine/input_processor.py`, `vllm/v1/engine/output_processor.py`, `vllm/v1/engine/core.py`, `vllm/v1/core/sched/scheduler.py`, `vllm/v1/engine/core_client.py`, `vllm/v1/engine/detokenizer.py`, `vllm/entrypoints/scale_out/factories.py`.
- SGLang: `python/sglang/srt/managers/tokenizer_manager.py`, `python/sglang/srt/managers/scheduler.py`, `python/sglang/srt/managers/detokenizer_manager.py`, `python/sglang/srt/managers/schedule_batch.py`, `python/sglang/srt/entrypoints/http_server.py`.
- Commits are inline in sections 8 and 9; pins in frontmatter.
