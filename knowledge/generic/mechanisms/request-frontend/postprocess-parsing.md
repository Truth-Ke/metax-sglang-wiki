---
id: mechanism.request-frontend.postprocess
type: mechanism
domain: request-frontend
family: postprocess
title: Detokenization and Postprocess
aliases: [incremental detokenization, streaming decode, reasoning parser, tool-call parser]
frameworks: [vllm, sglang]
phases: [decode, postprocess, frontend]
bottlenecks: [cpu, queueing]
scope: [frontend, engine]
model_patterns: [dense, moe, multimodal]
priority: P1
verified_at: '2026-12-02'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: Operators see garbled characters at stream boundaries, stop strings leaking into the response, reasoning content mixed into visible text, tool calls duplicated or split across chunks, and CPU cost
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# Detokenization and Postprocess

## 1. Problem

Operators see garbled characters at stream boundaries, stop strings leaking into the response, reasoning content mixed into visible text, tool calls duplicated or split across chunks, and CPU cost per token that grows with concurrency. All are postprocess bugs: the model produced correct token ids, but the path from ids to the client's chunks lost state (UTF-8 continuation bytes, a stop-string window, a parser state machine, or the finish reason).

## 2. First Principles

Incremental detokenization is a stateful function over a token stream:

```
decode(t_{n}) depends on t_{0..n}, not only on t_n
```

because byte-level BPE tokens may split a UTF-8 sequence or a whitespace run. A correct incremental decoder holds back the suffix that could still change when the next token arrives. Stop strings add a second lookback: when a stop string of length `L` is configured and excluded from output, at least `L-1` characters must be buffered so the match can be detected across chunk boundaries.

Parsers are state machines over deltas, not independent per-chunk functions:
a reasoning parser must remember whether it is inside `...`, and a tool parser must remember whether a JSON object is complete. Streaming and non-streaming must produce the same final content, or clients that switch modes see different answers.

## 3. Mechanism

The invariant idea is **offset-based incremental decoding plus a declared channel state machine**:

- Keep the full token id list and the decoded text; on each step, decode only the new ids and append, or re-decode a bounded suffix when the tokenizer requires it.
- Track a `sent_offset` (or token offset) so each streamed chunk contains only new text; never re-send text that was already emitted.
- Buffer the last `L-1` characters for stop-string matching; when a match is found, truncate the token ids and text consistently.
- Run reasoning/tool parsers over the delta stream with explicit state; derive `finish_reason` from both the engine's reason and whether tool calls were emitted.

## 4. Algorithm / Dataflow

1. Receive new token ids for a request (one or many per step).
2. Append to the request's token list; decode the new ids, holding back an incomplete suffix.
3. Append the stable text; update offsets.
4. Check stop tokens and stop strings within the lookback window; on match, truncate ids and text, set the finish reason.
5. Feed the delta to the channel parser (reasoning vs content vs tool call).
6. Emit a response chunk with the new text/delta and the current finish reason.
7. On completion, flush held-back text and emit usage.
8. On abort/error, terminate the stream exactly once and release state.

The synchronization points are the stop check (must happen before text is emitted) and the parser state update (must happen in token order).

## 5. Data Structures / Tensor Layout

- vLLM `IncrementalDetokenizer` stores the token ids, output text, and stop config; `FastIncrementalDetokenizer` decodes incrementally, while `SlowIncrementalDetokenizer` re-decodes a suffix for tokenizers that need it. `vllm/v1/engine/detokenizer.py:76-370`
- vLLM stop state: `stop_buffer_length = max(len(s) for s in stop) - 1` when stop strings are excluded from output. `vllm/v1/engine/detokenizer.py:122-136`
- vLLM `check_stop_strings` returns `(matched, truncate_to)` and is called with the new-character count computed from token offsets. `vllm/v1/engine/detokenizer.py:371`
- vLLM `ChatStreamProcessor` owns per-choice parser state, tool-call streaming, and finish-reason resolution. `vllm/entrypoints/openai/chat_completion/stream_processor.py:24-100`
- SGLang `DetokenizeHeader` / `DetokenizeState` carry the incremental decode state; `decode_inputs` and `sent_offset` produce the incremental output. `python/sglang/srt/managers/incremental_detokenize.py:71-130,195-246`
- SGLang `DetokenizerManager` owns the decode loop and `trim_matched_stop`. `python/sglang/srt/managers/detokenizer_manager.py:164,173-215`
- SGLang `ReasoningParser` selects a model-specific detector from `DetectorMap`; `FunctionCallParser` exposes non-stream, stream-segment, and stream-chunk entry points. `python/sglang/srt/parser/reasoning_parser.py:2476-2520`, `python/sglang/srt/function_call/function_call_parser.py:74,197-273`

## 6. Cost Model

- Decode: `O(new_tokens)` per step for a fast tokenizer; a slow detokenizer is `O(suffix_length)` and can be much worse at long context.
- Stop matching: `O(chars * num_stops)` on the lookback window.
- Parsing: `O(delta_chars)` per chunk; JSON tool parsing can be superlinear in the tool-call size.
- Streaming interval: batching `k` tokens per chunk reduces per-chunk overhead by ~`k` but increases time-to-first-visible-token and stop-match latency.
- When it helps: fast incremental decode, grouped batch decode, and parser state reuse.
- When it does not: very short outputs or non-streaming requests, where a single final decode is cheaper.

## 7. When It Helps / When It Does Not

Incremental postprocess matters for streaming chat at high concurrency, for reasoning models with long hidden segments, and for tool-calling agents that need valid JSON deltas. It matters less for offline batch generation, where only the final string is needed, and for very short outputs where the fixed per-request parser setup dominates.

## 8. vLLM Implementation

- `IncrementalDetokenizer.update` appends new ids, decodes incrementally, records token offsets, and then checks stop strings with `min_tokens` respected. `vllm/v1/engine/detokenizer.py:142-200`
- Stop strings are excluded from output by holding back `L-1` characters and truncating the token list after the match. `vllm/v1/engine/detokenizer.py:122-136,178-200`
- `check_stop_strings` selects the earliest-completing stop string and returns the truncation offset. `vllm/v1/engine/detokenizer.py:371`
- `ChatStreamProcessor.step` runs the reasoning/tool parser per chunk, hides logprobs/token ids when reasoning is hidden, filters parallel tool calls, and resolves the chat `finish_reason`. `vllm/entrypoints/openai/chat_completion/stream_processor.py:24-100`
- `ReasoningParser` defines start/end strings and separate non-stream and streaming extraction; `ToolParser` defines the same pair for tool calls. `vllm/reasoning/abs_reasoning_parsers.py:26-190`, `vllm/tool_parsers/abstract_tool_parser.py:43-220`
- The fast detokenizer is seeded with a prompt tail rather than the full prompt, reducing startup decode work per request. [da7acd6f](https://github.com/vllm-project/vllm/commit/da7acd6f4284e3b9b1a5a4359e2a0690e6276ec2)
- `ChatStreamProcessor` is shared between chat streaming and derender so both produce the same deltas. [5ea2c7ff](https://github.com/vllm-project/vllm/commit/5ea2c7ff1e64b36b45bf6bd502367c85633b2d8c)
- Batch `tool_choice` rules are applied to streamed tool calls, so a disallowed call is not emitted mid-stream. [f9591377](https://github.com/vllm-project/vllm/commit/f959137753c4734a6b47b7bed4d99e853e61639b)
- Stop-string selection was fixed to choose the earliest-completing match when several overlap. [1ad84fea](https://github.com/vllm-project/vllm/commit/1ad84fea866bc478942efa8550036ffa52a51283)
- Token ids/logprobs left past a stop string are trimmed under speculative decoding, preventing hidden speculative tokens from leaking. [51144dd8](https://github.com/vllm-project/vllm/commit/51144dd83ec557afa6fc6032bbf03d7f50a55b89)

## 9. SGLang Implementation

- `DetokenizerManager.event_loop` receives scheduler output, dispatches to handlers, and sends `BatchStrOutput` to the tokenizer manager. `python/sglang/srt/managers/detokenizer_manager.py:164-172`
- `trim_matched_stop` trims a matched stop string or the matched stop token; it preserves the trailing tool-call token for gpt-oss when appropriate. `python/sglang/srt/managers/detokenizer_manager.py:173-215`
- `_grouped_batch_decode` groups ids by `(skip_special_tokens, spaces_between_special_tokens)` before calling `batch_decode`, avoiding per-row tokenizer overhead at high concurrency. `python/sglang/srt/managers/detokenizer_manager.py:221-260`
- `DetokenizeState` stores `sent_offset` and the surrogate/read id lists so the incremental decoder can emit only new text. `python/sglang/srt/managers/incremental_detokenize.py:122-246`
- `ReasoningParser` maps a model type to a detector and keeps detector state across chunks; `FunctionCallParser` offers non-stream, stream-segment, and stream-end methods. `python/sglang/srt/parser/reasoning_parser.py:2476-2520`, `python/sglang/srt/function_call/function_call_parser.py:197-273`
- The serving layer owns both parser instances, constructed from `--reasoning-parser` and `--tool-call-parser`. `python/sglang/srt/entrypoints/openai/serving_chat.py:403-420`
- Each step's output ids are sent as one flat column with row offsets, reducing per-request IPC work in the detokenizer. [15ef6758](https://github.com/sgl-project/sglang/commit/15ef67584698eec9459d780ec47aaffaefc020f2)
- Step5 reasoning and tool-call parsers were added with both streaming and non-streaming behavior. [35982cb4](https://github.com/sgl-project/sglang/commit/35982cb43733445959c968842e52af383f73e7c4)
- The parser accepts `reasoning_content` and an empty join in response templates, so templates that split fields do not lose reasoning. [95d86324](https://github.com/sgl-project/sglang/commit/95d86324f7f448d0b014de1fbd2ef722bb6bf71f)

## 10. Comparison

vLLM detokenizes in the frontend `OutputProcessor` with an incremental detokenizer per request and applies stop strings there; SGLang detokenizes in a dedicated `DetokenizerManager` process and trims stop matches there, with grouped batch decode. vLLM's parser layer is a per-choice `ChatStreamProcessor` shared with derender; SGLang keeps parsers in the OpenAI serving class and feeds them deltas from the tokenizer manager. Both maintain parser state across chunks, both resolve finish reason from tool-call emission, and both must hide reasoning metadata when the client did not ask for it.

## 11. Configuration / Compatibility

- vLLM: `--enable-auto-tool-choice`, `--tool-call-parser`, `--reasoning-parser`, `--tool-strict-level`, `--stream-interval`. `vllm/entrypoints/common/cli_args.py:124-130`, `vllm/config/scheduler.py:289`
- SGLang: `--reasoning-parser`, `--tool-call-parser`, `--stream-interval`; the two parser flags are registered in `server_args.py` (their arg-group fields are `no_cli`), and the request parameter `no_stop_trim` keeps the matched stop string in the output (`python/sglang/srt/entrypoints/openai/protocol.py:1103`). `python/sglang/srt/server_args.py:395,405`, `python/sglang/srt/arg_groups/fields/serving.py:258`
- Tokenizer compatibility: a slow tokenizer or one with byte-level merges needs the slow path; fast tokenizers support incremental decode.
- Structured output/grammar constraints can interact with parsers: a parser must not reject tokens the grammar forced.

## 12. Failure Modes / Diagnostics

- **Garbled characters at chunk boundaries** → incomplete UTF-8 or whitespace was emitted; check the held-back suffix and the tokenizer's decode behavior.
- **Stop string appears in output** → lookback buffer too small or `include_stop_str_in_output` semantics misunderstood.
- **Reasoning text leaks into content** → parser state was reset per chunk or the detector map entry is wrong for the model.
- **Tool call duplicated/split** → parser emitted a partial JSON object and then re-emitted it; check stream-segment vs stream-end handling.
- **Finish reason missing tool_calls** → `tools_streamed` was not set when the parser emitted a call.

## 13. Performance Evidence

No measured detokenization or parsing latency is asserted at these pins; concrete values are 待验证. Measure with tokenizer type, output length, stream interval, concurrency, and metric (detok ms/token, parse ms/chunk, TTFT-to-first-visible-token). Report whether the measurement is server-side or client-side.

## 14. Related Mechanisms

- extends: [chat-template-tokenization](chat-template-tokenization.md)
- requires: [inference-request-lifecycle](../../concepts/inference-request-lifecycle.md)
- feeds: [structured-output](../sampling-structured-output/structured-output.md)
- measured_by: [latency-throughput-goodput](../../concepts/latency-throughput-goodput.md)
- failure_mode: [cpu-scheduler-path](cpu-scheduler-path.md)

## 15. Sources

- vLLM: `vllm/v1/engine/detokenizer.py`, `vllm/entrypoints/openai/chat_completion/stream_processor.py`, `vllm/reasoning/abs_reasoning_parsers.py`, `vllm/tool_parsers/abstract_tool_parser.py`, `vllm/entrypoints/common/cli_args.py`.
- SGLang: `python/sglang/srt/managers/detokenizer_manager.py`, `python/sglang/srt/managers/incremental_detokenize.py`, `python/sglang/srt/parser/reasoning_parser.py`, `python/sglang/srt/function_call/function_call_parser.py`, `python/sglang/srt/entrypoints/openai/serving_chat.py`.
- Commits are inline in sections 8 and 9; pins in frontmatter.
