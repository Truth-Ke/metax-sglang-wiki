---
id: mechanism.input-reduction-adjacent.input-reduction
type: mechanism
domain: input-reduction-adjacent
family: input-reduction
title: Input Reduction
aliases: [prompt compression, context pruning, token pruning, truncation, embedding truncate]
frameworks: [vllm, sglang]
phases: [frontend, prefill]
bottlenecks: [compute, hbm-capacity, cpu]
scope: [frontend, engine]
model_patterns: [dense, moe, multimodal]
priority: P2
verified_at: '2026-12-03'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: Prompt tokens set prefill compute, KV growth, and TTFT.
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# Input Reduction

## 1. Problem

Prompt tokens set prefill compute, KV growth, and TTFT. A RAG request with ten
near-duplicate documents, an agent turn with a 100K-token tool output, or a
video prompt with hundreds of frames all pay for tokens that may not affect
the answer. The symptom is a TTFT SLO breach, a prefill queue dominated by a
few long requests, or KV exhausted by prompts before the decode batch grows.
Reducing input tokens attacks all three at once, but most of the reduction
logic lives outside the engine and must be labeled as adjacent.

## 2. First Principles

For a decoder with `N` parameters and prompt length `T`:

```
prefill_FLOPs ≈ 2·N·T + attention_term(T²)
KV_bytes     ≈ T · bytes_per_token
TTFT_prefill ≈ max(FLOPs / FLOPS_peak, KV_bytes / HBM_BW, T / token_rate)
```

A reduction ratio `r = 1 − T'/T` saves roughly `r` of linear-layer work and
KV, and `2r − r²` of the attention term. It is a win only when

```
saved_prefill(T → T') > compression_cost(text) + quality_loss_cost
```

Compression can be hard (truncate/reject), structural (select chunks, drop
frames/patches, simplify a template), or model-based (summarize/rewrite). Hard
truncation is deterministic and engine-native; the rest is application or
retrieval-layer work. The engine therefore exposes budgets and hooks, not
semantic compressors.

## 3. Mechanism

Bound the token count the engine will accept, and give the caller a way to
submit an already-reduced sequence. The invariant is that the scheduler and KV
allocator see the reduced length; compression must happen before tokenization
or before prefill scheduling, not during the forward pass.

Three families of reduction: (a) drop tokens/positions (truncate, prune,
retrieve fewer chunks, fewer frames); (b) replace text with shorter text
(summarize/rewrite); (c) replace tokens with precomputed embeddings so the
caller controls the sequence length. Only (a) and (c) have direct engine
support; (b) is external.

## 4. Algorithm / Dataflow

1. Caller assembles context: retrieval set, tool outputs, media, template.
2. Caller applies reduction policy: rank/select chunks, summarize, cap frames
   or pixels, drop redundant turns.
3. Caller renders the prompt and counts tokens (tokenizer endpoint or local
   tokenizer).
4. Engine validates against `max_model_len` / `max_req_input_len`; optionally
   truncates from a configured side or rejects.
5. Engine tokenizes/schedules the surviving tokens; multimodal placeholders
   expand to their final token count before validation when the engine can do
   so.
6. KV is allocated for the surviving sequence only.

For the embedding path the caller skips steps 3-4's text tokenization and
submits `prompt_embeds`/`input_embeds`; the engine treats each embedding row
as one token position.

## 5. Data Structures / Tensor Layout

- **Token budget**: `max_model_len`, `max_req_input_len`, `max_prompt_len`, and per-request `truncate_prompt_tokens`.
- **Retrieval/chunk set**: application-level ranked documents; not an engine structure.
- **Prompt embeddings**: `[T', hidden]` tensor replacing token IDs; one row per position.
- **Multimodal placeholders**: image/video/audio tokens expanded by the processor; the expanded count is what the budget check must use.
- **Frame/patch budget**: processor kwargs such as `num_frames` and pixel limits that determine placeholder count.

## 6. Cost Model

- **Compute**: saved prefill FLOPs scale ~linearly with dropped tokens; attention scales quadratically.
- **Memory**: saved KV = dropped tokens × bytes_per_token; saved activation during prefill.
- **Communication**: none inside one engine; retrieval/compression may add network calls.
- **When it helps**: long, redundant contexts; tool-output-heavy agents; video with redundant frames; TTFT-bound workloads.
- **When it does not**: short prompts; tasks where a dropped token changes the answer; compression latency exceeds prefill savings; output length dominates.

## 7. When It Helps / When It Does Not

- **RAG** helps when retrieved chunks are redundant or low-ranked; chunk selection is usually cheaper and safer than model summarization.
- **Agentic tool output** helps via schema trimming and field selection; truncation can remove the one field the model needs.
- **Multimodal** helps via frame sampling and pixel caps, but the processor's placeholder count must be validated after expansion.
- **Long-context reasoning** often needs the full context; pruning can silently destroy accuracy.
- **Embedding input** helps when an external encoder already produces a shorter/compressed sequence; it disables prefix caching in SGLang.

## 8. vLLM Implementation

- Request-level `truncate_prompt_tokens` and `truncation_side` are accepted by chat/completions; truncation is applied after chat rendering and re-applied after multimodal placeholder expansion. `vllm/entrypoints/openai/chat_completion/protocol.py:326-333` `vllm/renderers/params.py:270-345`
  [1d7c940d74](https://github.com/vllm-project/vllm/commit/1d7c940d74f4923f7507725598bcd08f0f1dbd2d)
- The renderer re-applies truncation after placeholders expand and rejects a budget that would split a multimodal item. `vllm/renderers/base.py:1187-1232`
- A prompt longer than the model length is rejected in the input processor with a concrete `max_model_len` message and a suggestion; this is the hard backstop when the caller does not truncate. `vllm/v1/engine/input_processor.py:623-655`
- In the Completions API, echoed prompt text is rebuilt after tokenizer truncation so the response does not claim to have consumed the full prompt. `vllm/entrypoints/openai/completion/serving.py:69-85` `vllm/entrypoints/openai/completion/serving.py:469-499` [57906d3cc0](https://github.com/vllm-project/vllm/commit/57906d3cc08e8dd9c73a92958ea53fbc6c5f8576)
- `--enable-prompt-embeds` lets the caller submit `prompt_embeds`; the renderer expands a one-token sentinel into an N-token span, so the caller controls the effective input length. `vllm/config/model.py:342-347` `vllm/renderers/hf.py:184-230`
  [221cfc2fea](https://github.com/vllm-project/vllm/commit/221cfc2feaf6ad60b59882249de80eeba66446a6)
- Media preprocessing limits (frame count, pixel caps) are processor configuration; the expanded token count, not the raw media size, is what the budget check sees, and the post-expansion check is in the renderer. `vllm/renderers/base.py:1187-1232`
- No native prompt-compression, context-pruning, or token-pruning pass exists at the pin: searches for `prompt_compress`, `context_prun`, `token_prun`, and `llmlingua` under `vllm/` returned no implementation; the nearest behavior is renderer-level truncation. `vllm/renderers/base.py:1187-1232`

## 9. SGLang Implementation

- Server-wide `--allow-auto-truncate` is the text/generation truncation path: it head-truncates a text prompt to `max_req_input_len`, keeps a trailing separator token for embedding models via `truncate_input_ids(preserve_last_token_id=...)`, and refuses to cut multimodal prompts. `python/sglang/srt/managers/tokenizer_manager.py:1721-1737` `python/sglang/srt/managers/utils.py:319-339`
  [a8ccacc8b8](https://github.com/sgl-project/sglang/commit/a8ccacc8b8118ded5c993fe42e27fa3c6533e6d8)
- For embeddings, the current path is request-scoped `embedding_truncate` (`END|START|NONE`) with `embedding_max_tokens`, applied after multimodal processing; it never drops or partially slices media, preserves template special tokens via `special_tokens_mask`, refuses `START` on multimodal input, and `NONE` enforces the budget even when the server's legacy auto-truncation option is enabled. `python/sglang/srt/managers/embedding_truncation.py:14-18` `python/sglang/srt/managers/embedding_truncation.py:169-258` `python/sglang/srt/managers/io_struct.py:1437-1440` `python/sglang/srt/managers/tokenizer_manager.py:1664-1690`
- `max_req_input_len` is derived from the context/KV limit after reserving the first output token, a fixed margin, a dLLM block, and reserved tokens; the same policy is applied in the scheduler, tokenizer manager, and Rust frontend. `python/sglang/srt/managers/utils.py:342-356` `python/sglang/srt/managers/utils.py:364-383`
  [29e67c3294](https://github.com/sgl-project/sglang/commit/29e67c3294f89067a7693dc8a4a945a72eac6e01)
- Requests exceeding the limit are rejected with an error that names `--allow-auto-truncate`; a request whose `max_new_tokens` would exceed the context can also have it clamped under the same flag. `python/sglang/srt/managers/tokenizer_manager.py:1720-1770`
- `input_embeds` accepts precomputed embeddings as the prompt; each row is a token position, so the caller can submit a compressed sequence. It requires `--disable-radix-cache` and is rejected with speculative decoding. `python/sglang/srt/managers/io_struct.py:238-250` `python/sglang/srt/managers/tokenizer_manager.py:1372-1396`
  [1aea19f64b](https://github.com/sgl-project/sglang/commit/1aea19f64b06cee64368a6f0488af1fb2a39e328)
- The same embedding restriction is enforced for spec decoding because draft prefill consumes the request embeddings and needs prompt token IDs. `python/sglang/srt/managers/tokenizer_manager.py:1385-1396`
  [97c8b930b7](https://github.com/sgl-project/sglang/commit/97c8b930b7fd9ac3475449522027f0824dd61dd8)
- No native prompt-compression, context-pruning, or token-pruning pass exists at the pin: the same searches under `python/sglang/` returned no implementation; reduction is limited to truncation, rejection, and caller-supplied embeddings. `python/sglang/srt/managers/tokenizer_manager.py:1697-1765`

## 10. Comparison

vLLM applies truncation in the renderer after chat-template and multimodal
expansion, supports left/right side selection, and rebuilds echoed text in the Completions API. SGLang
validates and head-truncates before scheduling, refuses to truncate multimodal
prompts, and also clamps `max_new_tokens`; embedding requests add the
request-scoped `embedding_truncate`/`embedding_max_tokens` path, independent
of the server-wide option. Both expose an embedding input as
the escape hatch for external compression: vLLM's `prompt_embeds` is a
renderer-level multi-modal update, while SGLang's `input_embeds` is a
first-class request field with hard restrictions (no radix cache, no
speculative decoding). Neither engine implements semantic compression,
retrieval ranking, or summarization.

## 11. Configuration / Compatibility

- vLLM: `truncate_prompt_tokens` (-1 means model limit), `truncation_side`
  (`left|right`), `max_model_len`, `--enable-prompt-embeds`.
  `vllm/entrypoints/openai/chat_completion/protocol.py:326-333`
  `vllm/config/model.py:342-347`
- SGLang: `--allow-auto-truncate`, `--context-length`, derived
  `max_req_input_len`, the embedding request fields `embedding_truncate`
  (`END|START|NONE`) and `embedding_max_tokens`, `--disable-radix-cache`
  (required for `input_embeds`), and `--speculative-algorithm` (must be off
  for `input_embeds`).
  `python/sglang/srt/managers/utils.py:342-356`
  `python/sglang/srt/managers/io_struct.py:1437-1440`
  `python/sglang/srt/managers/tokenizer_manager.py:1380-1396`
- Multimodal processing limits (`num_frames`, pixel caps) are processor
  kwargs, not engine flags; they must be validated against the post-expansion
  token count.

## 12. Failure Modes / Diagnostics

- **Answer cut off by truncation** -> head truncation removed the question or
  the final instruction. Prefer explicit chunk selection over blind truncation;
  decision/scoring routes refuse truncation for this reason in SGLang.
  `python/sglang/srt/entrypoints/openai/serving_decisions.py:206-210`, `:348`
- **Echoed prompt disagrees with generated prefix** -> truncation happened
  after echo construction. vLLM rebuilds echoed text; check the served text.
  [57906d3cc0](https://github.com/vllm-project/vllm/commit/57906d3cc08e8dd9c73a92958ea53fbc6c5f8576)
- **Multimodal placeholder split** -> cutting inside an image/video span.
  Both engines reject or avoid truncating multimodal prompts.
  `python/sglang/srt/managers/utils.py:364-383`
- **Compression quality regression** -> measure task accuracy, not only token
  count; compression can remove the only relevant span.
- **Embedding request fails** -> SGLang requires radix cache disabled and no
  speculative decoding. `python/sglang/srt/managers/tokenizer_manager.py:1380-1396`
- **Embedding truncation rejected** -> `START` on multimodal input, a budget
  that would cut special/media tokens, or `NONE` with an over-budget input;
  use `END`/`START` on text and raise `max_tokens`.
  `python/sglang/srt/managers/embedding_truncation.py:169-258`

## 13. Performance Evidence

No measured numbers were produced; every value is `待验证`.

| gpu | dtype | shape | metric | value | source |
|---|---|---|---|---|---|
| any | BF16 | 32K → 8K prompt | TTFT reduction | 待验证 | this protocol |
| any | BF16 | 32K → 8K prompt | KV bytes saved | 待验证 | this protocol |
| any | BF16 | RAG task | accuracy delta | 待验证 | application eval |
| any | BF16 | video frames halved | TTFT/accuracy | 待验证 | processor config |

Protocol: fix model, batch, and output length; vary only prompt length through
a documented reduction policy; record TTFT, prefill tokens/s, KV bytes, and a
task-quality metric. Compression-model latency is part of the end-to-end cost.

## 14. Related Mechanisms

- `../input-reduction-adjacent/semantic-cache.md` — avoids the prompt entirely on a hit.
- `../input-reduction-adjacent/model-cascade.md` — sends short/easy requests to a smaller model.
- `../kv-cache-state/prefix-cache.md` — reuses the prefix that survives reduction.
- `../scheduling/chunked-prefill.md` — bounds per-step prefill work for long prompts.
- `../multimodal/multimodal-runtime.md` — processor-level frame/patch budgets.

## 15. Sources

- vLLM: `vllm/entrypoints/openai/chat_completion/protocol.py`,
  `vllm/renderers/params.py`, `vllm/renderers/base.py`,
  `vllm/v1/engine/input_processor.py`, `vllm/config/model.py`.
- SGLang: `python/sglang/srt/managers/tokenizer_manager.py`,
  `python/sglang/srt/managers/utils.py`,
  `python/sglang/srt/managers/io_struct.py`,
  `python/sglang/srt/arg_groups/fields/serving.py`.
- Pins: vLLM `df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3`; SGLang
  `49c9d75462ff8b7192c20f117bbd861d4dffd3ad`.
