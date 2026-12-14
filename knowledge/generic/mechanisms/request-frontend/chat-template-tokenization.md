---
id: mechanism.request-frontend.chat-template
type: mechanism
domain: request-frontend
family: chat-template
title: Chat Template and Tokenization
aliases: [chat rendering, prompt tokenization, tokenizer pool, render/encode]
frameworks: [vllm, sglang]
phases: [frontend, prefill]
bottlenecks: [cpu, queueing]
scope: [frontend, engine]
model_patterns: [dense, moe, multimodal]
priority: P1
verified_at: '2026-12-02'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: 'Operators see three failure classes from this stage: TTFT dominated by CPU before the first engine step; token counts that differ from what the model was trained on (double BOS, missing generation'
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# Chat Template and Tokenization

## 1. Problem

Operators see three failure classes from this stage: TTFT dominated by CPU before the first engine step; token counts that differ from what the model was trained on (double BOS, missing generation prompt, literal `[INST]` text instead of a control token); and prompt-cache misses caused by a template change that was not part of the cache key. The chat template and tokenizer are the only place where text becomes tokens, so an error here is both a correctness bug and a performance bug.

## 2. First Principles

Rendering is a pure function `messages, tools, kwargs -> text or token ids`. Encoding is a pure function `text -> token ids` under a tokenizer config. Both are CPU work proportional to prompt length, with a constant cost per message and per tool schema.

- Template render cost: `O(total_chars)` Jinja evaluation; tool schemas add `O(json_size)`.
- Tokenization cost: `O(bytes)` plus merge operations; HF fast tokenizers are Rust-backed but still take the GIL around Python calls.
- Token count sets prefill cost (`2*P*T`) and KV capacity (`T` slots), so an off-by-one special token is measurable at scale.
- Correctness invariant: `render(messages)` must produce exactly the control tokens the model expects, and `encode(render(...))` must not re-encode control tokens as literal text.

## 3. Mechanism

The invariant idea is to **separate render from encode** and to keep the tokenizer's special-token semantics explicit:

- Render to text when the template is Jinja over plain text; encode with `add_special_tokens=False` when the template already emitted role/BOS tokens.
- Render directly to ids when the tokenizer has control tokens without a faithful text form (e.g. Mistral `[INST]`); a text round-trip would corrupt them.
- Batch and pool tokenizer copies so concurrent requests do not serialize on one Rust tokenizer object.
- Make the template, its kwargs, and the tokenizer revision part of the prefix-cache key, so a template change cannot hit stale KV.

## 4. Algorithm / Dataflow

1. Normalize messages and tool schemas; validate roles and tool pairing.
2. Resolve the template: server default, model default, or request override (only when explicitly trusted).
3. Render to text or ids; add the generation prompt if the API asks for it.
4. Encode text if rendering produced text; choose `add_special_tokens` from the tokenizer's behavior.
5. Validate length and truncation policy; truncated prompts change the KV prefix and must invalidate echo/cache assumptions.
6. Insert multimodal placeholders at render time (see multimodal page).
7. Dispatch token ids to the engine; the engine never sees the template.

The synchronization point is "ids ready before dispatch"; rendering and encoding may run concurrently across requests but not on the scheduler loop.

## 5. Data Structures / Tensor Layout

- vLLM `ChatTemplateConfig` holds `chat_template`, content format, `trust_request_chat_template`, and default kwargs. `vllm/renderers/chat_utils/chat_template.py:15-21`
- vLLM `HfRenderer` owns the tokenizer and an async apply-chat-template wrapper; `OnlineRenderer.render_chat` is the online entry. `vllm/renderers/hf.py:1157-1180`, `vllm/renderers/online_renderer.py:176,250`
- vLLM `TokenizerPool` keeps `copies` deep-copied tokenizers in a queue and borrows one per call. `vllm/tokenizers/hf.py:41-100`
- vLLM `get_cached_tokenizer` caches expensive HF tokenizer properties on a copy. `vllm/tokenizers/hf.py:122-160`
- SGLang renders through `tokenizer.apply_chat_template` in `serving_chat`, then encodes; the probe records whether the text round-trip is lossy. `python/sglang/srt/entrypoints/openai/serving_chat.py:492-520,2192-2215`
- SGLang's Python chat-template installer replaces `tokenizer.apply_chat_template` while delegating unsupported modes to Jinja. `python/sglang/srt/parser/python_chat_template.py:170-248`
- SGLang token ids become `TokenizedGenerateReqInput`; tokenization is in `_tokenize_one_request`. `python/sglang/srt/managers/tokenizer_manager.py:1366`

## 6. Cost Model

- Compute: render `O(chars)`, encode `O(chars)`; tool schemas add JSON parse and template iteration.
- Memory: the prompt string and token list are O(prompt); both are copied across processes unless shared memory is used.
- Communication: one request message with the token list; no per-token IPC here.
- When it helps: tokenizer pooling, cached tokenizer properties, render caching, and skipping the text round-trip when ids can be produced directly.
- When it does not: short prompts make the fixed template cost visible only at very high request rates; a single-user server will not notice.

## 7. When It Helps / When It Does Not

This stage matters for high request rates with short prompts (frontend CPU becomes the bottleneck), for models with control-token tokenizers (correctness requires the ids path), and for prefix-cache-heavy workloads (the template must be in the cache key). It matters less for long prompts, where prefill dominates, and for offline batch jobs with no streaming SLO.

## 8. vLLM Implementation

- The renderer is selected from config by `renderer_from_config`, which resolves the tokenizer and loads the renderer class from a registry. `vllm/renderers/registry.py:87-96`
- `ChatTemplateConfig` defines the trust flag and validates the template string/path; the refusal itself is enforced in the online renderer's `validate_chat_template`, which returns a BadRequest when the flag is false. `vllm/renderers/chat_utils/chat_template.py:15-66`, `vllm/renderers/online_renderer.py:773-793`
- `HfRenderer` calls `safe_apply_chat_template` with the prompt's `chat_template_kwargs`; prompt-embed requests force `tokenize=True` because post-processing needs ids. `vllm/renderers/hf.py:1255-1295`
- The async apply-chat-template call runs on a render executor, so the API task does not block; a stuck worker can be replaced after a timeout. `vllm/renderers/hf.py:1171-1215`
- `TokenizerPool` makes tokenizer calls thread-safe by borrowing a deep-copied tokenizer, falling back to a fresh copy when the pool is empty. `vllm/tokenizers/hf.py:41-100`
- `get_cached_tokenizer` avoids recomputing HF tokenizer properties on every call. `vllm/tokenizers/hf.py:122-160`
- Chat rendering is a first-class, pluggable stage under `vllm/renderers/`. [c1692c85](https://github.com/vllm-project/vllm/commit/c1692c85f16272e6b6f3de5ae4157e2f3b61fd4a)
- Echoed prompt text is rebuilt when the tokenizer truncates the prompt, so the response does not claim a prompt the model never saw. [4ab76af1](https://github.com/vllm-project/vllm/commit/4ab76af1fd9a3717ecdfad53382df3e4222e5613)
- Reused prompt token ids are validated against the rendered template for media and echo requests, preventing a stale-token/template mismatch. [c6843d39](https://github.com/vllm-project/vllm/commit/c6843d397cce339ee60ee134e484ce936fb5338d)

## 9. SGLang Implementation

- `serving_chat` probes whether rendering to text and re-encoding loses control tokens, and records `_prompt_text_round_trip_is_lossy` once; this decides whether `apply_chat_template(tokenize=True)` must be used. `python/sglang/srt/entrypoints/openai/serving_chat.py:492-520`
- The chat path splits `apply_chat_template(tokenize=True)` into render + encode so it can control `add_special_tokens` for tokenizers that do or do not auto-add specials. `python/sglang/srt/entrypoints/openai/serving_chat.py:2192-2215`
- `install_python_chat_template` replaces `apply_chat_template` with a Python implementation for models that ship a Python template, while delegating request-supplied templates and Jinja-only modes to the original. `python/sglang/srt/parser/python_chat_template.py:170-248`
- `_tokenize_one_request` handles text, pre-tokenized ids, input embeds, and multimodal prompts; raw multimodal prompts may be tokenized later by the MM processor. `python/sglang/srt/managers/tokenizer_manager.py:1366-1440`
- With the opt-in `--enable-dynamic-batch-tokenizer` (default off), single-string prompts use `AsyncDynamicbatchTokenizer`, which batches pending encodes with `max_batch_size=32` and a 2 ms wait window. `python/sglang/srt/managers/async_dynamic_batch_tokenizer.py:17-33`, `python/sglang/srt/managers/tokenizer_manager.py:1295-1302`, `python/sglang/srt/arg_groups/fields/serving.py:297-300`
- The Rust processor path implements chat prompt rendering over `dynamo-renderer` with model-specific formatters (DeepSeek, GLM, Kimi, MiniMax, Qwen, Step), split into its own `render` module; the Python server uses the renderer above. [cf19ae6d](https://github.com/sgl-project/sglang/commit/cf19ae6d041eb37d6d52c24b651c8569f56e70f0)
- A transformers 5 `return_dict=False` fix keeps `apply_chat_template(tokenize=True)` returning ids instead of a `BatchEncoding`. [90396623](https://github.com/sgl-project/sglang/commit/90396623bdd943e3da8f768ff75b9da37f009526)
- GLM-5.3 Python chat templates are encoded segment by segment, avoiding a full-string re-render for each streamed segment. [fe1bd108](https://github.com/sgl-project/sglang/commit/fe1bd108372c9ba2ab959fcf99cf196433d155d5)
- The chat-template cache key preserves kwargs order, so a different kwargs order cannot hit an entry rendered in another order. [6405cf28](https://github.com/sgl-project/sglang/commit/6405cf288103304f399074ede8529af37cfdd51c)
- Request-supplied `chat_template` is rejected by default, matching vLLM's trust model. [3e7e6529](https://github.com/sgl-project/sglang/commit/3e7e6529002db8125967967e0aba394986eec27d)

## 10. Comparison

vLLM makes render a standalone object (`Renderer`/`HfRenderer`) selected by a registry, with its own executor, timeout, and tokenizer pool; SGLang keeps rendering in the OpenAI serving class and calls the HF tokenizer directly, with a Python-template installer for special models. vLLM's tokenizer pool is part of tokenizer construction; SGLang's batching tokenizer is an async queue in the tokenizer manager. Both now reject request-supplied templates by default, both need an explicit `add_special_tokens` decision, and both treat the lossy text round-trip as a correctness hazard rather than a style choice.

## 11. Configuration / Compatibility

- vLLM: `chat_template`, `chat_template_content_format`, `trust_request_chat_template`, `default_chat_template_kwargs`, `renderer_num_workers`. `vllm/renderers/chat_utils/chat_template.py:15-21`, `vllm/config/model.py:439,751-752`
- SGLang: `--chat-template`, `--trust-request-chat-template`, `--default-chat-template-kwargs`, `--hf-chat-template-name`. `python/sglang/srt/arg_groups/fields/serving.py:172-211`
- Tokenizer choice must match the model revision; a tokenizer with different special tokens produces different ids for the same text.
- Multimodal templates add placeholders that the MM processor later expands; see the multimodal page for the ordering constraint.

## 12. Failure Modes / Diagnostics

- **Output quality drops after a template change** → inspect the exact prompt ids, not the text; look for double BOS, missing generation prompt, or a literal control token.
- **Prefix cache hit rate collapses** → template/kwargs/revision not in the cache key; compare rendered token ids across requests.
- **TTFT CPU-bound at high QPS** → tokenizer pool too small or GIL-bound Python template; measure render+encode time separately.
- **Truncated prompt echoed incorrectly** → echo reconstruction must use the truncated ids, not the original text; see the vLLM echo/truncation handling above.

## 13. Performance Evidence

No measured render/tokenize latency is asserted at these pins; concrete numbers are 待验证. Measure with `gpu` (for the end-to-end effect), tokenizer type, prompt length distribution, QPS, and metric (render ms, encode ms, TTFT). A tokenizer throughput claim must state whether it is single-threaded or pooled.

## 14. Related Mechanisms

- uses: [multimodal-preprocess](multimodal-preprocess.md)
- requires: [cpu-scheduler-path](cpu-scheduler-path.md)
- feeds: [prefix-cache](../kv-cache-state/prefix-cache.md)
- measured_by: [latency-throughput-goodput](../../concepts/latency-throughput-goodput.md)
- failure_mode: [inference-request-lifecycle](../../concepts/inference-request-lifecycle.md)

## 15. Sources

- vLLM: `vllm/renderers/registry.py`, `vllm/renderers/hf.py`, `vllm/renderers/online_renderer.py`, `vllm/renderers/chat_utils/chat_template.py`, `vllm/tokenizers/hf.py`, `vllm/config/model.py`.
- SGLang: `python/sglang/srt/entrypoints/openai/serving_chat.py`, `python/sglang/srt/parser/python_chat_template.py`, `python/sglang/srt/managers/tokenizer_manager.py`, `python/sglang/srt/managers/async_dynamic_batch_tokenizer.py`, `python/sglang/srt/arg_groups/fields/serving.py`, `rust/sglang-processor/src/render/mod.rs`.
- Commits are inline in sections 8 and 9; pins in frontmatter.
