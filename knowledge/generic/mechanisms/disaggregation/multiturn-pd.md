---
id: mechanism.disaggregation.multiturn
type: mechanism
domain: disaggregation
family: pd-disaggregation
title: Multi-turn P/D
aliases: [stateful P/D, bidirectional KV, conversation-aware PD]
frameworks: [vllm, sglang]
phases: [prefill, decode]
bottlenecks: [network, cache-miss, queueing]
scope: [engine, replica, cluster]
model_patterns: [dense, moe, mla]
priority: P1
verified_at: '2026-12-03'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: In a multi-turn conversation, turn `n+1` repeats turn `n`'s prompt plus the generated tokens.
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# Multi-turn P/D

## 1. Problem

In a multi-turn conversation, turn `n+1` repeats turn `n`'s prompt plus the
generated tokens. In plain P/D, the prefill pool has no KV for turn `n` (it was
sent to decode and freed), so it recomputes the whole history on every turn.
The symptom is a TTFT that grows with conversation length even though the
decode pool still holds the KV, and a KV transfer that re-sends the same
prefix. Multi-turn P/D keeps or returns KV across turns so prefill computes
only the new suffix.

## 2. First Principles

For turn `n` with history `H` and new tokens `N`:

```
Without reuse: prefill_bytes = KV(H + N),   TTFT = compute(H + N)
With reuse:    prefill_bytes = KV(N),      TTFT = compute(N) + handoff
```

The saving is the hit ratio `H/(H+N)`. Three ways to realize it:

1. **Decode retains KV** and the next turn's request is routed to the same
   decode replica (cache affinity); prefill is skipped for the cached prefix
   and only asks for the suffix, or the decode handles the turn locally.
2. **Decode returns KV to prefill** (bidirectional transfer): prefill pulls the
   previous turn's blocks over RDMA, computes only `N`, then sends back.
3. **A shared cache** (host/remote) holds the prefix, and either pool can load
   it.

The trade is cache residency vs recompute, plus a session-identity problem:
the runtime must map a conversation to the replica holding its KV.

## 3. Mechanism

A session identity (conversation id) is carried with the request. The runtime
uses it to locate the replica that owns the previous turn's KV and to decide
whether to reuse, transfer back, or recompute. Correctness requires that the
cached prefix is exactly the token prefix of the new request: same token ids in
the same order, including the generated tokens and any template text. A cache
lease or expiry bounds staleness and memory retention.

## 4. Algorithm / Dataflow

Bidirectional (vLLM NIXL style):

1. Turn `n`: P computes, D reads KV, generates, and returns its
   `kv_transfer_params` (block ids, engine id, request id) to the proxy.
2. Proxy caches those params under `conversation_id`.
3. Turn `n+1`: proxy attaches the cached params to the P request.
4. P pulls the previous blocks from D over RDMA, computes the new suffix, sends
   its KV to D, and D continues.

Decode-retains (SGLang style):

1. Decode keeps the request's KV in its radix cache after the turn ends.
2. Next turn is routed to the same decode replica (cache-aware routing).
3. Decode reports its cached prefix length to prefill; prefill computes and
   transfers only the missing suffix.

## 5. Data Structures / Tensor Layout

- vLLM `kv_transfer_params` is the carrier: `do_remote_decode`,
  `do_remote_prefill`, and connector-specific `remote_block_ids`,
  `remote_engine_id`, `remote_request_id`.
  `examples/disaggregated/disaggregated_serving/disagg_proxy_multiturn.py:1-60`,
  `:400-455`
- vLLM proxy cache: a map `conversation_id → kv_transfer_params`, with a
  defensive copy per turn.
  `examples/disaggregated/disaggregated_serving/disagg_proxy_multiturn.py:100-150`
- SGLang decode-side radix cache matches the request prefix and locks reusable
  full KV; the SWA tail is always reallocated.
  `python/sglang/srt/disaggregation/decode.py:1190-1210`
- SGLang reports `prefix_len` (device hit) and `total_prefix_len` (promised to
  prefill) so prefill can send only the missing range.
  `python/sglang/srt/disaggregation/decode.py:1840-1890`

## 6. Cost Model

- Compute: `compute(N)` instead of `compute(H+N)` on a hit.
- Memory: decode must retain `KV(H)` across turns; the cache is evictable and
  competes with active requests.
- Communication: `KV(N)` instead of `KV(H+N)`; bidirectional adds one pull of
  `KV(H)` from D to P, which is profitable only when `H` is large and the link
  is fast.
- When it helps: long conversations, repeated system prompts, agent/subagent
  branches sharing a prefix.
- When it does not: short turns, low cache residency, or a link where pulling
  `H` costs more than recomputing it.

## 7. When It Helps / When It Does Not

- Helps: chat with long history; prefix-heavy agents; branch/subagent reuse;
  workloads with stable system prompts.
- Does not help: one-shot requests; conversations whose prefix changes every
  turn (tool output injected at the front); caches evicted before reuse.
- Model dependence: MLA prefixes are cheaper to move; MoE prefill recompute is
  more expensive, raising the value of reuse; hybrid state must be retained
  with KV.

## 8. vLLM Implementation

- Bidirectional KV transfer is documented as a first-class multi-turn mode on
  NIXL pull (the `NixlConnector` default `transfer_mode`): D holds the prior
  turn's KV, P pulls it before computing only the new tokens, then D pulls the
  new blocks.
  `docs/features/nixl_connector_usage.md:187-252`,
  `docs/design/nixl_kv_push_connector.md:3-15`
- The multi-turn proxy implements the flow with a `conversation_id` key and
  caches D's `kv_transfer_params` between turns.
  [320c52b1342](https://github.com/vllm-project/vllm/commit/320c52b1342ad961091bb3333b867c0899907b06)
  `examples/disaggregated/disaggregated_serving/disagg_proxy_multiturn.py:1-60`,
  `:100-150`, `:400-455`
- The proxy falls back to no-cache behavior when `conversation_id` is absent;
  the benchmark's `--send-conversation-id` is opt-in because the field is a
  non-standard OpenAI extension.
  `examples/disaggregated/disaggregated_serving/disagg_proxy_multiturn.py:30-70`
- `kv_transfer_params["prompt_token_ids"]` is the decode-side reuse channel:
  the chat path drops the ids when `messages` carry non-text content and
  re-renders, and batch chat completions reject them because one pre-tokenized
  prompt cannot serve several conversations.
  `vllm/entrypoints/openai/chat_completion/protocol.py:1092-1107`, `:1253-1263`,
  `docs/features/disagg_prefill.md:66-94`
- Lookahead block hashes let connectors reason about the prefix a speculative
  decode will need, which matters when the next turn reuses draft KV.
  [f0787a9ab83](https://github.com/vllm-project/vllm/commit/f0787a9ab838d1df96300c517bf109ef140b4598)
  `vllm/distributed/kv_transfer/kv_connector/v1/base.py:210-217`

## 9. SGLang Implementation

- Decode-side radix cache keeps KV prefixes on the decode server to avoid
  redundant transfers; it is opt-in and incompatible with HiSparse, the fake
  backend, and most speculative algorithms.
  [5b7ce417d05](https://github.com/sgl-project/sglang/commit/5b7ce417d0556a68179f53cc3e5bccff1b9bd23c)
  `python/sglang/srt/arg_groups/fields/disagg.py:112-120`
- Decode matches and locks the reusable prefix, then sends prefill the requested
  transfer range; prefill sends only the suffix.
  `python/sglang/srt/disaggregation/decode.py:1190-1210`, `:1840-1890`
- Incremental transfer on the Mooncake path sends only the pages the decode
  prefix does not already hold.
  [9a5450ad738](https://github.com/sgl-project/sglang/commit/9a5450ad7386a12fc1ea0082dbb28ae21355ddda)
  `python/sglang/srt/disaggregation/decode.py:1837-1885`
- Decode can offload retained KV asynchronously to host/remote storage and
  restore on the next turn (`--disaggregation-decode-enable-offload-kvcache`).
  `python/sglang/srt/arg_groups/fields/disagg.py:117-119`,
  `python/sglang/srt/disaggregation/decode_kvcache_offload_manager.py:64-120`
- A checksum under a decode-side radix cache covers only the pages prefill
  sends, because the cached prefix is not re-verified.
  [ee98bb09b02](https://github.com/sgl-project/sglang/commit/ee98bb09b02877ce55bbacd304121dfb7a2692a9)
  `python/sglang/srt/arg_groups/fields/disagg.py:90-98`
- Runtime PD role switching lets an idle instance flip roles, which matters for
  session placement when the pool that owns the KV is drained.
  [1f60ddef5dc](https://github.com/sgl-project/sglang/commit/1f60ddef5dc2ae3bbfbe0c5cea45690c4b60a251)
  `python/sglang/srt/disaggregation/role_switch.py:1-40`
- Session-aware routing itself lives in the router; the engine exposes the
  prefix length and cache state it needs.
  `docs/docs/advanced_features/pd_disaggregation.mdx:92-120`

## 10. Comparison

vLLM implements multi-turn as bidirectional KV transfer driven by a proxy-side
conversation map; the engine has no session concept, only `kv_transfer_params`.
SGLang keeps KV on decode and reuses it through the decode radix cache plus
router affinity, with prefill computing only the missing suffix. vLLM's model
moves history back to prefill; SGLang's avoids moving it unless needed. Both
depend on an external component (proxy or router) to bind a conversation to the
right replica.

## 11. Configuration / Compatibility

- vLLM: NIXL connector with `kv_role="kv_producer"` on prefill and
  `kv_role="kv_consumer"` on decode (`kv_both` is deprecated for
  NixlConnector), plus `kv_connector_extra_config.bidirectional_kv_xfer=true`
  on both sides; the proxy needs a `conversation_id` field and
  `--send-conversation-id` on the benchmark.
  `docs/features/nixl_connector_usage.md:185-290`, `:436-444`,
  `examples/disaggregated/disaggregated_serving/disagg_proxy_multiturn.py:30-70`
- SGLang: `--disaggregation-decode-enable-radix-cache`,
  `--disaggregation-decode-enable-offload-kvcache`; radix cache is
  incompatible with HiSparse, `fake` backend, and speculative algorithms
  outside EAGLE/EAGLE3/DSPARK/DFLASH.
  `python/sglang/srt/arg_groups/fields/disagg.py:112-119`
- SGLang: the checksum option must be enabled on both roles; a prefill whose
  layout differs is admitted unverified with a warning.
  `python/sglang/srt/arg_groups/fields/disagg.py:90-98`

## 12. Failure Modes / Diagnostics

- Cache never hits: check that the next turn's token prefix is byte-identical;
  a changed system prompt or template invalidates the whole prefix.
- Proxy returns no reuse: `conversation_id` missing or the cache entry was
  evicted. `examples/disaggregated/disaggregated_serving/disagg_proxy_multiturn.py:30-70`
- Decode radix cache leaks memory: check eviction and lease/expiry; retained KV
  is not free.
- Wrong output after reuse: verify the checked prefix range; SGLang's checksum
  intentionally covers only transferred pages.
  `python/sglang/srt/arg_groups/fields/disagg.py:90-98`

## 13. Performance Evidence

- vLLM documents bidirectional transfer as reducing TTFT for long-prefill
  multi-turn workloads but publishes no number.
  `docs/features/nixl_connector_usage.md:187-252`（文档口径，无数字）。
- SGLang documents decode radix cache as avoiding redundant transfers, without
  a measured hit-rate or latency figure.
  `python/sglang/srt/arg_groups/fields/disagg.py:112-120`
- 端到端收益：待验证（需要多轮负载与命中率；本次未运行 benchmark）。

## 14. Related Mechanisms

- extends: [P/D Disaggregation](pd-disaggregation.md)
- uses: [KV Handoff](kv-handoff.md),
  [Prefix Cache and Radix Tree](../kv-cache-state/prefix-cache.md)
- requires: [Cache-aware Routing](../routing-control-plane/cache-aware-routing.md)
- measured_by: [Cache and State Metrics](../observability/cache-state-metrics.md)
- failure_mode: [P/D Disaggregation](pd-disaggregation.md)

## 15. Sources

- vLLM: `examples/disaggregated/disaggregated_serving/disagg_proxy_multiturn.py`,
  `docs/features/nixl_connector_usage.md`,
  `vllm/entrypoints/openai/chat_completion/protocol.py`.
- SGLang: `python/sglang/srt/disaggregation/decode.py`,
  `python/sglang/srt/arg_groups/fields/disagg.py`,
  `python/sglang/srt/disaggregation/decode_kvcache_offload_manager.py`,
  `docs/docs/advanced_features/pd_disaggregation.mdx`.
- Commits are inline above.
