---
id: mechanism.input-reduction-adjacent.model-cascade
type: mechanism
domain: input-reduction-adjacent
family: model-cascade
title: Model Cascade
aliases: [model routing, escalation, small-model-first, confidence routing]
frameworks: [vllm, sglang]
phases: [frontend, cross-phase]
bottlenecks: [compute, queueing]
scope: [frontend, replica, cluster]
model_patterns: [dense, moe]
priority: P2
verified_at: '2026-12-03'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: inferred
description: 'One model size cannot serve a mixed-difficulty workload efficiently: a small model is cheap but fails hard requests, while a large model meets quality but pays full cost on easy traffic.'
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# Model Cascade

## 1. Problem

One model size cannot serve a mixed-difficulty workload efficiently: a small
model is cheap but fails hard requests, while a large model meets quality but
pays full cost on easy traffic. The symptom is either a cost per request far
above what the quality target requires, or a tail of failed/retried requests
when a single small model is used. A cascade routes each request to the
cheapest tier likely to succeed and escalates only when a confidence signal
says the cheap answer is inadequate.

This is an **adjacent** mechanism: at the review pins neither engine routes a
request across models. The engines expose the confidence and scoring
primitives a cascade needs.

## 2. First Principles

For a two-tier cascade with small-model cost `C_s`, large-model cost `C_l`,
escalation probability `p`, and check cost `C_chk`:

```
E[cost]  = C_s + C_chk + p·C_l
E[quality] = (1−p)·Q_s + p·Q_l − routing_error_penalty
```

The cascade wins when the quality target `Q*` is met at a lower expected cost
than always-large, i.e. when

```
p* < (C_l − C_target) / (C_l − C_s + C_chk)
```

Latency is additive on escalated requests: `T_s + T_chk + T_l`, so escalation
must be rare and the small tier must be much faster. The hard part is the
escalation signal: logprob/entropy, a verifier or scorer, schema validation, or
self-consistency. If the signal does not correlate with correctness, the
cascade is cost arbitrage that silently trades quality.

## 3. Mechanism

Send every request to a cheap tier, compute a signal that estimates whether the
answer is adequate, and re-run on a stronger tier only when the signal fails a
threshold. The invariant is that the escalation decision is made from
information the cheap tier can produce, and escalation is side-effect free
(the same prompt, no duplicated tool calls or writes).

A cascade is not the same as semantic routing: routing picks a model by
predicted difficulty before generation; a cascade generates first and decides
after. They compose (route easy traffic away entirely, cascade the remainder).

## 4. Algorithm / Dataflow

1. Build a routing/eligibility policy: task type, max output length, tenant
   tier, and a complexity classifier if available.
2. Call tier 0 (small model) with deterministic settings where possible.
3. Compute confidence features: token logprobs/entropy, prompt logprobs for
   constrained answers, schema/grammar validation, a scorer/reranker score, or
   agreement across samples.
4. Accept if the score passes the calibrated threshold; otherwise escalate.
5. Escalate by calling tier 1 with the same context (optionally including the
   tier-0 answer as a draft); return the tier-1 result.
6. Log the decision, score, and outcome for threshold recalibration.

The escalation call is serial after tier 0; KV from tier 0 is not reusable by
a different model, so escalation pays a second prefill.

## 5. Data Structures / Tensor Layout

- **Routing policy**: thresholds over confidence features, task classes, and tenant tiers.
- **Confidence features**: per-token logprobs, sequence logprob, entropy, scorer output, schema-validation result.
- **Model registry**: tier -> endpoint/model revision, cost and latency metadata.
- **Decision record**: request id, tier chosen, score, threshold, escalated flag, final quality label.
- **Candidate scoring input**: prompt plus candidate answers/documents for a verifier tier.

## 6. Cost Model

- **Compute**: tier-0 generation plus check; escalated requests add tier-1 generation and a second prefill.
- **Memory**: each tier is a separate engine/replica with its own weights and KV pool.
- **Communication**: one extra gateway hop; no engine-internal cross-model transfer.
- **When it helps**: a large fraction of traffic is easy, the small model is much cheaper/faster, and the confidence signal is well calibrated.
- **When it does not**: most traffic is hard, escalation is common, or the check costs as much as the large model.

## 7. When It Helps / When It Does Not

- **Classification/extraction/FAQ** usually has a strong verifier (schema or exact match) and cascades well.
- **Open-ended generation** lacks a cheap correctness signal; logprob thresholds are poorly calibrated.
- **Latency-critical** traffic cannot pay the additive small-model latency on escalated requests.
- **Multi-tenant SLOs** can use different thresholds per tier; the policy becomes a product decision, not an engine flag.
- **Agentic tools** must not escalate after side effects have already run; escalate before tool execution or make tools idempotent.

## 8. vLLM Implementation

- No model cascade or cross-model router exists at the pin: searches for `model_cascade`, `ModelCascade`, and `cascade` under `vllm/` hit only unrelated names (for example KV-offload tiering). One engine serves one model. `vllm/config/model.py:166`
- The Decisions API answers choice/score/yes-no questions by candidate scoring without generation, and `/v1/systemone` serves structured decision reads; both are non-generative verifier surfaces for supported architectures. `vllm/entrypoints/openai/decisions/api_router.py:25` `vllm/entrypoints/generate/structured_decisions/api_router.py:34`
- `SamplingParams.logprobs` returns per-token logprobs, and `prompt_logprobs` scores prompt tokens; these are the raw confidence features a cascade can threshold. `vllm/sampling_params.py:342-373`
  [9d9072a069](https://github.com/vllm-project/vllm/commit/9d9072a069202e7892a40ef94e9085019e73f370)
- The rerank API scores prompt/document pairs, so a cross-encoder verifier tier can be served by a separate vLLM engine. `vllm/entrypoints/pooling/scoring/api_router.py:37-86` `vllm/entrypoints/pooling/scoring/protocol.py:179`
  [0034b09ceb](https://github.com/vllm-project/vllm/commit/0034b09ceb7f578f2d097c7fb8c7042d17367c35)
- `/score` exposes the same scoring primitive without a rerank response shape. `vllm/entrypoints/pooling/scoring/api_router.py:37-46`
- Pooling tasks (`embed`, `classify`, `token_classify`) can serve a complexity/quality classifier in the same process; the task field selects the head. `vllm/pooling_params.py:114-190`
  [43eaefba5a](https://github.com/vllm-project/vllm/commit/43eaefba5a5dbccb71d2404e4bf28e21bb74fce6)
- The engine exposes no API for "call model B if model A is unsure"; the decision, threshold, model registry, and retry policy live in the gateway, and one engine serves one model. `vllm/config/model.py:166`

## 9. SGLang Implementation

- No model cascade or cross-model router exists at the pin: searches for `model_cascade`, `ModelCascade`, and `cascade` under `python/sglang/` hit only unrelated names (multimodal `Cascade` checkpoints and cache/attention comments). One engine serves one model. `python/sglang/srt/entrypoints/openai/serving_decisions.py:72-100`
- `/v1/decisions` answers choice/score/yes-no questions by candidate scoring without generation, which is a natural verifier tier for a cascade; it needs no special checkpoint and any generation model with a Jinja chat template can answer, but it refuses decision checkpoints. `python/sglang/srt/entrypoints/openai/serving_decisions.py:72-100` `python/sglang/srt/entrypoints/openai/serving_decisions.py:141` `docs/docs/supported-models/decision_models.mdx:6-9`
  [16d1c93b3d](https://github.com/sgl-project/sglang/commit/16d1c93b3d28227a40f0b4c5559f12dedbb64b26)
- `/v1/systemone` serves decision/pointer-head checkpoints, giving a dedicated classification tier rather than a generative one. `python/sglang/srt/entrypoints/http_server.py:2245-2260`
  [482b062d28](https://github.com/sgl-project/sglang/commit/482b062d282b2ef4e449bd108df5228d81da2112)
- Kev/Clef-style decision checkpoints are validated and served only through `/v1/systemone`, so the cascade can treat them as a non-generative tier. `python/sglang/srt/entrypoints/http_server.py:2588-2595`
  [ce66b3ab59](https://github.com/sgl-project/sglang/commit/ce66b3ab5935feea3a92935700669a9b8baba131)
- `return_logprob` exposes per-token confidence for a generative tier; these are the features a threshold policy consumes. `python/sglang/srt/managers/io_struct.py:292-298`
  [9a16fea012](https://github.com/sgl-project/sglang/commit/9a16fea0123ca731e74f919e494facfc5c30c30d)
- `top_logprobs_num` selects how many alternative token logprobs the response carries, giving a threshold policy a local distribution instead of one score. `python/sglang/srt/managers/io_struct.py:292-298`
  [3842eba5fa](https://github.com/sgl-project/sglang/commit/3842eba5fa305edfc2c66f82e8389d72784d5911)
- The engine does not route between a small and a large model; the gateway must hold the model registry and escalation policy. `python/sglang/srt/arg_groups/fields/model.py:50`

## 10. Comparison

Both engines expose non-generative decision surfaces (`/v1/decisions`,
`/v1/systemone`) plus generative logprobs; vLLM adds pooling/classification,
rerank, and `/score`, and SGLang adds `/v1/score`, `/v1/rerank`,
`/v1/classify`, and `/v1/embeddings`
(`python/sglang/srt/entrypoints/http_server.py:1918,1959,2114,2166`).
SGLang's `/v1/decisions` needs no special checkpoint and refuses decision
checkpoints, while `/v1/systemone` is the checkpoint-selected decision route;
vLLM's `/v1/systemone` reads are selected by the served architecture's read
strategy. Neither engine has a cascade policy, a model registry, or cross-model
KV transfer; both require one engine per tier and an external gateway.

## 11. Configuration / Compatibility

- No engine flag enables a cascade in either repo at the pins. The adjacent
  configuration is the confidence surface: vLLM `logprobs`, `prompt_logprobs`,
  pooling task selection, and architecture-selected decision routes with no
  opt-in flag; SGLang `return_logprob`, `top_logprobs_num`, the no-special-
  checkpoint `/v1/decisions` route, and the checkpoint-selected
  `/v1/systemone` route.
  `vllm/sampling_params.py:342-373` `vllm/entrypoints/openai/decisions/state.py:19-54` `python/sglang/srt/managers/io_struct.py:292-298` `python/sglang/srt/entrypoints/http_server.py:2588-2595`
- External requirements: a model registry with revision pins, per-tier
  endpoints, a calibrated threshold, a decision log, and an idempotency policy
  for escalation.
- Correctness constraints: tier-0 and tier-1 must see the same system prompt
  and tool state; an escalated request must not repeat side effects.

## 12. Failure Modes / Diagnostics

- **Confidence miscalibration** -> threshold passes wrong answers or escalates
  everything. Calibrate on a labeled set; report reliability curves per task.
- **Escalation thrash** -> `p` near 1 and cost worse than always-large. Route
  by task class first or disable the cascade for that class.
- **Duplicated side effects** -> tier 0 executed a tool/write before
  escalation. Escalate before side effects or make them idempotent.
- **Additive latency** -> escalated requests pay two prefills and two
  generations. Track the escalated-request latency distribution separately.
- **Model version skew** -> tier 0 and tier 1 pinned to different revisions of
  the same prompt template. Version the whole cascade, not each tier.
- **Cache pollution** -> tier-0 prefixes cached in a pool later used by tier 1
  (or vice versa). Keep per-tier caches separate; cross-model KV is not
  reusable because KV layout is bound to the model's layer/head geometry
  (`../kv-cache-state/kv-layout-addressing.md`).

## 13. Performance Evidence

No measured numbers were produced; every value is `待验证`.

| gpu | dtype | shape | metric | value | source |
|---|---|---|---|---|---|
| small+large | BF16 | mixed-difficulty set | cost/request at fixed quality | 待验证 | this protocol |
| small+large | BF16 | mixed-difficulty set | escalation rate | 待验证 | decision log |
| small+large | BF16 | escalated requests | p99 latency | 待验证 | this protocol |
| small+large | BF16 | labeled set | quality vs. always-large | 待验证 | application eval |

Protocol: fix both models and the prompt template; sweep the threshold; record
quality, escalation rate, cost per request, and p50/p99 latency. Report the
confidence signal and calibration method with every number.

## 14. Related Mechanisms

- `../input-reduction-adjacent/input-reduction.md` — shrinks the prompt for both tiers.
- `../input-reduction-adjacent/semantic-cache.md` — avoids both tiers on a cache hit.
- `../routing-control-plane/semantic-routing.md` — predicts difficulty before generation.
- `../routing-control-plane/request-routing.md` — replica selection and load balancing.
- `../speculative-decoding/draft-methods.md` — a different small-model-first pattern inside one request.

## 15. Sources

- vLLM: `vllm/sampling_params.py`, `vllm/pooling_params.py`,
  `vllm/entrypoints/pooling/scoring/`.
- SGLang: `python/sglang/srt/entrypoints/openai/serving_decisions.py`,
  `python/sglang/srt/entrypoints/http_server.py`,
  `python/sglang/srt/managers/io_struct.py`.
- Pins: vLLM `df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3`; SGLang
  `49c9d75462ff8b7192c20f117bbd861d4dffd3ad`.
