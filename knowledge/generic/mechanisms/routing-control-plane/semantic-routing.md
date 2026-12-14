---
id: mechanism.routing-control-plane.semantic
type: mechanism
domain: routing-control-plane
family: semantic-routing
title: Semantic Routing
aliases: [intent routing, complexity routing, model cascade routing]
frameworks: [vllm, sglang]
phases: [frontend]
bottlenecks: [queueing, compute]
scope: [cluster, frontend]
model_patterns: [dense, moe, multi-stage]
priority: P2
verified_at: '2026-12-03'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: A deployment serves several models, or one model at several quality/cost tiers, behind one endpoint.
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# Semantic Routing

## 1. Problem

A deployment serves several models, or one model at several quality/cost tiers,
behind one endpoint. The operator wants a cheap model for easy requests and a
large model only for hard ones, or a domain-specific adapter only for requests
that need it. Without semantic routing every request pays the large-model cost,
or a naive model-name rule sends hard requests to a small model and quality
collapses. The symptom is a cost/quality curve that cannot be tuned per
request; the metric is cost per successful request at fixed quality.

## 2. First Principles

Let a request have a latent difficulty `d` and a router score `s(x)` computed
from the prompt (embedding similarity to labeled clusters, a classifier, or a
learned complexity proxy). Choosing model `m` with cost `c_m` and quality
`q_m(d)` gives expected utility `q_m(d) - lambda*c_m`. The optimal policy is a
threshold per model pair, not a fixed rule: route to the small model when
`q_small(d) >= q_large(d) - lambda*(c_large - c_small)`. Every semantic router
therefore needs (a) a scoring function, (b) calibrated thresholds, and (c) a
fallback when the score is uncertain. The cost of a wrong route is asymmetric:
easy-to-hard misses cost quality, hard-to-easy misses cost latency and money.

## 3. Mechanism

Score the request before generation, map the score to a model or tier, and keep
the decision auditable: log the score, the chosen model, and the outcome so
thresholds can be recalibrated. A cascade is the online variant: run the cheap
model, measure confidence (logprob, self-consistency, verifier score), and
escalate only when confidence is below a threshold. The invariant is that the
router must never be on the critical path of the KV cache or the engine's
scheduler; it is a frontend decision over a model registry.

## 4. Algorithm / Dataflow

1. Parse the request; extract text, task hints, tenant, and requested model.
2. Compute a semantic score (embedding nearest cluster, classifier probability,
   or prompt-length/complexity heuristic).
3. Map score to a model id or adapter using calibrated thresholds.
4. Resolve that id in the model registry; reject unknown ids.
5. Forward to an engine serving that model; the engine's own router picks a replica.
6. Optionally verify the answer and escalate to a stronger model on low confidence, with a bounded retry budget.

Steps 2-3 are pure frontend; step 5 crosses into the control plane described in
`request-routing.md`.

## 5. Data Structures / Tensor Layout

- A model registry: model id -> worker set, plus aliases. SGLang's router keeps
  per-model config and a `canonical_alias` mapping (`model:adapter` suffix) `sgl-router/src/config/types.rs:396-474`.
- A classifier or embedding index (external): vector dimension and distance
  metric are deployment choices, not engine structures; neither pinned repo defines one.
- A threshold table: `(score_bucket, model_id, confidence)`; no such structure exists in either repo at the pin.

## 6. Cost Model

- Compute: one embedding or classifier forward per request, O(ms) on CPU/GPU;
  negligible against prefill for long prompts, significant for short ones.
- Memory: classifier weights or an embedding index, external to the engine.
- Communication: one extra hop if the classifier is a separate service; zero if in-process.
- When it helps: heterogeneous request difficulty and a large cost gap between
  tiers; when it does not: homogeneous traffic, or a quality gap that no threshold can recover.
- Cascade adds `p_escalate * (cost_small + cost_large)` and the verifier cost.

## 7. When It Helps / When It Does Not

- Helps with a clear easy/hard split, a cheap confidence signal, and a large
  model that is several times more expensive.
- Does not help when the small model fails silently (fluent but wrong), when
  the classifier itself is the latency bottleneck, or when the tenant requires a specific model for compliance.

## 8. vLLM Implementation

- No semantic, intent, complexity, or model-cascade router exists in the vLLM
  tree at this pin. Searched: `semantic router`, `semantic routing`,
  `intent classif`, `complexity`, `cascade`, `classifier` under `vllm/` and
  `docs/`; hits were unrelated uses of "semantics" (attention, tracing) and
  pooling classifiers, not routing. `unknown`.
- The nearest primitive is model selection by name: the OpenAI frontend
  resolves the request's `model` against the served model list and rejects
  unknown names; aliases can point several names at one deployment. `vllm/entrypoints/openai/models/api_router.py`
- vLLM's pooling/classification endpoints produce scores but are terminal
  tasks, not a routing signal; nothing in the tree feeds them back into a model choice. `vllm/entrypoints/pooling/`
- A production semantic router therefore lives outside vLLM (gateway or
  application) and calls vLLM as one of several backends. That is an
  application-layer mechanism, not a vLLM capability at this pin. `vllm/entrypoints/launchers/app.py:19`

## 9. SGLang Implementation

- No semantic, intent, complexity, or cascade routing exists in `sgl-router` or
  the Python server at this pin. Searched: `semantic`, `intent`, `classifier`,
  `complexity`, `cascade`, `escalat` in `sgl-router/src` and
  `python/sglang/srt`; no routing policy matched. `unknown`.
- The router supports multiple model families behind one process, with a
  per-model policy/config; that is name-based model routing, not semantic
  routing. `ModelConfig` lists the model families and their per-model policies
  [6e8fe176be](https://github.com/sgl-project/sglang/commit/6e8fe176be9cc0dbbebee3e87a841359f4fa5daa)
  `sgl-router/src/config/types.rs:396-440`
- `canonical_alias` maps `model:adapter` to the base model plus adapter, so one
  endpoint can select a tenant adapter by name; the choice is explicit in the request, not inferred from content.
  [4387a94cf2](https://github.com/sgl-project/sglang/commit/4387a94cf218ba870474d7a2a40a632bc4975798)
  `sgl-router/src/config/types.rs:455-474`
- `ChatRoutingKind` (`legacy` | `reorg`) selects the chat routing
  implementation: the bucket-first reorg resolver (recommended) or the legacy
  policy registry (the default when the flag is omitted). It is a routing
  switch, not a semantic classifier.
  `sgl-router/src/config/types.rs:97-102`
  `sgl-router/src/server/routes/chat.rs:350-361`
- Session and sticky affinity keep a conversation on a worker; they optimize
  cache locality, not model quality. `sgl-router/src/policies/sticky.rs:1-30`
- A semantic cache (embedding-similarity response reuse) is a different mechanism and is documented under
  `mechanisms/input-reduction-adjacent/semantic-cache.md`; SGLang's engine has
  no such cache at this pin (searched `semantic cache` under `python/sglang`).

## 10. Comparison

Neither framework implements semantic routing; both expose name-based model
selection and a registry. vLLM's frontend is bound to one served model set per
process, so a semantic gateway must sit in front and choose a process. SGLang's
router is multi-model, so an external classifier could choose a model id without
adding a process, but the classifier and thresholds are still out of tree. The
honest comparison is therefore about extension points, not algorithms.

## 11. Configuration / Compatibility

- vLLM: served model names and aliases; no semantic flags. A gateway must
  implement scoring, thresholds, and escalation.
- SGLang: per-model config and `--policy` apply after the model is chosen; no
  semantic flags. `sgl-router/src/config/cli.rs`
- External components (not in either pinned repo): embedding model, vector
  index, classifier, verifier, and a threshold store. Their latency and failure
  modes become part of the end-to-end SLO.

## 12. Failure Modes / Diagnostics

- Score drift: requests shift distribution and a fixed threshold over-routes to
  the expensive tier. Log score histograms and chosen model per tenant.
- Classifier outage: without a fallback the endpoint fails; define a default
  model and a timeout budget shorter than the request SLO.
- Silent quality loss: the small model answers fluently but wrongly; a
  verifier or sampled audit is the cheapest discriminator.
- Model not found after routing: the registry and the gateway's model list
  disagree; validate at config load, not per request.

## 13. Performance Evidence

- No measured semantic-routing numbers exist in either pinned tree, because the
  mechanism is not implemented there. Any vendor or blog number for a gateway is external evidence: 待验证 in this wiki.
- The only measured artifacts nearby are SGLang LoRA latency thresholds and
  vLLM pooling benchmarks, neither of which measures routing quality.

## 14. Related Mechanisms

- uses: `request-routing.md` after a model is chosen.
- extends: `mechanisms/input-reduction-adjacent/model-cascade.md` (the online confidence variant).
- alternative_to: a single large model for all traffic.
- conflicts_with: strict per-tenant model pinning.
- measured_by: `mechanisms/observability/end-to-end-metrics.md` plus a quality metric outside the engine.

## 15. Sources

- vLLM: `vllm/entrypoints/openai/models/api_router.py`,
  `vllm/entrypoints/pooling/`, `vllm/entrypoints/launchers/app.py`.
- SGLang: `sgl-router/src/config/types.rs`, `sgl-router/src/config/cli.rs`, `sgl-router/src/policies/sticky.rs`.
- Search logs for the absence claims are described inline in sections 8 and 9;
  no commit implements semantic routing at either pin.
