---
id: mechanism.reliability-capacity.admission
type: mechanism
domain: reliability-capacity
family: admission
title: Admission and Backpressure
aliases: [queue limit, overload control, 503 shedding, token budget]
frameworks: [vllm, sglang]
phases: [frontend, cross-phase]
bottlenecks: [queueing, cpu]
scope: [frontend, engine, cluster]
model_patterns: [dense, moe]
priority: P1
verified_at: '2026-12-03'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: An inference scheduler's waiting queue is unbounded unless something bounds it.
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# Admission and Backpressure

## 1. Problem

An inference scheduler's waiting queue is unbounded unless something bounds
it. Under overload, arrival rate exceeds service rate, the queue grows without
limit, queueing delay dominates TTFT, clients time out and retry, and retries
add more load. The operator symptom is a queue depth that climbs monotonically,
p99 TTFT far beyond the model's compute time, GPU utilization that looks busy
while goodput falls, and a wave of client timeouts that outlives the original
traffic spike.

## 2. First Principles

Little's law relates concurrency, arrival rate, and time in system:

```
L = λ · W        =>        W = L / λ
```

If `λ > μ` (service rate), `L` grows without bound and `W` follows. Admission
control caps `L` (requests or prompt tokens) so `W` stays inside the SLO, or
rejects work early so the client/load balancer can retry elsewhere. The cost of
rejection is one failed fast request; the cost of queueing is every request in
the queue missing its deadline plus retry amplification.

A useful sizing rule for a token-backlog cap:

```
max_queued_tokens ≈ target_TTFT × aggregate_prefill_throughput
```

For a request cap, size roughly `data_parallel_size × max_num_seqs` plus the
desired queue depth, so per-rank admission binds before the global cap.

## 3. Mechanism

Bound the work admitted to the engine at the frontend, before tokenization and
scheduling allocate state. Two currencies are available: request slots
(waiting + running, or only running) and prompt tokens in prefill. On overflow,
reject immediately with a retryable status, or evict a lower-priority queued
request. The invariant is that rejection is cheap and happens before the
engine commits memory or compute; queue depth is a controlled variable, not an
emergent one.

## 4. Algorithm / Dataflow

1. Arrival at the API server or scheduler.
2. Read current in-flight count/tokens (or waiting-queue length).
3. If admitting would exceed the cap, either reject the new request with a
   retryable status or, under priority scheduling, evict the least-preferred
   queued request.
4. Otherwise admit: tokenize (if not already), allocate request state, enqueue.
5. Scheduler admission into RUNNING is separately capped by `max_num_seqs` or
   an active-sequence limit.
6. Emit rejection metrics by reason so the cap can be tuned.

Synchronization: the check and increment must be atomic across API server
processes; otherwise each process admits its own quota and the effective cap
multiplies.

## 5. Data Structures / Tensor Layout

- **In-flight counter**: number of unfinished requests (waiting + running), or running only.
- **Token backlog**: sum of prompt lengths of requests still in prefill.
- **Waiting queue**: FCFS or priority queue of admitted-but-not-running requests.
- **Priority**: per-request integer and direction; used for eviction and scheduling order.
- **Rejection reason enum**: request cap vs. token cap, for metrics.

## 6. Cost Model

- **Compute**: admission check is O(1)/O(log n); negligible.
- **Memory**: bounding the queue bounds tokenized-input and request-state memory; bounding running requests bounds KV and activation.
- **Communication**: none; rejection returns immediately.
- **When it helps**: arrival spikes, multi-tenant bursts, slow clients, and heterogeneous prompt lengths where a few long prompts would monopolize prefill.
- **When it does not**: under stable load below capacity, admission only adds a check; a cap set below the service rate causes unnecessary 503s.

## 7. When It Helps / When It Does Not

- **Request-count caps** protect against many small requests exhausting request slots and scheduler CPU.
- **Token-backlog caps** protect TTFT against a few long prompts; they are the right currency for prefill-bound overload.
- **Running-sequence caps** protect KV and decode latency without shrinking graph/runner capacity.
- **Priority eviction** helps SLO tiers but can starve low-priority traffic; pair it with quotas.
- **Retryable rejection** only helps if the client or LB actually retries elsewhere; a single-endpoint client turns 503 into an error.

## 8. vLLM Implementation

- `max_num_queued_reqs` caps unfinished requests (waiting + running) and `max_num_queued_tokens` caps total prompt tokens still in prefill; both default to `None` (unbounded). The pin documents the request cap as primarily a coarse capacity valve and the token cap as a TTFT QoS cap; they are enforced in the API server process. `vllm/config/scheduler.py:123-163`
- `AsyncLLM.check_admission` raises `QueueOverflowError` or `MaxQueuedTokensError`; both map to HTTP 503 so LBs and SDKs retry on another instance. `vllm/v1/engine/async_llm.py:339-412` `vllm/exceptions.py:166-193`
  [dafbef15a1](https://github.com/vllm-project/vllm/commit/dafbef15a1c879c64ebb99427917e4ca8d5bca1e)
- The request cap is shared across API server processes, so N frontends do not each admit the full quota. `vllm/v1/engine/async_llm.py:379-397`
  [f0fbc98c48](https://github.com/vllm-project/vllm/commit/f0fbc98c488b40a07d3b269aeba2bda3c4c3b03b)
- The token cap is documented as a TTFT QoS mechanism sized by `target_TTFT × prefill_throughput`; it deliberately overestimates backlog because chunked-prefill progress and prefix hits are only known after prefill completes. `vllm/config/scheduler.py:136-160`
- `max_num_active_seqs` caps requests admitted into RUNNING without shrinking the model runner or CUDA graph capacity; `max_num_seqs` remains the per-rank runner/admission limit. `vllm/config/scheduler.py:63-76` `vllm/v1/core/sched/scheduler.py:149`
  [f730a93d2b](https://github.com/vllm-project/vllm/commit/f730a93d2bf2cad3002578238d5a1035ee1f4177)
- Rejections are counted by reason (`max_num_queued_reqs`, `max_num_queued_tokens`) in the frontend `vllm:admission_rejections` counter. `vllm/v1/metrics/loggers.py:48` `vllm/v1/metrics/loggers.py:861-870` `vllm/v1/metrics/loggers.py:1346-1347`
  [99b44c7a42](https://github.com/vllm-project/vllm/commit/99b44c7a4282e903edc0c4703f50d3a72f4d419b)
- `policy` selects FCFS or priority scheduling; priority affects ordering, while the queue caps above decide whether a request is admitted at all. `vllm/config/scheduler.py:193-205`
- Server-wide vs. per-rank scope is explicit in the config doc: `max_num_queued_reqs` counts across all DP ranks the API server routes to, unlike `max_num_seqs`. `vllm/config/scheduler.py:123-135`

## 9. SGLang Implementation

- `max_queued_requests` caps the scheduler waiting queue and defaults to `None` (unbounded); `_abort_on_queued_limit` rejects the incoming request with a service-unavailable abort when the queue is full. `python/sglang/srt/arg_groups/fields/schedule.py:42-45` `python/sglang/srt/managers/scheduler.py:4149-4195`
  [747dd45077](https://github.com/sgl-project/sglang/commit/747dd45077c57db11455b3d9071ebc0d357f97de)
- With priority scheduling, the limit check evicts the least-preferred queued request when the incoming request has strictly higher priority; otherwise it rejects the incoming one. `python/sglang/srt/managers/scheduler.py:4168-4195`
  [14fdd52740](https://github.com/sgl-project/sglang/commit/14fdd52740fb19056ebecaf20863c0885f5ad26b)
- The abort carries `status_code=503`; the tokenizer manager maps a non-400 abort status to an `HTTPException` with that code, so the client sees service unavailable rather than a generic 200/500. `python/sglang/srt/managers/scheduler.py:4141-4149` `python/sglang/srt/managers/tokenizer_manager.py:2686-2713`
- `max_running_requests` caps running requests and is exported to the scheduler from the model worker; it is the per-worker concurrency limit separate from the queue cap. `python/sglang/srt/arg_groups/fields/schedule.py:32-40` `python/sglang/srt/managers/scheduler.py:1315-1325`
- `max_total_tokens` is a development/debugging override for the KV-pool capacity; when exhausted the scheduler preempts/retracts instead of rejecting, so memory backpressure is expressed as recomputation, not 503. `python/sglang/srt/arg_groups/fields/schedule.py:46-53` `python/sglang/srt/managers/schedule_batch.py:1401-1424` `python/sglang/srt/managers/scheduler.py:5441-5465`
- Priority scheduling supports a preemption threshold and a low-priority-first direction; `--abort-on-priority-when-disabled` rejects requests that send a priority while priority scheduling is off. `python/sglang/srt/arg_groups/fields/schedule.py:140-160`
- The queue cap is ignored in disaggregation mode, as the field doc states; PD deployments need a separate admission policy at the router. `python/sglang/srt/arg_groups/fields/schedule.py:42-45`
- No native rate limiter exists at the pin: searches for rate-limit configuration under `python/sglang/srt/` found none; rate limiting is a gateway/router responsibility. `python/sglang/srt/arg_groups/fields/schedule.py:42-45`
- Queue depth is exported as `sglang:num_queue_reqs` and running count as `sglang:num_running_reqs`, which are the signals for tuning the cap. `python/sglang/srt/observability/metrics_collector.py:384-397`

## 10. Comparison

vLLM enforces admission in the API server with two currencies: request count
and prompt-token backlog. The request cap is shared across API processes and
covers all DP ranks; the token cap targets TTFT. SGLang enforces admission in
the scheduler with one currency, waiting-queue length, plus a running-request
cap and priority eviction; it has no token-backlog admission. vLLM documents
503 for both limits; SGLang emits a 503 abort through the tokenizer manager.
Only vLLM has a running-admission cap decoupled from runner/graph sizing.
Both queue caps default to unbounded, so admission is an explicit
production setting, not a default behavior. Neither engine has a native rate
limiter.

## 11. Configuration / Compatibility

- vLLM: `--max-num-queued-reqs`, `--max-num-queued-tokens`, `--max-num-seqs`,
  `--max-num-active-seqs`, `--scheduling-policy` (`fcfs|priority`).
  `vllm/config/scheduler.py:47-160`
- SGLang: `--max-queued-requests`, `--max-running-requests`,
  `--max-total-tokens` (debug override only), `--enable-priority-scheduling`,
  `--schedule-low-priority-values-first`, `--priority-scheduling-preemption-threshold`,
  `--abort-on-priority-when-disabled`.
  `python/sglang/srt/arg_groups/fields/schedule.py:28-53`
  `python/sglang/srt/arg_groups/fields/schedule.py:140-160`
- Compatibility: vLLM's token cap is approximate under chunked prefill and
  prefix caching; SGLang's queue cap is ignored in PD disaggregation. A
  cluster-level gateway should also implement retry budgets and per-tenant
  quotas, which neither engine provides.

## 12. Failure Modes / Diagnostics

- **503 storm with idle GPU** -> cap set below service rate or token admission
  overcounting a backlog that prefix caching would have absorbed. Raise the cap
  or enable prefix caching; watch the rejection reason counter.
- **Queue depth grows despite a request cap** -> cap is per API process or per
  rank, not global. Use the shared/server-wide scope or enforce at the LB.
  [f0fbc98c48](https://github.com/vllm-project/vllm/commit/f0fbc98c488b40a07d3b269aeba2bda3c4c3b03b)
- **Long prompts starve short ones** -> request cap alone does not bound
  prefill work. Add a token-backlog cap (vLLM) or chunked-prefill limits.
  `vllm/config/scheduler.py:136-160`
- **Priority starvation** -> low-priority requests are evicted repeatedly.
  Add per-priority quotas or disable eviction for that class.
  `python/sglang/srt/managers/scheduler.py:4168-4195`
- **Retry amplification** -> clients retry the same endpoint without jitter or
  a retry budget. Treat 503 as a signal to shed, not to hammer.
- **No 503 at all under PD** -> SGLang's queue cap is ignored in disaggregation
  mode; admission must be at the router. `python/sglang/srt/arg_groups/fields/schedule.py:42-45`

## 13. Performance Evidence

No measured numbers were produced; every value is `待验证`.

| gpu | dtype | shape | metric | value | source |
|---|---|---|---|---|---|
| any | BF16 | burst λ/μ = 2 | p99 TTFT with/without cap | 待验证 | this protocol |
| any | BF16 | mixed prompt lengths | rejection rate by reason | 待验证 | admission metrics |
| any | BF16 | fixed cap sweep | goodput at SLO | 待验证 | this protocol |
| any | BF16 | PD deployment | queue depth at router | 待验证 | `/v1/loads` |

Protocol: replay a burst trace against one engine; sweep the request and token
caps; record p50/p99 TTFT, rejection rate, retries, GPU utilization, and
goodput under an explicit SLO. Submit-message numbers are `提交口径`.

## 14. Related Mechanisms

- `../scheduling/continuous-batching.md` — the service process admission protects.
- `../scheduling/preemption.md` — memory backpressure inside the engine.
- `../kv-cache-state/eviction-admission.md` — KV-level admission, a different layer.
- `../routing-control-plane/admission-control.md` — router/cluster-level admission.
- `../observability/end-to-end-metrics.md` — queue depth and rejection metrics.
- `../reliability-capacity/capacity-planning.md` — sizing the caps.

## 15. Sources

- vLLM: `vllm/config/scheduler.py`, `vllm/v1/engine/async_llm.py`,
  `vllm/exceptions.py`, `vllm/v1/metrics/loggers.py`.
- SGLang: `python/sglang/srt/managers/scheduler.py`,
  `python/sglang/srt/managers/tokenizer_manager.py`,
  `python/sglang/srt/arg_groups/fields/schedule.py`,
  `python/sglang/srt/observability/metrics_collector.py`.
- Pins: vLLM `df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3`; SGLang
  `49c9d75462ff8b7192c20f117bbd861d4dffd3ad`.
