---
id: mechanism.routing-control-plane.admission
type: mechanism
domain: routing-control-plane
family: admission-control
title: Admission Control
aliases: [overload rejection, backpressure, load shedding, queue limits, reorg admission, max-kv-usage]
frameworks: [vllm, sglang]
phases: [cross-phase, frontend]
bottlenecks: [queueing, hbm-capacity, synchronization]
scope: [frontend, replica, cluster]
model_patterns: [dense, moe, multimodal]
priority: P1
verified_at: '2026-12-03'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: An inference endpoint has a finite service rate.
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# Admission Control

## 1. Problem

An inference endpoint has a finite service rate. If arrivals exceed it, the
waiting queue grows without bound: TTFT p99 explodes, clients time out and
retry, and retries add more load. The operator sees a server that is "busy" but
not productive, with GPU utilization high and goodput falling. Admission
control decides, before a response starts, whether a request may enter a queue
at all, and which worker may receive it; the metric it protects is TTFT at the
SLO and goodput under overload.

## 2. First Principles

For arrival rate `lambda`, service rate `mu`, and queue capacity `K`, Little's
law gives `L = lambda * W`. Once `lambda > mu` the queue grows at `lambda - mu`
regardless of scheduling; rejecting early bounds `W` and preserves the requests
already admitted. The admission rule is a threshold on a pressure signal `p`
(queue depth, running sequences, KV usage, pending prefill tokens): admit iff
`p + delta <= P_max`. Choosing `P_max` trades rejection rate for tail latency;
choosing `delta` (the request's expected occupancy) makes the rule conservative
for long prompts. Retries are only safe if rejection is cheap and idempotent;
otherwise a 503 storm amplifies load.

## 3. Mechanism

Three layers, coarse to fine. The frontend enforces a global cap on unfinished
requests or pending prefill tokens and returns 503. The router removes workers
that are over their per-worker queue/in-flight/KV limits from the candidate set
and falls back to a less loaded one. The engine caps its own running batch and
waiting queue. A circuit breaker removes a failing worker for a cool-down so
retries do not hammer it. The invariant: every rejection happens before the
first response byte, and every layer fails open (unknown state admits) so a
missing metric does not black-hole traffic.

## 4. Algorithm / Dataflow

1. Frontend checks the global cap: unfinished requests `+ n` and queued prefill
   tokens against configured maxima; reject with 503 if exceeded.
2. Router snapshots per-worker load; under reorg it filters candidates whose
   in-flight count is at `--max-inflight-requests` or whose KV/running/waiting
   usage is at a reorg cap; the legacy path can also gate on
   `--worker-queue-limit`.
3. Policy selects among survivors; if none survive, the legacy path falls back
   to a min-load sample, while reorg moves to the next bucket and returns 503
   when no bucket admits.
4. Engine scheduler admits the request only if a running-batch slot and KV
   tokens are available; otherwise it waits in the queue, and the queue itself has a cap.
5. On an upstream error or timeout, the router opens the worker's circuit
   breaker after N consecutive failures; retries exclude the blamed worker.
6. Rejections increment a labeled metric so the operator can distinguish capacity pressure from a broken worker.

## 5. Data Structures / Tensor Layout

- `SharedAdmissionStats`: per-process counters, each process writing to its own
  64-byte cache-line slot; readers sum slots to get a lock-free global count.
  `vllm/v1/engine/admission_control.py:11-52`
- `AdmissionLimits`: reorg per-engine caps; each unset limit is unchecked,
  usages are shares in (0, 1], and counts must be positive.
  `sgl-router/src/policies_reorg/admission.rs:92-135`
- Legacy `Overloaded` filter: keeps a worker when `router_inflight_load() <
  max_in_flight`. `sgl-router/src/policies/scoring/admission.rs:13-30`
- `EngineReportedLoadSnapshot`: per-worker/per-rank `num_waiting_reqs`,
  running requests, KV tokens, pending prefill tokens, timestamp.
  `sgl-router/src/state/load_monitor/engine_reported_load.rs`
- `DecodeGate`: a semaphore per `(decode worker, DP rank)` bounding requests dispatched before their first token.
  `sgl-router/src/workers/decode_gate.rs:11-43`
- `CircuitBreakerConfig { threshold, cool_down_secs }`. `sgl-router/src/config/types.rs:807-821`

## 6. Cost Model

- Compute: O(1) counter checks at the frontend; O(N) filter scans at the router.
- Memory: one counter per API process; per-worker load rows O(N * dp_size).
- Communication: reorg caps ride on the engine load feed; no extra RPC.
- When it helps: bursty or adversarial arrivals, heterogeneous prompt lengths,
  and slow workers that would otherwise accumulate an unbounded queue.
- When it does not: a single-tenant batch job that prefers waiting to
  rejection, or a queue that is already bounded by client concurrency.

## 7. When It Helps / When It Does Not

- Helps when `lambda` can exceed `mu`, when long prompts would monopolize the
  batcher, and when a failing worker must be quarantined quickly.
- Does not help when clients retry aggressively without backoff: rejection
  becomes amplification. Pair admission with jittered retry and a retry budget.
- The threshold must be sized per DP rank or global consistently: a global cap
  smaller than `dp_size * max_num_seqs` binds before the engine's own limit; larger lets each rank queue.

## 8. vLLM Implementation

- `AsyncLLM.check_admission` runs before the response starts and raises
  `QueueOverflowError` or `MaxQueuedTokensError`; both are `GracefulHTTPError`
  carrying HTTP 503 so load balancers retry elsewhere.
  [dafbef15a1](https://github.com/vllm-project/vllm/commit/dafbef15a1c879c64ebb99427917e4ca8d5bca1e)
  `vllm/v1/engine/async_llm.py:339-415` `vllm/exceptions.py:150-190`
- The request cap is `--max-num-queued-reqs` (default None): in-flight requests
  across all DP ranks, with a multi-sequence request counting `n` slots. `vllm/config/scheduler.py:123-136`
- The prefill-backlog cap is `--max-num-queued-tokens` (default None): total
  prompt tokens of requests still prefilling. It overestimates because chunked
  progress and cache hits are not subtracted, which rejects earlier and preserves TTFT.
  [dafbef15a1](https://github.com/vllm-project/vllm/commit/dafbef15a1c879c64ebb99427917e4ca8d5bca1e)
  `vllm/v1/engine/async_llm.py:350-415`
- `SharedAdmissionStats` lets multiple API-server processes share the count
  without locks or false sharing; `client_count` and `client_index` select the
  slot. `vllm/v1/engine/admission_control.py:11-52`
- Rejections are counted by reason (`max_num_queued_reqs`,
  `max_num_queued_tokens`) whenever a logger manager is attached.
  
  `vllm/v1/engine/async_llm.py:418-423`
- A Rust frontend enforces the same two flags and exports admission-rejection
  counters, so the cap holds even when the Python API server is not the ingress.
  [5dda863a4b](https://github.com/vllm-project/vllm/commit/5dda863a4b7dbc131ba3ec18d6fa85a58e096abf)
  [e4ac319d20](https://github.com/vllm-project/vllm/commit/e4ac319d203f3dad675d71b0b36e35e293ec291f)
  `rust/src/llm/src/admission.rs` `rust/src/metrics/src/request.rs`
- Per-rank admission stays in the scheduler: `--max-num-seqs` bounds running
  sequences per DP rank, `--max-num-batched-tokens` bounds chunked prefill, and
  `--long-prefill-token-threshold` caps one long prefill's share. `vllm/config/scheduler.py:47-116`
- Cache-aware admission ordering is not rejection; it reorders the first
  `--cache-aware-admission-window` waiting requests by cached prefix above a KV
  usage threshold. The window defaults to 0, so this is opt-in, and it requires
  prefix caching plus the `fcfs` policy. [2a777ce26e](https://github.com/vllm-project/vllm/commit/2a777ce26e8315fa503ac5e88b595235d1c2b928)
  `vllm/config/scheduler.py:252-267` `vllm/v1/core/sched/scheduler.py:2934-2972`

## 9. SGLang Implementation

- On the recommended reorg path, admission is per-engine caps checked against
  a fresh engine load report: `--max-kv-usage` and `--max-running-usage` as
  shares of reported capacity, `--max-waiting-requests`,
  `--max-pending-prefill-tokens`, and `--max-inflight-requests` as counts. An
  unknown metric fails open, and the caps observe load without reserving.
  `sgl-router/src/policies_reorg/admission.rs:92-175` `sgl-router/src/config/cli.rs:596-606`
- `--max-inflight-requests` (alias `--max-in-flight`) is the router-local cap
  and one of the reorg admission limits; on the legacy path it is available
  only through `--filter overloaded`.
  `sgl-router/src/config/cli.rs:300-315,875-885`
- Legacy cache-aware admission adds a queue gate: a worker at or above
  `--worker-queue-limit` is rejected, while an unknown queue admits (fail
  open). `--saturation-queue-floor` keeps the prefix owner when every worker
  queues, because diverting buys no wait reduction; reorg rejects both flags at
  startup and uses `--max-waiting-requests` with affinity mode instead.
  [c1f5b4736a](https://github.com/sgl-project/sglang/commit/c1f5b4736a7219151f409bfde70287f17c18f7a3)
  
  `sgl-router/src/policies/admission.rs:185-260`
- Legacy prefill/decode capacity admission returns a primary and a backup; a
  failed primary uses the backup, and a domain with no admitted worker triggers
  a min-load capacity fallback rather than an error. Reorg uses per-engine
  admission plus the policy's power-of-two fallback.
  
  `sgl-router/src/policies/admission.rs:400-540`
- The per-worker circuit breaker is on by default: `--cb-threshold` (default 3)
  consecutive failures open it for `--cb-cool-down-secs` (default 30), and `--disable-circuit-breaker` turns it off.
  [6e8fe176be](https://github.com/sgl-project/sglang/commit/6e8fe176be9cc0dbbebee3e87a841359f4fa5daa)
  [a3abea3560](https://github.com/sgl-project/sglang/commit/a3abea35609eeeff7e165486dd614963af211161)
  `sgl-router/src/config/types.rs:807-821` `sgl-router/src/config/cli.rs:330-345`
- Retry policy is jittered exponential backoff: initial 50 ms, cap 2000 ms,
  random wait in `[d/2, d]`; a request's stale-request budget defaults to 600 s
  and yields 504 `stale_request_expired`.
  
  `sgl-router/src/config/types.rs:20-95`
- `--decode-dispatch-limit` is admission at the PD boundary: at most N requests
  per prefill DP rank reach decode before their first token; the rest wait for
  a decode DP slot. 
  `sgl-router/src/workers/decode_gate.rs:11-43`
- Engine-level queue cap: `--max-queued-requests` aborts an incoming request
  when the waiting queue is full, with `The request queue is full.`
  [747dd45077](https://github.com/sgl-project/sglang/commit/747dd45077c57db11455b3d9071ebc0d357f97de)
  `python/sglang/srt/managers/scheduler.py:4166-4198`
- Priority scheduling adds priority-based acceptance and preemption on top of
  the queue cap, so a high-priority request can displace lower-priority work.
  
  `python/sglang/srt/arg_groups/fields/schedule.py:140-165`

## 10. Comparison

vLLM puts the decisive cap in the API frontend (`check_admission`) and shares
it across processes through a lock-free counter; per-rank limits remain the
scheduler's. SGLang's router makes admission a policy input: reorg per-engine
caps plus the overloaded filter; the legacy path adds a cache-aware queue gate
that can divert or pin. SGLang also exposes a per-worker circuit breaker and
retry budget on the data plane; vLLM relies on the external proxy for that,
with the Rust frontend only enforcing the queue flags.

## 11. Configuration / Compatibility

- vLLM: `--max-num-queued-reqs`, `--max-num-queued-tokens`, `--max-num-seqs`, `--max-num-batched-tokens`,
  `--long-prefill-token-threshold`, `--cache-aware-admission-window`, `--cache-aware-admission-threshold`.
  `vllm/config/scheduler.py:47-136,252-267`
- SGLang router, reorg (recommended): `--chat-routing reorg`,
  `--max-inflight-requests`, `--max-kv-usage`, `--max-running-usage`,
  `--max-waiting-requests`, `--max-pending-prefill-tokens`,
  `--decode-dispatch-limit`, `--cb-threshold`, `--cb-cool-down-secs`,
  `--retry-max-attempts`, `--retry-initial-backoff-ms`,
  `--retry-max-backoff-ms`.
- Legacy-style controls: `--filter overloaded` (also accepted under reorg),
  `--filter prefix_cache`, `--worker-queue-limit`, `--saturation-queue-floor`
  (the last three are rejected under reorg).
  `sgl-router/src/config/cli.rs:169-180,300-345,565-606`
- SGLang engine: `--max-running-requests`, `--max-queued-requests`,
  `--max-total-tokens` (development/debugging override), `--enable-priority-scheduling`.
  `python/sglang/srt/arg_groups/fields/schedule.py:32-50,140-165`
- Compatibility: a frontend cap below `dp_size * max_num_seqs` binds first;
  above it the engine queue grows. Size the cap as `dp_size * max_num_seqs + desired_queue_depth`.
  `vllm/config/scheduler.py:123-136`

## 12. Failure Modes / Diagnostics

- 503 rate rises while GPUs idle: the cap is too small or a worker was removed
  by the breaker. Check admission-rejection counters by reason.
- Queue grows unbounded despite caps: the cap is set on a different process
  than the ingress, or the frontend is not calling `check_admission`.
- Retry amplification: clients retry without backoff; confirm 503 carries a
  retryable status and the router excludes the failed worker.
- Legacy cache-aware gate inert: no fresh engine load samples; the router logs
  a sampled warning when `--worker-queue-limit` is set but no worker publishes
  load. `sgl-router/src/policies/selection.rs:445-470`

## 13. Performance Evidence

- No measured admission-control numbers (goodput, rejection rate, TTFT under
  overload) were found in either pinned tree's tests or docs. The mechanism's
  effect is workload- and threshold-dependent: 待验证.
- Commit messages state motivations, not measured outcomes; any quoted percentage is 提交口径.

## 14. Related Mechanisms

- requires: `mechanisms/observability/end-to-end-metrics.md` (pressure signals).
- used_by: `request-routing.md`, `cache-aware-routing.md`, `pd-routing.md`.
- extends: `mechanisms/reliability-capacity/admission-backpressure.md`.
- conflicts_with: unbounded client-side queuing.
- measured_by: `mechanisms/observability/workload-dimensions.md`.

## 15. Sources

- vLLM: `vllm/v1/engine/{async_llm,admission_control}.py`, `vllm/config/scheduler.py`, `vllm/exceptions.py`,
  `vllm/v1/core/sched/scheduler.py`, `rust/src/llm/src/admission.rs`.
- SGLang: `sgl-router/src/{policies/admission.rs,policies/scoring/admission.rs,policies_reorg/admission.rs,workers/decode_gate.rs,config/types.rs,config/cli.rs}`,
  `python/sglang/srt/managers/scheduler.py`, `python/sglang/srt/arg_groups/fields/schedule.py`.
- Commits are linked inline in sections 8 and 9.
