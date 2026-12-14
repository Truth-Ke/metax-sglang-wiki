---
id: mechanism.reliability-capacity.failure
type: mechanism
domain: reliability-capacity
family: failure-recovery
title: Failure and Recovery
aliases: [fault tolerance, watchdog, elastic EP, health, drain]
frameworks: [vllm, sglang]
phases: [cross-phase]
bottlenecks: [synchronization, queueing]
scope: [rank-group, engine, replica]
model_patterns: [dense, moe]
priority: P1
verified_at: '2026-12-03'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: 'A distributed inference engine fails in ways a single process does not: one rank hits an NCCL timeout, a GPU faults, a scheduler process dies, a KV transfer never completes, or the engine hangs with'
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# Failure and Recovery

## 1. Problem

A distributed inference engine fails in ways a single process does not: one
rank hits an NCCL timeout, a GPU faults, a scheduler process dies, a KV
transfer never completes, or the engine hangs with no progress while the port
stays open. Without recovery, the whole replica stops serving, in-flight
requests are lost, and the load balancer keeps routing to a dead endpoint. The
symptom is `/health` flapping, a hung server with falling GPU utilization,
client timeouts that outlive the fault, or an error-rate spike after one rank
disappears.

## 2. First Principles

Availability is `MTBF / (MTBF + MTTR)`, so recovery time matters as much as
failure rate. Failures live at different domains:

| Domain | Detection | Recovery |
|---|---|---|
| request | client disconnect, abort, timeout | cancel, free KV |
| rank/process | watchdog, process exit, collective timeout | restart or scale down |
| engine | liveness probe, health_generate | restart, reload, failover |
| replica | LB health check | route elsewhere, replace |
| node | orchestrator | reschedule |

Detection must distinguish **dead** (process gone, unrecoverable) from
**unhealthy/stuck** (alive but not making progress). Recovery has three
possible actions: retry the request, recompute it from its prompt, or abort it.
Recompute is only safe if the request is side-effect free and its KV can be
discarded; abort is the default when idempotency is unknown.

A fault also contaminates state: KV blocks written by the failed step may be
partial, and outputs already emitted may be stale. Recovery must fence that
state before resuming.

## 3. Mechanism

Detect faults with per-process liveness and progress watchdogs, transition the
engine to an explicit unhealthy/dead state, stop admitting new work, discard
contaminated KV and stale outputs, then either restore the failed rank into the
topology or shrink the topology and continue. Unfinished requests are handled
by one declared policy: recompute from the prompt, or fail/abort. Planned
shutdown uses the same state machine in reverse: mark not-ready, drain, then
exit.

## 4. Algorithm / Dataflow

1. Each rank/process feeds a watchdog; health endpoints probe liveness and a
   real forward or generation step.
2. On a fault, capture status and fault info; stop admitting new requests.
3. Fence state: evict KV blocks that the failed step may have written, drop
   stale outputs, and abort or preempt running requests per policy.
4. Decide recovery: `retry` the same topology after the fault clears, or
   `scale_down` the failed ranks/data-parallel engines.
5. Restore/rejoin: rebuild process groups, reload weights if needed, warm up,
   and run a health probe.
6. Resume admission; report the new topology so the router stops sending to
   retired ranks.
7. For planned shutdown: mark not-ready, drain in-flight requests until a
   deadline, then exit.

Synchronization: recovery is a cross-rank collective; every surviving rank
must participate in the same round, and an orchestrator must dispatch the same
instruction to all of them.

## 5. Data Structures / Tensor Layout

- **Engine status**: `HEALTHY`, `DIAGNOSING`, `UNHEALTHY`, `DEAD` (vLLM) or process liveness/drain flags (SGLang).
- **Fault info/mask**: exception type and the set of suspected/removed ranks.
- **Dead-rank set**: cumulative ranks excluded from all-to-all and collectives.
- **Request status**: running/waiting/preempted/aborted, plus in-flight and stale output token counters.
- **Checkpoint state**: running/preparing/prepared/restoring/failed for process checkpoints.
- **Drain flag**: graceful-exit state that makes health return 503 while requests finish.

## 6. Cost Model

- **Compute**: recompute repeats prefill (and any decode already done) for unfinished requests; abort wastes the same work but returns an error.
- **Memory**: fencing partial KV may release blocks early; a rejoin may need a full weight reload.
- **Communication**: recovery rounds add collectives; scale-down changes all-to-all width.
- **When it helps**: long-running services with rare but expensive faults, DP/EP deployments where losing one rank should not lose the replica, and planned rollouts.
- **When it does not**: single-rank engines where a process death is a full restart anyway, or workloads where aborting in-flight requests is cheaper than recomputing them.

## 7. When It Helps / When It Does Not

- **Dead process** -> restart/failover; in-process recovery is impossible.
- **Hung collective or stuck scheduler** -> watchdog dump + kill/restart; waiting longer usually does not help.
- **Transient GPU/NCCL error with surviving ranks** -> scale-down/rejoin can preserve the replica.
- **PD KV transfer failure** -> the request must abort or be recomputed; partial KV must never be read as complete.
- **Planned deploy** -> drain is strictly better than dropping connections, but it needs a health signal that flips before the drain deadline.

## 8. vLLM Implementation

- Fault tolerance is opt-in via `--enable-fault-tolerance`; `FaultToleranceConfig` sets a 120 s recovery timeout and a request policy of `fail` (default) or `recompute`. It also requires `--enable-expert-parallel` and an FT-capable all2all backend; scale-down additionally needs EPLB with enough redundant experts and a checkpoint the survivors can reload. `vllm/config/fault_tolerance.py:16-31` `vllm/config/parallel.py:634-641` `docs/serving/expert_parallel_deployment.md:484-492`
  [0b0bd2b5f6](https://github.com/vllm-project/vllm/commit/0b0bd2b5f6a7f15ef59621efe6e535b54c6348f9)
- Under `recompute`, `EngineCoreSentinel.on_fault` preempts running requests back to the waiting queue and clears in-flight/stale counters; under `fail`, it aborts all unfinished requests immediately. `vllm/v1/fault_tolerance/engine_core_sentinel.py:142-185`
  [0ef2a95cc8](https://github.com/vllm-project/vllm/commit/0ef2a95cc861adfae9a92ba104bdfd40ede8cbaa)
- The sentinel evicts KV blocks that the failed step may have partially written before any recovery, so recomputation never reads contaminated KV. `vllm/v1/fault_tolerance/engine_core_sentinel.py:231-255`

- The engine transitions `DIAGNOSING -> UNHEALTHY` (or `DEAD` when the executor is gone) and pushes status to the client; commands are rejected until it is unhealthy. `vllm/v1/fault_tolerance/engine_core_sentinel.py:150-200`
- `retry` and `scale_down` are the only allowed instructions; `scale_down` removes a validated set of DP ranks and replays masks for the cumulative dead set. `vllm/v1/fault_tolerance/utils.py:10` `vllm/v1/fault_tolerance/engine_core_sentinel.py:295-340`
  [913fccd118](https://github.com/vllm-project/vllm/commit/913fccd11847f5b4d4769e3a69c8925f955bc29e)
- The control plane is `POST /v1/fault_tolerance/apply` (202 + poll) and `GET /v1/fault_tolerance/status`; recovery runs in the background so the orchestrator can dispatch to every engine without blocking. `vllm/entrypoints/serve/fault_tolerance/api_router.py:41-105`
- Fault tolerance requires a single API server process because one AsyncMPClient must manage all engines. `vllm/config/parallel.py:698-703`
- Elastic EP adds `POST /scale_elastic_ep` with a drain timeout; external-LB mode (`data_parallel_external_lb`) lets the orchestrator shrink the topology. `vllm/entrypoints/serve/elastic_ep/api_router.py:28-100` `vllm/config/parallel.py:287` `vllm/config/parallel.py:394-396`

- `/health` returns 503 on `EngineDeadError`; `/health_generate` checks that every EngineCore can run the model — a busy core reports busy, an idle one runs a forward probe — and reports `engine_dead`, `probe_timeout`, `probe_failed`, or `sleeping`. Use `/health` for liveness and `/health_generate` for readiness so a sleeping or slow server is removed from rotation instead of restarted. `vllm/entrypoints/serve/instrumentator/health.py:23-70` `vllm/v1/engine/core.py:1832-1842` `docs/serving/online_serving/README.md:100-117`
  [a9b678aab0](https://github.com/vllm-project/vllm/commit/a9b678aab0a5dd85d867eb07675c0dc092b8abec)
- Engine liveness is monitored by a process monitor thread that marks the engine dead and fails subsequent operations with `EngineDeadError`. `vllm/v1/engine/core_client.py:819-888` `vllm/v1/engine/exceptions.py:14-30`
- The stack-dump watchdog detects a stuck main thread and writes thread stacks; it is diagnostic, not a killer. `vllm/config/watchdog_config.py:13-30` `vllm/utils/watch_dog.py:168-190`

- Process checkpoints expose `/checkpoint/prepare`, `/checkpoint/restore`, and `/checkpoint/status`, with 503 until prepared and 500 after failure, for orchestrator-driven capture/restore. `vllm/entrypoints/serve/checkpoint/api_router.py:39-102`

- Request abort is explicit (`abort_requests`) and runs through the scheduler so KV and connector state are released. `vllm/v1/engine/core.py:602-612`
- No general per-request engine-side iteration timeout exists at the pin: searches in `vllm/envs.py` and `vllm/v1/engine/` found none; the only request abort timer is the Mooncake connector's `VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT` (480 s default), so timeouts remain a client/LB responsibility. `vllm/envs.py:288` `vllm/v1/engine/core.py:607-612`

## 9. SGLang Implementation

- A soft watchdog on the tokenizer manager detects a stuck main loop, dumps stack traces, and does not kill the process. `python/sglang/srt/managers/tokenizer_manager.py:1076-1085` `python/sglang/srt/utils/watchdog.py:30-120`
  [454a2544f2](https://github.com/sgl-project/sglang/commit/454a2544f25c30cb3c76c8424430930059baa56c)
- A hard watchdog `SubprocessWatchdog` polls child liveness and sends SIGQUIT to the parent when a scheduler crashes, because a C++ abort never runs Python exception handlers. `python/sglang/srt/utils/watchdog.py:183-243`
  [22e4733ab9](https://github.com/sgl-project/sglang/commit/22e4733ab9dcbac3281614b33e6dab3cf1660e22)
- A health-check failure only logs, marks the server `UnHealthy`, and returns 503 (`python/sglang/srt/entrypoints/http_server.py:833-840`); a SIGTERM that arrives while `UnHealthy` forces `dump_requests_before_crash()` and an immediate exit (`python/sglang/srt/managers/tokenizer_manager.py:4357-4374`).
- `/health_generate` sends a real one-token request. `/health` takes the same path by default (`SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=True`); an early 200 without a probe is returned for `/health` when that env is `0`, or for both endpoints when `SGLANG_DIAG_BYPASS_HEALTH_GENERATE=True`. Both return 503 while starting or during graceful exit. `python/sglang/srt/entrypoints/http_server.py:762-820`, `:780-790` `python/sglang/srt/environ.py:413-415`
- `/ready` is the readiness probe: 200 only when the server accepts new requests, and 503 while starting, paused, unhealthy, or shutting down; `/ping` stays 200 while paused for SageMaker. `python/sglang/srt/entrypoints/http_server.py:755-759` `python/sglang/srt/entrypoints/http_server.py:2254-2262` `docs/docs/basic_usage/native_api.mdx:119-120`
- SIGTERM sets `gracefully_exit`, makes health return 503, and drains requests; SIGQUIT stops the subprocess watchdog, dumps requests, and kills the process tree. `python/sglang/srt/managers/tokenizer_manager.py:5168-5210`
- Elastic EP exposes `POST /scale_elastic_ep` and `GET /is_scaling_elastic_ep`; the request is rejected unless `--elastic-ep-backend` is set. `python/sglang/srt/entrypoints/elastic_ep.py:14-93`
- Runtime scale-down retires EP ranks through the selected backend (`mooncake` or `nixl`); the retiree performs CUDA quiesce, deactivation, and backend teardown before exiting or parking for an external orchestrator. `python/sglang/srt/elastic_ep/elastic_ep.py:1489-1570`
  [c8186c7b4b](https://github.com/sgl-project/sglang/commit/c8186c7b4bd100ada1da37e3a5275333d0717792)
- `--elastic-ep-join-mode recover` rejoins an existing slot after a fault, while `scale` joins as a new rank beyond the original group; the scale timeout bounds the operation. `python/sglang/srt/arg_groups/fields/exec_.py:1135-1155`
  [77d23a796e](https://github.com/sgl-project/sglang/commit/77d23a796e94c37f8657bc261856db725fa35891)
  [c8186c7b4b](https://github.com/sgl-project/sglang/commit/c8186c7b4bd100ada1da37e3a5275333d0717792)
- `/abort_request` cancels a request by id or all requests; the tokenizer manager frees request state and notifies the scheduler. `python/sglang/srt/entrypoints/http_server.py:1755-1765` `python/sglang/srt/managers/tokenizer_manager.py:3086-3100`
- Explicit abort requests and decode-side abort notifications are classified as abort reasons (`python/sglang/srt/disaggregation/utils.py:127-136`). An in-flight transfer failure is aborted via `prepare_abort` in `handle_inflight_transfer_failure` (`python/sglang/srt/disaggregation/prefill.py:1627-1630`, `:1674-1712`), and a bootstrap failure aborts at `:1729-1751`; transfer failures are not retried, and partial KV is never treated as complete.
- Crash dumps can be written to `--crash-dump-folder` by the Python and Rust frontends for post-mortem diagnosis. `python/sglang/srt/managers/tokenizer_manager.py:4270-4280`
- No automatic engine restart or model reload exists at the pin: searches for a restart/reload supervisor under `python/sglang/srt/` found only process-level watchdogs; replacement is the orchestrator/router's job. `python/sglang/srt/utils/watchdog.py:183-243`

## 10. Comparison

vLLM has a first-class FT control plane: an explicit status model, HTTP
`retry`/`scale_down` instructions, a recompute-or-fail request policy, and
contaminated-KV fencing. SGLang has stronger process-level watchdogs (soft and
hard, plus SIGQUIT cleanup), health/drain endpoints, and elastic-EP scale
endpoints, but does not expose a request-continuation policy as a first-class
config. SGLang also separates `/ready` readiness from the deeper
`/health`/`/health_generate` probe; vLLM uses `/health` for liveness and
`/health_generate` for readiness. Both support elastic EP scale-down and both
require external orchestration for replica replacement. vLLM's FT is
constrained to a single API server process; SGLang's watchdogs assume the
tokenizer process supervises scheduler children.

## 11. Configuration / Compatibility

- vLLM: `--enable-fault-tolerance`, `engine_recovery_timeout_sec`,
  `request_failure_policy` (`recompute|fail`, default `fail`), `--enable-elastic-ep`,
  `--elastic-ep-max-dp-size`, `--api-server-count=1` (FT requirement).
  `vllm/config/fault_tolerance.py:13-40` `vllm/config/parallel.py:394-396`
  `vllm/config/parallel.py:698-703`
- SGLang: watchdog timeouts (`watchdog_timeout`, `soft_watchdog_timeout`),
  `--elastic-ep-backend`, `--elastic-ep-join-mode`,
  `--elastic-ep-scale-timeout`, `--crash-dump-folder`, and SIGTERM/SIGQUIT
  handling in the tokenizer manager; health is `/ready` for readiness,
  `/health`/`/health_generate` for the deep probe, and `/ping` for SageMaker.
  `python/sglang/srt/arg_groups/fields/device.py:66-75`
  `python/sglang/srt/arg_groups/fields/exec_.py:1115-1160`
- Compatibility: a rejoin after scale-down must rebuild process groups and
  all-to-all masks; a checkpoint restore requires the platform sleep/checkpoint
  backend and a KV connector that supports it.

## 12. Failure Modes / Diagnostics

- **Alive but no progress** -> stuck collective or scheduler; check watchdog
  dumps and `/health_generate`, then restart. A plain port check is not enough.
- **Recovery loop** -> the same rank fails again; `scale_down` it instead of
  retrying, and verify the removed-rank set is valid.
  `vllm/v1/fault_tolerance/engine_core_sentinel.py:295-340`
- **Stale/partial KV after recovery** -> client sees corrupt output; ensure
  contaminated blocks were evicted before recompute.
  `vllm/v1/fault_tolerance/engine_core_sentinel.py:231-255`
- **Recompute storm** -> all in-flight requests preempt at once and TTFT
  spikes; use `fail` policy for non-idempotent or latency-critical traffic.
- **Split-brain during scale_down** -> surviving ranks disagree on topology.
  Recovery requires one instruction round with the same request id on every
  engine. `vllm/entrypoints/serve/fault_tolerance/api_router.py:41-75`
- **Drain never completes** -> long-running streams hold the drain; enforce a
  deadline and abort remaining requests at exit.
- **Watchdog false positive** -> a legitimate long CUDA op exceeds the soft
  timeout; raise the timeout or use the soft watchdog for dumps only.

## 13. Performance Evidence

No measured numbers were produced; every value is `待验证`.

| gpu | dtype | shape | metric | value | source |
|---|---|---|---|---|---|
| any | BF16 | one DP rank killed | RTO | 待验证 | this protocol |
| any | BF16 | one DP rank killed | requests lost/recomputed | 待验证 | request log |
| any | BF16 | stuck scheduler | detection time | 待验证 | watchdog |
| any | BF16 | planned drain | drain duration at QPS | 待验证 | this protocol |

Protocol: inject a rank/process fault at fixed QPS; record detection time,
recovery completion, requests recomputed vs. aborted, p99 latency during
recovery, and post-recovery health. Report the topology and fault type.

## 14. Related Mechanisms

- `../reliability-capacity/admission-backpressure.md` — stops admitting during recovery.
- `../reliability-capacity/capacity-planning.md` — spare capacity for failover.
- `../disaggregation/kv-handoff.md` — transfer failure semantics.
- `../parallelism/expert-parallelism.md` — topology that elastic EP shrinks.
- `../observability/diagnosis-maps.md` — turning a hang into a diagnosis.
- `../kv-cache-state/kv-transfer-connector.md` — connector state during faults.

## 15. Sources

- vLLM: `vllm/config/fault_tolerance.py`, `vllm/config/parallel.py`,
  `vllm/v1/fault_tolerance/`, `vllm/entrypoints/serve/fault_tolerance/`,
  `vllm/entrypoints/serve/elastic_ep/`, `vllm/entrypoints/serve/checkpoint/`,
  `vllm/entrypoints/serve/instrumentator/health.py`.
- SGLang: `python/sglang/srt/utils/watchdog.py`,
  `python/sglang/srt/entrypoints/elastic_ep.py`,
  `python/sglang/srt/elastic_ep/elastic_ep.py`,
  `python/sglang/srt/managers/tokenizer_manager.py`,
  `python/sglang/srt/entrypoints/http_server.py`.
- Pins: vLLM `df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3`; SGLang
  `49c9d75462ff8b7192c20f117bbd861d4dffd3ad`.
