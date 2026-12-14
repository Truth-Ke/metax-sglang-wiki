---
id: mechanism.scheduling.distributed
type: mechanism
domain: scheduling
family: distributed-scheduling
title: Distributed Scheduling
aliases: [DP scheduling, cross-rank scheduling, 分布式调度, DP 负载均衡]
frameworks: [vllm, sglang]
phases: [cross-phase]
bottlenecks: [queueing, synchronization, network]
scope: [replica, cluster, rank-group]
model_patterns: [dense, gqa, mla, moe, hybrid]
priority: P1
verified_at: '2026-12-03'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: A deployment with more than one engine replica must decide which replica gets each request, and replicas that run MoE/EP collectives must agree on when to step.
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# Distributed Scheduling
## 1. Problem

A deployment with more than one engine replica must decide which replica gets
each request, and replicas that run MoE/EP collectives must agree on when to
step. A per-engine scheduler that is optimal alone can produce a globally
imbalanced cluster: one DP rank holds the queue while others idle, or one rank
pauses and the others wait in an all-reduce. The operator sees per-rank
`sglang:num_queue_reqs` / `vllm:num_requests_waiting` diverge and step time set
by the slowest rank.
## 2. First Principles

For `N` replicas, request `j` with cost `c_j` on rank `i`:

```text
makespan >= max_i load_i,  load_i = sum of c_j routed to i
```

A router with only queue length ignores token cost; one with only token count
ignores KV pressure. Under expert parallelism the ranks are lockstep: a rank
that takes an extra step makes every other rank wait, so imbalance costs more
than the extra work suggests. Load information also has staleness: a snapshot
that is 100 ms old can be overwritten by a burst.
## 3. Mechanism

Two layers:

1. **Routing**: a front-end or controller assigns requests to replicas using a
   load signal (round robin, request count, total tokens, or prefix affinity).
2. **Step coordination**: replicas that must run collectives agree on a shared
   step cadence and a global running/paused state, so no rank enters a
   collective alone.

The scheduler stays per-engine; the distributed mechanism supplies the inputs
(load snapshots) and the barriers (waves, MLP sync).
## 4. Algorithm / Dataflow

Routing: read per-rank snapshots -> score -> pick a rank -> send the request
over IPC -> increment local speculative counters so a burst does not all land
on one rank.

Coordination: each rank publishes `(waiting, running, kv_usage)` plus a step
counter; each rank participates in a periodic all-reduce of "has unfinished
work"; when all ranks are idle the cluster moves to a paused wave; the first
request on any rank starts the next wave and the coordinator broadcasts it.
## 5. Data Structures / Tensor Layout
- vLLM: `EngineState.request_counts = [waiting, running, kv_cache_usage]`;
  `DPCoordinator` publishes a `(wave, engines_running)` tuple; each engine has
  `pending_pause`, `ignore_start_dp_wave`, and `current_wave`.
- SGLang: `LoadSnapshot` per DP rank (running/waiting requests, tokens,
  token_usage, throughput, cache hit rate, utilization); the controller keeps
  `DPBudget.total_requests` and `total_tokens` arrays.

Both are host-side metadata; no tensor is sharded differently by scheduling.
## 6. Cost Model
- **Compute**: routing does not change total work, only its distribution.
- **Memory**: token-aware routing avoids sending a long prompt to a rank with
  little KV headroom.
- **Communication**: wave coordination adds one all-reduce per interval; MLP
  sync adds a collective per step in DP attention.
- **When it helps**: heterogeneous request sizes, DP>1, prefix-affine traffic.
- **When it does not**: a single replica, uniform requests, or an external
  load balancer that already routes with better information.
## 7. When It Helps / When It Does Not

Token-aware and prefix-aware routing help when request cost varies widely or
prefix reuse crosses requests. Round robin is adequate for uniform short
requests and is the least stale. Under expert parallelism, coordination is
mandatory: independent stepping causes collective mismatch, so the mechanism
helps by correctness, not only by balance.
## 8. vLLM Implementation
- `DPCoordinator` runs a separate process that collects per-engine stats,
  publishes them to front-ends, tracks the global request wave, and broadcasts
  `START_DP_WAVE` (`vllm/v1/engine/coordinator.py:23-137`,
  `vllm/v1/engine/coordinator.py:360-460`; introduced in
  [2dbe8c0](https://github.com/vllm-project/vllm/commit/2dbe8c07744cd5b7531c191a734a613f8b797e65)).
- Engines own wave wake-ups: a paused engine ignores stale start messages and
  only the engine that received a new request starts the wave
  (`vllm/v1/engine/core.py:2700-2760`,
  `vllm/v1/engine/core.py:2920-2930`;
  [a94c315](https://github.com/vllm-project/vllm/commit/a94c3157119e52adacb4d580d4e950983d14e353)).
- The global pause decision is an all-reduce of local unfinished work, sampled
  every `dp_sync_interval` steps; a consensus pause sets
  `ignore_start_dp_wave` so a late start message cannot revive the wave
  (`vllm/v1/engine/core.py:2933-2954`).
- Front-end internal load balancing scores each engine as
  `max(client_count * inflight, waiting + running)`, adding a waiting penalty
  that scales from 0 at 50% KV usage to 3x waiting at 100%
  (`vllm/v1/engine/core_client.py:1845-1890`). The scan start rotates so ties
  do not favor one engine (`vllm/v1/engine/core_client.py:1888-1890`).
- Internal, hybrid, and external LB modes are selected by
  `data_parallel_external_lb` / `data_parallel_hybrid_lb`; external mode keeps
  one client per DP rank (`vllm/v1/engine/core_client.py:170-180`,
  `vllm/config/parallel.py:848-861`).
- A DP load-balancing fix for internal LB is
  [59a6b04](https://github.com/vllm-project/vllm/commit/59a6b0411d1817c712728a17fa8c2e0cdb4cf1f9);
  coordinator startup timeout is configurable
  ([24bf1ef](https://github.com/vllm-project/vllm/commit/24bf1ef10180c6c773ac67ef722877e0f0b4ab22)).
- Stats from different engines can arrive out of step order; the coordinator
  logs that case at debug level rather than treating it as a new wave
  (`vllm/v1/engine/coordinator.py:400-430`;
  [51300e3](https://github.com/vllm-project/vllm/commit/51300e32e4821b6e262a04edf4d473c238307ac7)).
- PP stages coordinate implicitly: a non-last rank sends `IntermediateTensors`
  to the next stage and the scheduler's PP microbatch cap sizes each stage's
  prefill (`vllm/v1/worker/gpu_worker.py:1560-1585`,
  `vllm/v1/core/sched/pp_utils.py:14-73`).
## 9. SGLang Implementation
- `DataParallelController` dispatches tokenized requests to per-rank scheduler
  processes. The methods are `auto`, `round_robin`, `follow_bootstrap_room`,
  `total_requests`, and `total_tokens`; `auto` (the default) resolves to
  `round_robin` outside PD and to `follow_bootstrap_room` on a PD prefill
  server (`python/sglang/srt/managers/data_parallel_controller.py:112-126`,
  `python/sglang/srt/managers/data_parallel_controller.py:948-992`,
  `python/sglang/srt/arg_groups/serving_hook.py:230-249`).
- `DPBudget` stores per-rank `total_requests` and `total_tokens`; a dispatch
  adds one request and the estimated prompt tokens to the chosen rank as a
  speculative increment (`python/sglang/srt/managers/data_parallel_controller.py:129-162`).
- Budget refresh is throttled to 20 ms. Without the throttle a burst resets the
  speculative counters on every request and all requests land on one rank
  (`python/sglang/srt/managers/data_parallel_controller.py:398-413`).
- `follow_bootstrap_room` is the P/D path: decode rank is chosen by
  `bootstrap_room % num_workers`, which pins a prefill/decode pair
  (`python/sglang/srt/managers/data_parallel_controller.py:963-973`).
- Load data comes from `LoadSnapshot`, published per scheduler over SHM (single
  node) or ZMQ (multi-node DP attention), and read by the controller and
  `/v1/loads` (`python/sglang/srt/managers/load_snapshot.py:1-40`,
  `python/sglang/srt/managers/load_snapshot.py:210-240`;
  [4ff1296](https://github.com/sgl-project/sglang/commit/4ff1296f5ebfd5fc9fe781481c411dc426c3e9b8)).
- The load-aware methods were unified and the dispatch logic simplified in
  [c0248d6](https://github.com/sgl-project/sglang/commit/c0248d6f37cce10120feda25b7d384828392e036); minimum
  token load balancing dates to
  [f7b2853](https://github.com/sgl-project/sglang/commit/f7b2853ff8b4d2728e4781b45b8c4d7394cd9be9) and
  decode round-robin to
  [cb30d05](https://github.com/sgl-project/sglang/commit/cb30d056e3bc1b2f70fa7c00e0844cfe15716d65).
- DP attention splits attention across ranks while FFN stays TP; every rank
  must run the same MLP-sync step, and the scheduler converts batches through
  `maybe_prepare_mlp_sync_batch` / `maybe_convert_decode_to_extend`
  (`python/sglang/srt/arg_groups/fields/parallel.py:85-93`,
  `python/sglang/srt/managers/scheduler.py:4588-4619`).
- The prefill delayer is the DP TTFT smoother: it holds prefill so ranks enter
  the MLP-sync step together; its queue trigger and max-delay bound are
  documented at `python/sglang/srt/arg_groups/fields/schedule.py:292-341`.
## 10. Comparison

| Aspect | vLLM | SGLang |
|---|---|---|
| Router location | EngineCore front-end + DPCoordinator | DataParallelController process |
| Signals | waiting, running, KV usage, local inflight | requests, total tokens, running/waiting, load snapshot |
| Score | `max(inflight, waiting+running)` + KV-pressure waiting penalty | min requests or min tokens with speculative increment |
| Coordination | wave all-reduce; START_DP_WAVE broadcast | MLP-sync batch conversion; prefill delayer |
| P/D affinity | data_parallel_rank on request | `bootstrap_room % workers` |
| Snapshot transport | ZMQ stats publish | SHM / ZMQ load snapshot |

vLLM centralizes wave state in a coordinator process; SGLang keeps the
controller as a dispatcher and relies on the MLP-sync path for lockstep.
## 11. Configuration / Compatibility
- vLLM: `--data-parallel-size`, `--data-parallel-external-lb`,
  `--data-parallel-hybrid-lb`,
  `--data-parallel-coordinator-startup-timeout-seconds`
  (`vllm/config/parallel.py:848-861`,
  `vllm/v1/engine/coordinator.py:85-137`).
- SGLang: `--dp-size`, `--load-balance-method
  {auto,round_robin,follow_bootstrap_room,total_requests,total_tokens}`,
  `--attn-dp-size` (`python/sglang/srt/arg_groups/fields/parallel.py:85-110`).
- Expert-parallel ranks require lockstep collectives; independent DP stepping
  is only safe without cross-rank collectives or with an explicit sync.
## 12. Failure Modes / Diagnostics
- **One rank's queue grows** -> router signal is stale or cost-blind; compare
  `dp_rank`-labeled queue and token metrics.
- **All ranks pause but one has work** -> wave/START message race; check
  coordinator wave and `engines_running`.
- **DP attention step time set by slowest rank** -> MLP-sync imbalance or
  prefill cadence mismatch; check per-rank `num_running_reqs` and prefill
  delayer wait metrics.
- **Burst lands on one rank** -> budget refresh throttle missing or speculative
  counters reset each request.
- **Coordinator startup timeout** -> raise the timeout or check ZMQ address
  handshake.
## 13. Performance Evidence

No measured DP balance or wave-coordination gain exists in either pinned
repository; all claims are 待验证. The vLLM load-balancing fix and SGLang
dispatch refactor carry no gpu/dtype/shape measurement
([59a6b04](https://github.com/vllm-project/vllm/commit/59a6b0411d1817c712728a17fa8c2e0cdb4cf1f9),
[c0248d6](https://github.com/sgl-project/sglang/commit/c0248d6f37cce10120feda25b7d384828392e036)).
## 14. Related Mechanisms
- `extends` [Continuous Batching](./continuous-batching.md) — distribution
  happens before the per-engine scheduler.
- `requires` [Communication Primitives](../communication/communication-primitives.md)
  for wave all-reduce and MLP sync.
- `uses` [P/D Routing](../routing-control-plane/pd-routing.md) — bootstrap-room
  affinity is the P/D instance.
- `uses` [Cache-aware Routing](../routing-control-plane/cache-aware-routing.md)
  when prefix affinity drives placement.
- `measured_by` [Workload Dimensions](../observability/workload-dimensions.md)
  — per-rank queue/token labels expose imbalance.
- `failure_mode` [Preemption](./preemption.md) — a skewed rank can starve and
  retract while others idle.
## 15. Sources
- vLLM: `vllm/v1/engine/coordinator.py`, `vllm/v1/engine/core.py`,
  `vllm/v1/engine/core_client.py`, `vllm/v1/core/sched/pp_utils.py`,
  `vllm/config/parallel.py`.
- SGLang: `python/sglang/srt/managers/data_parallel_controller.py`,
  `python/sglang/srt/managers/load_snapshot.py`,
  `python/sglang/srt/managers/scheduler.py`,
  `python/sglang/srt/arg_groups/fields/parallel.py`.
- Commits: vLLM
  [2dbe8c0](https://github.com/vllm-project/vllm/commit/2dbe8c07744cd5b7531c191a734a613f8b797e65),
  [a94c315](https://github.com/vllm-project/vllm/commit/a94c3157119e52adacb4d580d4e950983d14e353),
  [59a6b04](https://github.com/vllm-project/vllm/commit/59a6b0411d1817c712728a17fa8c2e0cdb4cf1f9),
  [24bf1ef](https://github.com/vllm-project/vllm/commit/24bf1ef10180c6c773ac67ef722877e0f0b4ab22);
  SGLang
  [c0248d6](https://github.com/sgl-project/sglang/commit/c0248d6f37cce10120feda25b7d384828392e036),
  [f7b2853](https://github.com/sgl-project/sglang/commit/f7b2853ff8b4d2728e4781b45b8c4d7394cd9be9),
  [4ff1296](https://github.com/sgl-project/sglang/commit/4ff1296f5ebfd5fc9fe781481c411dc426c3e9b8).
