---
id: mechanism.parallelism.dp
type: mechanism
domain: parallelism
family: data-parallel
title: Data Parallelism
aliases: [DP, Data Parallelism, 数据并行]
frameworks: [vllm, sglang]
phases: [prefill, decode]
bottlenecks: [queueing, hbm-capacity, network]
scope: [engine, replica, cluster]
model_patterns: [dense, moe]
priority: P0
verified_at: '2026-12-02'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: 'One replica cannot use the whole cluster: TP/PP have saturated, the model already fits, and throughput must grow with request concurrency.'
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# Data Parallelism

## 1. Problem

One replica cannot use the whole cluster: TP/PP have saturated, the model
already fits, and throughput must grow with request concurrency. A single
scheduler also serializes admission and KV allocation for all requests. The
operator sees queueing delay and underutilized GPUs while per-step latency is
already acceptable. DP replicates the full engine (weights, scheduler, KV cache)
and distributes requests across replicas.

## 2. First Principles

For `N` independent replicas each serving `lambda` requests/s, aggregate
throughput is `N * lambda` as long as routing is balanced and replicas do not
synchronize. The costs are:

- Memory: model weights and activations replicated `N` times. Aggregate KV
  capacity is `N * KV_per_replica`; per-request capacity is unchanged.
- Load balance: with per-replica queue times `q_i`, request latency is
  `q_i + service`; routing to the minimum queue is optimal for homogeneous
  replicas.
- Synchronization: when the model uses EP or MoE collectives, all DP ranks must
  enter the collective; the deployment becomes lockstep and the slowest replica
  sets the step time. vLLM measures this with a global all-reduce every
  `dp_sync_interval` steps (`vllm/config/parallel.py:1094-1119`).

DP is the right axis when `N` requests are independent and the model fits one
replica; it is the wrong axis for one latency-critical request.

## 3. Mechanism

Replicate the model and give each replica its own scheduler and KV cache. A
front-end dispatch layer assigns each request to a replica. If replicas are
fully independent (dense model, no EP), each runs its event loop freely. If the
model has EP/MoE collectives whose ranks span DP, the replicas must run in
lockstep: a coordinator tracks a global "request wave" and starts/pauses all
replicas together.

## 4. Algorithm / Dataflow

vLLM-style:
1. `data_parallel_size` engine-core processes are launched; each has a
   TP×PP×PCP world and its own scheduler + KV cache.
2. A DP coordinator collects per-engine waiting/running/KV stats over ZMQ and
   publishes them to front-ends.
3. Front-end picks an engine (internal LB), or an external router does
   (external LB), and sends the request with a wave number.
4. Each engine steps; on pause consensus all engines pause, and a new request
   triggers `START_DP_WAVE` so all resume together.
5. `coordinate_batch_across_dp` exchanges token counts and pads each rank's
   batch to the max so every DP rank executes the same collective shape.

SGLang-style:
1. `DataParallelController` receives tokenized requests over ZMQ.
2. It chooses a worker slot by load-balance method; each slot owns a TP group.
3. The worker's scheduler admits and runs the request; load snapshots flow back
   through shared memory.
4. PD deployments use `bootstrap_room` affinity so a decode request returns to
   the same DP rank that holds its KV.

## 5. Data Structures / Tensor Layout

- Replica: one full model + one scheduler + one KV pool; no tensor is split
  across DP ranks for a dense model.
- vLLM engine state: `[waiting, running, kv_cache_usage]` per engine, published
  by the coordinator (`vllm/v1/engine/coordinator.py:154-160`).
- DP batch metadata: `num_tokens_after_padding` is a tensor of length
  `data_parallel_size`, one entry per rank, and `synced_cudagraph_mode` is the
  min across ranks (`vllm/v1/worker/dp_utils.py:190-260`).
- SGLang load budget: `total_requests[]`, `total_tokens[]`, `last_timestamp[]`
  per DP rank, updated from shared-memory snapshots
  (`python/sglang/srt/managers/data_parallel_controller.py:129-165`).
- Request affinity key: `bootstrap_room` for PD; `req.bootstrap_room %
  len(workers)` selects the decode slot
  (`python/sglang/srt/managers/data_parallel_controller.py:963-973`).

## 6. Cost Model

- Compute: linear in `N` for independent replicas; no per-layer collective is
  added.
- Memory: weights ×`N`; KV capacity ×`N`; no cross-replica sharing unless a
  prefix/KV cache is shared externally.
- Communication: routing metadata only for dense DP; for lockstep MoE DP, one
  CPU all-reduce of 2 int32 per `dp_sync_interval` steps plus per-layer EP
  all-to-all.
- When it helps: high request concurrency, model fits a replica, independent
  requests, prefix cache can be replicated or routed by affinity.
- When it does not: one long request; EP/MoE lockstep with skewed batches
  (padding waste); tight per-request TPOT where pause waves add jitter; cold
  cache on every replica after a routing change.

## 7. When It Helps / When It Does Not

DP is the default scale-out axis for dense models once TP/PP fit. For MoE with
EP, DP is not free: the EP group spans DP ranks, so all replicas share expert
shards and must run the same number of collectives. It then helps only if
requests can be balanced and padded batches are not too imbalanced. For PD
disaggregation, DP routing must preserve the prefill→decode KV owner, hence
`bootstrap_room` affinity.

## 8. vLLM Implementation

- `data_parallel_size` engine replicas; local/external/hybrid LB modes and the
  all2all backend are part of `ParallelConfig`
  (`vllm/config/parallel.py:259-300`).
- DP groups are built from the rank layout, one group per `(TP, PP, PCP)`
  position (`vllm/distributed/parallel_state.py:2385-2400`), introduced with
  the initial DP communication setup by
  [3e472d88](https://github.com/vllm-project/vllm/commit/3e472d882a6071813bf6e683f5b9269e0d1d9678).
- `DPCoordinator` collects per-engine stats and publishes load plus the current
  request wave/running state to front-ends
  (`vllm/v1/engine/coordinator.py:23-140`); the process and socket protocol is
  in `DPCoordinatorProc` (`:160-460`).
- `DPEngineCoreProc` owns `current_wave`, wakes peers through the coordinator
  when an idle engine receives a request, and ignores stale `START_DP_WAVE`
  messages (`vllm/v1/engine/core.py:2650-2835`).
- `_has_global_unfinished_reqs` all-reduces `[has_unfinished, pending_pause]`
  on CPU every `dp_sync_interval` steps; a SUM of the pause flag equal to
  `dp_size` is pause consensus (`vllm/config/parallel.py:1094-1119`,
  `vllm/v1/engine/core.py:2933-2954`).
- Engines, not the front-end, own wave wake-ups
  [a94c3157](https://github.com/vllm-project/vllm/commit/a94c3157119e52adacb4d580d4e950983d14e353),
  the first step of a wave is now synced
  [039ea826](https://github.com/vllm-project/vllm/commit/039ea82660621a9668c7d7e81c7144b6f2f75011),
  and a two-phase pause avoids the pause/resume deadlock
  [0335316a](https://github.com/vllm-project/vllm/commit/0335316a9ba245e5e82a20ef1b53ba3da108afd5).
- `coordinate_batch_across_dp` exchanges unpadded token counts, decides whether
  to microbatch, pads to the max across DP ranks, and syncs the CUDA-graph mode
  (`vllm/v1/worker/dp_utils.py:122-260`).
- Internal LB can be replaced by external LB (`--data-parallel-external-lb`) or
  a hybrid split; API-server scale-out introduced many-to-many server-engine
  communication
  [2dbe8c07](https://github.com/vllm-project/vllm/commit/2dbe8c07744cd5b7531c191a734a613f8b797e65).

## 9. SGLang Implementation

- `DataParallelController` launches `dp_size` scheduler workers, each with its
  own TP group, and dispatches tokenized requests over ZMQ
  (`python/sglang/srt/managers/data_parallel_controller.py:165-300`,
  `:480-545`), dating to the static DP support in
  [0463f7fb](https://github.com/sgl-project/sglang/commit/0463f7fb52f06dcae2b10b7ca2a18a86ac135f96).
- LB methods are `round_robin`, `follow_bootstrap_room`, `total_requests`,
  `total_tokens` (`python/sglang/srt/managers/data_parallel_controller.py:112-126`);
  `auto` resolves to `follow_bootstrap_room` for PD prefill and `round_robin`
  otherwise (`python/sglang/srt/arg_groups/serving_hook.py:230-248`), reshaped
  by
  [cbff7ad9](https://github.com/sgl-project/sglang/commit/cbff7ad985a7ea6b532814e09e09934b186233d2).
- `DPBudget.dispatch` picks the minimum requested/token rank and speculatively
  increments it; `refresh_load_budget` overwrites the speculative counters from
  shared-memory snapshots at most once per 20 ms to avoid burst herd behavior
  (`python/sglang/srt/managers/data_parallel_controller.py:129-165`,
  `:398-436`).
- Load snapshots over shared memory (rather than RPC) were added by
  [4ff1296f](https://github.com/sgl-project/sglang/commit/4ff1296f5ebfd5fc9fe781481c411dc426c3e9b8)
  (`python/sglang/srt/managers/data_parallel_controller.py:398-436`).
- `follow_bootstrap_room` sends a PD decode request to
  `bootstrap_room % len(workers)` so it lands on the rank holding its KV; a
  request without a room falls back to round-robin
  (`python/sglang/srt/managers/data_parallel_controller.py:963-973`).
- Elastic EP scale-up/scale-down can add or retire DP workers at runtime
  (`python/sglang/srt/managers/data_parallel_controller.py:321-383`).
- `launch_dp_attention_schedulers` is the DP-attention variant where multiple
  schedulers share one TP group; that is the DPA mechanism, not plain DP
  (`python/sglang/srt/managers/data_parallel_controller.py:673-738`).

## 10. Comparison

- vLLM runs DP as engine-core processes plus a dedicated coordinator process;
  SGLang runs DP as a controller in front of scheduler processes.
- vLLM's DP is explicitly wave-coordinated because EP collectives cross DP
  ranks; SGLang plain DP has no cross-replica collective, while its DP-attention
  mode is a different mechanism (attention is split, FFN stays shared).
- vLLM internal LB receives coordinator stats; SGLang reads load snapshots
  through shared memory and keeps a speculative budget between refreshes.
- Both support PD affinity: vLLM through routing metadata/external LB, SGLang
  through `bootstrap_room`.
- Both replicate weights; neither shares KV across replicas by default.

## 11. Configuration / Compatibility

- vLLM: `--data-parallel-size`, `--data-parallel-size-local`,
  `--data-parallel-backend`, `--data-parallel-external-lb`,
  `--data-parallel-hybrid-lb`, `--data-parallel-rank`
  (`vllm/config/parallel.py:259-300`); `dp_sync_interval` defaults to 16
  (`:281`).
- SGLang: `--data-parallel-size`, `--load-balance-method`, `--nnodes`,
  `--node-rank`, `--dist-init-addr`
  (`python/sglang/srt/arg_groups/fields/parallel.py:36-100`).
- Constraints: dense DP replicas must not share EP groups; with
  `--enable-expert-parallel` the EP group spans DP, so all DP ranks step
  together. vLLM's `data_parallel_backend` is `mp` (default) or `ray`; Ray is
  the multi-node launcher, not a separate mechanism (`vllm/config/parallel.py:285-286`).
  External LB requires `data_parallel_size > 1` and a MoE model; non-MoE
  scale-out launches independent vLLM instances without `--data-parallel-*`
  (`vllm/config/parallel.py:287-293`, `:718-723`).

## 12. Failure Modes / Diagnostics

- Symptom: one replica saturated while others idle. Cause: routing imbalance or
  a stale load snapshot. Check per-rank counts and the 20 ms refresh path.
- Symptom: all DP ranks stall. Cause: a pause/wave mismatch or an unequal
  number of EP collectives. Check `START_DP_WAVE` and the global all-reduce.
- Symptom: padding waste. Cause: lockstep DP pads to the largest batch. Compare
  `num_tokens_unpadded` with `num_tokens_after_padding`.
- Symptom: PD decode reads the wrong KV. Cause: `bootstrap_room` affinity lost
  or DP ranks changed; check the room-to-slot mapping.

## 13. Performance Evidence

- Measured DP scaling and 提交口径 numbers for named GPU/dtype/shape: 待验证; no
  pinned artifact carries the required
  `gpu/dtype/shape/metric/value/source` tuple.

## 14. Related Mechanisms

- part_of: `parallelism-composition.md`; extends `tensor-parallelism.md` and
  `pipeline-parallelism.md` as the outer replica axis.
- interacts_with: `expert-parallelism.md` (EP spans DP),
  `attention-data-parallelism.md` (intra-TP DP is different), PD affinity
  routing (not yet written).
- measured_by: `mechanisms/observability/end-to-end-metrics.md` (not yet written).

## 15. Sources

- vLLM: `vllm/config/parallel.py`, `vllm/v1/engine/core.py`,
  `vllm/v1/engine/coordinator.py`, `vllm/v1/worker/dp_utils.py`,
  `vllm/distributed/parallel_state.py`.
- SGLang: `python/sglang/srt/managers/data_parallel_controller.py` and
  `python/sglang/srt/{arg_groups/fields/parallel,runtime_context}.py`.
- Commits are inline above; line numbers are from the pins in frontmatter.
