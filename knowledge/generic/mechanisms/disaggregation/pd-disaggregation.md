---
id: mechanism.disaggregation.pd
type: mechanism
domain: disaggregation
family: pd-disaggregation
title: Prefill/Decode Disaggregation
aliases: [PD disaggregation, P/D split, disaggregated prefill]
frameworks: [vllm, sglang]
phases: [prefill, decode]
bottlenecks: [compute, network, queueing]
scope: [engine, replica, cluster]
model_patterns: [dense, moe, mla, multimodal]
priority: P0
verified_at: '2026-12-03'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: 'Colocated prefill and decode interfere: a long prefill inserted into a decode step raises tail ITL, while decode occupancy limits how many prefill tokens a step can take.'
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# Prefill/Decode Disaggregation

## 1. Problem

Colocated prefill and decode interfere: a long prefill inserted into a decode
step raises tail ITL, while decode occupancy limits how many prefill tokens a
step can take. A single pool cannot be sized for both TTFT and TPOT. The
symptom is a p99 ITL spike correlated with long prompts, or prefill throughput
capped by KV residency for decoding requests. PD disaggregation places prefill
and decode in separate worker pools with independent parallelism, batching and
scaling.

## 2. First Principles

Let a request have `P` prompt tokens and `G` generated tokens. Colocated, one
step serves both; disaggregated:

- Prefill pool cost ≈ `P` tokens of compute plus KV write/transfer.
- Decode pool cost ≈ `G` steps of KV read plus one token of compute each.
- Extra cost = KV transfer of `P` tokens' KV + one extra scheduling handoff.

Disaggregation pays when the isolation benefit (tail ITL, independent
parallelism, pool sizing) exceeds the handoff cost. It does not create compute;
it can only improve goodput by removing interference and letting each pool run
at its best batch shape. The crossover is workload-dependent: long prompts and
tight ITL SLOs favor it, short prompts and low load do not.

## 3. Mechanism

Two roles share one request lifecycle. The prefill role admits the request,
computes the prompt KV, and stops after the first output token; the decode role
allocates KV pages, pulls or receives the prefill KV, and continues generation.
A control channel exchanges (a) where the KV lives, (b) when it is ready, and
(c) how many tokens were computed. The decode role must not schedule the
request until the KV arrives; the prefill role must not free the KV until the
transfer completes.

## 4. Algorithm / Dataflow

1. A router or client sends the request to a prefill worker.
2. Prefill admits it, computes the prompt (possibly chunked), and sends
   bootstrap/transfer metadata to the decode worker.
3. Decode reserves destination pages and returns its handle (or the prefill
   pushes to a registered destination).
4. Prefill transfers KV pages; decode polls status until success.
5. Decode schedules the request with the transferred prefix and generates.
6. Prefill releases its KV only after the transfer is acknowledged.

The serial boundary is between "KV ready" and "decode first step"; every
optimization in this domain either shrinks that gap or overlaps it with other
requests.

## 5. Data Structures / Tensor Layout

- vLLM request carries `kv_transfer_params` from `sampling_params.extra_args`;
  `RequestStatus.WAITING_FOR_REMOTE_KVS` marks a request whose KV is in flight.
  `vllm/v1/request.py:109-130`, `:432`
- vLLM `KVTransferConfig`: `kv_connector`, `kv_role`
  (`kv_producer`/`kv_consumer`/`kv_both`, the last deprecated for
  NixlConnector), `kv_buffer_device`, `kv_connector_extra_config`.
  `vllm/config/kv_transfer.py:85-160`,
  `vllm/distributed/kv_transfer/kv_connector/v1/nixl/connector.py:110-113`
- SGLang `disaggregation_mode` is `null`/`prefill`/`decode`; the transfer
  backend defaults to Mooncake; bootstrap port defaults to 8998.
  `python/sglang/srt/arg_groups/fields/disagg.py:55-101`
- SGLang prefill queue `PrefillBootstrapQueue` and decode queue
  `DecodePreallocQueue` hold requests between admission and transfer.
  `python/sglang/srt/disaggregation/prefill.py:280-375`,
  `python/sglang/srt/disaggregation/decode.py:487-620`
- SGLang bootstrap server keeps a `prefill_port_table` keyed by
  (dp, cp, tp, pp) rank and a `room_to_dp_rank` map.
  `python/sglang/srt/disaggregation/common/conn.py:3506-3560`

## 6. Cost Model

- Compute: prefill `P` tokens on the P pool; decode `G` steps on the D pool.
- Memory: P pool sized for activation + KV until transfer; D pool sized for
  KV residency of all in-flight requests.
- Communication: `KV_bytes(P) / B` plus bootstrap RTT plus completion latency;
  see [KV Handoff](kv-handoff.md).
- When it helps: long prompts, tight p99 ITL, different optimal TP for prefill
  and decode, or bursty prompt traffic.
- When it does not: short prompts, low concurrency, or a KV transfer slower
  than the prefill it replaces. vLLM's own docs state disaggregated prefill
  does not improve throughput by itself.
  `docs/features/disagg_prefill.md:10-16`

## 7. When It Helps / When It Does Not

- Helps: TTFT/ITL tuned independently; prefill TP/PP chosen for compute,
  decode TP/DP chosen for KV bandwidth; tail ITL no longer contains prefill.
- Does not help: when the interconnect cannot move `P` tokens of KV faster
  than the interference it removes; decode-only or tiny-prompt workloads.

## 8. vLLM Implementation

- PD is implemented entirely through the KV connector API, not a separate
  server type: `KVConnectorBase_V1` with producer/consumer roles and per-step
  `start_load_kv` / `wait_for_save` hooks.
  [3408e471597](https://github.com/vllm-project/vllm/commit/3408e471597e7a36ca79fab5fc849f4fb5576df8)
  `vllm/distributed/kv_transfer/kv_connector/v1/base.py:182-266`,
  `:397-460`
- On decode, an async connector load puts the request in
  `WAITING_FOR_REMOTE_KVS`; its blocks are reserved but it is not scheduled
  until the load finishes.
  `vllm/v1/core/sched/scheduler.py:1593-1625`, `:3225-3240`
- On prefill, the request finishes after the prefill and the connector returns
  `kv_transfer_params` (remote block ids, engine id, request id) to the client.
  `vllm/v1/core/sched/scheduler.py:2650-2710`,
  `vllm/distributed/kv_transfer/kv_connector/v1/nixl/pull_scheduler.py:284-286`
- The user-visible protocol is two flags in `kv_transfer_params`:
  `do_remote_decode` on the prefill request and `do_remote_prefill` on the
  decode request; the proxy examples implement the routing.
  `examples/disaggregated/disaggregated_serving/disagg_proxy_demo.py`
- vLLM selects no connector by default (`kv_connector` is unset), so a PD
  deployment names one explicitly: NIXL (pull by default; `transfer_mode`
  extra config selects the opt-in push variant) and Mooncake are the
  production choices, and MoRIIO is the ROCm alternative. ExampleConnector is
  testing-only, and LMCache, MultiConnector, FlexKV and OffloadingConnector
  are cache or composition layers rather than the PD transport.
  `vllm/config/kv_transfer.py:104-106`,
  `vllm/distributed/kv_transfer/kv_connector/factory.py:135-143`,
  `docs/features/disagg_prefill.md:18-60`,
  `docs/design/nixl_kv_push_connector.md:3-15`
- Pipeline parallelism on the prefill side is supported by the Mooncake
  connector and must respect PP stage ownership.
  [d53f4593cec](https://github.com/vllm-project/vllm/commit/d53f4593cec92f9114ed6574dec24b0d69deb65e)
  `vllm/distributed/kv_transfer/kv_connector/v1/mooncake/mooncake_connector.py`

## 9. SGLang Implementation

- `--disaggregation-mode prefill|decode` selects the role; the original
  implementation is the `[PD] Release initial code` commit.
  [c7c7dbebbef](https://github.com/sgl-project/sglang/commit/c7c7dbebbef194c445851b275df5d74b8df43362)
  `python/sglang/srt/arg_groups/fields/disagg.py:55-64`
- Transfer backends are abstracted behind `BaseKVManager`/`BaseKVSender`/
  `BaseKVReceiver`; Mooncake is the default
  (`--disaggregation-transfer-backend` default `mooncake`) and NIXL is the
  supported alternative. MORI and Ascend are ROCm/NPU alternatives,
  `mooncake_tcp` is the no-RDMA fallback, and `fake` is testing-only.
  [a9499885e97](https://github.com/sgl-project/sglang/commit/a9499885e97e77b8b0a57642423c6e2c1a6fcaa8)
  `python/sglang/srt/disaggregation/base/conn.py:159-350`,
  `python/sglang/srt/arg_groups/fields/disagg.py:83-89`,
  `python/sglang/srt/arg_groups/choices.py:186-193`
- Bootstrap was unified between NIXL and Mooncake: prefill registers to an HTTP
  bootstrap server; decode queries it for rank info and a room.
  [e806f708c95](https://github.com/sgl-project/sglang/commit/e806f708c954020bda7d1cc98035a44fd6a4eb96)
  `python/sglang/srt/disaggregation/common/conn.py:3506-3580`
- Decode admission policy: `early` (default) reserves KV before prefill
  completes; `prefill_complete` computes first and admits on decode after the
  final prefill result. The docs frame `prefill_complete` as a way to stop long
  prefills from holding decode KV slots, not as a general throughput
  improvement.
  [5b5d7212393](https://github.com/sgl-project/sglang/commit/5b5d72123935dc2a3fb341790796ec1a987d31ce)
  `python/sglang/srt/arg_groups/fields/disagg.py:56-64`,
  `docs/docs/advanced_features/pd_disaggregation.mdx:25-40`
- `prefill_complete` supports a pipeline-parallel prefill; readiness follows
  the final prefill result and transfer worker. [de631c3be6a](https://github.com/sgl-project/sglang/commit/de631c3be6a2245d76c774d0e5d30cbedf0ffc89)
  `python/sglang/srt/disaggregation/prefill.py:1513-1673`
- The same policy supports decode DCP; room/bootstrap handling is in the
  common bootstrap module. [ca93bd9c43f](https://github.com/sgl-project/sglang/commit/ca93bd9c43f34950b1e9acba12e84a4eb14acd17)
  `python/sglang/srt/disaggregation/common/bootstrap.py:1-84`
- A prefill server answers one-token requests itself, without a decode or KV
  transfer; longer requests without a bootstrap host are rejected.
  [221713687e0](https://github.com/sgl-project/sglang/commit/221713687e005c7bf044f97d7ca8c98015c119b6)
  `python/sglang/srt/disaggregation/prefill.py`,
  `docs/docs/advanced_features/pd_disaggregation.mdx:86-90`
- The decode server can choose when to stream the prefill-sampled first token:
  at admission or with the first decode output.
  [ddda5e37abe](https://github.com/sgl-project/sglang/commit/ddda5e37abee2fdd8cf14b9d2d4d8738618671cd)
  `python/sglang/srt/arg_groups/fields/disagg.py:65-82`
- Runtime role switching flips a fully idle instance between prefill and decode
  without reallocating the token KV pool.
  [1f60ddef5dc](https://github.com/sgl-project/sglang/commit/1f60ddef5dc2ae3bbfbe0c5cea45690c4b60a251)
  `python/sglang/srt/disaggregation/role_switch.py:1-60`
- P/D load balancing and fault tolerance are delegated to `sgl-router`; the P/D
  page only defines the worker protocol.
  `docs/docs/advanced_features/pd_disaggregation.mdx:92-120`

## 10. Comparison

vLLM has no first-class "disagg server": any request with `kv_transfer_params`
becomes a P/D request, and the connector decides pull vs push. Its production
transport choices are NIXL and Mooncake, with MoRIIO for ROCm. SGLang makes the
role a server argument, defaults the transfer backend to Mooncake, ships a
bootstrap protocol, request queues per role, and cluster-level policy (`early`
default vs `prefill_complete`). vLLM's connector API is connector-neutral;
SGLang's bootstrap and admission policy are more opinionated and integrated
with its router.

## 11. Configuration / Compatibility

- vLLM: `--kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_producer"}'`
  on prefill and `"kv_role":"kv_consumer"` on decode (`kv_both` is deprecated
  for NixlConnector); the prefill instance runs with `max_tokens=1` and
  `do_remote_decode`, the decode instance receives `do_remote_prefill`.
  `vllm/config/kv_transfer.py:85-160`,
  `examples/disaggregated/disaggregated_serving/disagg_proxy_demo.py`,
  `docs/features/nixl_connector_usage.md:436-444`
- SGLang: `--disaggregation-mode`, `--disaggregation-transfer-backend`
  (`mooncake` default; `nixl`; `mooncake_tcp` fallback; `mori`/`ascend`
  hardware paths; `fake` testing), `--disaggregation-bootstrap-port` (8998),
  `--disaggregation-ib-device`, `--disaggregation-decode-allocation-policy`
  (`early` default, `prefill_complete` opt-in).
  `python/sglang/srt/arg_groups/fields/disagg.py:55-111`,
  `python/sglang/srt/arg_groups/choices.py:186-193`
- SGLang timeouts: `SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT` (300 s) and
  `SGLANG_DISAGGREGATION_WAITING_TIMEOUT` (300 s).
  `python/sglang/srt/environ.py:890-894`
- Constraint: `prefill_complete` requires Mooncake (RDMA or `mooncake_tcp`),
  attention CP = 1, decode PP = 1, and matching policy on both roles;
  unsupported combinations fail validation.
  `docs/docs/advanced_features/pd_disaggregation.mdx:44-72`

## 12. Failure Modes / Diagnostics

- Decode never schedules: request stuck in `WAITING_FOR_REMOTE_KVS`; check the
  connector's `get_finished` and the prefill-side transfer completion.
  `vllm/v1/core/sched/scheduler.py:3860-3920`
- Prefill KV freed while decode still pulls: check the release ordering and
  lease/heartbeat (NIXL `kv_lease_duration`, default 30 s).
  `vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_scheduler.py:83-92`
- Bootstrap timeout under load: raise the bootstrap/waiting timeout or reduce
  prefill queue depth; SGLang starts the prefill timeout after the final
  prefill result. `docs/docs/advanced_features/pd_disaggregation.mdx:64-68`

## 13. Performance Evidence

- SGLang staging buffer for heterogeneous TP: 2–5× throughput over per-token
  slice transfer at high concurrency, within ~5% of homogeneous TP. gpu:
  未注明; dtype: 未注明; shape: 异构 TP、高并发; metric: 吞吐; value: 2–5×;
  source: `docs/docs/advanced_features/pd_disaggregation.mdx:399`（文档口径）。
- vLLM states disaggregated prefill does not improve throughput by itself;
  the benefit is TTFT/ITL isolation and tail control.
  `docs/features/disagg_prefill.md:10-16`（文档口径，无数字）。
- 端到端收益：待验证（本次未运行 benchmark）。

## 14. Related Mechanisms

- requires: [KV Handoff](kv-handoff.md),
  [P/D Transfer Optimization](pd-transfer-optimization.md)
- uses: [P/D Routing](../routing-control-plane/pd-routing.md)
- extends: [Continuous Batching](../scheduling/continuous-batching.md)
- alternative_to: [Chunked Prefill](../scheduling/chunked-prefill.md)
- measured_by: [End-to-end Metrics](../observability/end-to-end-metrics.md)
- failure_mode: [Multi-turn P/D](multiturn-pd.md)

## 15. Sources

- vLLM: `vllm/distributed/kv_transfer/`, `vllm/v1/core/sched/scheduler.py`,
  `vllm/config/kv_transfer.py`, `examples/disaggregated/`,
  `docs/features/disagg_prefill.md`.
- SGLang: `python/sglang/srt/disaggregation/`,
  `python/sglang/srt/arg_groups/fields/disagg.py`,
  `docs/docs/advanced_features/pd_disaggregation.mdx`.
- Commits are inline above.
