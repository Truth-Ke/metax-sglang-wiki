---
id: mechanism.communication.interconnect
type: mechanism
domain: communication
family: interconnect
title: Interconnect and Network
aliases: [NVLink, PCIe, InfiniBand, RoCE, GPUDirect RDMA, topology]
frameworks: [vllm, sglang]
phases: [cross-phase]
bottlenecks: [network]
scope: [gpu, rank-group, cluster]
model_patterns: [dense, moe, mla]
priority: P1
verified_at: '2026-12-03'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: Two GPUs can be connected by NVLink, PCIe, an XGMI/UALink fabric, or a NIC path, and the same collective or KV transfer can be much slower on the wrong one (magnitude 待验证).
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# Interconnect and Network

## 1. Problem

Two GPUs can be connected by NVLink, PCIe, an XGMI/UALink fabric, or a NIC
path, and the same collective or KV transfer can be much slower on the wrong
one (magnitude 待验证). The operator symptom is a config that works on one host and stalls on
another: custom all-reduce silently disabled, a KV transfer falling back to
TCP, or a multi-node run where only the cross-node step is slow. The mechanism
is topology discovery plus path selection, not the collective itself.

## 2. First Principles

- Effective bandwidth is the minimum over every hop on the path. A cross-node
  group is bounded by the inter-node link even if intra-node hops are NVLink.
- Latency adds per hop: PCIe switch traversal and NIC store-and-forward are
  both visible at decode-step tensors.
- Peer-to-peer capability is not transitive: two GPUs may each be P2P-capable
  with a third but not with each other, and the driver's report can be wrong.
- GPUDirect RDMA removes the host bounce buffer, so a KV transfer can write
  device memory directly; without it the same bytes traverse PCIe twice.
- Topology changes the best algorithm: full NVLink clique → multicast/one-shot;
  PCIe tree → ring over the smallest spanning set; multi-node NVLink → a
  hierarchical or MNNVL path.

## 3. Mechanism

At startup the runtime probes the fabric, records a capability matrix per rank
group, and picks a communication backend from it. The probe has three levels:
the driver's P2P report (fast, sometimes wrong), a real IPC/P2P access test
(slow, authoritative), and NVML fabric attributes (cluster UUID, cluster size,
link type) for multi-node NVLink. The resolved capability is cached and then
consulted by every collective and KV-transfer backend; a backend that cannot
map the group is disabled rather than retried per call.

## 4. Algorithm / Dataflow

1. Enumerate visible devices and their physical IDs.
2. Query driver P2P status for every ordered pair; optionally run a real
   CUDA-IPC access test and cache the result (per visible-device set).
3. Query NVML for NVLink P2P status / one-hop clique membership; on multi-node
   systems query the GPU fabric info and compare cluster UUID and cluster size.
4. Build the group's transport descriptor: intra-node IPC, cross-node NVLink,
   or network (IB/RoCE/TCP).
5. Select the backend: custom/NVLS collective for a clique; NCCL for mixed
   paths; NIXL/Mooncake with a chosen RDMA device for KV transfer.
6. On failure, fall back one level (accelerated → NCCL → TCP) and log once.

## 5. Data Structures / Tensor Layout

- vLLM `SymmetricMemoryTopology`: `INTRA_NODE`, `CROSS_NODE_NVLINK`,
  `UNSUPPORTED`; derived from NVML fabric cluster UUID and cluster size.
  `vllm/distributed/device_communicators/nvlink_fabric.py:25-90`
- vLLM P2P matrix: by default `_can_p2p(rank, world_size)` trusts the driver's
  report (`VLLM_SKIP_P2P_CHECK` defaults on); setting it to 0 runs the real
  `gpu_p2p_access_check` against every peer.
  `vllm/distributed/device_communicators/custom_all_reduce.py:89-105`,
  `vllm/envs.py:1257-1260`
- SGLang P2P cache: a JSON file keyed by the visible-device list under
  `SGLANG_CACHE_DIR`, filled by a real IPC access test.
  `python/sglang/srt/distributed/device_communicators/custom_all_reduce_utils.py:236-332`,
  `python/sglang/srt/environ.py:1657`
- SGLang IB device spec: a shared list (`mlx5_0,mlx5_1`), a per-GPU JSON map
  (`{"0": "mlx5_0,mlx5_1", "1": "mlx5_2"}`), or a JSON file path.
  `python/sglang/srt/distributed/device_communicators/mooncake_transfer_engine.py:85-114`
- SGLang fabric capability for ROCm: UALink/UALoE fields (`link_type`,
  `ppod_id`, `vpod_id`, `vpod_size`) parsed from sysfs.
  `python/sglang/srt/distributed/device_communicators/gfx1250_fabric.py:12-50`

## 6. Cost Model

- Bandwidth: `min(link_bw)` along the path; NVLink ≫ PCIe, IB/RoCE ≈ NIC
  line rate, TCP ≈ host stack.
- Latency: per-hop store-and-forward plus protocol overhead; one-shot
  collectives pay it once, ring pays it per step.
- Bytes: GPUDirect RDMA moves `S` device-to-device; host-staged moves `2S`
  over PCIe plus CPU copies.
- When it helps: keeping a group inside one NVLink clique, choosing a NIC per
  GPU (multi-NIC pooling), or enabling MNNVL for cross-node symmetric memory.
- When it does not: a group that spans fabrics with no common backend; a NIC
  shared by more GPUs than its bandwidth can feed.

## 7. When It Helps / When It Does Not

- Helps: TP within an NVLink island; multi-node EP with per-GPU HCA mapping;
  KV handoff over GPUDirect RDMA; multi-node NVLink (GB200/GB300 NVL72) for
  symmetric-memory collectives.
- Does not help: PCIe-only hosts where the collective is bandwidth-bound on
  the switch; cross-node groups without RDMA (TCP fallback); per-GPU mapping
  that names a device the process cannot see.
- Model dependence: MoE EP stresses all-to-all and NIC fan-in; MLA KV handoff
  moves large pages and benefits most from RDMA; dense TP stresses the
  intra-node clique.

## 8. vLLM Implementation

- NVML-based fabric detection classifies a group as intra-node, cross-node
  NVLink, or unsupported; cross-node symmetric memory is refused unless the
  rendezvous proves one NVLink domain.
  [348b4bf8968](https://github.com/vllm-project/vllm/commit/348b4bf89680af55b5cf9dbeb63684e4b2cedc97)
  `vllm/distributed/device_communicators/nvlink_fabric.py:25-123`
- MNNVL all-to-all-v support arrived through FlashInfer and is the path for
  multi-node NVLink EP. [54e42b72dbf](https://github.com/vllm-project/vllm/commit/54e42b72dbf7ec259de1c28e66ea9575fe594685)
  `vllm/distributed/device_communicators/all2all.py:680-803`
- `all2all_backend="auto"` resolves to `allgather_reducescatter`; it picks
  `flashinfer_nvlink_one_sided` only for expert parallelism without elastic EP
  on GB200/GB300/VR200 or a single HGX B200/B300 node, so the choice is gated
  by EP mode and by an MNNVL-capable fabric.
  [cf0a516f95c](https://github.com/vllm-project/vllm/commit/cf0a516f95cf2ad6f63c11980123d288790b7f4f)
  `vllm/config/parallel.py:105-167`, `:339-368`,
  `vllm/distributed/device_communicators/all2all.py:804-967`
- vLLM ships no default KV connector (`kv_connector` defaults to None), so a
  PD deployment names one explicitly; NIXL is the documented production
  choice. The registered `NixlConnector` name resolves through
  `kv_connector_extra_config.transfer_mode` (default `pull`) to
  `NixlPullConnector` (READ, the default) or `NixlPushConnector` (WRITE,
  opt-in). Its default transport is UCX; `UCX_TLS` and `UCX_NET_DEVICES`
  select transports and NICs, and `kv_connector_extra_config.backends` can
  pick LIBFABRIC or another NIXL plugin transport. TCP is the fallback when no
  RDMA/NVLink transport applies. `vllm/config/kv_transfer.py:104-106`,
  `vllm/distributed/kv_transfer/kv_connector/factory.py:135-143`,
  `docs/design/nixl_kv_push_connector.md:3-15`,
  `docs/features/nixl_connector_usage.md:28-66`,
  `vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_worker.py:784-945`
- Same-host NIXL keeps traffic on NVLink with the extensible KV cache; without
  an IMEX channel it falls back to TCP for driver-mapped memory.
  [80e2e486f2b](https://github.com/vllm-project/vllm/commit/80e2e486f2b895c06ea962e6146b8f97376dcaff)
  `docs/features/nixl_connector_usage.md:83-93`
- KV connector state must agree across a multi-node TP group: `engine_id` is
  broadcast from TP rank 0 before the connector is created (the TP>8 fix).
  [71bcd02ef36](https://github.com/vllm-project/vllm/commit/71bcd02ef369866403c8a8bc03f7dc86e4f68f46)
  `vllm/distributed/kv_transfer/kv_transfer_state.py:52-84`

## 9. SGLang Implementation

- P2P is probed for real, not trusted from the driver: `can_actually_p2p`
  opens a peer IPC handle, and the result is cached per visible-device set.
  `python/sglang/srt/distributed/device_communicators/custom_all_reduce_utils.py:150-235`,
  `:236-332`
- `is_full_nvlink` checks every ordered pair's NVML NVLink P2P status;
  `is_one_nvlink_clique` extends this to a multi-node clique.
  [55c48534874](https://github.com/sgl-project/sglang/commit/55c48534874a02fea8b0f3adf4ee218673d4754a)
  `python/sglang/srt/distributed/device_communicators/custom_all_reduce_utils.py:355-430`
- On switch-free PCIe hosts, an opt-in FlashInfer PCIe-IPC all-reduce is the
  SOTA path for the `tp` group (`SGLANG_ENABLE_PCIE_IPC_ALLREDUCE`), with
  autotuned tactics; NVLink hosts stay on custom all-reduce.
  [c7be3e935b5](https://github.com/sgl-project/sglang/commit/c7be3e935b5034006cd6ae7977b41e2459b4126c)
  `python/sglang/srt/distributed/device_communicators/pcie_ipc_ar.py:86-113`,
  `python/sglang/srt/environ.py:1869`
- On ROCm gfx1250, UALink/UALoE fabric cliques are detected from sysfs and
  required before a multi-node custom all-reduce workspace is mapped.
  [fd978b6cec4](https://github.com/sgl-project/sglang/commit/fd978b6cec9058dbd05ba3ef1f9664d8d6d1d270)
  `python/sglang/srt/distributed/device_communicators/gfx1250_fabric.py:1-50`
- MSCCL++ added 8-node all-reduce/all-gather and MNVLS, which only runs inside
  one multicast/NVLink domain.
  [e047e50d4e3](https://github.com/sgl-project/sglang/commit/e047e50d4e304beec011730cc30e957b0c9274b0)
  `python/sglang/srt/distributed/device_communicators/pymscclpp.py:376-420`
- Mooncake is SGLang's default PD transport; NIXL is the supported alternative.
  Mooncake per-GPU IB mapping accepts a shared list, a JSON map, or a JSON
  file; `MC_FORCE_TCP=1` clears the HCA so Mooncake installs the TCP fallback
  transport.
  [544f3039d5b](https://github.com/sgl-project/sglang/commit/544f3039d5b7a7b110f1bb008bfcdc40eddbdedc)
  [6076066e38](https://github.com/sgl-project/sglang/commit/6076066e380a6abae257167ff4c764e624137111)
  `python/sglang/srt/arg_groups/fields/disagg.py:83-89`,
  `python/sglang/srt/arg_groups/choices.py:186-193`,
  `python/sglang/srt/distributed/device_communicators/mooncake_transfer_engine.py:85-114`, `:138-141`
- NIXL UCX resolves a per-GPU device list; a non-empty `UCX_NET_DEVICES`
  takes precedence over `--disaggregation-ib-device`.
  [2e7c9d851c8](https://github.com/sgl-project/sglang/commit/2e7c9d851c868678ddfcd93b4e8000cd23e1f779)
  `python/sglang/srt/disaggregation/nixl/conn.py:319-330`,
  `python/sglang/srt/arg_groups/fields/disagg.py:102-111`
- Multi-node NVLink keeps a multimem logits all-gather on the clique instead
  of spilling to the network (`MultimemAllGatherer`).
  [21adb48ae08](https://github.com/sgl-project/sglang/commit/21adb48ae089b9ea7b43d66088bfe0c3aadac97d)
  `python/sglang/srt/distributed/device_communicators/triton_symm_mem_ag.py:469-500`

## 10. Comparison

vLLM asks NVML for fabric identity and treats cross-node NVLink as a property
of the group; SGLang probes real IPC access and caches a full P2P matrix,
then additionally detects ROCm UALink cliques. vLLM's KV transport is
NIXL/UCX-centric with env-driven NIC selection; SGLang exposes an explicit
per-GPU IB map shared by Mooncake and NIXL. Both gate one-sided/MNVLS
collectives on the group being a single fabric domain.

## 11. Configuration / Compatibility

- vLLM: `VLLM_SKIP_P2P_CHECK`, `UCX_TLS`, `UCX_NET_DEVICES`,
  `UCX_CUDA_IPC_ENABLE_MNNVL`, `--enable-cumem-allocator`,
  `--kv-transfer-config ... backends`.
  `vllm/distributed/device_communicators/custom_all_reduce.py:89-105`,
  `docs/features/nixl_connector_usage.md:28-66`, `:458`
- SGLang: `--disaggregation-ib-device`, `SGLANG_DISAGGREGATION_NIXL_BACKEND`
  (UCX default; LIBFABRIC or another NIXL plugin), `SGLANG_SKIP_P2P_CHECK`,
  `MC_FORCE_TCP` (TCP fallback), `UCX_NET_DEVICES`,
  `SGLANG_ENABLE_PCIE_IPC_ALLREDUCE`.
  `python/sglang/srt/arg_groups/fields/disagg.py:102-111`,
  `python/sglang/srt/environ.py:900`, `:922`, `:1869`
- Constraint: a per-GPU IB map keyed by GPU ID must use process-visible IDs
  after `CUDA_VISIBLE_DEVICES`; NIXL UCX expects HCA names without port
  suffixes. `python/sglang/srt/arg_groups/fields/disagg.py:102-111`

## 12. Failure Modes / Diagnostics

- Custom all-reduce disabled on a host that has NVLink: run the P2P probe and
  inspect the cached matrix; a stale cache from a different visible-device set
  is a common cause. `python/sglang/srt/distributed/device_communicators/custom_all_reduce_utils.py:236-332`
- KV transfer over TCP despite RDMA hardware: check the selected IB device,
  `UCX_NET_DEVICES`, and whether the process can see the HCA.
  `python/sglang/srt/distributed/device_communicators/mooncake_transfer_engine.py:138-145`
- Cross-node symmetric memory refused: the NVML cluster UUID/size check failed;
  verify the group is one NVLink domain. `vllm/distributed/device_communicators/nvlink_fabric.py:60-90`
- Multi-node TP>8 transfer hangs: check per-rank NIC assignment before the
  connector retry logic; the engine id is broadcast from TP rank 0 so every
  worker keys the same transfer. `vllm/distributed/kv_transfer/kv_transfer_state.py:52-84`
  [71bcd02ef36](https://github.com/vllm-project/vllm/commit/71bcd02ef369866403c8a8bc03f7dc86e4f68f46)

## 13. Performance Evidence

- vLLM documents that same-host NIXL KV reads must show `cuda_ipc`, not `tcp`,
  under `UCX_PROTO_INFO=y`; the fallback is described as slower but no value is
  given. gpu: 未注明; dtype: 未注明; shape: 未注明; metric: transport; value:
  定性; source: `docs/features/nixl_connector_usage.md:93`（文档口径）。
- SGLang's UALink fabric guard exists because HIP FABRIC handles only map
  within one VPOD; no throughput number is recorded.
  `python/sglang/srt/distributed/device_communicators/gfx1250_fabric.py:1-8`
- 端到端带宽/时延收益：待验证（本次未运行 benchmark）。

## 14. Related Mechanisms

- enables: [Collective Algorithms](collective-algorithms.md),
  [P/D Transfer Optimization](../disaggregation/pd-transfer-optimization.md)
- measured_by: [Communication Metrics](../observability/communication-metrics.md)
- alternative_to: [Communication Primitives](communication-primitives.md) 的
  纯软件后端选择（拓扑是硬件前提）
- failure_mode: [Topology-aware Parallelism](../parallelism/topology-aware-parallelism.md)

## 15. Sources

- vLLM: `vllm/distributed/device_communicators/{nvlink_fabric,mnnvl_compat,custom_all_reduce,all2all}.py`,
  `docs/features/nixl_connector_usage.md`.
- SGLang: `python/sglang/srt/distributed/device_communicators/{custom_all_reduce_utils,pcie_ipc_ar,gfx1250_fabric,mooncake_transfer_engine,multicast_all_gather}.py`,
  `python/sglang/srt/disaggregation/nixl/conn.py`.
- Commits are inline above; no external blog or paper was used.
