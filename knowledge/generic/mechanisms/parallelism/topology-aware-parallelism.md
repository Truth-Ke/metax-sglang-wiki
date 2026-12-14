---
id: mechanism.parallelism.topology
type: mechanism
domain: parallelism
family: topology
title: Topology-aware Parallelism
aliases: [Topology-aware Parallelism, 拓扑感知并行, Rank Mapping]
frameworks: [vllm, sglang]
phases: [prefill, decode, cross-phase]
bottlenecks: [network, synchronization]
scope: [rank-group, cluster]
model_patterns: [dense, moe, mla, sparse]
priority: P1
verified_at: '2026-12-02'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: The same TP/PP/DP/EP composition runs at very different speeds depending on which ranks share an NVLink domain, which share a PCIe root complex, and which cross InfiniBand/RoCE.
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# Topology-aware Parallelism

## 1. Problem

The same TP/PP/DP/EP composition runs at very different speeds depending on
which ranks share an NVLink domain, which share a PCIe root complex, and which
cross InfiniBand/RoCE. The operator sees a config that is theoretically valid
but places a per-layer all-reduce across nodes, or puts EP ranks in different
NVLink domains so the all-to-all falls back to RDMA. Topology-aware parallelism
maps rank groups onto the physical fabric and selects the collective backend
the fabric can actually sustain.

## 2. First Principles

Collective cost is `alpha + bytes/beta`, where `alpha` and `beta` depend on the
link:

- Same NVLink/NVSwitch domain: lowest latency, highest bandwidth, and (on
  rack-scale systems) peer memory access across nodes.
- Same node but PCIe-only: higher latency and lower bandwidth; peer-to-peer may
  be unavailable through the root complex.
- Across nodes over IB/RoCE: highest latency, bandwidth shared with other
  traffic; all-to-all is the most sensitive pattern.

A parallel axis belongs on the fastest link its collective frequency demands:
TP all-reduce per layer -> intra-node NVLink; EP all-to-all per MoE layer -> one
NVLink domain or rack-scale fabric; PP hand-off per microbatch -> NVLink or fast
P2P; DP routing -> network, because it is per request.

## 3. Mechanism

Order ranks so each axis group is physically local and choose a communicator per
group: custom/NVLink all-reduce for intra-node TP, NCCL for cross-node,
copy-engine P2P for PP when peers are NVLink-connected, one-sided NVLink
all-to-all for EP inside one fabric domain. If the fabric cannot host a fast
path, fall back to a portable backend rather than failing. Group membership is a
deployment decision: both frameworks build groups from a fixed rank layout, so
the launcher must map ranks to the intended physical GPUs.

## 4. Algorithm / Dataflow

1. Enumerate topology: GPUs per node, NVLink clique, PCIe domains, NIC affinity.
2. Place axes: TP innermost, EP within one NVLink domain for one-sided kernels,
   PP across adjacent stages, DP outermost.
3. Map logical ranks to physical devices (visible order or explicit mapping).
4. Build groups and attach a communicator per group; at runtime detect fast-path
   eligibility (NVLink clique, MNNVL, kernel availability) and fall back.

## 5. Data Structures / Tensor Layout

- vLLM rank layout `ExternalDP x DP x PP x PCP x TP` makes TP the innermost
  axis, so contiguous ranks are in the same TP group; the API documents that
  adjacent ranks should be on the same node
  (`vllm/distributed/parallel_state.py:2149-2162`, `:2201-2210`).
- vLLM logical→physical GPU mapping: `assigned_physical_gpu_ids` lets a
  deployment place logical GPU `i` on a chosen physical device
  (`vllm/config/parallel.py:520-535`).
- vLLM sibling communicators: `make_sibling_device_group` creates a second
  device group with the same membership but a distinct communicator for
  concurrent traffic (`vllm/distributed/parallel_state.py:595-615`).
- SGLang rank ownership is exposed as `tp_rank`, `pp_rank`, `moe_ep_rank`,
  `attn_dp_rank`, etc.; node rank and init address are launch fields
  (`python/sglang/srt/arg_groups/fields/parallel.py:37-63`,
  `:390-430`).
- SGLang fabric detection: `is_one_nvlink_clique` all-gathers the GPU fabric
  clique id and requires every rank to report the same non-empty clique
  (`python/sglang/srt/distributed/device_communicators/custom_all_reduce_utils.py:397-423`).

## 6. Cost Model

- TP all-reduce: `2(p-1)/p * M*H*bytes` per layer; must stay on NVLink for
  latency-sensitive decode.
- EP all-to-all: `O(T*top_k*H*bytes)` per MoE layer; a one-sided NVLink kernel
  avoids NCCL's SM usage and scales with fabric bandwidth.
- PP hand-off: `O(M*H*bytes)` per microbatch plus fixed latency; a copy-engine
  path removes SM usage when peers are NVLink-connected.
- DP routing: per request, so WAN/IB latency is acceptable; lockstep DP adds a
  per-interval all-reduce.

## 7. When It Helps / When It Does Not

Topology awareness pays for any model with per-layer collectives: TP and EP
dominate decode and MoE prefill, PP dominates stage hand-off, DP is insensitive.
It cannot compensate for a rank layout that puts TP groups across nodes; on
rack-scale NVLink systems multi-node TP/EP become viable, on HGX-class systems
they do not.

## 8. vLLM Implementation

- The `initialize_model_parallel` docstring instructs callers to keep adjacent
  ranks on the same node; the layout puts TP innermost
  (`vllm/distributed/parallel_state.py:2149-2162`, `:2201-2235`).
- All-to-all backend selection is topology-aware: `auto` picks
  `flashinfer_nvlink_one_sided` only for GB200/GB300/VR200 (MNNVL) or a
  single-node HGX B200/B300 deployment, otherwise
  `allgather_reducescatter`
  (`vllm/config/parallel.py:76-160`), refined by
  [cf0a516f](https://github.com/vllm-project/vllm/commit/cf0a516f95cf2ad6f63c11980123d288790b7f4f).
- `is_fully_connected` queries NVML P2P/NVLink status across the physical
  device ids; it is used to gate symmetric-memory fast paths
  (`vllm/platforms/cuda.py:885-905`).
- PP copy-engine transport requires all PP GPUs to be NVLink peers; it is
  default where supported and extends to multi-node NVLink
  (`vllm/distributed/pp_transport/copy_engine.py:1-35`), by
  [ce896d69](https://github.com/vllm-project/vllm/commit/ce896d69cc80bfd8393d457629cfbc3a9427979d).
- EPLB's symmetric-memory migration backend requires all EP ranks in one NVLink
  domain (MNNVL across nodes); otherwise it raises and directs the user to
  NIXL or torch_gloo
  (`vllm/distributed/eplb/eplb_communicator.py:757-777`), added by
  [b2f46e78](https://github.com/vllm-project/vllm/commit/b2f46e785fe1584ecc654e5ef1bdc3fccc2c597a).
- Sibling communicators let PP sampled-token broadcast and stage P2P use
  different wires
  (`vllm/distributed/parallel_state.py:595-615`;
  `vllm/v1/worker/gpu/pp_utils.py:57-100`).
- Cross-node DP fixed the MessageQueue `connect_ip` path
  [0f2f24c8](https://github.com/vllm-project/vllm/commit/0f2f24c8b205b5bf2dadacf1f95f1ad9f7de73e0);
  API-server scale-out made server-engine communication many-to-many
  [2dbe8c07](https://github.com/vllm-project/vllm/commit/2dbe8c07744cd5b7531c191a734a613f8b797e65).
- Launch flags: `--nnodes`, `--node-rank`, `--master-addr`, `--master-port`
  (`vllm/config/parallel.py:465-475`).

## 9. SGLang Implementation

- Launch fields `--nnodes`, `--node-rank`, `--dist-init-addr` (alias
  `--nccl-init-addr`) define the multi-node world
  (`python/sglang/srt/arg_groups/fields/parallel.py:37-63`).
- Custom all-reduce v2 uses symmetric memory and fabric peer VAs only when the
  whole group is one NVLink clique; `is_one_nvlink_clique` all-gathers the
  fabric clique id (an empty/zero clique means the fabric ends at the node,
  e.g. an HGX NVSwitch baseboard) (`.../custom_all_reduce_utils.py:397-423`),
  extended to multi-node single-clique groups by
  [55c48534](https://github.com/sgl-project/sglang/commit/55c48534874a02fea8b0f3adf4ee218673d4754a).
- On a switch-free host with no NVLink, an optional FlashInfer PCIe-IPC
  all-reduce is available
  [c7be3e93](https://github.com/sgl-project/sglang/commit/c7be3e935b5034006cd6ae7977b41e2459b4126c)
  (`python/sglang/srt/distributed/device_communicators/pcie_ipc_ar.py:1-20`).
- Vocab gather prefers an NVLink multicast symmetric workspace; it falls back
  to the NCCL ring when the slice does not fit or NVLink is unavailable
  (`python/sglang/srt/distributed/device_communicators/vocab_gather.py:76-90`,
  `:227-250`), from the DSV4.1 communication work
  [7d5696b3](https://github.com/sgl-project/sglang/commit/7d5696b3a1638a7c980e46ed77eb876faad158a2).
- The layout docstring repeats the same placement rule: keep adjacent ranks on
  the same node for efficiency
  (`python/sglang/srt/distributed/parallel_state.py:2789-2792`).
- PP layer partitioning can be pinned per stage with
  `SGLANG_PP_LAYER_PARTITION` to compensate for embedding/head-heavy stages
  (`python/sglang/srt/distributed/utils.py:110-155`).
- The MegaMoE single-node branch sets `NVSHMEM_IB_ENABLE_IBGDA=0` by default
  (`python/sglang/srt/arg_groups/moe_hook.py:452`); this is not a DeepEP-wide
  default.

## 10. Comparison

- Both put TP innermost and document intra-node placement; both build groups
  from a fixed layout rather than discovering topology at group-creation time.
- vLLM exposes logical→physical GPU mapping and a single `auto` all-to-all
  policy keyed on MNNVL/HGX identification. SGLang exposes per-backend choices
  and probes an explicit NVLink clique, with a PCIe-IPC fallback.
- vLLM uses NVML P2P queries for symmetric-memory gates; SGLang all-gathers
  fabric clique ids, which handles multi-node MNNVL.
- PP transport: vLLM has a dedicated copy-engine path gated on NVLink peers;
  SGLang uses the PP group's `send_tensor_dict`/`recv_tensor_dict` plus a gloo
  sync channel, with environment-level tuning.
- DP: vLLM has external/hybrid LB and coordinator networking; SGLang has
  node-rank/init-address fields and shared-memory load snapshots.

## 11. Configuration / Compatibility

- vLLM: `--nnodes`, `--node-rank`, `--master-addr`, `--master-port`,
  `--all2all-backend`, `--disable-custom-all-reduce`,
  `assigned_physical_gpu_ids` (`vllm/config/parallel.py:465-535`).
- SGLang: `--nnodes`, `--node-rank`, `--dist-init-addr`, `--nccl-port`,
  `--moe-a2a-backend`, `--deepep-mode`, `--enable-p2p-check`,
  `SGLANG_PP_LAYER_PARTITION`
  (`python/sglang/srt/arg_groups/fields/parallel.py:37-63`, `:300-325`).
- A fast path that is ineligible at runtime must fall back; both frameworks log
  the fallback explicitly. `fi_a2a` requires Blackwell and a DCP group within
  one MNNVL domain (`python/sglang/srt/arg_groups/fields/parallel.py:131-143`).

## 12. Failure Modes / Diagnostics

- Symptom: TP all-reduce falls back to NCCL or slows down. Cause: TP group spans
  nodes or custom all-reduce is disabled. Check rank-to-node mapping and the
  custom-AR eligibility log.
- Symptom: EP all-to-all much slower than expected. Cause: EP group is not in
  one NVLink domain, or the one-sided kernel is unavailable and the portable
  backend was selected. Check the resolved `all2all_backend`.
- Symptom: PP copy-engine error. Cause: PP peers are not all NVLink-connected.
  Check `CopyEngineUnavailable` and the fabric clique.
- Symptom: EPLB migration fails. Cause: EP ranks span NVLink domains with the
  symm_mem backend. Switch to NIXL/torch_gloo.
- Symptom: NVLink clique detection false negative. Cause: zero cluster UUID on
  an HGX baseboard or a failed NVML query on one rank; check the all-gathered
  clique ids.

## 13. Performance Evidence

- Measured topology-sensitive speedups on a named GPU/dtype/shape: 待验证. No
  benchmark artifact pinned to the review commits carries the required
  `gpu/dtype/shape/metric/value/source` tuple.
- 提交口径: the topology-related commits report gains in their submit messages,
  but no measured grid is recorded here.

## 14. Related Mechanisms

- constrains: `parallelism-composition.md` — the composition is placed on the
  fabric.
- selects_backend_for: `tensor-parallelism.md` (custom AR),
  `expert-parallelism.md` (one-sided/NVLink all-to-all),
  `pipeline-parallelism.md` (copy-engine transport).
- uses: `mechanisms/communication/interconnect-network.md` (not yet written).
- measured_by: `mechanisms/observability/communication-metrics.md` (not yet
  written).

## 15. Sources

- vLLM: `vllm/distributed/parallel_state.py`, `vllm/config/parallel.py`,
  `vllm/platforms/cuda.py`, `vllm/distributed/pp_transport/copy_engine.py`,
  `vllm/distributed/eplb/eplb_communicator.py`,
  `vllm/distributed/device_communicators/all2all.py`.
- SGLang: `python/sglang/srt/distributed/parallel_state.py`,
  `python/sglang/srt/distributed/device_communicators/`,
  `python/sglang/srt/arg_groups/{fields/parallel,moe_hook}.py`,
  `python/sglang/srt/distributed/utils.py`.
