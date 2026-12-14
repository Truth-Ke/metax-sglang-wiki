---
id: mechanism.communication.primitives
type: mechanism
domain: communication
family: collectives
title: Communication Primitives
aliases: [collective ops, NCCL ops, tensor collectives, FlashInfer all-reduce, custom all-reduce v2, symmetric memory]
frameworks: [vllm, sglang]
phases: [cross-phase]
bottlenecks: [network, synchronization]
scope: [gpu, rank-group, engine]
model_patterns: [dense, gqa, mla, moe]
priority: P0
verified_at: '2026-12-03'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: TP, EP, CP and PP turn every layer boundary into a rank-group exchange.
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# Communication Primitives

## 1. Problem

TP, EP, CP and PP turn every layer boundary into a rank-group exchange. The
operator symptom is a decode step whose GPU idle time tracks the slowest rank,
a TPOT that grows with TP, or a prefill tail that spikes when one rank's
all-reduce lands late. The primitive layer chooses bytes, rounds and
synchronization points.

## 2. First Principles

For a message of `S` bytes on `N` ranks, per-link bandwidth `B`, latency `α`:

| Primitive | Bytes per rank | Rounds |
|---|---|---|
| All-Reduce (ring) | `2(N-1)/N · S` | `2(N-1)` |
| Reduce-Scatter (ring) | `(N-1)/N · S` | `N-1` |
| All-Gather (ring) | `(N-1)/N · S` | `N-1` |
| Broadcast (tree) | `S` per level | `log N` |
| Reduce (tree) | `(N-1)/N · S` | `log N` |
| All-to-All | `S` (`S/N` per peer) | 1 |
| Send/Recv | `S` | 1 |

Time floor: `α · rounds + bytes / B`. Fewer bytes can lose to fewer rounds at
small `S`, and vice versa at large `S`; every runtime keeps several
implementations and gates them on size, world size and topology.

## 3. Mechanism

A collective is a barrier-free agreement: every rank contributes, and every
rank (or a designated subset) receives a deterministic function of all inputs.
The runtime hides this behind one coordinator per rank group, owning a CPU
process group (metadata), a device process group (tensor traffic), and zero or
more accelerated backends, chosen per call by size, dtype and topology.
Invariants: a group is its rank list; every rank must issue the same collective
in the same order; in-place versus out-of-place must be fixed before graph
capture. Compiled models route collectives through registered custom ops so a
graph records one opaque call instead of point-to-point traffic.

## 4. Algorithm / Dataflow

1. Caller asks a coordinator for a primitive (`all_reduce`, `all_gather`,
   `reduce_scatter`, `all_to_all`, `broadcast`, `send`/`recv`); `world_size == 1`
   short-circuits and returns the input.
2. The coordinator checks cached capability: backend present and enabled,
   tensor contiguous, dtype supported, byte size inside the backend window.
3. Hit: accelerated backend launches on the current stream. Miss: fall through
   to PyNCCL, then `torch.distributed`.
4. Metadata dictionaries split into a CPU metadata broadcast plus asynchronous
   tensor broadcasts; all handles are waited before return.
5. MoE `dispatch` and `combine` are separate one-way exchanges with compute in
   between, not one round trip.

## 5. Data Structures / Tensor Layout

- vLLM `GroupCoordinator` fields: `rank`, `ranks`, `world_size`, `local_rank`,
  `rank_in_group`, `cpu_group`, `device_group`, `device_communicator`,
  `mq_broadcaster`. `vllm/distributed/parallel_state.py:440-462`
- vLLM groups: `world`, `inner_dp_world`, `tp`, `etp`, `edp`, `dcp`, `pcp`,
  `pp`, `dp`, `ep`, `eplb` (`vllm/distributed/parallel_state.py:2087-2456`).
  SGLang groups: `world`, `tp`, `dcp`, `attn_cp`, `attention_tp`,
  `shared_experts_tp`, `moe_dp`, `moe_ep`, `moe_tp`, `pp`, `self_pp`
  (`python/sglang/srt/distributed/parallel_state.py:2311-3134`).
- SGLang keeps separate coordinators per role because attention TP, MoE TP and
  MoE EP can have different widths.

## 6. Cost Model

- Compute: none except reduction adds (`N-1` per element for all-reduce) and
  any fused epilogue.
- Memory: input plus (out-of-place) output buffer; accelerated backends add
  registered IPC/symmetric buffers sized by world size and max window.
- Communication: `α·rounds + bytes/B`; bytes are `S` or an `(N-1)/N` multiple.
- Helps: size-gated custom kernels, symmetric-memory paths, fused epilogues.

## 7. When It Helps / When It Does Not

- Helps: small-to-medium decode-step tensors on NVLink/NVSwitch islands where a
  custom all-reduce removes the ring's `2(N-1)` rounds; MoE all-to-all with an
  optimized EP backend; PCIe-only hosts with a PCIe-IPC backend.
- Does not help: cross-node groups where the fabric is the bottleneck; tensors
  below alignment/size gates; graphs that force a different path anyway.

## 8. vLLM Implementation

- One coordinator per group, with a device communicator created only when
  `world_size > 1`. [ea3890a5f03](https://github.com/vllm-project/vllm/commit/ea3890a5f0314e49d69afca45fe706504cb14029)
  `vllm/distributed/parallel_state.py:530-570`
- `all_reduce` is out-of-place at the public boundary because a Dynamo custom
  op cannot mutate and return the same tensor; the custom-op call passes only
  the group name. `vllm/distributed/parallel_state.py:730-751`
- The TP all-reduce is wrapped in a DBO hand-off: launch on the comm stream,
  yield the compute thread, resume on a compute event.
  [5e51c0ca104](https://github.com/vllm-project/vllm/commit/5e51c0ca1041168de7aa9e096982aebaeebabd38)
  `vllm/distributed/parallel_state.py:753-771`
- Dispatch order per call: NCCL symmetric memory (only when enabled, and
  skipped when the FlashInfer-AR predicate accepts) → QuickReduce (ROCm) →
  FlashInfer PCIe IPC (opt-in) → FlashInfer AR → AITER custom (ROCm) → custom
  all-reduce → batch-invariant (ROCm) → torch symmetric memory → PyNCCL →
  `torch.distributed`. The FlashInfer-AR `should_use_fi_ar(input_)` predicate
  is evaluated first, but its call sits after the PCIe-IPC check.
  `vllm/distributed/device_communicators/cuda_communicator.py:399-483`
- SOTA defaults at the pin: for a TP group vLLM enables FlashInfer all-reduce
  (`VLLM_ALLREDUCE_USE_FLASHINFER` default 1) and the torch symmetric-memory
  communicator (`VLLM_ALLREDUCE_USE_SYMM_MEM` default 1); custom all-reduce
  stays enabled for the mid-size band that FlashInfer rejects, and torch
  symmetric memory follows custom all-reduce in the chain. The NCCL
  symmetric-memory copy path is opt-in
  (`VLLM_USE_NCCL_SYMM_MEM` default 0), PCIe-IPC is opt-in and still being
  qualified (`VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC` default 0), QuickReduce
  and AITER are ROCm-only, and PyNCCL then `torch.distributed` are the current
  fallback. `vllm/envs.py:297-299`, `:324`, `:2102-2113`, `:2242-2244`,
  `vllm/distributed/device_communicators/cuda_communicator.py:67-88`, `:399-478`
- `all_gather`/`reduce_scatter` go through the device communicator; custom
  all-gather and custom reduce-scatter are separate opt-in entry points.
  `vllm/distributed/parallel_state.py:773-858`,
  `vllm/distributed/device_communicators/cuda_communicator.py:486-495`
- `broadcast_tensor_dict` sends metadata on the CPU group and tensors on the
  device (or CPU metadata) group via async broadcasts, then waits all handles;
  plain `broadcast` uses `torch.distributed.broadcast` on the device group.
  `vllm/distributed/parallel_state.py:1006-1099`, `:860-873`
- MoE dispatch/combine goes to an `all2all_manager`: AgRs, DeepEP HT/LL, NIXL
  EP, FlashInfer NVLink two-sided/one-sided, Mori/Mori v2, DeepEP v2,
  MoonEP, passthrough; Mooncake EP is a separate manager in `mooncake_ep.py`.
  The SOTA default is `--all2all-backend=auto`; the other managers are opt-in
  regime alternatives, not co-equal defaults. See
  [Collective Algorithms](collective-algorithms.md).
  `docs/serving/expert_parallel_deployment.md:34-48`,
  `vllm/distributed/device_communicators/cuda_communicator.py:217-310`,
  `vllm/distributed/device_communicators/all2all.py:43-1316`,
  `vllm/distributed/device_communicators/mooncake_ep.py:28`
- PyNCCL exposes all-reduce, all-gather, all-gatherv, all-to-all-single and
  send/recv; P2P was added to make graph-capturable send/recv possible.
  [5eda2ea02a0](https://github.com/vllm-project/vllm/commit/5eda2ea02a01b2457f4d6ac2a217f2fa8a2e5d5f)
  `vllm/distributed/device_communicators/pynccl.py:91-95`, `:291-588`
- `torch.ops.vllm.all_reduce` exists so CUDA graphs and `torch.compile` see one
  opaque op per collective.
  [9a88f897993](https://github.com/vllm-project/vllm/commit/9a88f897993a83fad79d1bf6b95595be25a8d68a)
  `vllm/distributed/parallel_state.py:748-749`

## 9. SGLang Implementation

- Same coordinator shape, with separate flags for custom and quick all-reduce.
  `python/sglang/srt/distributed/parallel_state.py:311-360`, `:480-482`
- SOTA default on CUDA is the JIT custom all-reduce v2
  (`SGLANG_OPT_USE_CUSTOM_ALL_REDUCE_V2` default true); setting it to 0 selects
  the legacy `CustomAllreduce`. AITER custom all-reduce is the ROCm default.
  PCIe-IPC is opt-in for switch-free PCIe hosts
  (`SGLANG_ENABLE_PCIE_IPC_ALLREDUCE` default false), MSCCL++ and torch
  symmetric memory are opt-in, and PyNCCL/NCCL is the fallback.
  `python/sglang/srt/environ.py:1860`, `:1869`,
  `python/sglang/srt/distributed/device_communicators/custom_all_reduce.py:385-403`,
  `python/sglang/srt/distributed/parallel_state.py:1024-1071`
- `all_reduce` has an explicit CPU path (shared-memory kernel when dtype/world
  size allow, else Gloo) before any GPU path.
  [8f844db699a](https://github.com/sgl-project/sglang/commit/8f844db699aeaf397ed2fb5bcbb0802e77500980)
  `python/sglang/srt/distributed/parallel_state.py:746-780`
- Under `torch.compile`, the runtime emits an opaque in-place or out-of-place
  custom op and defers algorithm choice to runtime, so byte-size thresholds do
  not recompile per symbolic shape.
  `python/sglang/srt/distributed/parallel_state.py:786-816`
- The out-of-place resolver checks `ca`/`pcie_ipc` only when the opt-in
  PyMscclpp predicate declines; with PyMscclpp enabled it wins, otherwise the
  order is `ca` → `pcie_ipc` → `qr` → `torch_symm_mem` → `pynccl`. PCIe-IPC is
  deliberately after custom all-reduce so an NVLink host never lands on the
  PCIe kernel, and it is built only when its opt-in env is set. `qr` is a ROCm
  path and `pymscclpp` is opt-in.
  [c7be3e935b5](https://github.com/sgl-project/sglang/commit/c7be3e935b5034006cd6ae7977b41e2459b4126c)
  `python/sglang/srt/distributed/parallel_state.py:1024-1071`
- `_all_reduce_out_place` executes the resolved method and clones for
  `pymscclpp`, which reduces in place.
  [15d73f1e038](https://github.com/sgl-project/sglang/commit/15d73f1e038ee1762adeae8d93d67be003269ebc)
  `python/sglang/srt/distributed/parallel_state.py:1096-1141`
- `all_to_all_single` prefers PyNCCL so the DCP all-to-all stays
  CUDA-graph-capturable, then falls back to `torch.distributed`.
  `python/sglang/srt/distributed/parallel_state.py:1283-1295`
- `all_gather_into_tensor` prefers AITER custom all-gather on ROCm, then
  MSCCL++, then PyNCCL, then the CPU shared-memory kernel; `reduce_scatter` is
  still plain `torch.distributed.reduce_scatter`.
  `python/sglang/srt/distributed/parallel_state.py:1391-1450`, `:1297-1330`
- `send`/`recv` are P2P with explicit in-group ranks
  (`python/sglang/srt/distributed/parallel_state.py:2210-2234`); `control_request_barrier` and
  `control_request_all_gather_object` keep control-plane sync off the model
  fast path (`python/sglang/srt/distributed/communication_op.py:125-143`).
- Fused variants are coordinator methods:
  `tensor_model_parallel_fused_allreduce_rmsnorm` and the per-group quant
  variant. [17b0affbdf3](https://github.com/sgl-project/sglang/commit/17b0affbdf3b532f816a644194168e004cf4fe4d),
  [e8e765b9d65](https://github.com/sgl-project/sglang/commit/e8e765b9d6577a53b7186f068728ca04c7d06036)
  `python/sglang/srt/distributed/communication_op.py:33-80`,
  `python/sglang/srt/distributed/parallel_state.py:887-1000`

## 10. Comparison

vLLM funnels every primitive through one `CudaCommunicator.all_reduce` switch
and gives all-reduce a ten-deep backend chain whose default order is FlashInfer
AR, then custom AR for the mid-size band, then torch symmetric memory, then
PyNCCL/NCCL; SGLang
splits attention-TP, MoE-TP and MoE-EP into separate coordinators and resolves
the algorithm per call from coordinator flags, defaulting to custom all-reduce
v2 on CUDA. vLLM's dispatch is stateless per call; SGLang's resolver is a method
table ordered so custom all-reduce beats PCIe-IPC on NVLink hosts. SGLang also
exposes fused all-reduce + RMSNorm (+ quant).

## 11. Configuration / Compatibility

- vLLM: `--disable-custom-all-reduce`; quick all-reduce is ROCm-only. The
  FlashInfer and symmetric-memory backends are default-on for TP
  (`VLLM_ALLREDUCE_USE_FLASHINFER`, `VLLM_ALLREDUCE_USE_SYMM_MEM`);
  NCCL symmetric memory and PCIe-IPC are opt-in. Size gates are per-SM tables
  (`CUSTOM_ALL_REDUCE_MAX_SIZES`) plus a custom-AR-preferred byte range for
  symmetric memory.
  `vllm/envs.py:297-299`, `:324`, `:2102-2113`, `:2242-2244`,
  `vllm/distributed/device_communicators/cuda_communicator.py:115-191`,
  `vllm/distributed/device_communicators/all_reduce_utils.py:22-45`, `:110-152`
- SGLang: `--disable-custom-all-reduce`, `--enable-torch-symm-mem`,
  `--enable-mscclpp`, `SGLANG_ENABLE_PCIE_IPC_ALLREDUCE`,
  `SGLANG_OPT_USE_CUSTOM_ALL_REDUCE_V2` (default 1), and
  `SGLANG_SKIP_P2P_CHECK` to trust the driver's P2P report; quick all-reduce is
  a coordinator parameter (`use_quick_allreduce`), not a CLI flag.
  `python/sglang/srt/arg_groups/fields/exec_.py:869-884`,
  `python/sglang/srt/distributed/device_communicators/pcie_ipc_ar.py:98-113`,
  `python/sglang/srt/environ.py:922`, `:1860`, `:1869`
- The PCIe-IPC all-reduce backend serves bf16/fp16 in vLLM and bf16 only in
  SGLang; other dtypes drop to another backend. Both log this once, not per
  layer.
  `vllm/distributed/device_communicators/flashinfer_pcie_ipc_all_reduce.py:34`,
  `python/sglang/srt/distributed/device_communicators/pcie_ipc_ar.py:118-123`

## 12. Failure Modes / Diagnostics

- One rank stalls in a collective: check that every rank issues the same
  primitive in the same order; a data-dependent `world_size == 1`
  short-circuit desynchronizes it. `vllm/distributed/parallel_state.py:744-746`
- Custom all-reduce silently unused: check disabled flag, world size, dtype and
  contiguity gates, and the P2P probe.
  `vllm/distributed/device_communicators/custom_all_reduce.py:511-520`,
  `python/sglang/srt/distributed/device_communicators/custom_all_reduce.py:268`

## 13. Performance Evidence

- vLLM's symmetric-memory all-reduce gate is described in code as based on H100
  and GB200 benchmarks: symm_mem preferred at `≤16 KiB` and at `≥128 KiB`
  (8 GPUs) / `≥512 KiB` (4 GPUs); custom AR preferred in between. gpu:
  H100/GB200; dtype: 未注明; shape: 未注明; metric: 相对时延; value: 上述区间;
  source: `vllm/distributed/device_communicators/all_reduce_utils.py:123-136`
  （源码注释口径，未附原始测量表）。
- Custom all-reduce max sizes are per-SM constants (sm_90: 64 MiB at 2 GPUs
  down to 256 KiB at 8; sm_100: 2 MiB at 2/4, 1 MiB at 6/8). gpu:
  sm_90/sm_100; dtype: 未注明; shape: 未注明; metric: 启用上限; value: 表值;
  source: `vllm/distributed/device_communicators/all_reduce_utils.py:22-45`.
- 端到端吞吐/时延收益：待验证。

## 14. Related Mechanisms

- implements: [Tensor Parallelism](../parallelism/tensor-parallelism.md),
  [Expert Parallelism](../parallelism/expert-parallelism.md),
  [Decode Context Parallelism](../parallelism/decode-context-parallelism.md)
- uses: [Collective Algorithms](collective-algorithms.md),
  [Interconnect and Network](interconnect-network.md)
- measured_by: [Communication Metrics](../observability/communication-metrics.md)
- failure_mode: [Communication/Compute Overlap](communication-overlap.md)

## 15. Sources

- vLLM: `vllm/distributed/parallel_state.py`,
  `vllm/distributed/communication_op.py`, and
  `vllm/distributed/device_communicators/`.
- SGLang: `python/sglang/srt/distributed/{parallel_state,communication_op}.py`
  and `python/sglang/srt/distributed/device_communicators/`.
- Commits are inline above; no external blog or paper was used.
