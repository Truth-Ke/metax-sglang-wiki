---
id: mechanism.communication.collectives
type: mechanism
domain: communication
family: collectives
title: Collective Algorithms
aliases: [ring all-reduce, tree all-reduce, one-shot, two-shot, MSCCL++, all2all backend, AgRs, FlashInfer NVLink one-sided]
frameworks: [vllm, sglang]
phases: [cross-phase]
bottlenecks: [network, synchronization]
scope: [gpu, rank-group, cluster]
model_patterns: [dense, moe, mla]
priority: P1
verified_at: '2026-12-03'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: 'The primitive is fixed but the algorithm is not: the same all-reduce can run as a ring, a tree, recursive doubling, a one-shot exchange, a two-shot reduce-scatter + all-gather, or a vendor collective.'
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# Collective Algorithms

## 1. Problem

The primitive is fixed but the algorithm is not: the same all-reduce can run
as a ring, a tree, recursive doubling, a one-shot exchange, a two-shot
reduce-scatter + all-gather, or a vendor collective. Choosing the wrong one
turns a decode step into a bandwidth-bound or latency-bound stall. The symptom
is a step time that scales with world size in one direction and with message
size in the other, with a knee that moves when the topology changes.

## 2. First Principles

For message `S` on `N` ranks:

| Algorithm | Rounds | Bytes per rank | Regime |
|---|---|---|---|
| Ring all-reduce | `2(N-1)` | `2(N-1)/N · S` | bandwidth-bound, large `S` |
| Recursive doubling | `log N` | `S · log N` | latency-bound, small `S` |
| Tree all-reduce | `2 log N` | `≈2S` | latency-bound, medium `S` |
| One-shot | 1 | `(N-1) · S` written | small `N`, small `S`, full mesh |
| Two-shot | 2 | `(N-1)/N · S` per phase | large `S`, one kernel |
| Chunked / pipelined | `C` chunks | same total | hides latency behind compute |

The crossover is where `α·rounds` equals `S/B`. Hierarchical algorithms apply
a different algorithm per level: intra-node over NVLink/IPC, inter-node over
RDMA/NCCL, so the expensive cross-node link carries only the reduced result.
The lower bound for any all-reduce is `2(N-1)/N · S` bytes on a ring; anything
that writes `(N-1)·S` (one-shot) trades bandwidth for a single round.

## 3. Mechanism

An algorithm is a schedule of point-to-point moves plus a reduction order. The
runtime keeps a small portfolio and picks by `(N, S, dtype, topology)`;
accelerated portfolios are often pre-tuned per message-size bucket. Two modern
variants matter for inference: **fused** collectives that append an epilogue
(RMSNorm, quantize, residual add) so the reduced tensor never round-trips
through HBM, and **one-sided / GPU-initiated** collectives where a kernel writes
directly into a peer's registered buffer and the peer polls a flag, removing the
host launch and the receiver's participation from the critical path.

## 4. Algorithm / Dataflow

- Ring: `N-1` reduce-scatter steps, then `N-1` all-gather steps; each step
  moves `S/N`. Synchronization is implicit in the FIFO order.
- Recursive doubling: at step `k`, rank `r` exchanges with `r XOR 2^k`; after
  `log N` steps every rank holds the sum. Latency-optimal, bandwidth-heavy.
- Tree: reduce up the tree, broadcast down; `2 log N` rounds, `≈2S` bytes.
- One-shot: every rank writes its shard to every peer's buffer, then each rank
  reduces locally; one round, `(N-1)·S` traffic.
- Two-shot: reduce-scatter then all-gather in one kernel, same bytes as a ring
  but fewer launches.
- Hierarchical: intra-node exchange first (IPC/multicast), then one inter-node
  exchange of the per-node partial.
- One-sided: the sender posts a write to a registered symmetric buffer; the
  receiver's kernel waits on a phase word. No receive-side collective call.

## 5. Data Structures / Tensor Layout

- Symmetric memory: every rank allocates the same-shaped buffer at a
  peer-mappable address; the algorithm indexes by rank. vLLM registers a
  symmetric pool through `pynccl_allocator`; SGLang keeps one workspace per
  group (`symm_workspace.py`). `vllm/distributed/device_communicators/symm_mem.py:29-60`
- IPC handle tables: one pointer/offset per peer, written once and dereferenced
  by the kernel at replay. SGLang's v2 kernel keeps a device-side pointer table
  for CUDA-graph inputs. `python/sglang/srt/distributed/device_communicators/custom_all_reduce_v2.py:1-22`
- Phase/counter words: 64-bit counters or flags beside the buffer; the ring
  implementation orders chunks through a FIFO of chunk-sized slices.
  `python/sglang/srt/distributed/device_communicators/ring_simple_all_reduce.py:31-38`
- Multicast: one VMM address mapped to every rank's memory; a single write
  lands in all peers. `python/sglang/srt/distributed/device_communicators/multicast_all_gather.py:66-101`

## 6. Cost Model

- Compute: reduction adds, plus the fused epilogue if any.
- Memory: symmetric/IPC buffers of `max_window · world_size`; one-shot needs
  `(N-1)·S` of peer-visible space, two-shot needs `S`.
- Communication: `α·rounds + bytes/B`; choose the row whose knee is below the
  actual `S`.
- Helps: one-shot/tree at small `S`; ring/two-shot at large `S`; hierarchical
  across a node boundary; fused when the consumer would re-read the tensor.
- Does not help: a tuned bucket that does not contain `S`, or a topology the
  algorithm cannot map (no NVLink, no multicast, no IPC).

## 7. When It Helps / When It Does Not

- Helps: decode-step all-reduce (small `S`) on an NVLink island; MoE
  dispatch/combine on a fabric with a tuned all-to-all; sequence-parallel
  all-gather where multicast avoids a ring.
- Does not help: cross-node groups dominated by the inter-node link; worlds
  larger than the algorithm's supported set; tensors below the minimum bucket.

## 8. vLLM Implementation

- `CustomAllreduce` runs a device kernel with one-shot and two-shot variants
  (`VLLM_CUSTOM_ALLREDUCE_ALGO=oneshot|twoshot|1stage|2stage`); the Python side
  only gates eligibility and registers buffers.
  `csrc/custom_all_reduce.cuh:278-286`,
  `vllm/distributed/device_communicators/custom_all_reduce.py:120-160`, `:561-601`
- Custom all-gather and custom reduce-scatter are separate kernels on the same
  communicator. `vllm/distributed/device_communicators/custom_all_reduce.py:603-720`
- NCCL symmetric memory provides an all-reduce with copy-in/copy-out, selected
  by a byte-range table rather than a fixed preference.
  [8c1c81a3de3](https://github.com/vllm-project/vllm/commit/8c1c81a3de344fba340cb2efc82f29d2c1563a2d)
  `vllm/distributed/device_communicators/symm_mem.py:29-160`,
  `vllm/distributed/device_communicators/all_reduce_utils.py:110-152`
- A fused scaled-matmul + reduce-scatter is registered as a symmetric-memory
  op, removing the staging pass between GEMM and collective.
  [4a99ca40d64](https://github.com/vllm-project/vllm/commit/4a99ca40d647a0b5618315fe44fcb85554ddcb53)
  `vllm/distributed/parallel_state.py:382-390`
- MoE all-to-all is selected by `--all2all-backend`. The `auto` default is the
  SOTA selection: `allgather_reducescatter` as the general-purpose baseline, or
  `flashinfer_nvlink_one_sided` for expert parallelism without elastic EP on
  GB200/GB300/VR200 or a single HGX B200/B300 node, for BF16/FP16, ModelOpt
  NVFP4 or 128x128 block FP8 models without LoRA or a MoE-EP backend.
  [cf0a516f95c](https://github.com/vllm-project/vllm/commit/cf0a516f95cf2ad6f63c11980123d288790b7f4f)
  `vllm/config/parallel.py:105-167`, `:339-368`,
  `vllm/distributed/device_communicators/all2all.py:804-967`
- Regime alternatives: `deepep_high_throughput` for multi-node prefill,
  `deepep_low_latency` for multi-node decode, `deepep_v2` for the DeepEP-v2
  kernels, `moonep` for MoonEP balanced EP with dynamic redundant experts on
  NVLink, `alltoall_batched` for per-token `all_to_all_single` in batched
  activation format, `mooncake_ep` for CUDA decode on NVLink/RDMA,
  `flashinfer_nvlink_two_sided` for multi-node MNNVL, and `mori` for ROCm
  (EPv2 where supported). `nixl_ep` and `deepep_low_latency` are the
  fault-tolerant backends. `passthrough` is internal and auto-bound for
  FlashInfer MoE-EP megakernels, not a CLI choice.
  `docs/serving/expert_parallel_deployment.md:34-48`, `:484-486`,
  `vllm/config/parallel.py:54-71,339-368`,
  `vllm/distributed/device_communicators/cuda_communicator.py:213-303`
- Multi-node NVLink all-to-all-v uses the FlashInfer MNNVL path
  [54e42b72dbf](https://github.com/vllm-project/vllm/commit/54e42b72dbf7ec259de1c28e66ea9575fe594685),
  [58c903ac944](https://github.com/vllm-project/vllm/commit/58c903ac944a06ba15bf1b2a61e5e9ee06b8c751)
  `vllm/distributed/device_communicators/all2all.py:680-803`; MoRI EPv2
  (ROCm) and Mooncake EP (CUDA, low-latency kernels with elastic buffers) add
  their managers through the same
  dispatch [d5301a4f548](https://github.com/vllm-project/vllm/commit/d5301a4f5487db1d7e8d87daf7828225b95b1774),
  [944ec109da4](https://github.com/vllm-project/vllm/commit/944ec109da42f696cab16d67a977cf4f26e6d263)
  `vllm/distributed/device_communicators/all2all.py:1123-1221`,
  `vllm/distributed/device_communicators/mooncake_ep.py:28`
- Legacy choices: `mori_high_throughput` and `mori_low_latency` are deprecated
  (use `mori`); `flashinfer_all2allv` is an alias for
  `flashinfer_nvlink_two_sided`; `pplx` and `naive` were removed and fall back
  to `allgather_reducescatter`.
  `vllm/config/parallel.py:135-143`,
  `vllm/distributed/device_communicators/cuda_communicator.py:242-250`,
  `:285-296`

## 9. SGLang Implementation

- Custom all-reduce v2 is the CUDA default
  (`SGLANG_OPT_USE_CUSTOM_ALL_REDUCE_V2` default true; 0 selects the legacy
  `CustomAllreduce`). It separates the storage plane from the kernel and
  exposes three algorithms: `1shot_push`, `1shot_pull`, `2shot_pull`, with
  three pull data sources (eager buffer, CUDA-graph pointer table, multicast
  address).
  [132ade55cd6](https://github.com/sgl-project/sglang/commit/132ade55cd65c3679a60adec563c8e6ca81238c5)
  `python/sglang/srt/distributed/device_communicators/custom_all_reduce_v2.py:1-22`,
  `:158-405`, `python/sglang/srt/environ.py:1860`,
  `python/sglang/srt/distributed/device_communicators/custom_all_reduce.py:385-403`
- All v2 collectors share one symmetric workspace per group instead of one per
  communicator. [410e64bb847](https://github.com/sgl-project/sglang/commit/410e64bb847a1ef80572926f07349fef092bb5cb)
  `python/sglang/srt/distributed/device_communicators/symm_workspace.py`
- MSCCL++ is opt-in (`--enable-mscclpp` default false) and supplies a tuned
  all-reduce/all-gather/reduce-scatter portfolio with per-algorithm topology
  constraints (`world_sizes`, `ipc_domain_counts`, `requires_nvls`,
  `requires_symmetric_memory`) and message-size ranges tuned over powers of two
  from 512 B to 8 MiB.
  [c2eae96c562](https://github.com/sgl-project/sglang/commit/c2eae96c5628bd5704d8dc850d6375d541456545)
  `python/sglang/srt/distributed/device_communicators/pymscclpp.py:28-70`,
  `:1136-1157`, `python/sglang/srt/arg_groups/fields/exec_.py:877-880`
- MSCCL++ gained 8-node all-reduce/all-gather and MNVLS (multicast NVLink
  SHARP) support, which is the hierarchical/one-sided entry.
  [e047e50d4e3](https://github.com/sgl-project/sglang/commit/e047e50d4e304beec011730cc30e957b0c9274b0)
  `python/sglang/srt/distributed/device_communicators/pymscclpp.py:376-420`
- On ROCm gfx1250, `ring_simple` and `hier_ring_simple` implement a one-ring-
  per-block and a two-level partitioned ring, with a tuned two-shot push
  threshold. `python/sglang/srt/distributed/device_communicators/ring_simple_all_reduce.py:31-175`
- `MulticastAllGather` uses a CUDA multicast VMM address to deliver one write to
  every rank, reusing the gated-transfer machinery.
  [725b98b114f](https://github.com/sgl-project/sglang/commit/725b98b114f3af937636e4e709f1898b9fcb0ad0)
  `python/sglang/srt/distributed/device_communicators/multicast_all_gather.py:66-197`
- Fused all-reduce + RMSNorm (+ per-group quant) are coordinator methods, so a
  layer can consume the reduced tensor without a second HBM pass.
  [17b0affbdf3](https://github.com/sgl-project/sglang/commit/17b0affbdf3b532f816a644194168e004cf4fe4d),
  [e8e765b9d65](https://github.com/sgl-project/sglang/commit/e8e765b9d6577a53b7186f068728ca04c7d06036)
  `python/sglang/srt/distributed/parallel_state.py:887-1000`
- AITER custom all-reduce is the ROCm default when available; it is dispatched
  through `dispatch_custom_allreduce`.
  [e4b29370172](https://github.com/sgl-project/sglang/commit/e4b29370172158cf50ad1968ceb596ae4d772f45)
  `python/sglang/srt/distributed/device_communicators/custom_all_reduce.py:385-456`

## 10. Comparison

vLLM keeps algorithm choice mostly inside vendor kernels plus a fixed dispatch
chain whose SOTA default is `auto` (AgRs, or one-sided NVLink on the gated
fabric); the other all-to-all families are regime alternatives. SGLang carries
an explicit algorithm registry: MSCCL++ entries declare topology and byte
ranges, and custom all-reduce v2 is the CUDA default. SGLang shares one
symmetric workspace per group; vLLM allocates per communicator. Fused
collectives are coordinator methods in SGLang and layer-level in vLLM.

## 11. Configuration / Compatibility

- vLLM: `--all2all-backend` defaults to `auto`; the deprecated `mori_*` and
  `flashinfer_all2allv` choices are aliases or legacy names, and `pplx`/`naive`
  were removed. The all-reduce portfolio is selected by SM architecture and
  byte size; disabling custom all-reduce falls through to FlashInfer AR, torch
  symmetric memory, then PyNCCL/NCCL.
  `vllm/config/parallel.py:135-167`, `:339-368`,
  `vllm/distributed/device_communicators/all_reduce_utils.py:22-45`,
  `:110-152`
- vLLM: `--enable-cumem-allocator` plus `UCX_CUDA_IPC_ENABLE_MNNVL=y` are
  required for multi-node NVLink KV transfers; otherwise NIXL uses RDMA/TCP.
  `docs/features/nixl_connector_usage.md:458`
- SGLang: `--enable-mscclpp` (default false) requires its own build and is
  disabled during piecewise CUDA graph capture because it changes the dispatch
  path; `SGLANG_OPT_USE_CUSTOM_ALL_REDUCE_V2` defaults to 1.
  `python/sglang/srt/distributed/device_communicators/pymscclpp.py:1148-1157`,
  `python/sglang/srt/environ.py:1860`
- SGLang: multicast all-gather checks `CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED`
  and can still fail the rendezvous if the fabric manager cannot bind.
  `python/sglang/srt/distributed/device_communicators/multicast_all_gather.py:26-42`

## 12. Failure Modes / Diagnostics

- A tuned algorithm is skipped for a shape: check the message-size bucket and
  dtype in the registry (`python/sglang/srt/distributed/device_communicators/pymscclpp.py:1136-1147`), not the algorithm code.
- One-shot hangs: check that every peer's buffer is registered and the phase
  word is reset; one-shot has no receiver-side collective to bound the wait.
- Hierarchical collective gives no gain: check that intra-node traffic actually
  stays on NVLink and that the inter-node step carries only per-node partials.

## 13. Performance Evidence

- SGLang `ring_simple`: with the partitions of each accelerator placed apart,
  every hop leaves the accelerator and the ring runs 1.5–1.8× slower from
  64 MB. gpu: gfx1250; dtype: 未注明; shape: 64 MB+; metric: 相对时延; value:
  1.5–1.8×; source:
  `python/sglang/srt/distributed/device_communicators/ring_simple_all_reduce.py:36-38`
  （源码注释口径，非独立测量）。
- 端到端吞吐收益：待验证（本次未运行 benchmark）。

## 14. Related Mechanisms

- extends: [Communication Primitives](communication-primitives.md)
- requires: [Interconnect and Network](interconnect-network.md)
- alternative_to: [Communication/Compute Overlap](communication-overlap.md)
  （重叠消除的关键路径与算法选择消除的字节/轮次是两条独立杠杆）
- measured_by: [Communication Metrics](../observability/communication-metrics.md)
- failure_mode: [Pipeline Parallelism](../parallelism/pipeline-parallelism.md)

## 15. Sources

- vLLM: `vllm/distributed/device_communicators/{custom_all_reduce,symm_mem,quick_all_reduce,all2all}.py`,
  `vllm/distributed/parallel_state.py`.
- SGLang: `python/sglang/srt/distributed/device_communicators/` and
  `python/sglang/srt/distributed/parallel_state.py`.
- Commits are inline above; no external paper was used.
