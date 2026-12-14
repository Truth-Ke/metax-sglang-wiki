---
id: mechanism.fundamentals.communication-cost
type: mechanism
domain: fundamentals
family: cost-model
title: Communication Cost
aliases: [collective cost model, all-reduce bytes, interconnect cost]
frameworks: [vllm, sglang]
phases: [prefill, decode, cross-phase]
bottlenecks: [network, synchronization, hbm-bandwidth]
scope: [rank-group, engine, cluster]
model_patterns: [dense, moe, mla]
priority: P0
verified_at: '2026-12-02'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: An operator scales tensor parallelism from 1 to 2 GPUs and sees decode TPOT get worse, or scales to 8 and sees throughput plateau despite idle SMs.
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# Communication Cost

## 1. Problem

An operator scales tensor parallelism from 1 to 2 GPUs and sees decode TPOT get worse, or scales to 8 and sees throughput plateau despite idle SMs. The symptom is that per-token work fell by the TP factor but per-token communication did not: each layer now ends with an all-reduce whose latency is exposed once per decode step. The same bytes that are cheap in prefill (amortized over many tokens) are expensive in decode (one token per sequence). This page gives the byte-count and critical-path model, then the dispatch rules the engines use to choose NCCL, custom all-reduce, symmetric memory, or a fused kernel.

## 2. First Principles

Let `S` be the message size in bytes, `N` the group size, `B` the link bandwidth, and `alpha` the per-message latency.

- **Ring all-reduce**: each rank moves `2(N-1)/N * S` bytes; `T ~ 2(N-1)*alpha + 2(N-1)/N * S/B`.
- **Ring all-gather**: `T ~ (N-1)*alpha + (N-1)/N * S/B`.
- **Ring reduce-scatter**: `T ~ (N-1)*alpha + (N-1)/N * S/B`.
- **All-to-all**: each rank sends/receives `(N-1)/N * S`; `T ~ (N-1)*alpha + (N-1)/N * S/B` on a full bisection network.
- **Tree / recursive doubling**: `O(log N)` rounds, each with `alpha`, and `O(S)` bytes at the root; better for small `S`, worse for bandwidth-bound large `S`.
- **TP critical path per transformer layer**: two all-reduces (attention output projection, MLP down projection), each of size `B_batch * d_model * bytes_activation` in prefill and `B_batch * 1 * d_model * bytes_activation` in decode. In decode the byte count is small enough that `alpha` and kernel launch dominate, which is why small-message collectives need custom kernels rather than NCCL rings.

The crossover between "compute wins from TP" and "communication loses" is:

```
speedup(N) = T_compute(1) / (T_compute(1)/N + T_comm(N))
```

`T_comm` has an `alpha` term that does not shrink with `N`; at small decode batch the `alpha` term dominates and TP can be a net loss beyond the point where the model no longer fits or the KV capacity requires it.

## 3. Mechanism

The invariant idea is to reduce either the **number of rounds** or the **bytes per round**, and to move the remaining communication off the critical path:

- Fuse the collective with the adjacent kernel (all-reduce + RMSNorm, or all-reduce + quantize) so the output is not written to HBM and re-read.
- Use one-shot / two-shot algorithms for small messages, where a ring's `N-1` rounds are pure latency.
- Use symmetric memory or peer writes so the collective is a direct store, not a copy through a staging buffer.
- Overlap the collective with independent compute (another microbatch, the next layer's GEMM, or the previous step's decode).

The invariant: a collective is only free if it is off the critical path and does not steal SM/HBM bandwidth from the compute it overlaps.

## 4. Algorithm / Dataflow

1. Determine the group (TP, EP, DP, CP) and the message size for the op.
2. Let the engine's dispatcher choose a backend by size and topology: FlashInfer all-reduce or custom all-reduce for small/mid-size TP messages on NVLink-class links, torch symmetric memory at the size/topology edges (default-on in vLLM, opt-in in SGLang), and PyNCCL/NCCL otherwise; PyMscclpp is opt-in. Fuse the collective with the adjacent kernel when the op is known.
3. If the message is large enough, use a ring/tree algorithm; if small, use a one-shot or two-shot kernel.
4. Launch the collective; record an event or use stream semantics so the consumer waits only when it reads the result.
5. If overlapped, switch to the communication stream, launch, and yield back to compute; the compute stream must not read the output before the event.
6. At the end of the step, synchronize before sampling/next-layer reads.

The synchronization boundary is the event between the communication stream and the compute stream; an async launch without an event is a race, not overlap.

## 5. Data Structures / Tensor Layout

- vLLM `GroupCoordinator` owns the process group and device communicator; `all_reduce` is out-of-place and dispatches through a custom op so Dynamo can trace it. `vllm/distributed/parallel_state.py:427,730-770`
- vLLM `CustomAllreduce` supports world sizes `[2,4,6,8,16]`, requires 16-byte-multiple weakly contiguous inputs, and caps messages at `max_size` (default 8 MiB). `vllm/distributed/device_communicators/custom_all_reduce.py:120-145,511-525`
- vLLM custom all-reduce also has all-gather and reduce-scatter size caps (2 MiB default all-gather, 16 MiB reduce-scatter, 64 MiB MNNVL multimem). `vllm/distributed/device_communicators/custom_all_reduce.py:124-136`
- SGLang `GroupCoordinator.all_reduce` selects among PyMscclpp (opt-in), custom all-reduce (default), symmetric-memory PyNCCL (opt-in), FlashInfer all-reduce, and the in-place fallback. `python/sglang/srt/distributed/parallel_state.py:746-860`
- SGLang's default `CustomAllReduceV2.should_custom_ar` requires a supported dtype, a 16-byte-multiple weakly contiguous input, and an algorithm plan for the size; the legacy `CustomAllreduce` fallback additionally requires world size 2 or full NVLink (or the AMD deterministic path). `python/sglang/srt/distributed/device_communicators/custom_all_reduce_v2.py:434-449`, `python/sglang/srt/distributed/device_communicators/custom_all_reduce.py:268-294`
- SGLang reports all-reduce bytes as `numel * element_size`; the fused all-reduce+RMSNorm path uses `token_num` and `total_bytes * world_size` as its selection keys. `python/sglang/srt/distributed/parallel_state.py:915-925`

## 6. Cost Model

- Bytes: ring all-reduce moves `2(N-1)/N*S` per rank; a fused all-reduce+norm removes one HBM write+read of the activation.
- Rounds: ring has `2(N-1)` rounds; one-shot has 1, two-shot has 2. Small messages favor fewer rounds.
- Critical path: `T_layer_comm = 2 * T_allreduce(S_layer)`. In decode this is paid per token; in prefill it is amortized over the chunk.
- SM contention: custom kernels use a few SMs; if they use too many, the overlapped GEMM loses throughput. Low-SM variants exist for this reason.
- When it helps: large messages, NVLink domains, and fusing with the adjacent norm/quant.
- When it does not: small messages over PCIe, cross-node rings for tiny tensors, or overlap that steals the SMs the GEMM needs.

## 7. When It Helps / When It Does Not

TP helps when the model does not fit, when prefill compute dominates, or when KV capacity requires sharding. It hurts decode at small batch on PCIe or cross-node links. EP helps MoE when experts are large and tokens per expert are sufficient; it hurts when all-to-all latency exceeds the expert GEMM. Fast-path all-reduce (FlashInfer all-reduce, custom all-reduce, symmetric memory) helps single-node NVLink messages in the size range the dispatcher selects; each path is disabled or falls back when the message exceeds its buffer, the dtype/shape is unsupported, or the topology is not fully connected.

## 8. vLLM Implementation

- `GroupCoordinator.all_reduce` bypasses the collective at world size 1, goes through `torch.ops.vllm.all_reduce` when tracing, and otherwise calls the device communicator out-of-place. `vllm/distributed/parallel_state.py:730-770`
- vLLM's device communicator picks the TP all-reduce path per tensor: with the default env on NVIDIA and FlashInfer installed, FlashInfer all-reduce (`VLLM_ALLREDUCE_USE_FLASHINFER=1`) is tried first for a contiguous 2-D tensor that fits its workspace, then custom all-reduce, then torch symmetric memory (`VLLM_ALLREDUCE_USE_SYMM_MEM=1`), then PyNCCL and a `torch.distributed` fallback; the NCCL symmetric-memory path is opt-in (`VLLM_USE_NCCL_SYMM_MEM=0`). `vllm/distributed/device_communicators/cuda_communicator.py:399-483`, `vllm/envs.py:297-299,324`
- For TP, `_all_reduce_out_place` runs the collective on the communication stream and yields back to compute, implementing all-reduce/compute overlap for microbatched execution. `vllm/distributed/parallel_state.py:755-770`
- `CustomAllreduce.should_custom_ar` gates on size, dtype, contiguity, and topology; the default `max_size` is 8 MiB and only world sizes `[2,4,6,8,16]` are supported. `vllm/distributed/device_communicators/custom_all_reduce.py:120-145,511-525`
- The custom path also implements all-gather and reduce-scatter with separate size caps; MNNVL multimem reduce-scatter has a larger 64 MiB cap. `vllm/distributed/device_communicators/custom_all_reduce.py:124-136,649-655`
- A low-SM multimem reduce-scatter kernel was added for SM100/SM103 so the collective does not consume SMs needed by overlapped compute. [442bd00d](https://github.com/vllm-project/vllm/commit/442bd00d9feff7d6a0cebf74248674bad74ec391)
- Custom all-reduce was enabled under `VLLM_BATCH_INVARIANT`, extending the fast path to deterministic runs. [785b9901](https://github.com/vllm-project/vllm/commit/785b990116ab2b7c77f5d946b2f52c2a8f9b9515)
- MNNVL all-reduce workspace creation is gated on fabric support so a non-fabric multi-node group does not silently take the MNNVL path. [f214e0d4](https://github.com/vllm-project/vllm/commit/f214e0d4cdbf2305c0a0d131e5ff100f56a41347)

## 9. SGLang Implementation

- `GroupCoordinator.all_reduce` handles CPU SHM all-reduce, HPU/XPU communicators, PyNCCL, symmetry-memory, FlashInfer, PyMscclpp, custom all-reduce, and the inplace fallback in one dispatch; custom all-reduce is on by default, while PyMscclpp and torch symmetric memory are opt-in. `python/sglang/srt/distributed/parallel_state.py:746-860,2473-2476`
- `tensor_model_parallel_all_reduce` is the thin public entry; the policy lives in `GroupCoordinator`, not in the linear layer. `python/sglang/srt/distributed/communication_op.py:23-26`
- The legacy `CustomAllreduce` fallback's `should_custom_ar` requires a supported dtype, 16-byte multiple, weak contiguity, and either world size 2 or full NVLink; the CUDA-default `CustomAllReduceV2` uses the algorithm-plan predicate above. `python/sglang/srt/distributed/device_communicators/custom_all_reduce.py:268-294`, `python/sglang/srt/distributed/device_communicators/custom_all_reduce_v2.py:434-449`
- `PyMscclppCommunicator.should_mscclpp_allreduce` rejects non-contiguous inputs, non-sum reductions, unsupported world sizes, and any piecewise CUDA graph phase. `python/sglang/srt/distributed/device_communicators/pymscclpp.py:1136-1160`
- Fused all-reduce+RMSNorm chooses the 1-stage kernel when `token_num <= 80` and `total_bytes * world_size <= 8*128 KiB`; otherwise it uses the multi-stage path. `python/sglang/srt/distributed/parallel_state.py:104-105,915-925`
- A fused AR+RMSNorm 1-stage kernel is selected by token count and read volume, matching the cost model above. [bf40ca98](https://github.com/sgl-project/sglang/commit/bf40ca98f4287347ec8d19662aa390eacc253a1e)
- NVIDIA 2shot_push was enabled in the SM107 TP4/TP8/TP16 heuristic, a small-message algorithm choice rather than a ring. [08b9ec6c](https://github.com/sgl-project/sglang/commit/08b9ec6c1d0618bd368c0a87a120167d27179e70)
- The JIT custom all-reduce v2 is the CUDA default (`SGLANG_OPT_USE_CUSTOM_ALL_REDUCE_V2=1`); setting it to 0 selects the legacy `CustomAllreduce`, and on ROCm v2 is opt-in while AITER custom all-reduce is the default when available. `dispatch_custom_allreduce` admits v2 only for a supported world size and a single NVLink clique (or a gfx1250 fabric clique on ROCm). `python/sglang/srt/distributed/device_communicators/custom_all_reduce.py:385-417`, `python/sglang/srt/environ.py:1860`, `python/sglang/srt/distributed/device_communicators/custom_all_reduce_v2.py:649-685`; ROCm v2 support was introduced by [e45e1d0c](https://github.com/sgl-project/sglang/commit/e45e1d0c56265e6cdbeb6efd980a3f00e491c01e)
- A hierarchical ring all-reduce over partition pairs was added for gfx1250, trading rounds for lower per-link pressure. [cf1ab1bd](https://github.com/sgl-project/sglang/commit/cf1ab1bd65baaa80f0a476d973f29642d24cbf50)

## 10. Comparison

vLLM keeps one `GroupCoordinator` API and delegates topology-specific choice to a device communicator; its overlap is stream-based and tied to microbatching (`dbo_switch_to_comm_sync`). SGLang puts the selection policy inside `GroupCoordinator.all_reduce` and exposes fused variants (AR+RMSNorm, AR+quant) as separate entry points, so the caller can request a fused op. vLLM's `CustomAllreduce` is limited to same-node CUDA IPC groups; cross-node MNNVL supports only its all-gather/reduce-scatter, while MNNVL all-reduce defaults to FlashInfer's MNNVL backend, with torch symmetric memory (`VLLM_ALLREDUCE_USE_SYMM_MEM`, default 1) next and PyNCCL/NCCL after that for unsupported cases `vllm/distributed/device_communicators/custom_all_reduce.py:158-162,206-207,511-525`, `vllm/distributed/device_communicators/flashinfer_all_reduce.py:185-220`, `vllm/distributed/device_communicators/cuda_communicator.py:429-468`; SGLang's PyMscclpp and symmetric-memory PyNCCL are opt-in, its CUDA default is `CustomAllReduceV2`, and its ROCm default is AITER custom all-reduce with the legacy `CustomAllreduce` as fallback. Both gate on message size and contiguity, and both disable fast paths during CUDA graph capture when the path would change the captured graph.

## 11. Configuration / Compatibility

- vLLM: `VLLM_ALLREDUCE_USE_FLASHINFER` and `VLLM_ALLREDUCE_USE_SYMM_MEM` default to 1, custom all-reduce is on by default where supported, and the NCCL symmetric-memory path is opt-in (`VLLM_USE_NCCL_SYMM_MEM=0`); size caps are runtime constants; `VLLM_BATCH_INVARIANT` keeps custom all-reduce and disables FlashInfer/AITER/QuickReduce/torch symmetric memory. `vllm/envs.py:297-299,324`, `vllm/distributed/device_communicators/cuda_communicator.py:59-78,399-483`, `vllm/distributed/device_communicators/symm_mem.py:127-128`
- SGLang: custom all-reduce is on by default (`_ENABLE_CUSTOM_ALL_REDUCE=True`); `CustomAllReduceV2` is the CUDA default (`SGLANG_OPT_USE_CUSTOM_ALL_REDUCE_V2=1`, 0 selects the legacy `CustomAllreduce`), and ROCm defaults to AITER custom all-reduce (`SGLANG_USE_AITER_AR=1`) with the legacy class as fallback. `--enable-mscclpp`, `--enable-symm-mem`, and `--enable-torch-symm-mem` opt into those paths; `SGLANG_USE_1STAGE_ALLREDUCE` can override the fused AR+RMSNorm heuristic, and FlashInfer all-reduce fusion auto-enables on SM100 for supported MoE models. `python/sglang/srt/distributed/parallel_state.py:2473-2476,915-925`, `python/sglang/srt/arg_groups/fields/exec_.py:862-883,913-933`, `python/sglang/srt/environ.py:1860`, `python/sglang/srt/distributed/device_communicators/custom_all_reduce.py:385-417`
- Topology constraints: the legacy `CustomAllreduce` needs full NVLink or world size 2; `CustomAllReduceV2` admits a single NVLink clique (or a gfx1250 fabric clique on ROCm); cross-node vLLM `CustomAllreduce` needs MNNVL fabric and implements only all-gather/reduce-scatter; MNNVL all-reduce defaults to FlashInfer's MNNVL backend, with torch symmetric memory next. `vllm/distributed/device_communicators/custom_all_reduce.py:106-118,229,279-300`

## 12. Failure Modes / Diagnostics

- **TP=2 slower than TP=1 at small batch** → per-step collective latency is exposed; check message size vs the custom AR cap and whether all-reduce is on the critical path.
- **Custom AR silently not used** → inspect dtype, 16-byte alignment, and topology; `should_custom_ar` returns false for each of these.
- **Overlap does not reduce step time** → the collective still occupies SMs or waits on an event; profile the comm stream and SM utilization.
- **Hang after enabling a new backend** → graph capture or a cross-node group took an unsupported path; check the guard conditions above.

## 13. Performance Evidence

No absolute collective latency was measured at these pins; concrete values are 待验证. Report `gpu`, interconnect (NVLink/PCIe/IB), world size, message bytes, algorithm, and metric (us per collective or % of step time). A relative claim needs the baseline algorithm and the same message size.

## 14. Related Mechanisms

- implements: [communication-primitives](../mechanisms/communication/communication-primitives.md)
- implements: [collective-algorithms](../mechanisms/communication/collective-algorithms.md)
- uses: [interconnect-network](../mechanisms/communication/interconnect-network.md)
- measured_by: [communication-metrics](../mechanisms/observability/communication-metrics.md)
- alternative_to: [communication-overlap](../mechanisms/communication/communication-overlap.md)

## 15. Sources

- vLLM: `vllm/distributed/parallel_state.py`, `vllm/distributed/communication_op.py`, `vllm/distributed/device_communicators/custom_all_reduce.py`, `vllm/distributed/device_communicators/cuda_communicator.py`, `vllm/distributed/device_communicators/symm_mem.py`, `vllm/v1/worker/ubatching.py`.
- SGLang: `python/sglang/srt/distributed/parallel_state.py`, `python/sglang/srt/distributed/communication_op.py`, `python/sglang/srt/distributed/device_communicators/custom_all_reduce.py`, `python/sglang/srt/distributed/device_communicators/custom_all_reduce_v2.py`, `python/sglang/srt/distributed/device_communicators/pymscclpp.py`, `python/sglang/srt/arg_groups/fields/exec_.py`.
- Commits are inline in sections 8 and 9; pins in frontmatter.
