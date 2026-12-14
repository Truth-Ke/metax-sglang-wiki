---
id: mechanism.weight-memory.residency
type: mechanism
domain: weight-memory
family: weight-residency
title: Weight Residency and Offload
aliases: [CPU offload, expert offload, weight paging, sleep mode, memory saver]
frameworks: [vllm, sglang]
phases: [prefill, decode]
bottlenecks: [hbm-capacity, hbm-bandwidth, network]
scope: [layer, gpu, engine]
model_patterns: [dense, moe, hybrid]
priority: P1
verified_at: '2026-12-03'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: Weights are resident in HBM for the life of the engine, and that residency is the largest fixed deduction from the KV-cache budget.
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# Weight Residency and Offload

## 1. Problem

Weights are resident in HBM for the life of the engine, and that residency is
the largest fixed deduction from the KV-cache budget. The symptom appears as a
model that does not fit, a KV cache too small for the target concurrency, OOM
when a second model or a larger TP shard is added, or a MoE model whose rare
experts occupy HBM while contributing almost nothing. Offload trades HBM
capacity for interconnect bandwidth and latency; the page makes that trade
explicit.

## 2. First Principles

HBM demand is `B_weights + B_kv + B_act + B_graph`. Offloading reduces
`B_weights` but adds transfer bytes and a residency policy:

```
T_step ≈ T_compute + (1 - hit_rate) * B_layer / BW_link
```

- **UVA/zero-copy** does not copy; each GPU access to host memory pays PCIe latency and bandwidth, so it works only for rarely touched parameters or compute-heavy layers.
- **Prefetch** copies explicitly. It hides latency only when `T_prefetch(layer N+d) <= T_compute(layer N..N+d-1)`; the price is `d * layer_bytes` of extra HBM for staging.
- **Expert paging** keeps `K` experts per layer resident and pages the rest; cost scales with miss rate and router locality.

Crossover: offload helps when HBM saved enables more KV concurrency or a larger model and the transfer is hidden behind compute; it hurts when every step touches the full weight set, the usual dense decode case.

## 3. Mechanism

Keep cold parameters in pinned host memory, host shared memory, or a disk
tier; bring a parameter into a reusable HBM slot immediately before its module
runs; release or overwrite the slot after the module finishes. The invariant
is a device working set bounded by slot count, not model size, and a copy for
layer `N+d` issued before layer `N` finishes. Static slot assignment and
stream-ordered copies make the mechanism compatible with CUDA graph capture.

## 4. Algorithm / Dataflow

1. Wrap decoder modules during construction; decide which modules or parameter-name segments are offloaded.
2. Move selected parameters to pinned CPU memory (or host shared memory or a disk file) and keep name/shape/stride/dtype metadata.
3. Pre-allocate `prefetch_step` HBM slots per unique parameter shape.
4. At forward entry, wait for the current layer's copy; start the copy for layer `N+prefetch_step` on a dedicated stream.
5. Run the layer against the slot; after forward, mark the slot reusable.
6. For expert paging: plan each step's distinct experts into waves, page each wave from host/disk, run the fused MoE kernel, evict by LRU.

Copy streams fork/join the compute stream via events; graph capture must include copy and wait nodes, otherwise replay reads stale slots.

## 5. Data Structures / Tensor Layout

- **CPU parameter store**: pinned host tensor per parameter, preserving shape, stride, and dtype.
- **Static buffer pool**: `slot_capacity` device tensors per unique `(name, shape, stride, dtype)`; layer `N` uses slot `N % slot_capacity`.
- **Param metadata**: `ParamInfo(name, shape, stride, dtype)` and byte size.
- **Expert cache**: per-layer LRU mapping `logical_expert -> device_slot`, plus host rows and optional disk-tier files.
- **Wave plan**: experts, slots, and `(expert, slot)` loads for one MoE step.
- **Sleep/release tags**: allocator tags separating weight/KV/graph allocations so sleep can offload or discard selectively; SGLang releases the `kv_cache` and `weights` regions by tag. `python/sglang/srt/managers/io_struct.py:2430-2433`

## 6. Cost Model

- **Compute**: unchanged; offload adds no FLOPs.
- **Memory**: HBM freed = offloaded bytes − `prefetch_step × layer_bytes` (or − `K × expert_bytes`); host memory grows by the offloaded object.
- **Communication**: `bytes_offloaded × reuse_count / BW_link`; UVA pays per access instead of per prefetch.
- **When it helps**: model does not fit; KV concurrency is the bottleneck; MoE routing is skewed so a small resident set covers most tokens.
- **When it does not**: dense decode touching every weight every step; slow PCIe relative to compute; latency-critical traffic with no slack.

## 7. When It Helps / When It Does Not

- **Dense models** fit the trade only when layers are compute-heavy and PCIe/NVLink is fast; small-batch decode is usually transfer-bound.
- **MoE models** benefit most: top-k routing means a fraction of experts serves most tokens.
- **Multi-node TP** does not reduce per-rank weight bytes below the shard size, so offload remains necessary when a shard does not fit.
- **Multi-model co-residency** needs separate engines or adapters with their own residency policy; per-engine offload alone does not solve it.
- **Sleep mode** helps suspend/resume and RL weight updates, not steady-state throughput.

## 8. vLLM Implementation

- `OffloadConfig` selects `auto|uva|prefetch`. UVA is the simple budget-based fit path (`cpu_offload_gb`) and requires a fast CPU-GPU interconnect; prefetch is the SOTA latency-hiding path (`offload_group_size`, `offload_num_in_group`, `offload_prefetch_step`) because it hides the transfer behind compute. `vllm/config/offload.py:15-31` `vllm/config/offload.py:47-68` `vllm/config/offload.py:79-130`
- `create_offloader` picks prefetch when `offload_group_size > 0`, UVA when `cpu_offload_gb > 0`, otherwise noop. `vllm/model_executor/offloader/base.py:127-165`
- `UVAOffloader` moves parameters to pinned CPU memory and creates accelerator views; without UVA it falls back to a `functional_call`-based on-demand move. `vllm/model_executor/offloader/uva.py:22-160`
- `PrefetchOffloader` groups layers, offloads the last `num_in_group` of each group, allocates static slots for `prefetch_step` layers, and prefetches ahead on a copy stream; `wait_prefetch`/`start_prefetch` make it graph-capturable. `vllm/model_executor/offloader/prefetch.py:60-260` [6831650c40](https://github.com/vllm-project/vllm/commit/6831650c40ac3a34f049e285d9ad6b87daddbe00)
- `_get_next_prefetch_index` preserves static-buffer slot ownership, so a refill never targets a slot an in-flight layer still uses. `vllm/model_executor/offloader/prefetch.py:127-139`
- Offload wrapping also covers submodules `make_layers` never reaches, such as multimodal towers. `vllm/model_executor/offloader/base.py:44-70`
- Pinned-memory use is gated by `VLLM_WEIGHT_OFFLOADING_DISABLE_PIN_MEMORY`, because pinned memory eats device memory on unified-memory systems. `vllm/model_executor/offloader/base.py:27-38`
- The default `cumem` sleep backend uses `CuMemAllocator`: tagged allocations are offloaded to CPU, the rest discarded; level 2 discards only parameters that will be reloaded. `vllm/config/model.py:393-410` `vllm/device_allocator/cumem.py:266-330`
- CUDA graph pools can be backed up to CPU during sleep and restored in place on wake. `vllm/config/model.py:407-409` [5e56e9af2a](https://github.com/vllm-project/vllm/commit/5e56e9af2aaede223a5f723cba88fa35999ac813)
- Model loaders expose `on_sleep`/`on_wake_up`/`reload_model` hooks so external weight state stays consistent with allocator sleep/wake. `vllm/model_executor/model_loader/base_loader.py:56-105` [afb35f85e7](https://github.com/vllm-project/vllm/commit/afb35f85e7e25720a9acb656d0b20b20d33ffcd0)
- `/sleep`, `/wake_up`, `/is_sleeping`, and `/release_kv_cache_memory` drive sleep levels. `vllm/entrypoints/serve/dev/sleep/api_router.py:26-65`

## 9. SGLang Implementation

- `create_offloader` selects V1 when `cpu_offload_gb > 0`, V2 when `offload_group_size > 0`, otherwise noop; V2 modes are `cpu` (default), `shm_cpu`, and `sharded_gpu`. `python/sglang/srt/layers/offloader.py:68-84`
- `OffloaderV1` is the budget-based simple path: it offloads whole parameters until the byte budget is reached, pins them, and restores them with a wrapped forward. `python/sglang/srt/layers/offloader.py:136-201`
- `OffloaderV2` is the SOTA latency-hiding path: it selects the last `num_in_group` modules of every group, runs copies on a dedicated `offload` stream, and prefetches `prefetch_step` modules ahead through hooks. `python/sglang/srt/layers/offloader.py:203-300` `python/sglang/srt/layers/offloader.py:324-386` [2600fc0d47](https://github.com/sgl-project/sglang/commit/2600fc0d47c97c2152678e23cb53d5077acd1585)
- The default V2 mode `cpu` stores in pinned CPU memory
  (`--offload-mode` defaults to `cpu` at
  `python/sglang/srt/arg_groups/fields/exec_.py:1285`); the experimental
  `shm_cpu` and `sharded_gpu` compatibility modes require TP=1 and a naive
  distributed rendezvous. `python/sglang/srt/layers/offloader.py:221-231`
  `python/sglang/srt/layers/offloader.py:426-466`
  `python/sglang/srt/layers/offloader.py:540-556`
- H2D copies are inlined during CUDA graph capture so the offloader does not isolate the copy stream from the graph. `python/sglang/srt/layers/offloader.py:360-380`
- Cached weights are preserved when a module is offloaded, avoiding a reload from checkpoint. `python/sglang/srt/layers/offloader.py:149-201`
- Attention-specific parameters such as the DSA indexer stay resident under CPU offload because they are needed on every decode step. `python/sglang/srt/layers/offloader.py:97-135`
- The opt-in memory saver (`--enable-memory-saver`) releases the `kv_cache` and `weights` regions by tag through `/release_memory_occupation` and restores them with `/resume_memory_occupation`; it asserts an idle engine, and `--enable-weights-cpu-backup` keeps weight state in CPU memory. `python/sglang/srt/arg_groups/fields/exec_.py:75-82` `python/sglang/srt/entrypoints/http_server.py:1618-1637` `docs/docs/advanced_features/sglang_for_rl.mdx:34-44` `docs/docs/advanced_features/sglang_for_rl.mdx:73-76`
- Paged experts keep only `K` routed experts per MoE layer on GPU and page the rest from pinned host memory; `--paged-experts-num-resident auto` sizes `K` next to the KV pool. `python/sglang/srt/arg_groups/fields/exec_.py:1177-1215` `python/sglang/srt/layers/moe/paged_experts/method.py:64-90` [8e7601ae4a](https://github.com/sgl-project/sglang/commit/8e7601ae4a48c1127afd1bcdccf0a0ad61dbf043) [8a0edcf799](https://github.com/sgl-project/sglang/commit/8a0edcf799d06bdee8832356d382495e7fb50f22)
- Residency is an LRU over expert slots; a step's distinct experts split into waves: resident first, then host rows, then disk reads. `python/sglang/srt/layers/moe/paged_experts/residency.py:1-80` [8e7601ae4a](https://github.com/sgl-project/sglang/commit/8e7601ae4a48c1127afd1bcdccf0a0ad61dbf043) [88a44c1adb](https://github.com/sgl-project/sglang/commit/88a44c1adb333412db119647c3da72079f8db5ff)
- An optional disk tier stores each layer's experts under `$SGLANG_CACHE_DIR/paged_experts`; experts not fitting the host budget are served from disk and later starts reuse the files. `python/sglang/srt/layers/moe/paged_experts/expert_cache.py:78-110` [b6e1401f2f](https://github.com/sgl-project/sglang/commit/b6e1401f2fb6ac7e5c4f611a462491b0fea8453b) [88a44c1adb](https://github.com/sgl-project/sglang/commit/88a44c1adb333412db119647c3da72079f8db5ff)
- The SSD `expert_pack` loader is a narrower offline variant: routed experts live in per-layer files and are streamed rather than pinned. `python/sglang/srt/model_loader/expert_pack_loader.py:1-10`

## 10. Comparison

vLLM offers UVA zero-copy for the simple budget-based fit path and group-based
prefetch with static slots and graph-safe custom ops for latency hiding.
SGLang offers a budget-based V1 and a group-based V2 (SOTA) with three storage
modes, plus expert-level paging that vLLM does not have. vLLM's default sleep
mode is an allocator-level suspend/resume with tagged offload/discard;
SGLang's sleep/wake analogue is the opt-in memory saver (release/resume memory
occupation), while `pause_generation` alone only pauses/retracts requests and
does not free weights (`python/sglang/srt/managers/scheduler.py:6941-6979`). Both
require the copy stream to participate in graph capture, solved with custom
ops in vLLM and inline H2D in SGLang.

## 11. Configuration / Compatibility

- vLLM: `--cpu-offload-gb`, `--offload-group-size`, `--offload-num-in-group`, `--offload-prefetch-step`, `--offload-backend`, `--enable-sleep-mode`, `--sleep-mode-backend`, `--sleep-mode-offload-cudagraph`. `vllm/config/offload.py:14-118` `vllm/config/model.py:393-410`
- SGLang: `--cpu-offload-gb`, `--offload-group-size`, `--offload-num-in-group`, `--offload-prefetch-step`, `--offload-mode` (usable set `cpu|shm_cpu|sharded_gpu`; the CLI field is not choice-restricted and also has a debug `meta` mode, `python/sglang/srt/arg_groups/fields/exec_.py:1285`); sleep/wake uses `--enable-memory-saver` with `--enable-weights-cpu-backup`; paged experts use `--enable-paged-experts`, `--paged-experts-num-resident`, `--paged-experts-enable-disk`, `--paged-experts-host-memory-gb`. `python/sglang/srt/arg_groups/fields/exec_.py:75-82` `python/sglang/srt/arg_groups/fields/exec_.py:1177-1215` `python/sglang/srt/arg_groups/fields/exec_.py:1261-1315`
- vLLM UVA needs a fast CPU-GPU interconnect; on unified memory pinning is disableable. SGLang V2 `shm_cpu`/`sharded_gpu` require TP=1. `vllm/model_executor/offloader/base.py:27-38` `python/sglang/srt/layers/offloader.py:215-228`

## 12. Failure Modes / Diagnostics

- **Throughput collapses after enabling offload** -> transfer-bound; check copy-stream utilization and `T_prefetch <= T_compute`, reduce offloaded bytes or raise prefetch depth.
- **HBM not actually freed** -> staging slots or pinned memory remain; compare `prefetch_step × layer_bytes` and host pinned bytes to the budget.
- **CUDA graph replay reads stale weights** -> copies captured outside the graph; vLLM requires the prefetch custom ops, SGLang inline H2D. `vllm/model_executor/offloader/prefetch.py:231-260` `python/sglang/srt/layers/offloader.py:360-380`
- **Paged-expert thrash** -> hit rate below the resident set; check router skew and raise `--paged-experts-num-resident`; disk reads add NVMe latency to the MoE step. `python/sglang/srt/layers/moe/paged_experts/residency.py:1-80`
- **Sleep mode unavailable** -> platform or KV connector lacks support; both are validated at config time. `vllm/config/model.py:704-710` `vllm/config/vllm.py:1359-1370`
- **Offloaded weights lost after wake** -> level-2 sleep discards parameters and requires a reload; check `on_wake_up`/`reload_model` ordering. `vllm/model_executor/model_loader/base_loader.py:56-105`
- **Memory-saver release rejected or state corrupted** -> called while requests are in flight; SGLang asserts an idle engine before releasing `kv_cache`/`weights`. `docs/docs/advanced_features/sglang_for_rl.mdx:73-76`

## 13. Performance Evidence

No measured numbers were produced; every value is `待验证`.

| gpu | dtype | shape | metric | value | source |
|---|---|---|---|---|---|
| any | BF16 | dense layer offload | TPOT delta | 待验证 | this protocol |
| any | BF16 | MoE K/E resident | expert hit rate | 待验证 | `residency.py` |
| any | FP8 | prefetch step 1 vs. 2 | HBM freed vs. stall | 待验证 | `prefetch.py` |
| any | BF16 | sleep level 1/2 | wake latency | 待验证 | `cumem.py` |

Protocol: fix model, batch, and context; compare TTFT/TPOT and HBM freed
against no offload; record copy bandwidth, prefetch stall time, expert hit
rate. Submit-message numbers are `提交口径`.

## 14. Related Mechanisms

- `../weight-memory/weight-loading.md` — populates the offload backing store.
- `../weight-memory/gpu-memory-planning.md` — decides how much HBM remains after residency.
- `../moe/expert-load-balance.md` — changes expert placement and paging locality.
- `../graph-compile/cuda-graph.md` — requires graph-safe copy scheduling.
- `../kv-cache-state/cache-offload-tiering.md` — the same tiering idea for KV.

## 15. Sources

- vLLM: `vllm/config/offload.py`, `vllm/model_executor/offloader/` (`base.py`, `uva.py`, `prefetch.py`), `vllm/device_allocator/cumem.py`, `vllm/entrypoints/serve/dev/sleep/api_router.py`.
- SGLang: `python/sglang/srt/layers/offloader.py`, `python/sglang/srt/layers/moe/paged_experts/`, `python/sglang/srt/arg_groups/fields/exec_.py`.
- Pins: vLLM `df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3`; SGLang `49c9d75462ff8b7192c20f117bbd861d4dffd3ad`.
