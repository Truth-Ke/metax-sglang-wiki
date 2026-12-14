---
id: mechanism.weight-memory.loading
type: mechanism
domain: weight-memory
family: weight-loading
title: Weight Loading
aliases: [model loading, checkpoint loading, cold start, weight preload]
frameworks: [vllm, sglang]
phases: [cross-phase]
bottlenecks: [cpu, hbm-capacity, network]
scope: [rank-group, engine, replica]
model_patterns: [dense, moe, hybrid]
priority: P1
verified_at: '2026-12-03'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: A 100B-parameter BF16 checkpoint is ~200 GB that every new replica, restart, or scale-out must move from storage to HBM before the first request.
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# Weight Loading

## 1. Problem

A 100B-parameter BF16 checkpoint is ~200 GB that every new replica, restart,
or scale-out must move from storage to HBM before the first request. The
symptom is a multi-minute `/health` gap, saturated NFS/Lustre, uneven rank
completion under TP/EP, or host-RAM OOM while the GPU is idle. This is the
one-time/restart path from checkpoint bytes to kernel-ready tensors, not KV
loading or runtime weight offload.

## 2. First Principles

```
T_load ≈ max(B_read/BW_storage, B_h2d/BW_host_to_device, T_quant_pack)
         + T_serial_fixup
```

`B_read` is checkpoint bytes a rank actually reads: TP divides most tensors
but replicates norms/embeddings; EP without filtering makes every rank read
every expert. Filtering attacks `B_read`, prefetch attacks `BW_storage`,
multi-threading attacks latency, and they compose only if they do not fight
for one I/O queue. A checkpoint that fits host RAM costs RAM bandwidth on the
second read; checkpoint size vs. host RAM is the first sizing question, and
loaded bytes feed the KV budget in `../weight-memory/gpu-memory-planning.md`.

## 3. Mechanism

Stream a checkpoint as `(name, CPU tensor)` pairs, decide per name whether the
local rank needs it, and hand survivors to `weight_loader`, which slices and
copies into pre-allocated device parameters. The invariant is bounded peak
host memory (a streaming window, not the whole checkpoint) and skipping work
before bytes are read. Every feature is a policy on four knobs: which
files/names to read, how to read them, where to get them from, and what to do
after arrival.

## 4. Algorithm / Dataflow

1. Resolve path/revision and index; choose safetensors vs. `.bin`, enumerate shards.
2. Optionally stage shards into the OS page cache with background threads.
3. Iterate tensors: lazy mmap faults pages on access; eager reads whole files.
4. Filter names before materialization: unused weights, non-local experts, LM-only shards under encoder-only, MTP layers.
5. Yield CPU tensors to `model.load_weights`; per-parameter loaders slice for TP/EP and copy to device, possibly on a copy stream.
6. Quantize/pack/tie, release transient buffers, optionally drop page cache.

Prefetch completion is optional/asynchronous; H2D copies synchronize with the
default or a dedicated stream; post-load quantization may synchronize before
the KV budget is measured.

## 5. Data Structures / Tensor Layout

- **Safetensors shard**: JSON header of name/dtype/shape/offsets plus payload; mmap exposes payload without copying.
- **Index JSON**: tensor -> shard, so shards holding no wanted tensor are never opened.
- **Weight stream**: `(name, Tensor)` in checkpoint naming; `weight_loader` owns fused/sharded parameter layout.
- **Per-rank shard**: `model-rank-{rank}-part-{part}.safetensors`; each rank reads only its slice.
- **IPC/VMM cache**: post-processed tensors as CUDA IPC handles or VMM allocations passed as file descriptors.
- **Expert pack**: routed experts in per-layer files, separate from dense weights.

## 6. Cost Model

- **Compute**: online quantization/repacking scales with parameter count.
- **Memory**: host staging = in-flight shards × shard size (whole checkpoint under eager); device peak = final weights plus quant buffers.
- **Communication**: storage read plus H2D; remote loading substitutes network for disk.
- **When it helps**: large checkpoints on network storage, repeated restarts, EP with mostly non-local experts, multi-node starts reading the same shards.
- **When it does not**: models already in page cache, local NVMe single GPU, or post-load quantization dominating.

## 7. When It Helps / When It Does Not

- **EP filtering** helps when `local_experts/total_experts` is small; EPLB filters against the initial placement and is safe, while elastic EP disables the filter because its placement changes at runtime.
- **Prefetch** helps on NFS/Lustre when the checkpoint fits host RAM; hurts when prefetch threads compete with the loader.
- **Multi-thread** helps on local NVMe with many shards; hurts on shared network storage by multiplying queue pressure.
- **Presharded** helps repeated starts with fixed TP/PP/quant; invalidated by a parallelism or quantization change.
- **IPC weight cache** helps restarts of the same model on the same GPU; it does not help first start and can pin GPU memory in the daemon.

## 8. vLLM Implementation

- `BaseModelLoader.load_model` builds the model on target device, streams `get_all_weights()`, runs `process_weights_after_loading`, and releases transients. `vllm/model_executor/model_loader/base_loader.py:134-195`
- `_prepare_weights` handles sharded vs. consolidated safetensors, index filtering, `.bin` fallback, and duplicate-shard rejection; `_get_weights_iterator` dispatches per `--load-format`. `vllm/model_executor/model_loader/default_loader.py:152-411`
- Default safetensors iteration mmaps with `safe_open`; `eager` reads whole files and `torchao` reconstructs tensor subclasses. `vllm/model_executor/model_loader/weight_utils.py:1150-1198`
- Auto-prefetch turns on for NFS/Lustre when the checkpoint is at most 90% of available RAM; prefetch threads/block size are configurable, and warming every node's page cache is deliberate. `vllm/model_executor/model_loader/weight_utils.py:1086-1147` `vllm/config/load.py:86-94` [a93a53f8a1](https://github.com/vllm-project/vllm/commit/a93a53f8a1302c992ad185e70c6ab4affe43c4d7)
- The default strategy is lazy mmap; `eager` is the recommended strategy on network filesystems, and `prefetch` warms the page cache for high-latency storage. `vllm/config/load.py:64-85`
- Multi-thread loading submits whole shards to a thread pool with `num_threads` workers. `vllm/model_executor/model_loader/weight_utils.py:1201-1233` [43d9ad03ba](https://github.com/vllm-project/vllm/commit/43d9ad03ba8584547537da71aee3e1810a0abbfd)
- Under EP, `--enable-ep-weight-filter` skips non-local `.weight`/`.weight_packed` tensors before reading while keeping scale/metadata tensors for backends that need global scales; it is EPLB-aware and disables itself for elastic EP. `vllm/model_executor/model_loader/ep_weight_filter.py:102-119` `vllm/model_executor/model_loader/default_loader.py:463-555` [821eb80c0d](https://github.com/vllm-project/vllm/commit/821eb80c0d9c3eec0201fda21dbeead83b6ac1fc) [2f8c840032](https://github.com/vllm-project/vllm/commit/2f8c840032c6f72c195113f8e37eaf99e428d682)
- `--mm-encoder-only` drops shards containing only language-model weights. `vllm/model_executor/model_loader/default_loader.py:315-331`
- InstantTensor is the GPU-side fast-start path: distributed loading with pipelined prefetch and direct I/O; fastsafetensors is the GPU Direct Storage iterator. `vllm/model_executor/model_loader/weight_utils.py:1355-1441` `vllm/model_executor/model_loader/__init__.py:39-67` `docs/models/extensions/instanttensor.md:1-14` `docs/models/extensions/fastsafetensor.md:1-6` [8c29042bb9](https://github.com/vllm-project/vllm/commit/8c29042bb98e79546576ff1a46c9def863046258)
- `sharded_state`/`runai_streamer_sharded` read pre-sharded checkpoints for a fixed TP/PP/quant layout, and `runai_streamer` streams safetensors from network or object storage. `vllm/model_executor/model_loader/sharded_state_loader.py:30` `vllm/model_executor/model_loader/runai_streamer_loader.py:123`
- `tensorizer` is a compatibility path for checkpoints already serialized by its separate script; it is not the default, pre-sharded, or restart path. `vllm/config/load.py:47-49` `vllm/model_executor/model_loader/tensorizer_loader.py:42` `docs/models/extensions/tensorizer.md:1-10`
- `pt` loads `*.pt` checkpoints and `npcache` the legacy `*.bin` cache format;
  `auto` falls back to `.bin` only when no safetensors file exists. `vllm/model_executor/model_loader/default_loader.py:189-205`
- The `ipc_cache` loader maps post-quantized weights from a local preload daemon (`vllm preload`) over CUDA IPC/VMM; the model is built on the meta device. `vllm/model_executor/model_loader/weight_cache/ipc_loader.py:66-110`
- The ModelExpress format is the weight-update path: it installs immutable weight versions published through ModelExpress, not a cold-start recommendation. `vllm/model_executor/model_loader/modelexpress_loader.py:36` `docs/training/weight_updates/engines/modelexpress.md:1-14`

## 9. SGLang Implementation

- `DefaultModelLoader.load_model` builds the model and calls `load_weights_and_postprocess` (`python/sglang/srt/model_loader/loader.py:1053-1081`, `:1084-1086`), which runs `model.load_weights` at `:1119` and then `quant_method.process_weights_after_loading` (`:1135-1146`); loaders that bypass `model.load_weights` call the fallback `post_load_weights` helper (`:341-348`).
- `_prepare_weights` mirrors index/consolidated/fallback rules; `_get_weights_iterator` adds MTP safetensors when needed (`python/sglang/srt/model_loader/loader.py:671-677`), and the format set includes `presharded`, `expert_pack`, `remote_instance`, `fastsafetensors`, and `runai_streamer`. `python/sglang/srt/model_loader/loader.py:526-649` `python/sglang/srt/configs/load_config.py:28-51`
- The default `auto`/safetensors path uses the bounded multithread iterator; `--weight-loader-prefetch-checkpoints` is recommended on NFS/Lustre, InstantTensor and fastsafetensors are the GPU-side fast-start paths, and `runai_streamer` is the object-storage/SSD streamer. `docs/docs/advanced_features/model_loading.mdx:10` `docs/docs/advanced_features/model_loading.mdx:42-51` `docs/docs/advanced_features/model_loading.mdx:232-233` `docs/docs/advanced_features/object_storage.mdx:41-61`
- Safetensors defaults to the buffered multi-thread iterator (`enable_multithread_load` true), with a sliding window bounded by `max_inflight_bytes`. `python/sglang/srt/model_loader/loader.py:661-775` `python/sglang/srt/model_loader/weight_utils.py:1558-1660` [2e7bdf77a2](https://github.com/sgl-project/sglang/commit/2e7bdf77a2df45cab8fdede7d67930b07748c750)
- When coordinated prefetch is active the loader falls back to single-threaded loading to avoid I/O oversubscription unless multi-threading is explicit. `python/sglang/srt/model_loader/loader.py:716-744`
- Coordinated prefetch distributes shard prefetch across local ranks on each node and exposes a cancellable, waitable handle. `python/sglang/srt/model_loader/weight_utils.py:1177-1327` [04a53955b9](https://github.com/sgl-project/sglang/commit/04a53955b98ec0d50f90fb5ad216cf3df4a45ee9)
- InstantTensor has its own iterator. `python/sglang/srt/model_loader/weight_utils.py:1378-1497`
- `presharded` dumps per-rank/per-tensor shards with deduplication after a first load; later starts skip re-quantization/re-sharding. `sharded_state` reads per-rank state dicts directly. `python/sglang/srt/model_loader/loader.py:1782` `python/sglang/srt/model_loader/loader.py:1596-1610` [659d349b61](https://github.com/sgl-project/sglang/commit/659d349b61724f8eb368df2b96c8adce0f6396c6)
- The weight-cache daemon shares post-processed weights over `torch_ipc` or `vmm_fd`; client mode falls back to disk only when the socket is absent. `python/sglang/srt/weight_cache/ipc_loader.py:90-113` `python/sglang/srt/arg_groups/fields/model.py:422-460` [f9c14e6bd4](https://github.com/sgl-project/sglang/commit/f9c14e6bd4e17653ed2727c94010aa02ee84d794)
- `remote_instance` loads from another live engine instead of checkpoint storage. `python/sglang/srt/model_loader/loader.py:3211`
- `expert_pack` is a narrow compatibility path for DeepSeek-V4-Flash MXFP4 and text-only Kimi-K3 GGUF checkpoints on SSD; routed experts are stored separately. `python/sglang/srt/model_loader/expert_pack_loader.py:1-10`

## 10. Comparison

vLLM's SOTA default is lazy safetensors with automatic NFS/Lustre prefetch,
with `eager` recommended on network filesystems; SGLang's is the bounded
multi-thread iterator with opt-in coordinated prefetch recommended on
NFS/Lustre. Both add GPU-side fast starts (InstantTensor, fastsafetensors), a
runai streamer, and a restart daemon (`ipc_cache`/`vllm preload` vs.
`weight_cache_mode`); both expose pre-sharded loading (`sharded_state`; SGLang
also persists a `presharded` dump). vLLM filters non-local experts at read
time; SGLang keeps them in host/disk tiers or an expert pack. Tensorizer,
`pt`, and `npcache` remain compatibility formats, not the default path.

## 11. Configuration / Compatibility

- vLLM: `--load-format`, `--safetensors-load-strategy` (`lazy|eager|prefetch|torchao`), prefetch thread/block-size flags, `--model-loader-extra-config` (`enable_multithread_load`, `num_threads`), `--enable-ep-weight-filter`, `--mm-encoder-only`. `vllm/config/load.py:29-105` `vllm/config/parallel.py:317`
- SGLang: `--load-format`, `--model-loader-extra-config` (`enable_multithread_load`, `num_threads`, `max_inflight_bytes`), `--weight-loader-disable-mmap`, `--weight-loader-prefetch-checkpoints`, `--weight-loader-drop-cache-after-load`, and `--weight-cache-mode/socket/transport`. `python/sglang/srt/arg_groups/fields/model.py:344-365` `python/sglang/srt/arg_groups/fields/model.py:422-460` `docs/docs/advanced_features/model_loading.mdx:225-243`
- Quantized checkpoints need a layout-aware loader: online quantization runs in the loader; pre-quantized AWQ/GPTQ/FP8/MXFP4 metadata changes names and packing.

## 12. Failure Modes / Diagnostics

- **Stale/mismatched shard set** -> duplicate or missing tensors; check the index and duplicate-shard filter. `vllm/model_executor/model_loader/default_loader.py:267-298` `python/sglang/srt/model_loader/loader.py:603-649`
- **Host OOM during load** -> eager mode or unbounded multi-thread window; lower in-flight bytes, disable eager, prefetch only if it fits RAM.
- **NFS saturation/uneven finish** -> every rank reads every shard; use coordinated prefetch, per-rank shards, or EP filtering.
- **EP filter drops needed tensors** -> accuracy collapse or missing scale; non-`.weight` tensors are kept and elastic EP disables the filter. `vllm/model_executor/model_loader/ep_weight_filter.py:102-119`
- **Weight-cache fallback masks a broken daemon** -> SGLang falls back only when the socket is absent; refused connections/config mismatch are errors. `python/sglang/srt/weight_cache/ipc_loader.py:100-112`
- **Presharded dump invalid after config change** -> re-dump for the new TP/quant layout.

## 13. Performance Evidence

No measured numbers were produced; every value is `待验证`.

| gpu | dtype | shape | metric | value | source |
|---|---|---|---|---|---|
| any | BF16 | 100B+ on NFS | cold-start seconds | 待验证 | this protocol |
| any | BF16 | EP=8, 64 experts | bytes read/rank | 待验证 | `ep_weight_filter.py` |
| any | BF16 | checkpoint < host RAM | second-load seconds | 待验证 | `vllm/model_executor/model_loader/weight_utils.py:1086` |
| any | FP8 | online-quantized | quant seconds | 待验证 | `vllm/model_executor/model_loader/base_loader.py:180` |

Protocol: same model/GPU count, cold vs. warm page cache; record
`time_to_health`, block-device bytes read, peak host RSS, peak device memory.
Submit-message speedups are `提交口径` until reproduced this way.

## 14. Related Mechanisms

- `../weight-memory/gpu-memory-planning.md` — uses load peaks to size KV.
- `../weight-memory/weight-residency-offload.md` — runtime weight paging.
- `../quantization/weight-quantization.md` — checkpoint layout/packing.
- `../parallelism/expert-parallelism.md` — which expert shards a rank needs.
- `../kv-cache-state/prefix-cache.md` — the other large reusable startup object.

## 15. Sources

- vLLM: `vllm/config/load.py`, `vllm/model_executor/model_loader/` (`base_loader.py`, `default_loader.py`, `weight_utils.py`, `ep_weight_filter.py`, `weight_cache/ipc_loader.py`).
- SGLang: `python/sglang/srt/model_loader/`, `python/sglang/srt/weight_cache/`, `python/sglang/srt/configs/load_config.py`, `python/sglang/srt/arg_groups/fields/model.py`.
- Pins: vLLM `df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3`; SGLang `49c9d75462ff8b7192c20f117bbd861d4dffd3ad`.
