---
id: mechanism.kv-cache-state.recurrent
type: mechanism
domain: kv-cache-state
family: recurrent-state
title: Recurrent State Pool
aliases: [Mamba state pool, SSM state, GDN/KDA state, state checkpoint pool]
frameworks: [vllm, sglang]
phases: [prefill, decode, cross-phase]
bottlenecks: [hbm-capacity, hbm-bandwidth, synchronization, cache-miss]
scope: [engine, gpu]
model_patterns: [linear, hybrid]
priority: P1
verified_at: '2026-12-03'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: Mamba2, Gated DeltaNet and KDA carry a fixed-size state per request instead of per-token KV.
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# Recurrent State Pool

## 1. Problem

Mamba2, Gated DeltaNet and KDA carry a fixed-size state per request instead of
per-token KV. The state grows O(1) per request, not with context, but it is
mutated in place every step, cannot be paged token-by-token, and is only
reusable at an exact sequence position. The operator sees concurrency capped by
the number of state slots rather than by KV bytes, stale state after a prefix
hit, or a wrong state after preemption. The pool must allocate one slot per
in-flight request, snapshot it at checkpoint boundaries, copy it on reuse, and
free it exactly once.

## 2. First Principles

- State bytes per request: `sum(numel * dtype_bytes)` over conv and SSM tensors;
  conv is `conv_dim * (kernel - 1)`, SSM shape varies by model.
- State summarizes the whole prefix at a point, so reuse requires the exact
  token boundary where the snapshot was taken.
- Checkpoint spacing `K` costs `state_bytes` each but bounds replay to `K`
  tokens; `K* ~ sqrt(2 * state_bytes / prefill_per_token)`.
- A request mutates its slot in place, so reuse needs copy-on-write into a
  private slot; sharing corrupts both.
- Slot 0 is a padding slot for CUDA-graph dummy batches and must never carry a
  live state.

## 3. Mechanism

A state pool is an array of slots, one per concurrent request. Admission takes
a slot with the request row; the forward writes state into it each step. At
chosen boundaries the slot is copied to a checkpoint store keyed by the prefix
fingerprint, and the radix tree records the checkpoint as a node value. A prefix hit at a checkpoint copies the stored
state into the request's private slot (copy-on-write) instead of replaying the
prefix; a hit away from a checkpoint replays from the nearest earlier one. A
slot returns to the free pool at finish or after a failed retraction.

## 4. Algorithm / Dataflow

1. Admit: take a request row and one state slot; clear it (or mark it needing
   clear) so stale bytes never leak into the first step.
2. Prefill/decode: write conv/temporal state in place; it is per-request
   scratch, never shared.
3. Checkpoint: at a block/grid boundary, copy the slot to a checkpoint slot
   (device or host) and publish it with the token position.
4. Match: a prefix hit reports the deepest valid state boundary; the tree
   stores the corresponding checkpoint value.
5. Copy-on-write: the request copies the matched checkpoint into its own slot,
   on the forward stream, before reading it.
6. Replay: if full KV extends past the state boundary, replay the gap from the
   checkpoint (or recompute) and update the state.
7. Free: return the slot, release the checkpoint reference, and clear the
   request's state fields.

## 5. Data Structures / Tensor Layout

- vLLM `MambaSpec`: `shapes`, `dtypes`, `state_alignment`, optional
  `page_size_padded`, `mamba_type`, `tokens_per_state = -1` (one state per
  block). State bytes are the sum of aligned tensor sizes.
  `vllm/v1/kv_cache_interface.py:551-589`.
- vLLM `MambaManager`: per-request block table, `last_state_block_idx`,
  `_checkpoints`, `_mid_block_states`, `_producer_partial_tail_reqs`, tip
  chains and the `_decode_resume_blocks` map.
  `vllm/v1/core/single_type_kv_cache_manager.py:1852-2012`.
- vLLM block budget: prefix caching needs 2 blocks (previous state copied
  from, current state) plus `decode_hold` when the common grid is coarser than
  the Mamba block, plus speculative and prefill checkpoint blocks.
  `vllm/v1/core/single_type_kv_cache_manager.py:1878-1920`.
- vLLM sparse retention: `reachable_block_mask` marks segment boundaries and
  reachable replay/shared-prefix boundaries; other states are not cached.
  `vllm/v1/core/single_type_kv_cache_manager.py:2086-2168`.
- SGLang `MambaPool.State`: `conv: List[tensor]`, `temporal: tensor`, optional
  ReplaySSM rings (`replayssm_d`, `replayssm_k`, `replayssm_g`, raw v/k, beta).
  `python/sglang/srt/mem_cache/memory_pool.py:628-672`.
- SGLang `SpeculativeState` adds `intermediate_ssm`, `intermediate_conv_window`
  and lossless tuple rings. `python/sglang/srt/mem_cache/memory_pool.py:674-700`.
- SGLang slot layout is `[num_mamba_layers, size + 1, ...]` per state tensor;
  the `+1` is padding slot 0. `python/sglang/srt/mem_cache/memory_pool.py:850-900`.
- SGLang `HybridReqToTokenPool` binds each request row to a state slot:
  `mamba_map`, `mamba_pool`, `mamba_allocator`, `mamba_ckpt_pool`, ping-pong
  fields and `get_mamba_indices`/`translate_mamba_indices`.
  `python/sglang/srt/mem_cache/memory_pool.py:1573-1912`.
- SGLang checkpoint pool: `mamba_checkpoint_pool.py` holds saved states; the
  int8 variant halves their footprint.
  `python/sglang/srt/mem_cache/mamba_checkpoint_pool.py`.

## 6. Cost Model

- Pool: `state_slots * state_bytes`; concurrency is capped by `state_slots`
  even when KV pages remain.
- Checkpoints: `num_checkpoints * state_bytes` on device or host; int8 roughly
  doubles capacity at the same budget.
- Replay: `prefill(gap)`, gap <= checkpoint spacing.
- Copy-on-write: one state-sized D2D copy per hit, cheaper than replay.
- Host round trip: `2 * state_bytes` per offload/restore.

## 7. When It Helps / When It Does Not

Helps for linear/hybrid models with multi-turn or shared-prefix traffic, where
a checkpoint turns a long replay into a copy. It does not help when prefixes
are unique, when checkpoint memory rivals KV, or when the state cannot be
snapshotted mid-sequence (no-buffer mode caches only the sequence-end state).
Speculative decoding needs extra draft slots/rings and can dominate the pool.

## 8. vLLM Implementation

- Mamba2 support introduced the state spec, the state block and the manager.
  [a89209b78d](https://github.com/vllm-project/vllm/commit/a89209b78de0aa3d47a684a34861336d3ba7c0fe)
  `vllm/v1/core/single_type_kv_cache_manager.py:1852-1900`
- vLLM has no `mamba_cache_mode`; sparse retention is the single policy, selected
  by `prefix_cache_retention_interval`.
  [9a4930a797](https://github.com/vllm-project/vllm/commit/9a4930a797846e4d57af7f72df20d82acaeb9c10)
  `vllm/config/cache.py:289-295`
- Decode-crossed Mamba boundary states are retained under sparse retention so
  a multi-turn request resumes from a state it actually crossed.
  [52767604d0](https://github.com/vllm-project/vllm/commit/52767604d08f5d3a2a3367b46b74e419492cbe90)
  `vllm/v1/core/single_type_kv_cache_manager.py:2604-2700`
- Decode states are retained at common cache-block boundaries (LCM of all
  groups' block sizes) so every component can resume at the same point.
  [8e7295ed44](https://github.com/vllm-project/vllm/commit/8e7295ed44dff65818bec6402bf88ace78dafedb)
  `vllm/v1/core/single_type_kv_cache_manager.py:1893-1911`, `:2150-2200`
- Invariant: a state block's token count names its exact done position, so a
  decode resume cannot read a later state.
  [35e0e3c65c](https://github.com/vllm-project/vllm/commit/35e0e3c65cdda1183cdfdc381cc17fc324702f6d)
  `vllm/v1/core/single_type_kv_cache_manager.py:2590-2602`
- P/D loads are cut at the Mamba checkpoint, so a transfer never sends tail KV
  that has no matching state. [da6aefd315](https://github.com/vllm-project/vllm/commit/da6aefd315917ba2f8c68f11badddd719ecec8e7)
  `vllm/v1/core/kv_cache_manager.py:936-948`,
  `vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_scheduler.py:421-443`
- Budget rule: `2 + decode_hold + speculative + prefill_checkpoint` blocks per
  request when prefix caching is on; `1 + speculative` otherwise.
  `vllm/v1/core/single_type_kv_cache_manager.py:1878-1920`.
- Retention interval semantics: `None` dense, `0` only reachable boundaries,
  `>0` one state per segment. `vllm/config/cache.py:289-295`.
- Mamba block size and dtype are separate knobs; a block size must satisfy the
  prefix hash alignment. `vllm/config/cache.py:307-322`
  `vllm/v1/core/kv_cache_coordinator.py:600-613`.

## 9. SGLang Implementation

- Qwen3-Next support introduced `MambaPool`, `HybridReqToTokenPool` and the
  request-row-to-state-slot binding used by hybrid models.
  [30c6e1f569](https://github.com/sgl-project/sglang/commit/30c6e1f56967957615f4402b17e1ce6e15d63785)
  `python/sglang/srt/mem_cache/memory_pool.py:613-760`
- Slot 0 is skipped so a dummy/padded request never writes a live state.
  [72f790bf6f](https://github.com/sgl-project/sglang/commit/72f790bf6f1fee2b31bd80a6652976fda9d9c3ce)
  `python/sglang/srt/mem_cache/memory_pool.py:850-900`
- The `+1` padding slot is reserved in the memory-budget solve, so the pool
  cannot be sized to a value that overcommits HBM.
  [59ef3b15cc](https://github.com/sgl-project/sglang/commit/59ef3b15cc86eb64c48cd5e687a95dbefb872a29)
  `python/sglang/srt/mem_cache/kv_cache_configurator.py:3949-4053`
- The pool is sized per pipeline stage, not per whole model.
  [2fc557254b](https://github.com/sgl-project/sglang/commit/2fc557254b3aaf539e80266e52a6d1e1f8da9980)
  `python/sglang/srt/mem_cache/kv_cache_configurator.py:3867-3876`
- Mamba radix-cache support for the overlap scheduler made the state slot part
  of the overlapped batch lifecycle.
  [e61dabf5e4](https://github.com/sgl-project/sglang/commit/e61dabf5e4c336844198c7b6224e84e16b8f489f)
  `python/sglang/srt/mem_cache/memory_pool.py:1861-1912`
- The int8 checkpoint pool stores radix-cached linear-attention states in int8
  for about 2x cached-prefix capacity at fixed memory.
  [3340f4e3da](https://github.com/sgl-project/sglang/commit/3340f4e3dae66807abbbe3acaa3ebc1174a1eb7c)
  `python/sglang/srt/mem_cache/mamba_checkpoint_pool.py`
- `MambaPool.copy_from`/`clear_slots` are the slot-to-slot and slot-clear
  primitives; `get_cpu_copy`/`load_cpu_copy` move a slot to host and back.
  `python/sglang/srt/mem_cache/memory_pool.py:1342-1470`.
- `reset_for_retract` clears every state field together with the row, so a
  retracted request cannot reuse a stale slot.
  `python/sglang/srt/managers/req.py:257-291`.
- Sizing knobs: `--max-mamba-cache-size` (slots) and
  `--mamba-full-memory-ratio` (state bytes vs full KV); the configurator
  derives the slot count from whichever is set.
  `python/sglang/srt/arg_groups/fields/schedule.py:253-272`,
  `python/sglang/srt/mem_cache/kv_cache_configurator.py:3737-3760`.

## 10. Comparison

vLLM treats state as a special KV block type: one state per block, a block
table with null interior entries, checkpoints retained under a sparse mask.
SGLang treats state as a separate per-request slot pool bound to the request
row, with ping-pong buffers and an optional compressed checkpoint pool. vLLM's
checkpoint identity is a block hash chain; SGLang's is a radix node with a
Mamba value. vLLM sizes state blocks from the shared `num_blocks` pool; SGLang
sizes slots from a separate ratio/budget.

## 11. Configuration / Compatibility

- vLLM: `--mamba-block-size` (requires prefix caching), `--mamba-cache-dtype`,
  `--mamba-ssm-cache-dtype`, `--prefix-cache-retention-interval`,
  `--enable-mamba-shared-prefix-checkpoint`, `--replayssm-buffer-len`;
  `vllm/config/cache.py:289-340`.
- SGLang: `--max-mamba-cache-size`, `--mamba-full-memory-ratio`,
  `--mamba-radix-cache-strategy`, `--mamba-track-interval`,
  `--enable-int8-mamba-checkpoint`, `--int8-mamba-ckpt-size`;
  `python/sglang/srt/arg_groups/fields/schedule.py:253-272`,
  `python/sglang/srt/arg_groups/fields/exec_.py:615-680`.
- Draft state needs its own slots/rings; P/D must carry state as its own
  `StateType.MAMBA` component or decode starts without it.

## 12. Failure Modes / Diagnostics

- Concurrency below KV capacity -> state slots exhausted; raise
  `--max-mamba-cache-size` or lower `--mamba-full-memory-ratio`.
- Output diverges after a prefix hit -> state copied from a checkpoint at a
  different token position; compare the checkpoint token count with the hit
  length.
- State leak across requests -> slot cleared/COW not executed; inspect
  `mamba_needs_clear` and `mamba_cow_src_index`.
- Dummy batch writes slot 0 -> padding-slot invariant broken; check the
  `+1` reservation and slot-0 skip.

## 13. Performance Evidence

No measured number is recorded. The int8 checkpoint commit's "~2x capacity" is
a 提交口径 (no gpu/dtype/shape/metric/value); the effect is 待验证.
## 14. Related Mechanisms

- uses: `mechanism.kv-cache-state.hybrid-state` (component validity),
  `mechanism.kv-cache-state.lifecycle` (slot ownership).
- extends: `mechanism.kv-cache-state.prefix-cache` with state checkpoints.
- used by: `mechanism.kv-cache-state.transfer` (state),
  `mechanism.speculative-decoding.runtime` (draft state).
## 15. Sources

- Pinned code: `vllm/v1/core/single_type_kv_cache_manager.py`,
  `vllm/v1/kv_cache_interface.py`, `vllm/config/cache.py`;
  `python/sglang/srt/mem_cache/memory_pool.py`, `.../mamba_checkpoint_pool.py`,
  `python/sglang/srt/managers/req.py`.
- Tests/docs: `tests/v1/attention/test_mamba_align_block_table.py` and vLLM
  `docs/design/prefix_caching.md`; SGLang
  `test/registered/mem_cache/test_int8_checkpoint_store.py`,
  `docs/docs/advanced_features/hicache_design.mdx`.
