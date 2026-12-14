---
id: mechanism.adapter-serving.isolation
type: mechanism
domain: adapter-serving
family: tenant-isolation
title: Tenant Isolation
aliases: [multi-tenant LoRA, adapter fairness, cache isolation]
frameworks: [vllm, sglang]
phases: [cross-phase]
bottlenecks: [hbm-capacity, queueing, cache-miss]
scope: [frontend, replica, cluster]
model_patterns: [dense, moe]
priority: P2
verified_at: '2026-12-02'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: Several tenants share one base model and a pool of adapters.
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# Tenant Isolation

## 1. Problem

Several tenants share one base model and a pool of adapters. Without isolation,
tenant A's prompt can hit tenant B's prefix cache, a tenant with many adapters
can evict everyone else's, and one tenant's long generations can starve another
adapter's requests. The operator sees cross-tenant output leakage, unfair TTFT
between tenants, and adapter thrash caused by one noisy tenant. Isolation
combines cache namespacing, adapter access control, quotas, and anti-starvation
scheduling.

## 2. First Principles

Isolation is a namespace problem plus a scheduling problem. The cache key must
include every tenant-controlled dimension that changes the KV: adapter identity,
cache salt, and multimodal identity. If two requests share a key, they share KV
and can leak. Fairness is a max-min objective over tenants: allocate slots or
batch space so the minimum tenant throughput is maximized, which requires
per-tenant accounting. Perfect isolation (one pool per tenant) maximizes
fairness but wastes capacity; sharing maximizes utilization but needs
namespacing and quotas.

## 3. Mechanism

Put adapter id and a tenant salt into every cache key, so identical tokens under
different tenants or adapters are distinct blocks. Authenticate adapter
management separately from inference, and refcount adapters so an unload cannot
race an in-flight request. Bound the global adapter registry, and when slots are
full, pick a victim that does not starve a waiting tenant: prefer draining an
adapter whose requests are about to finish, never a pinned one. Quotas can be
enforced as per-tenant request or token caps at the frontend.

## 4. Algorithm / Dataflow

1. Authenticate the request; resolve tenant id and requested adapter.
2. Build the cache namespace: adapter name/path, cache salt, multimodal ids.
3. Resolve the adapter in the registry; acquire a reference before dispatch.
4. Schedule; if the adapter set for the batch is full, either skip the request or drain a victim adapter.
5. On completion, release the reference; an unload waits for zero references.
6. On registry overflow, evict LRU unpinned adapters, excluding pinned ones.
7. On unload, wait for in-flight forwards, zero the slot, and broadcast to all ranks.

Step 2 is the isolation boundary; steps 4 and 6 are the fairness decisions.

## 5. Data Structures / Tensor Layout

- vLLM cache extra keys: `("lora", name, path)` plus `("cache_salt", salt)` on the first block.
  `vllm/v1/core/kv_cache_utils.py:630-647,677-710`
- vLLM adapter identity: `LoRARequest(lora_name, lora_int_id, lora_path)`;
  equality uses `(name, int_id)`, and global uniqueness is documented as not enforced. `vllm/lora/request.py:15-70`
- SGLang request namespace: `extra_key` includes `lora_id`; `cache_salt` is a
  separate field. `python/sglang/srt/managers/req.py:444-452`
- SGLang registry: `OrderedDict[LoRARef]` plus per-id `ConcurrentCounter`;
  `acquire` moves to MRU and increments, `release` decrements, `wait_for_unload`
  waits for zero. `python/sglang/srt/lora/lora_registry.py:171-319`
- SGLang `LoRADrainer` state: starving adapters, victim adapter, anchor request
  remaining tokens. `python/sglang/srt/lora/lora_drainer.py:40-139`

## 6. Cost Model

- Memory: each tenant's adapters and KV are additive; salts prevent sharing,
  which lowers hit rate but protects isolation.
- Scheduling: a per-tenant quota bounds that tenant's queue occupancy; unused quota is wasted unless reallocated.
- Fairness: drain/refcount bookkeeping is O(adapters) per step, negligible.
- When it helps: multi-tenant SaaS with per-tenant adapters or data domains.
- When it does not: a single tenant, or tenants that intentionally share a corpus and want cross-tenant cache hits.

## 7. When It Helps / When It Does Not

- Helps when tenants must not see each other's data, when adapter counts exceed
  slots, and when one tenant's long requests can monopolize the batch.
- Does not help when all tenants are trusted and share a corpus: salting then only reduces hit rate.
- Per-tenant quotas protect tail latency but can idle capacity; pair with
  work-conserving borrowing if utilization matters.

## 8. vLLM Implementation

- LoRA identity enters the block hash
  [467a96a541](https://github.com/vllm-project/vllm/commit/467a96a5415dc896170cecc0bb83d9c49c2f3c5e);
  name hashing was added by
  [1651003c35](https://github.com/vllm-project/vllm/commit/1651003c35d263fbc7d87c2e75b9cca5d590eb27)
  and path hashing by
  [c055c1e075](https://github.com/vllm-project/vllm/commit/c055c1e075ed461cff922aa710d387281f651940).
  The key includes name and path, so re-pointing a name at different weights
  cannot reuse KV; `cache_salt` is appended for the first block. Tests pin both
  non-collision properties. `vllm/v1/core/kv_cache_utils.py:630-647,677-710`
- `LoRARequest` requires `lora_int_id > 0` but does not enforce global
  uniqueness; equality/hash use `(lora_name, lora_int_id)`, so a reload under a
  new id is a distinct adapter. `vllm/lora/request.py:15-70`
- The runtime adapter admin API is gated only by
  `VLLM_ALLOW_RUNTIME_LORA_UPDATING` (default False), logs a local-development
  warning, and is incompatible with `api_server_count > 1`
  (`vllm/entrypoints/cli/serve.py:335`); there is no per-tenant authorization.
  Requests pick an adapter by exact `model` name or a resolver.
  [db3bf7c991](https://github.com/vllm-project/vllm/commit/db3bf7c991cd1a0297d1a8ba501e59cfa226c337)
  `vllm/entrypoints/serve/lora/api_router.py:30-45` `vllm/envs.py:133`
- Scheduler admission is a hard batch-wide `max_loras` cap: while admitting
  waiting requests, a request whose adapter is not already scheduled is skipped
  when `len(scheduled_loras) == max_loras`, which can starve a tenant.
  [a5cfbab3c8](https://github.com/vllm-project/vllm/commit/a5cfbab3c8d53dbf7cb76edfb6ca1264342bf6ed)
  `vllm/v1/core/sched/scheduler.py:1061-1070,1145-1156`
- The CPU LRU is global, not tenant-scoped: adding an adapter over capacity
  evicts the least-recently-used registered adapter regardless of owner.
  `vllm/lora/worker_manager.py:342-348` `vllm/lora/model_manager.py:1513-1531`
- `cache_salt` is a per-request field on the OpenAI protocol and enters the block
  hash; it is the supported way to isolate two tenants' identical prompts.
  `vllm/entrypoints/openai/chat_completion/protocol.py:538`
  [77073c77bc](https://github.com/vllm-project/vllm/commit/77073c77bc2006eb80ea6d5128f076f5e6c6f54f)

## 9. SGLang Implementation

- Radix-cache namespace: `Req.__init__` concatenates `lora_id` into `extra_key`
  when present, so a request's radix namespace differs per adapter; `cache_salt`
  is stored separately.
  [12d6cf18f0](https://github.com/sgl-project/sglang/commit/12d6cf18f027437568f0fd27ec02abd0d3ea1793)
  `python/sglang/srt/managers/req.py:444-452`
- The registry refcounts adapter use: `acquire` on dispatch, `release` on
  completion, `wait_for_unload` after unregistering; `_unload_lora_adapter_locked`
  waits for zero before dispatching the unload to ranks. `python/sglang/srt/lora/lora_registry.py:171-319`
  `python/sglang/srt/managers/tokenizer_control_mixin.py:718-741`
- `--max-loaded-loras` is a global LRU quota, not per tenant: a request whose
  unique adapters exceed it is rejected; after a load, LRU unpinned adapters are
  evicted until the registry fits. Pinned adapters are skipped.
  
  `python/sglang/srt/managers/tokenizer_manager.py:4854-4861`
  `python/sglang/srt/managers/tokenizer_control_mixin.py:777-803`
- Adapter management endpoints are `admin_force`: refused unless
  `--admin-api-key` is set, and they do not accept the normal `--api-key`.
  Request-time adapter selection is not tenant-scoped: any client with the API
  key can pick any loaded adapter via `lora_path` or `model:adapter`.
  [f7f0c930c1](https://github.com/sgl-project/sglang/commit/f7f0c930c1e2b2cc0f8bf98dd9ce07d140bab384)
  `python/sglang/srt/utils/auth_levels.json:42-43,81` `python/sglang/srt/arg_groups/fields/serving.py:156-164`
- Anti-starvation: when `running_adapters | pinned >= max_loras_per_batch`,
  adapters whose oldest waiting request exceeds `--lora-drain-wait-threshold`
  become starving; the drainer picks the running adapter whose longest request
  has the fewest remaining output tokens, and that adapter may only admit
  requests that finish within the anchor's remaining tokens. Pinned adapters are
  never drained; the mechanism is best-effort.
  [76b9c8de6f](https://github.com/sgl-project/sglang/commit/76b9c8de6f495bf738e61de01ff8be0e74e99cbc)
  `python/sglang/srt/lora/lora_drainer.py:40-139`
  `python/sglang/srt/managers/scheduler.py:2691-2698,4923-4946,5246-5272`
- Pinned dominance is bounded: a load is rejected if it would pin more than
  `max_loras_per_batch - 1` adapters, reserving one slot for unpinned traffic
  and the base model. `python/sglang/srt/lora/lora_manager.py:372-378`
- Adapter ids are deterministic across multi-node ranks for `--lora-paths`
  (`uuid5(NAMESPACE_URL, name\\0path)`), while dynamic ids use `uuid4`.
  [f0368a6666](https://github.com/sgl-project/sglang/commit/f0368a6666419a0c7ba1e147cfce4f6372c14b68)
  `python/sglang/srt/lora/lora_registry.py:113-139`

## 10. Comparison

Both systems namespace KV by adapter and salt, and both bound the adapter
registry globally. vLLM's admin API is an env-gated development feature without
per-tenant auth; SGLang requires a global admin key for management but still
lets any API-key client select any adapter. SGLang goes further on fairness with
refcounted unload and `LoRADrainer`; vLLM has a hard `max_loras` admission skip
and global LRU. Neither implements per-tenant quotas or ACLs at this pin.

## 11. Configuration / Compatibility

- vLLM: `VLLM_ALLOW_RUNTIME_LORA_UPDATING` (False), `--max-loras` (1),
  `--max-cpu-loras`, per-request `cache_salt`; `api_server_count > 1` is
  incompatible with runtime updates. `vllm/envs.py:133` `vllm/config/lora.py:41-57`
- SGLang: `--max-loaded-loras`, `--max-loras-per-batch` (8),
  `--lora-drain-wait-threshold` (0.0), `--api-key`, `--admin-api-key`; `SGLANG_ADMIN_API_KEY` env.
  `python/sglang/srt/arg_groups/fields/{lora,serving}.py` `python/sglang/srt/environ.py:397`
- Compatibility: deterministic adapter ids require static `--lora-paths`;
  dynamic adapters get random ids and require `dp_size == 1` for updates.

## 12. Failure Modes / Diagnostics

- Cross-tenant cache hit: the cache key omits adapter id or salt; inspect the extra keys in `BlockStored` events.
- Adapter thrash from one tenant: `max_loaded_loras` too small or the LRU is
  global; check eviction logs and per-tenant adapter counts.
- Starvation: waiting requests for an adapter never scheduled; enable
  `--lora-drain-wait-threshold` and inspect drain decisions.
- Unload race: a request uses an adapter being unloaded; refcount should block
  until zero, verify `wait_for_unload` is on the path.
- Unauthorized adapter management: admin endpoints return errors without the admin key; that is expected, not a bug.

## 13. Performance Evidence

- SGLang CI, Llama-3.1-8B-Instruct, 400 random prompts, input 256 / output 256,
  request rate 8, `--max-loras-per-batch 1`, `--max-lora-rank 256`, base plus
  one adapter, CUDA `1-gpu-large` (GPU model runner-specific, dtype not pinned):
  median E2E latency <= 2270 ms and median TTFT <= 52 ms; with concurrent
  load/unload, <= 3420 ms and <= 55 ms (AMD limits looser).
  `test/registered/basic_perf/test_lora_latency.py:23-52,106-131`
- vLLM: no recorded multi-tenant numbers at the pin. 待验证.

## 14. Related Mechanisms

- requires: `adapter-memory.md`, `heterogeneous-batching.md`.
- uses: `mechanisms/kv-cache-state/prefix-cache.md` (salt namespace).
- related: `mechanisms/reliability-capacity/admission-backpressure.md`.
- measured_by: `mechanisms/observability/end-to-end-metrics.md`.

## 15. Sources

- vLLM: `vllm/v1/core/{kv_cache_utils,sched/scheduler}.py`, `vllm/lora/{request,worker_manager,model_manager}.py`,
  `vllm/entrypoints/serve/lora/api_router.py`, `vllm/envs.py`.
- SGLang: `python/sglang/srt/lora/{lora_registry,lora_drainer,lora_manager}.py`,
  `python/sglang/srt/managers/{req,tokenizer_manager,tokenizer_control_mixin,scheduler}.py`,
  `python/sglang/srt/utils/auth_levels.json`, `test/registered/basic_perf/test_lora_latency.py`.
- Commits are linked inline in sections 8 and 9.
