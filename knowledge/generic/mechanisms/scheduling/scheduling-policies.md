---
id: mechanism.scheduling.policies
type: mechanism
domain: scheduling
family: scheduling-policy
title: Scheduling Policies
aliases: [FCFS, priority scheduling, LPM, shortest-prefill-first, HRRN, UniBoost, 调度策略]
frameworks: [vllm, sglang]
phases: [prefill, cross-phase]
bottlenecks: [queueing, cache-miss, hbm-capacity]
scope: [engine]
model_patterns: [dense, gqa, mla, moe, hybrid]
priority: P1
verified_at: '2026-12-03'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: Two engines with identical hardware and load can differ in p99 TTFT because they admit waiting requests in a different order (待验证; no measured 2x figure is recorded).
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# Scheduling Policies
## 1. Problem

Two engines with identical hardware and load can differ in p99 TTFT because
they admit waiting requests in a different order (待验证; no measured 2x
figure is recorded). The default FCFS order lets a single long prompt that arrived first sit at the head and block every short
request behind it; at the other extreme, always admitting the shortest prompt
starves long requests. The operator sees either TTFT tail inflation under
mixed lengths or a queue that never drains for one request class.

Policy is also a cache decision: admitting a request whose prefix is resident
reuses KV, while admitting a cold request evicts blocks the resident one needs.
The order therefore changes both latency and HBM traffic.
## 2. First Principles

A policy is a key function `K(req)` applied to the waiting set. FCFS uses
arrival time; priority uses an integer; prefix-aware policies use the length of
the matched cached prefix; shortest-prefill uses uncached work. The key trades
three quantities:

```text
wait_i       = time until request i is admitted
hit_i        = cached_prefix_tokens(i)
work_i       = prompt_tokens(i) - hit_i
eviction_i   = blocks a cold admission displaces
```

A policy that minimizes mean wait can maximize p99 wait (shortest-first), and a
policy that maximizes cache hits can starve a cold request (LPM). Aging or a
class boundary is the standard correction.
## 3. Mechanism

The scheduler ranks the waiting queue before each prefill pass and admits in
that order until a capacity or token budget is exhausted. The order can be
recomputed every pass or incrementally maintained. Starvation control takes one
of three forms: age the key by waited work, split the queue into a preferred
class and an arrival-order tail, or cap the number of reorders.
## 4. Algorithm / Dataflow

1. Score or sort the waiting queue.
2. Walk it in order, admitting each candidate whose KV, state, and token budget
   fit.
3. Stop or skip when a candidate does not fit; skipped requests are re-queued
   in their original relative order.
4. Age/refresh counters after the pass so the next pass can change the order.

The ranking runs on the scheduler CPU thread and is on the critical path; the
cost is `O(n log n)` plus one prefix lookup per candidate for cache-aware
policies.
## 5. Data Structures / Tensor Layout
- vLLM: `FCFSRequestQueue` is a `deque`; `PriorityRequestQueue` is a heap using
  `Request.__lt__` on `(priority, arrival_time, request_id)`; a cache-aware
  head window stores per-request cached-token counts.
- SGLang: the waiting queue is a `List[Req]` reordered in place. `Req` carries
  `num_matched_prefix_tokens`, `arrival_processed_tokens`, `time_stats`,
  `priority`, `routing_key`, and `last_node` for the radix tree.

No tensor layout changes; the policy only changes list order and therefore
which requests appear in the next batch.
## 6. Cost Model
- **Compute**: sorting is host work; prefix matching costs one tree walk per
  candidate.
- **Memory**: cache-aware order reduces evictions; shortest-first can increase
  them by admitting many cold prompts quickly.
- **Communication**: ordering that groups same-prefix requests can reduce
  duplicate prefill and TP/EP work.
- **When it helps**: mixed prompt lengths, skewed prefix reuse, or priority
  classes.
- **When it does not**: a single request class with uniform lengths; FCFS is
  then optimal and cheaper.
## 7. When It Helps / When It Does Not
- **FCFS** is the right default for uniform traffic and the cheapest to reason
  about. It is wrong when a long prompt at the head blocks short ones.
- **Priority** is right when classes are externally defined (interactive vs
  batch). It is wrong without a preemption story, because a high-priority
  arrival cannot displace a running low-priority request.
- **LPM / DFS-weight** help when many requests share prefixes (multi-turn,
  RAG). They hurt when the cache is cold or the queue is large enough that
  matching costs more than the saved prefill.
- **Shortest-prefill-first / HRRN** reduce mean and tail TTFT under mixed
  lengths. Without aging or a class boundary they starve long prompts.
- **UniBoost / routing-key** are workload-specific: tail-aware admission and
  session affinity, respectively.

At the pin the SGLang tuning guide recommends `lpm` for shared-prefix traffic
and `uniboost` for mixed-length tail latency
(`docs/docs/advanced_features/hyperparameter_tuning.mdx:82,95-100`), and the
cookbook recipes use `fcfs`, `lpm` and `shortest-prefill-first`
(`docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx:246-258,358-371`).
The remaining values are alternatives, not peer defaults: `lof` admits the
longest `max_new_tokens` first (after priority when priority scheduling is on),
a throughput-oriented cache-agnostic order
(`python/sglang/srt/managers/schedule_policy.py:200-206,878-893`);
`dfs-weight` is a radix-tree depth-first cache-aware order
(`python/sglang/srt/managers/schedule_policy.py:190-197,870-876`); `hrrn` is
token-aged response-ratio ordering
(`python/sglang/srt/managers/schedule_policy.py:835-868`); `random` only
shuffles the queue and is for benchmarking/diagnosis
(`python/sglang/srt/managers/schedule_policy.py:895-898`).
## 8. vLLM Implementation
- The full policy set is `fcfs` and `priority`
  (`vllm/config/scheduler.py:20`, `vllm/config/scheduler.py:200-205`).
  `create_request_queue` maps them to a deque or a heap
  (`vllm/v1/core/sched/request_queue.py:250-264`).
- Priority is a lower-is-earlier integer: `Request.__lt__` compares priority,
  then arrival time, then request id (`vllm/v1/request.py:415-425`). Priority
  scheduling in V1 was added in
  [4a0f788](https://github.com/vllm-project/vllm/commit/4a0f7888a3f0de1d460d90f43b8f3e1826b68dbb).
- Preemption follows the same order: the scheduler preempts the lowest-priority
  running request by `max(priority, arrival_time)` under priority, or the last
  running request under FCFS
  (`vllm/v1/core/sched/scheduler.py:938-944`).
- Cache-aware admission is a bounded reorder inside the FCFS queue only:
  `cache_aware_admission_window` defaults to 0, and the pass is skipped below
  `cache_aware_admission_threshold` KV usage
  (`vllm/config/scheduler.py:252-273`,
  `vllm/v1/core/sched/scheduler.py:436-445`). It has no effect under priority
  because the queue is a heap (`vllm/v1/core/sched/scheduler.py:438-442`).
- The reorder sorts the window by deepest cached prefix, arrival order breaking
  ties, and moves only plain waiting requests
  (`vllm/v1/core/sched/scheduler.py:2934-2972`;
  [2a777ce](https://github.com/vllm-project/vllm/commit/2a777ce26e8315fa503ac5e88b595235d1c2b928)).
- Skipped requests keep their relative order: the scheduler prepends skipped
  items ahead of older skipped items rather than re-appending them
  (`vllm/v1/core/sched/scheduler.py:1690-1701`;
  [2be765b](https://github.com/vllm-project/vllm/commit/2be765b68ace5efe4cba4d03495f543c85784688),
  [42dbe45](https://github.com/vllm-project/vllm/commit/42dbe4578c7bbeceadc28bd8c6a3826949163f5c)).
- vLLM has no shortest-prefill, HRRN, or LPM policy at this pin: the policy
  enum contains only FCFS and PRIORITY
  (`vllm/v1/core/sched/request_queue.py:14-20`), and a search for those symbols
  in `vllm/v1/core/sched/` returns only the cache-aware window.
## 9. SGLang Implementation
- The policy vocabulary is explicit:
  `CacheAwarePolicy {lpm, dfs-weight, hrrn, shortest-prefill-first, uniboost}`
  and `CacheAgnosticPolicy {fcfs, lof, random, routing-key}`
  (`python/sglang/srt/managers/schedule_policy.py:190-207`). The CLI default is
  `fcfs` (`python/sglang/srt/arg_groups/fields/schedule.py:96-114`).
- `calc_priority` is the single ranking entry point; it dispatches to the sort
  for the active policy (`python/sglang/srt/managers/schedule_policy.py:281-418`).
- LPM sorts by `-num_matched_prefix_tokens`; DFS-weight delegates to the radix
  tree's depth-first order; HRRN uses
  `1 + waited_prefill_tokens / uncached_tokens` with a monotonic processed-token
  clock (`python/sglang/srt/managers/schedule_policy.py:816-876`;
  HRRN added in
  [4df5df9](https://github.com/sgl-project/sglang/commit/4df5df911ba9f1d1ffdeb1516e106f2df691fbdf)).
- Shortest-prefill-first sorts by uncached work and supports opt-in aging;
  past a load-scaled class boundary requests fall back to arrival order so long
  prompts are not passed indefinitely
  (`python/sglang/srt/managers/schedule_policy.py:687-760`;
  [65ef55e](https://github.com/sgl-project/sglang/commit/65ef55e2a8c51be0523723fcb98d7138b5839ebb),
  [b959096](https://github.com/sgl-project/sglang/commit/b959096ecfac779048a1926eeda2f6cd173becf3)).
- LPM and HRRN fall back to FCFS when the queue exceeds
  `WAITING_QUEUE_PREFIX_MATCH_MAX = 128`; a bounded LPM mode keeps a fixed
  64-request working set to avoid repeated expensive matching
  (`python/sglang/srt/managers/schedule_policy.py:147`,
  `python/sglang/srt/managers/schedule_policy.py:183`,
  `python/sglang/srt/managers/schedule_policy.py:545-556`;
  [f76ac26](https://github.com/sgl-project/sglang/commit/f76ac26543deb2149c2da9173b59b3adce16df0f)).
- The shortest-prefill sorter de-duplicates shared prefixes: of requests with
  almost nothing cached and the same prefix, only one runs first
  ([0e8c255](https://github.com/sgl-project/sglang/commit/0e8c25511701f7303e8d9a29c2d4d5a35a5ab7cc)).
- UniBoost sorts by a tail-aware phi value and keeps a match window of 64; the
  routing-key policy prioritizes requests whose key is already in the running
  batch (`python/sglang/srt/managers/schedule_policy.py:963-1023`;
  [99e4233](https://github.com/sgl-project/sglang/commit/99e4233f633a9835987308e6f0a7fb262fc34d62)).
- FCFS-like policies still refresh waiting prefixes under LRU eviction so the
  load snapshot sees matched-token counts
  (`python/sglang/srt/managers/schedule_policy.py:509-544`;
  [20d1f3f](https://github.com/sgl-project/sglang/commit/20d1f3f56a4661b49eeec508580012370ca34176)).
## 10. Comparison

| Policy | vLLM | SGLang |
|---|---|---|
| FCFS | yes, default | yes, default |
| Priority | yes, lower integer first | yes, higher integer first (separate switch) |
| LPM / DFS-weight | no | yes (cache-aware) |
| Shortest-prefill / HRRN | no | yes |
| Tail-aware / routing-key | no | UniBoost, routing-key |
| Cache-aware reorder | bounded head window, FCFS only | full sort under cache-aware policies |
| Large-queue fallback | none | LPM/HRRN -> FCFS above 128 |

SGLang exposes a larger policy surface and its matching cost; vLLM keeps two
policies and a bounded cache-aware window.
## 11. Configuration / Compatibility
- vLLM: `--scheduling-policy {fcfs,priority}`,
  `--cache-aware-admission-window`, `--cache-aware-admission-threshold`
  (`vllm/config/scheduler.py:200`, `vllm/config/scheduler.py:252-273`).
- SGLang: `--schedule-policy` with `lpm`, `random`, `fcfs`, `dfs-weight`,
  `lof`, `routing-key`, `hrrn`, `shortest-prefill-first`, `uniboost`;
  priority scheduling is a separate switch (`--enable-priority-scheduling`,
  valid with `fcfs` or `lof`), with
  `--schedule-low-priority-values-first`,
  `--priority-scheduling-preemption-threshold`
  (`python/sglang/srt/arg_groups/fields/schedule.py:94-170`,
  `python/sglang/srt/arg_groups/validation_hook.py:425-430`). `priority` is
  still in the argparse choice list
  (`python/sglang/srt/arg_groups/fields/schedule.py:94-111`) but is not a
  `SchedulePolicy` value; with `--enable-priority-scheduling` the policy must
  stay `fcfs` or `lof`
  (`python/sglang/srt/managers/schedule_policy.py:567-591`).
- Shortest-prefill-first requires prefix caching; with the tree cache disabled
  SGLang rejects it, and LPM/DFS-weight degrade to FCFS
  (`python/sglang/srt/managers/schedule_policy.py:567-590`).
## 12. Failure Modes / Diagnostics
- **One class never drains** -> policy has no aging; use HRRN, SPF aging, or a
  priority class with preemption.
- **TTFT rises after enabling LPM** -> queue beyond 128 or cold cache; matching
  is wasted, use FCFS/bounded LPM.
- **Cache hit rate falls while policy is cache-aware** -> priority queue is
  active, where vLLM disables the reorder window.
- **Priority inversion** -> a high-priority request waits behind a running
  lower-priority one; check whether preemption is enabled and the threshold.
- **Ordering changes between identical steps** -> in-batch prefix dedupe or
  stale `last_node`; see the refresh path in SGLang.
## 13. Performance Evidence

No measured policy comparison exists in either pinned repository; all claims
are 待验证. Commit messages describe directions without gpu/dtype/shape:
SGLang HRRN says "significantly reduce TTFT"
([4df5df9](https://github.com/sgl-project/sglang/commit/4df5df911ba9f1d1ffdeb1516e106f2df691fbdf)),
shortest-prefill-first and UniBoost give no number
([65ef55e](https://github.com/sgl-project/sglang/commit/65ef55e2a8c51be0523723fcb98d7138b5839ebb),
[99e4233](https://github.com/sgl-project/sglang/commit/99e4233f633a9835987308e6f0a7fb262fc34d62)).
vLLM priority scheduling has no measurement in its commit. These are 提交口径
or unquantified, not measured results.
## 14. Related Mechanisms
- `extends` [Continuous Batching](./continuous-batching.md) — policy decides
  which waiting requests fill the batch.
- `uses` [Prefix Cache](../kv-cache-state/prefix-cache.md) — LPM/DFS-weight and
  cache-aware admission read the radix tree.
- `conflicts_with` [Preemption](./preemption.md) — a policy without preemption
  cannot honor priority for an already-running request.
- `alternative_to` [SLO-aware Scheduling](./slo-aware-scheduling.md) — priority
  is a static class signal; SLO scheduling derives order from deadlines.
- `measured_by` [Workload Dimensions](../observability/workload-dimensions.md) —
  per-priority queue counts and length histograms expose policy effects.
## 15. Sources
- vLLM: `vllm/v1/core/sched/request_queue.py`,
  `vllm/v1/core/sched/scheduler.py`, `vllm/config/scheduler.py`,
  `vllm/v1/request.py`.
- SGLang: `python/sglang/srt/managers/schedule_policy.py`,
  `python/sglang/srt/arg_groups/fields/schedule.py`.
- Commits: vLLM
  [4a0f788](https://github.com/vllm-project/vllm/commit/4a0f7888a3f0de1d460d90f43b8f3e1826b68dbb),
  [2a777ce](https://github.com/vllm-project/vllm/commit/2a777ce26e8315fa503ac5e88b595235d1c2b928),
  [42dbe45](https://github.com/vllm-project/vllm/commit/42dbe4578c7bbeceadc28bd8c6a3826949163f5c),
  [2be765b](https://github.com/vllm-project/vllm/commit/2be765b68ace5efe4cba4d03495f543c85784688);
  SGLang
  [4df5df9](https://github.com/sgl-project/sglang/commit/4df5df911ba9f1d1ffdeb1516e106f2df691fbdf),
  [65ef55e](https://github.com/sgl-project/sglang/commit/65ef55e2a8c51be0523723fcb98d7138b5839ebb),
  [99e4233](https://github.com/sgl-project/sglang/commit/99e4233f633a9835987308e6f0a7fb262fc34d62),
  [f76ac26](https://github.com/sgl-project/sglang/commit/f76ac26543deb2149c2da9173b59b3adce16df0f),
  [20d1f3f](https://github.com/sgl-project/sglang/commit/20d1f3f56a4661b49eeec508580012370ca34176).
