---
id: mechanism.disaggregation.multistage
type: mechanism
domain: disaggregation
family: multistage
title: Multi-stage Serving
aliases: [stage graph, stage deployments, diffusion disaggregation, SPG]
frameworks: [vllm, sglang]
phases: [prefill, decode, frontend]
bottlenecks: [network, compute, hbm-capacity]
scope: [engine, replica, cluster]
model_patterns: [multi-stage, multimodal]
priority: P2
verified_at: '2026-12-03'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: 'A model can be a graph of stages with different resource profiles: text encoder → denoiser → VAE decoder for diffusion; encoder → prefill → decode for a VLM; text encoder → AR model → vocoder for'
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# Multi-stage Serving

## 1. Problem

A model can be a graph of stages with different resource profiles: text
encoder → denoiser → VAE decoder for diffusion; encoder → prefill → decode for
a VLM; text encoder → AR model → vocoder for speech. Colocating all stages
forces one GPU count and one parallelism on every stage, and a slow stage stalls
the rest. Multi-stage serving places stages (or groups of consecutive stages)
on separate workers and passes tensors between them under a coordinator.

## 2. First Principles

For a pipeline of `S` stages with times `t_i` on one request:

```
Colocated (serial):  T = Σ t_i
Pipelined across S workers: T ≈ max(t_i) · (1 + fill/drain) + Σ transfer_i
```

Pipelining helps throughput when stages are balanced; for a single request it
adds transfers and does not reduce the sum of stage times. The right question
is whether stage `i` is the bottleneck and whether a separate pool lets it
scale independently. Memory also disaggregates: each stage holds only its own
weights, so a stage that cannot fit beside another becomes possible.

## 3. Mechanism

A **stage graph** declares stages, their order, and which components each stage
needs. A **deployment** maps consecutive stage groups to roles, each with its
own process/GPU allocation and endpoint. A coordinator (head node) receives the
request, dispatches it to the first role, and passes intermediate tensors
directly between workers; only control/metadata goes through the coordinator.
Handoff is usually one-shot (the whole intermediate tensor) or bufferable
(streamed), and some pipelines need per-step feedback between stages.

## 4. Algorithm / Dataflow

1. A deployment declares `stages[]` and `roles{stages, endpoints, node,
   server_args}`.
2. Each role process loads only the components its stages need.
3. The coordinator receives an HTTP request and assigns it to the first role.
4. Role `i` computes, registers/stages its output tensor, and notifies the
   coordinator (or pushes directly to role `i+1`).
5. Role `i+1` allocates/receives, computes, and so on.
6. The last role returns the result; the coordinator tracks slots, timeouts and
   per-stage metrics.

## 5. Data Structures / Tensor Layout

- SGLang `RoleType`: `monolithic`, `encoder`, `prompt_encoder`,
  `image_encoder`, `denoiser`, `decoder`, `server`.
  `python/sglang/multimodal_gen/runtime/disaggregation/roles.py:17-40`
- SGLang `DiffusionServer` orchestrator: role pools, request records, transfer
  registration/alloc/push/done messages, per-request timeouts.
  `python/sglang/multimodal_gen/runtime/disaggregation/orchestrator.py:149-340`,
  `:1100-1470`
- SGLang transport: allocator, buffer, codec, engine and manager for tensor
  payloads (Mooncake-backed), plus request framing.
  `python/sglang/multimodal_gen/runtime/disaggregation/transport/manager.py:1-60`
- SGLang deployment file: `stages` (name/index, `components`) and `roles`
  (`stages`, `endpoints`, `node`, `server_args`).
  `docs/docs/sglang-diffusion/disaggregation/stage-deployments.mdx:40-110`
- vLLM has no stage-graph structure; its E/P/D proxy hard-codes three roles.
  `examples/disaggregated/disaggregated_encoder/disagg_epd_proxy.py:1-60`

## 6. Cost Model

- Compute: `Σ t_i` per request; throughput ≈ `S / max(t_i)` with perfect
  balance and enough concurrency.
- Memory: per-stage weights only; intermediate tensors live in the transport
  buffer.
- Communication: `Σ bytes_i / B`; image/video/latent tensors can be large, so
  the transport is often the second bottleneck after the slowest stage.
- When it helps: one dominant stage that can be replicated; stages that need
  different GPUs; weights that do not co-fit.
- When it does not: a single request with balanced stages (transfers add
  latency), or a stage graph with parallel branches that the coordinator cannot
  merge automatically.

## 7. When It Helps / When It Does Not

- Helps: diffusion (encoder/denoiser/VAE have very different costs), omni
  models (text/image/audio encoders), multi-model pipelines, heterogeneous GPU
  pools.
- Does not help: a single-stage LLM (use P/D instead); low concurrency where
  fill/drain dominates; branches requiring custom merge logic.
- Model dependence: video diffusion is dominated by the denoiser loop; VLM
  pipelines by encoder + prefill; speech by the AR stage.

## 8. vLLM Implementation

- **No generic stage graph at the pin.** Searches:
  `grep -rln "stage_graph|StageGraph|multi_stage|multistage" --include=*.py vllm/`
  returns no hits.
- Nearest: E/P/D is a fixed three-role graph implemented by a proxy plus the EC
  and KV connectors; the roles are encoder, prefill, decode, not arbitrary
  stages. [4f819f801b7](https://github.com/vllm-project/vllm/commit/4f819f801b7702e39d9588cc9f2ecd28560b31f5)
  `examples/disaggregated/disaggregated_encoder/disagg_epd_proxy.py:1-80`
- Nearest in-engine split: pipeline parallelism maps contiguous layer groups to
  stages but keeps one model and one scheduler.
  `vllm/distributed/parallel_state.py:2365-2380`
- Nearest transport: PP copy-engine transport and the KV connector can move
  tensors between processes, but neither exposes a stage graph or per-stage
  endpoints.
  [ce896d69cc8](https://github.com/vllm-project/vllm/commit/ce896d69cc80bfd8393d457629cfbc3a9427979d)
  `vllm/distributed/pp_transport/copy_engine.py:1-45`

## 9. SGLang Implementation

- Diffusion disaggregation introduced encoder/denoiser/decoder roles with a
  central server; each role is launched independently.
  [9da998a882c](https://github.com/sgl-project/sglang/commit/9da998a882c810cad5bb739e691a457fa61eb1f1)
  `python/sglang/multimodal_gen/runtime/disaggregation/orchestrator.py:162-340`,
  `python/sglang/multimodal_gen/runtime/launch_server.py:640-700`
- `--disagg-role` selects a preset role; the head node is `--disagg-role server`
  with no GPU and per-role URLs (`--encoder-urls`, `--denoiser-urls`,
  `--decoder-urls`). `docs/docs/sglang-diffusion/disaggregation.mdx:10-90`
- Preset roles (`--disagg-role`) are the stable path; declarative stage
  deployments are experimental and opt-in. A `deployment.json` groups
  arbitrary consecutive stages into roles with endpoints and per-role
  `server_args`.
  [065e9061076](https://github.com/sgl-project/sglang/commit/065e906107610a30e189c3a878a7147d8de7ec4b)
  `docs/docs/sglang-diffusion/disaggregation/stage-deployments.mdx:1-31`,
  `:40-140`
- Automatic context transfer supports consecutive stage groups, not parallel
  branch merging; the doc states the limitation explicitly.
  `docs/docs/sglang-diffusion/disaggregation/stage-deployments.mdx:20-30`
- The coordinator has a fast path (direct push to the next role) and a slow
  path (alloc on the receiver), so the common case avoids a round trip through
  the head node.
  `python/sglang/multimodal_gen/runtime/disaggregation/orchestrator.py:1216-1340`
- Per-request batching policies let the diffusion scheduler batch requests with
  compatible stage parameters.
  [0b4e6db1333](https://github.com/sgl-project/sglang/commit/0b4e6db13332bdc932a478ac0ab67ec6f0532212)
  `python/sglang/multimodal_gen/runtime/disaggregation/orchestrator.py:629-770`
- A worker loss or multi-rank OOM fails the affected requests closed instead of
  hanging the stage graph.
  [0f41fffec86](https://github.com/sgl-project/sglang/commit/0f41fffec86fc1d8c3bb87629baaa4a1c61c3d64)
  `python/sglang/multimodal_gen/runtime/entrypoints/http_server.py:259-296`
- Decoded images stay in tensor transport instead of being serialized between
  stages, avoiding an encode/decode round trip.
  [f0f6fd4e9d2](https://github.com/sgl-project/sglang/commit/f0f6fd4e9d2460348fe64e4b35fb1f9e381b4cee)
  `python/sglang/multimodal_gen/runtime/disaggregation/scheduler_mixin.py:1562-1568`

## 10. Comparison

SGLang has a stable preset-role runtime for diffusion (encoder/denoiser/decoder
roles with a coordinator, fast/slow transfer paths, per-stage metrics and
failure isolation) and an experimental declarative stage graph for arbitrary
consecutive groups. vLLM has no generic stage graph; its multi-stage story is
the fixed E/P/D proxy plus PP. For LLM serving, both reduce to P/D; for
diffusion/omni pipelines, only SGLang offers a supported multi-stage
decomposition at the pins.

## 11. Configuration / Compatibility

- SGLang diffusion: `--disagg-role` (`monolithic`/`encoder`/`denoiser`/
  `decoder`/`server`), `--disagg-server-addr`, `--scheduler-port`,
  `--master-port`, `--num-gpus`, `--base-gpu-id`, `--disagg-p2p-hostname`,
  `--disagg-ib-device`. `docs/docs/sglang-diffusion/disaggregation.mdx:10-120`
- SGLang stage deployments (experimental, opt-in): a `deployment.json` with
  `stages` and `roles`; the same SGLang version, model revision and numerical
  settings are required on every process.
  `docs/docs/sglang-diffusion/disaggregation/stage-deployments.mdx:1-31`,
  `:30-90`
- Constraint: internal RPC uses Python serialization and must run on a trusted
  private network. `docs/docs/sglang-diffusion/disaggregation/stage-deployments.mdx:46-47`
- vLLM: no configuration for arbitrary stages; only E/P/D connector configs.

## 12. Failure Modes / Diagnostics

- A stage hangs: check the coordinator's per-request timeout and the transfer
  state (registered/staged/allocated/pushed/done).
  `python/sglang/multimodal_gen/runtime/disaggregation/orchestrator.py:1032-1070`
- A role cannot start: check that every process sees the same model revision,
  endpoints and numerical settings; port offsets derive from
  `--disagg-server-addr`.
  `python/sglang/multimodal_gen/runtime/launch_server.py:640-690`
- Parallel branches produce wrong inputs: automatic context transfer does not
  merge branches; declare branch inputs/outputs explicitly.
  `docs/docs/sglang-diffusion/disaggregation/stage-deployments.mdx:20-30`
- Stage throughput does not improve: one stage dominates; replicate that stage
  rather than adding stages.

## 13. Performance Evidence

- SGLang diffusion, Wan2.1-T2V-1.3B on 8×H200, 81-frame 1024×1024 video:
  encoder (TextEncoding) 2.3 s, denoiser 312.8 s (50 steps, layerwise
  offload), decoder (VAE) 7.1 s, total ~322 s. gpu: 8×H200; dtype: 未注明;
  shape: 81-frame 1024×1024; metric: 阶段时延/总时延; value: 2.3 / 312.8 /
  7.1 / ~322 s; source:
  `docs/docs/sglang-diffusion/disaggregation.mdx:99-101`（文档标注为实测）。
- 端到端吞吐收益：待验证（未与 monolithic 对比）。

## 14. Related Mechanisms

- extends: [P/D Disaggregation](pd-disaggregation.md),
  [EPD](epd.md)
- uses: [Pipeline Parallelism](../parallelism/pipeline-parallelism.md),
  [KV Handoff](kv-handoff.md)（LLM 阶段）
- alternative_to: [Frontend Disaggregation](frontend-disaggregation.md)
  （前端拆分 vs 模型阶段拆分）
- measured_by: [End-to-end Metrics](../observability/end-to-end-metrics.md)
- failure_mode: [Pipeline Parallelism](../parallelism/pipeline-parallelism.md)

## 15. Sources

- SGLang: `python/sglang/multimodal_gen/runtime/disaggregation/`,
  `python/sglang/multimodal_gen/runtime/launch_server.py`,
  `docs/docs/sglang-diffusion/disaggregation.mdx`,
  `docs/docs/sglang-diffusion/disaggregation/stage-deployments.mdx`,
  `docs/docs/sglang-diffusion/disaggregation/stage-contracts.mdx`.
- vLLM: `examples/disaggregated/disaggregated_encoder/`,
  `vllm/distributed/pp_transport/copy_engine.py`.
- Commits are inline above.
