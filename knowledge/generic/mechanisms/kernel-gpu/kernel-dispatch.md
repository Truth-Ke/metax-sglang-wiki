---
id: mechanism.kernel-gpu.dispatch
type: mechanism
domain: kernel-gpu
family: kernel-dispatch
title: Kernel Dispatch
aliases: [Kernel Selection, Backend Registry, Shape-based Dispatch, Autotuning, 内核调度]
frameworks: [vllm, sglang]
phases: [prefill, decode, cross-phase]
bottlenecks: [kernel-launch, compute, cpu]
scope: [operator, layer, gpu]
model_patterns: [dense, moe, mla]
priority: P1
verified_at: '2026-12-03'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: 'The same logical operation has many implementations: a BF16 GEMM can be cuBLAS, FlashInfer, CUTLASS, CuTe-DSL skinny, or a split-K kernel; an RMSNorm can be CUDA, AITER, torch.compile, or native; an'
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# Kernel Dispatch

## 1. Problem

The same logical operation has many implementations: a BF16 GEMM can be
cuBLAS, FlashInfer, CUTLASS, CuTe-DSL skinny, or a split-K kernel; an RMSNorm
can be CUDA, AITER, torch.compile, or native; an FP8 GEMM has per-platform
CUTLASS, DeepGEMM, FlashInfer, AITER, Triton, or Marlin. Choosing the wrong
one costs 2-10x, and choosing it on the hot path adds Python overhead to every
token step. The operator sees a kernel that is unexpectedly slow on one GPU or
shape, a run that behaves differently after an upgrade, or a dispatch cost
that is visible at decode when kernels are short.

## 2. First Principles

- Dispatch inputs: dtype, shape (`M`, `N`, `K`, routing), hardware (arch,
  vendor), phase (prefill/decode), quantization scheme, and mode flags
  (batch-invariant, deterministic, LoRA, CUDA-graph capture).
- Dispatch cost is paid per call unless cached. A Python predicate chain of
  tens of microseconds is fine for a 1 ms prefill GEMM and fatal for a 5 us
  decode elementwise kernel; static inputs should be resolved once.
- A predicate must be sound: if it accepts a shape the kernel cannot handle,
  the result is an illegal access or silent wrong output, not a slow path.
- Priority is a policy: fastest first, with a correctness-preserving fallback
  last. The fallback must be reachable and must be a valid implementation, not
  a dequantization that changes the numeric contract.
- Autotuning is a dispatch subproblem: a shape-keyed config table (offline
  sweep) or a runtime tuner; the runtime tuner must not run inside CUDA-graph
  capture.
- The selected implementation must be observable, otherwise a performance
  regression is indistinguishable from a hardware change.

## 3. Mechanism

Register implementations with metadata (device capability, dtype support,
shape constraints), build an ordered candidate list per platform, filter by
hard predicates, and resolve to one callable. Cache the resolution when the
inputs are static; keep an explicit per-call override for tests and debugging.
The invariant: every accepted `(op, args, platform)` maps to exactly one
implementation, the mapping is deterministic, and a rejected candidate cannot
be selected later by a different code path.

## 4. Algorithm / Dataflow

1. Import time: each implementation registers a spec with its target,
   backend/provenance, and capability requirements.
2. First call: detect the platform once; collect candidates for the op;
   filter by capability; order by priority.
3. Filter by call arguments: dtype, shape, alignment, scale layout, and mode
   flags (`supported`, `supports_args`, `can_implement`).
4. Select the first eligible candidate; cache it (and its imported callable)
   keyed by the static inputs.
5. Call the resolved callable; on a mode change, re-resolve or use the
   explicit override.
6. Log the selection once per layer/op so the deployment is auditable.

Steps 1-4 are cold-path; step 5 is the steady-state path and must be a direct
call or a cached lookup.

## 5. Data Structures / Tensor Layout

- vLLM `IrOp`: `impls: dict[str, IrOpImpl]`, `_priority_impls: list[IrOpImpl]`,
  and a native impl that is always supported; `register_impl(provider,
  supported, supports_args, inplace)` adds an implementation
  `vllm/ir/op.py:153-311`.
- vLLM `IrOp.dispatch` walks `_priority_impls`, checks `supported`, then
  `supports_args`, and raises if none matches; a missing priority list uses
  native `vllm/ir/op.py:334-370`.
- vLLM `IrOpPriorityConfig` holds per-op priority lists and installs them
  once at worker init; `KernelConfig` also holds `linear_backend`,
  `linear_backend_per_quant`, and `moe_backend`
  `vllm/config/kernel.py:18-101`, `vllm/config/kernel.py:302-505`,
  `vllm/v1/worker/worker_base.py:105`.

## 6. Cost Model

- Dispatch cost: a Python predicate chain is ~5-50 us; a cached callable
  lookup is <1 us. At decode with hundreds of kernels per step, the former is
  measurable.
- Compile/JIT cost: CuTe-DSL/Triton JIT can take seconds on first call; the
  dispatch cache must be warmed before capture and benchmarking.
- Wrong-choice cost: a weight-only Marlin kernel instead of a native FP8
  GEMM is ~2x; a tile GEMM instead of a GEMV at `M=1` can be 5-10x.

## 7. When It Helps / When It Does Not

- Helps: a serving image deployed on SM80/SM90/SM100 nodes; FP8/FP4
  checkpoints whose kernels differ per arch; MoE whose backend depends on
  expert count and quantization.
- Helps: switching between prefill and decode kernels for the same logical op
  (tile GEMM vs GEMV), and between eager and CUDA-graph modes.

## 8. vLLM Implementation

At this pin vLLM IR is deprecated: `ir_op_priority`/`--ir-op-priority` are
documented as being removed in v0.34.0, and kernels will be selected by the
platform as for other custom ops
`vllm/config/kernel.py:308-312`, `vllm/engine/arg_utils.py:459-462`. The IR
path below is still what the pinned code runs.

- The IR skeleton introduced `IrOp`, `register_op`, and native reference
  implementations as the compiler-visible op layer over kernels
  [40bb175027](https://github.com/vllm-project/vllm/commit/40bb17502736a9b6127cefc535303285b13e0630)
  `vllm/ir/op.py:79-150`.
- IR op priority is installed once at worker init instead of per call, which
  removes the priority check from the hot path
  [fb5bd03f51](https://github.com/vllm-project/vllm/commit/fb5bd03f51f986bf263c299abe3bc4e22407ab33)
  `vllm/config/kernel.py:98-101`, `vllm/v1/worker/worker_base.py:105`.
- RoPE was ported to an IR op with CUDA and ROCm/AITER implementations,
  showing the per-op provider pattern for a non-GEMM kernel
  [6092bb9b59](https://github.com/vllm-project/vllm/commit/6092bb9b59a97b9b5b1eaca9581da179ceff3e05)
  `vllm/ir/ops/rotary_embedding.py:1-60`.
- `CustomOp.dispatch_forward` resolves a platform method once: ROCm, CPU,
  TPU, XPU, OOT, then CUDA; `forward_native` is the final fallback
  `vllm/model_executor/custom_op.py:172-233`.

## 9. SGLang Implementation

- `KernelSpec` is a frozen `msgspec.Struct` with `op`, `backend`, `target`,
  and `capabilities`; `load()` imports the target lazily, so registering a
  kernel does not import its backend
  `python/sglang/kernels/spec.py:220-251`.
- `KernelRegistry.register` rejects duplicate `(op, backend)` pairs and
  `get` returns the list; `register_kernel` is the module-level entry
  `python/sglang/kernels/registry.py:17-78`.
- `select_kernel` is deterministic: one spec resolves directly, several are
  filtered by device eligibility, and an ambiguous set requires an explicit
  `backend=` argument; there is no performance ranking
  `python/sglang/kernels/selector.py:37-83`.
- `get_kernel` caches the resolved callable in an unbounded `lru_cache`,
  because the platform is constant per process and repeated resolution would
  re-import the backend
  `python/sglang/kernels/selector.py:86-97`.
- The `sglang.kernels` namespace and registry were introduced to replace
  scattered `triton_ops`/`jit_kernel` imports with one op-id namespace
  [6ed9843b57](https://github.com/sgl-project/sglang/commit/6ed9843b57aaecbf0566f24a4eaf78c7c92ef25d)
  `python/sglang/kernels/__init__.py:1-74`.
- `KernelBackend` was decoupled from the device: provenance (AOT/JIT/Triton/
  CuTe-DSL/...) and device capability (`CapabilityRequirement`) are separate,
  so the same backend can serve CUDA and HIP with different specs
  [8432eafd3d](https://github.com/sgl-project/sglang/commit/8432eafd3d1d834b6020111dae34834906d3a089)
  `python/sglang/kernels/spec.py:29-56`.
- The RFC finale retired `sglang.jit_kernel` and moved every JIT operator
  into `sglang.kernels.ops.<group>`, leaving one import surface and one
  registry [99f636a86f](https://github.com/sgl-project/sglang/commit/99f636a86fb80d5e399eda93902e772fba1957b9)
  `python/sglang/kernels/README.md:1-40`.
- `BaseFusedOp.forward` implements the dispatch ladder: explicit backend,
  global forced backend, OOT platform override, optimized backend from
  `priority`, platform `forward_<key>`, native fallback
  `python/sglang/kernels/fused_op.py:714-752`.
- The backend choice is static per process unless `backend_eligible` is
  overridden; overriding it switches to per-call selection, which is the
  escape hatch for shape-dependent eligibility
  `python/sglang/kernels/fused_op.py:519-570`.
- `SGLANG_FORCE_FUSED_OP_BACKEND` forces a backend for bisecting numeric
  bugs; an op that lacks the forced backend falls back with a one-time
  warning, so the switch does not take a model down
  `python/sglang/kernels/fused_op.py:224-240`,
  `python/sglang/srt/environ.py:1822`.
- The TLX backend added a new `KernelBackend` value and moved the TLX kernels
  into their operator groups, demonstrating that adding a backend is a
  registry change rather than a call-site change
  [38eae8b057](https://github.com/sgl-project/sglang/commit/38eae8b0574e3f944a680b88101266f607053879)
  `python/sglang/kernels/spec.py:40-56`.
- The plugin backend split external-library contracts from their runtime
  integration, so an out-of-tree kernel library registers a spec without
  changing the operator group
  `python/sglang/kernels/plugin_kernels/README.md:1-40`.

## 10. Comparison

- vLLM dispatches at three levels: `CustomOp` (platform method), `IrOp`
  (provider priority for compiler-visible ops; deprecated at this pin,
  removal planned in v0.34.0), and `LinearKernel` tables (quantized GEMMs).
  SGLang dispatches at two: `KernelSpec` (op/backend/
  capability) and `BaseFusedOp` (module forward with platform/backend
  priority).
- vLLM's IR dispatch is a runtime loop over a priority list with
  `supports_args` predicates on the hot path; its linear-kernel selection is
  load-time. SGLang's `select_kernel` is fixed-path and cached, with no
  ranking; shape-dependent choice lives in `backend_eligible` or the op's
  `forward_*`.

## 11. Configuration / Compatibility

- vLLM: `--linear-backend` (unquantized and scaled-MM), the
  `KernelConfig.linear_backend_per_quant` field supplied through
  `--kernel-config`, and `--moe-backend`; `ir_op_priority` per IR op
  (deprecated at this pin, removal planned in v0.34.0); `KernelConfig` is part
  of the compile hash, so changing it invalidates the compile cache
  `vllm/config/kernel.py:18-101`, `vllm/config/kernel.py:448-505`,
  `vllm/engine/arg_utils.py:771,1938`.
- vLLM: `current_platform.import_ir_kernels()` and
  `import_kernels()` register the platform's implementations before priority
  is set `vllm/config/kernel.py:60-101`, `vllm/kernels/vllm_c.py:1-12`.

## 12. Failure Modes / Diagnostics

- A kernel is slow on one GPU but fine on another -> capability predicate
  accepts a kernel the arch cannot run well; inspect the selected spec and
  its `min_sm/max_sm`.
- First request is slow, later requests are fine -> JIT/autotune on first
  call; warm up before serving or capture.

## 13. Performance Evidence

- No measured dispatch number with `gpu/dtype/shape/metric/value` was
  produced for this page. The commit titles below are 提交口径 only.
- vLLM IR priority set once at worker init
  [fb5bd03f51](https://github.com/vllm-project/vllm/commit/fb5bd03f51f986bf263c299abe3bc4e22407ab33);
  common linear-kernel base
  [2409a8f844](https://github.com/vllm-project/vllm/commit/2409a8f844e9af4664e604c39c9846846c770f14).

- Dispatch overhead per decode step, speedup from correct small-M selection,
  and the cost of a wrong fallback: 待验证.

## 14. Related Mechanisms

- implements: [Attention Backend Dispatch](../attention/attention-backend-dispatch.md)
  — the same registry/priority pattern for attention.
- uses: [GEMM and GEMV](gemm-gemv.md) — the kernels being selected.
- uses: [Quantized Compute](../quantization/quantized-compute.md) — kernel
  tables and quant keys.
- interacts: [CUDA Graph](../graph-compile/cuda-graph.md) — capture requires a
  warm, stable selection.
- interacts: [Quantization Runtime Compatibility](../quantization/quant-runtime-compatibility.md)
  — capability gates.
- measured_by: [GPU and Kernel Metrics](../observability/gpu-kernel-metrics.md).

## 15. Sources

- vLLM pinned code: `vllm/ir/op.py`, `vllm/ir/ops/`, `vllm/config/kernel.py`,
  `vllm/v1/worker/worker_base.py`, `vllm/model_executor/custom_op.py`,
  `vllm/model_executor/kernels/linear/__init__.py`, `base.py`,
  `vllm/platforms/interface.py`.
- SGLang pinned code: `python/sglang/kernels/spec.py`,
  `python/sglang/kernels/registry.py`, `python/sglang/kernels/selector.py`,
  `python/sglang/kernels/fused_op.py`, `python/sglang/kernels/README.md`,
  `python/sglang/srt/environ.py`.
- Commit URLs are inline in sections 8 and 9.