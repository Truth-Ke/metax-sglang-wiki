---
id: mechanism.graph-compile.torch-compile
type: mechanism
domain: graph-compile
family: torch-compile
title: torch.compile
aliases: [Dynamo, Inductor, FX graph, graph break, piecewise compilation, compilation cache]
frameworks: [vllm, sglang]
phases: [prefill, decode, cross-phase]
bottlenecks: [kernel-launch, cpu, compute]
scope: [engine, layer]
model_patterns: [dense, gqa, mla, moe, hybrid]
priority: P1
verified_at: '2026-12-03'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: Eager PyTorch issues one kernel per operator and pays Python/dispatcher cost per op.
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# torch.compile

## 1. Problem

Eager PyTorch issues one kernel per operator and pays Python/dispatcher cost per op. Transformer blocks become many small elementwise, norm, and RoPE kernels, each with launch overhead and an HBM round trip. Operators see a profile full of tiny kernels, a decode step whose GPU time is a fraction of wall time, or a MoE block running dozens of small GEMMs. `torch.compile` traces the module into an FX graph, lets Inductor fuse and codegen kernels, and optionally specializes shapes.

## 2. First Principles

Dynamo traces Python bytecode into an FX graph. Unsupported constructs (data-dependent control flow on tensor values, unsupported side effects, custom ops without fake/meta implementations) become **graph breaks**: the graph is cut and the rest runs eagerly.

```
step = Σ fused_kernel_time + Σ graph_break_eager_time + launch_overhead
```

Inductor's value is fusion (elementwise chains, norm+RoPE, activation quantization) and shape-specialized Triton kernels. Its risk is recompilation: each new symbolic shape or guard failure compiles again, so a dynamic batch can explode compile time and cache size. The engine controls dynamic-shape marking, compile-size lists, and guard evaluation.

## 3. Mechanism

Two products are conflated: the **compiled function** (an FX graph, optionally split at graph-unsafe ops, each piece compiled by Inductor) and the **CUDA-graph wrapper** (each piece captured per runtime shape). The engine chooses a mode (eager, stock torch.compile, single Dynamo trace, or a custom backend with caching and piecewise splitting), marks dynamic dimensions, decides which ops stay outside CUDA graphs, and persists artifacts so restarts do not recompile.

## 4. Algorithm / Dataflow

1. Decorate the model class (vLLM `@support_torch_compile`, SGLang `install_torch_compiled`/`torch.compile`), or wrap the forward at runtime.
2. Dynamo traces on first call with marked dynamic dims; unsupported ops raise (fullgraph) or split the graph.
3. The custom backend receives the FX graph and optionally splits it at configured ops.
4. Each piece is compiled by Inductor (or an eager adapter) with a cache key from config factors.
5. Artifacts are cached; a later process loads them.
6. Runtime selects a compiled graph by shape; pieces are optionally captured as CUDA graphs.

## 5. Data Structures / Tensor Layout

- FX `GraphModule` and FakeTensor `example_inputs` with symbolic shapes.
- `CompileKey` / compile factors: model config, dtype, shapes, inductor config, env flags.
- `splitting_ops`/`split_ops`: qualified op names that delimit pieces.
- Piecewise table: `(piece index, is_splitting_graph, compiled callable, cudagraph entry per shape)`.
- Dynamic-shape markers: per-argument dynamic dims, including last-dim marking for mRoPE positions in SGLang.
- Cache: vLLM binary/unpacked compile cache under `cache_dir`; SGLang `sglang_compile_cache.py` plus Inductor's cache.

## 6. Cost Model

- **Compile time:** one Dynamo trace per shape regime plus Inductor codegen per piece/specialized size; AOT and binary caches reduce restarts.
- **Runtime gain:** fusion removes HBM round trips; CUDA-graph capture removes launches; largest at small decode batches and elementwise-heavy blocks.
- **Recompile risk:** `O(num_shapes)` compiles if dynamic dims are unmarked or guards fail; cache-size limits and guard evaluation catch this.
- **Helps:** dense/MoE decode with many small ops, stable shapes, attention split out cleanly.
- **Does not:** attention-dominated long-context prefill, data-dependent control flow, custom ops without fake kernels, or short-lived deployments where compile time dominates.

## 7. When It Helps / When It Does Not

- Decode batch ≤ ~256: fusion + CUDA graphs give the largest win.
- MoE: fusing routing/activation/quantization reduces kernel count; all-to-all and dynamic expert counts can force breaks.
- Prefill: piecewise compile helps small/prefill-light workloads; large chunked prefill is GPU-bound.
- Spec decode: draft and verify have different query lengths; compile sizes must include verify widths.
- Multimodal encoders: compile only when traceable and shape-bounded.
- Custom kernels: need fake/meta implementations and correct mutation semantics, or Dynamo breaks/functionalization clones buffers.

## 8. vLLM Implementation
- **Four modes.** `CompilationMode` = `NONE`, `STOCK_TORCH_COMPILE`, `DYNAMO_TRACE_ONCE`, `VLLM_COMPILE`; V1 defaults to `VLLM_COMPILE` `vllm/config/compilation.py:36-49,565-580`. The mode-centric config overhaul is [96b9aa5](https://github.com/vllm-project/vllm/commit/96b9aa5aa076e64c68765232aec343e4d0006e2a), on the original integration [e4d652e](https://github.com/vllm-project/vllm/commit/e4d652ea3ed9b2a60c1582cb2e2605695e61280f).
- **Models opt in by decorator.** `@support_torch_compile` infers `dynamic_arg_dims` from annotations; `TorchCompileWithNoGuardsWrapper` calls `torch.compile(fullgraph=True, backend=VllmBackend)` and installs the bytecode hook `vllm/compilation/decorators.py:104-250`, `vllm/compilation/wrapper.py:76-190`.
- **The custom backend splits at attention.** `VllmBackend` splits the FX graph by `splitting_ops` and hands each piece to `PiecewiseCompileInterpreter` `vllm/compilation/backends.py:538-600,669-790,787-1160`.
- **Splitting ops are the CUDA-graph boundary, not graph breaks.** Defaults to attention ops; empty means no boundary (suitable for full graphs); `use_inductor_graph_partition` moves the split to Inductor codegen with `torch._C.Tag.cudagraph_unsafe` `vllm/config/compilation.py:633-655,870-885`.
- **Piecewise compilation is one backend per piece.** `PiecewiseBackend` compiles a general-shape callable plus per-size callables, then captures CUDA graphs for the capture list `vllm/compilation/piecewise_backend.py:80-120,357`.
- **Inductor graph partition is the alternative split point.** Compile once and partition at codegen, applying a CUDA-graph wrapper per partition `vllm/config/compilation.py:870-885`; introduced in [8945b00](https://github.com/vllm-project/vllm/commit/8945b001db3202f882108e50d16b6f9c5e6f01ed).
- **Dynamic shapes are a policy.** `DynamicShapesType` = `BACKED`, `UNBACKED`, `BACKED_SIZE_OBLIVIOUS`; `evaluate_guards` fails on guard specialization; `assume_32_bit_indexing` controls index width; UNBACKED needs the bytecode hook off `vllm/config/compilation.py:451-505`, `vllm/compilation/wrapper.py:133-170`.
- **Compile cache and AOT.** `cache_dir`, `compile_cache_save_format` (`binary`/`unpacked`), and `InductorAdaptor(use_aot_compile=...)` persist/reload artifacts; compile factors replaced `compute_hash` in [a7a5d09](https://github.com/vllm-project/vllm/commit/a7a5d0919b8b05098ebf0a290b13c38a779ebe9a) `vllm/config/compilation.py:571-600`, `vllm/compilation/compiler_interface.py:401-420`.
- **Custom ops are policy-controlled.** `custom_ops` accepts `all`/`none` plus `+op`/`-op`; with Inductor, disabled ops are generated as fused Triton kernels `vllm/config/compilation.py:600-633`.
- **Compile sizes/ranges control specialization.** `compile_sizes`, `compile_ranges_endpoints`, and `"cudagraph_capture_sizes"` choose specialized sizes; a compile size inside a range takes priority `vllm/config/compilation.py:713-740`.
- **AOT compile and warmup are separate.** `compile_sizes` trigger ahead-of-time compilation during load; runtime only captures graphs and replays `vllm/compilation/caching.py:64-200`.
- **Compilation is observable.** `compilation_counter` records Dynamo captures, Inductor compiles, and graph captures; the monitor logs per-module timing `vllm/compilation/counter.py`, `vllm/compilation/monitor.py`.

## 9. SGLang Implementation
- **Two entry points.** `install_torch_compiled` wraps a module with `torch.compile(fullgraph=True, backend=SGLangBackend)` and marks dynamic dims on first use; `patch_model` wraps the whole forward without fullgraph for the decode compile bucket `python/sglang/srt/compilation/compile.py:150-242`, `python/sglang/srt/compilation/torch_compile_decoration.py:43-67`.
- **The backend splits by configured ops.** `SGLangBackend` calls `split_graph` with `compile_config.split_ops`, builds a `PiecewiseCompileInterpreter`, and compiles each piece `python/sglang/srt/compilation/backend.py:223-273,371-478`.
- **Compilation and capture are one backend per piece.** `CUDAPiecewiseBackend` compiles a general shape plus `compile_sizes` and independently captures CUDA graphs for `cudagraph_capture_sizes`; a shape needing both is compiled then captured `python/sglang/srt/compilation/cuda_piecewise_backend.py:49-107`.
- **The original piecewise+CUDA backend** is [4ac8e09](https://github.com/sgl-project/sglang/commit/4ac8e09df0a908c05db4b952ce1b19d705dc92b8); `tc_piecewise` was retired as a user-selectable backend in [8b2aaf7](https://github.com/sgl-project/sglang/commit/8b2aaf70609244bb662da2aca202e7708d9d6b04).
- **Dynamic dims are marked explicitly.** `dynamic_arg_dims` maps arguments to dims; annotation inference marks dim 0, except mRoPE positions where the token axis is `-1`; forward-batch fields are marked separately `python/sglang/srt/compilation/compile.py:63-148`.
- **The decode compile path toggles fused ops.** `_to_torch` calls `enter_torch_compile`/`leave_torch_compile` on `BaseFusedOp` modules around the compiled call `python/sglang/srt/compilation/torch_compile_decoration.py:26-56`.
- **The compile cache is a Python file plus Inductor's cache.** `CompilerManager` reads/writes `sglang_compile_cache.py`; `InductorAdaptor.initialize_cache` points Inductor at the shared dir `python/sglang/srt/compilation/backend.py:82-160`, `python/sglang/srt/compilation/compiler_interface.py:170-230`.
- **Backend selection is platform-specific.** `make_backend` picks CUDA/NPU/XPU piecewise backends; NPU piecewise compile landed in [2d25767](https://github.com/sgl-project/sglang/commit/2d257677598134fbb091ecf5f023d1d678ee8c26).
- **CPU graphs have a separate compile grid.** `generate_cpu_graph_batch_sizes` derives sizes from `torch_compile_max_bs`; CPU prefill torch-compile graphs landed in [bf20186](https://github.com/sgl-project/sglang/commit/bf20186739060dadf3e1f4a9e8772917e710ff14) `python/sglang/srt/arg_groups/cuda_graph_hook.py:628-660`.
- **Compile runs only on the graph path.** `install_torch_compiled` installs a trampoline; the compiled callable is used only when `is_in_tc_piecewise_cuda_graph()` is true, else the original forward runs `python/sglang/srt/compilation/compile.py:225-242`.
- **The warmup-compile phase is marked.** `compile_phase` exposes `enable_torch_compile_warmup()` and the capture stream so the FX backend does not capture graphs during warmup `python/sglang/srt/compilation/compile_phase.py:1-57`.

## 10. Comparison

vLLM treats compilation as an engine-level mode with a custom backend, explicit split ops, dynamic-shape policy, and a compile cache; SGLang treats it as per-module decoration plus a piecewise backend, with a runtime trampoline and a separate decode `torch.compile` path. vLLM defaults to `VLLM_COMPILE` and integrates CUDA graphs through the same config; SGLang exposes `--enable-torch-compile` and limits compilation to a `torch_compile_max_bs` bucket. Both split at attention ops so CUDA graphs capture the rest, and both persist artifacts; vLLM uses binary/unpacked caches with compile factors, SGLang a Python cache file plus Inductor's cache.

## 11. Configuration / Compatibility

- vLLM: `--optimization-level` (`-O0`..`-O3`, default `O2`; maps to a preset `CompilationConfig`) `vllm/config/vllm.py:390-395,536`, `vllm/utils/argparse_utils.py:395-406`; `--compilation-config`/`-cc` JSON fields `mode`, `compile_sizes`, `compile_ranges_endpoints`, `splitting_ops`, `use_inductor_graph_partition`, `dynamic_shapes_config.type`, `custom_ops`, `inductor_passes`, `cache_dir`, plus top-level `--max-cudagraph-capture-size` `vllm/engine/arg_utils.py:1857-1868,1931`.
- SGLang: `--enable-torch-compile`, `--torch-compile-max-bs`, `--enable-torch-compile-debug-mode`, `SGLANG_TORCH_COMPILE_MODE`, `SGLANG_TORCH_DYNAMIC_SHAPE` (HIP), plus graph buckets.
- Constraints: `--disable-cuda-graph-padding` is incompatible with `--enable-torch-compile` `python/sglang/srt/arg_groups/validation_hook.py:325-333`; fullgraph needs every op traceable or explicitly split.
- Custom kernels need fake/meta registration and correct in-place semantics; a kernel that reallocates output breaks piecewise CUDA graphs.

## 12. Failure Modes / Diagnostics

| Symptom | Likely cause | Cheapest check |
|---|---|---|
| Startup takes minutes with many compiles | Dynamic dims unmarked / guard failures | Enable guard evaluation; inspect compile counter/cache hits |
| Graph break at a custom op | No fake/meta or data-dependent control flow | Run `TORCH_LOGS=graph_breaks`; add split or fake impl |
| Compiled path slower than eager | Bad fusion or lost split boundary | Compare piece count and per-piece timing |
| Recompiles every batch size | Compile sizes not covering the workload | Add sizes/ranges or mark dims dynamic |
| OOM after enabling compile | Inductor workspace or functionalized K/V clone | Check fused K/V and AOTAutograd clones |
| Cache miss every restart | Cache dir not persistent or factors change | Compare compile factors; set stable `cache_dir` |
| Verify phase recompiles | Verify query width absent from compile sizes | Add `1+k` sizes or varlen decode |

## 13. Performance Evidence

No measured numbers were captured. Fusion and launch-overhead gains are model- and shape-specific and remain `待验证` until measured with `gpu/dtype/shape/metric/value/source`.

## 14. Related Mechanisms

- implements: `mechanisms/kernel-gpu/kernel-fusion.md`
- uses: `mechanisms/graph-compile/cuda-graph.md`
- requires: `mechanisms/graph-compile/runtime-graph-management.md`
- requires: `mechanisms/kernel-gpu/kernel-dispatch.md`
- extends: `mechanisms/attention/attention-backend-dispatch.md`
- conflicts_with: dynamic-shape execution
- measured_by: `mechanisms/observability/end-to-end-metrics.md`

## 15. Sources

- vLLM: `vllm/config/compilation.py`, `vllm/compilation/decorators.py`, `vllm/compilation/wrapper.py`, `vllm/compilation/backends.py`, `vllm/compilation/piecewise_backend.py`, `vllm/compilation/compiler_interface.py`, `vllm/compilation/caching.py`, `vllm/compilation/counter.py`, `vllm/compilation/monitor.py`.
- SGLang: `python/sglang/srt/compilation/compile.py`, `.../backend.py`, `.../cuda_piecewise_backend.py`, `.../compiler_interface.py`, `.../torch_compile_decoration.py`, `.../compile_phase.py`, `python/sglang/srt/arg_groups/cuda_graph_hook.py`.
