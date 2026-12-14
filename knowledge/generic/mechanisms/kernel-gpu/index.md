# 通用知识 / Mechanisms / kernel-gpu

- [GEMM and GEMV](gemm-gemv.md)：Every linear layer is a matrix multiplication, and its shape changes by an order of magnitude between phases: prefill has `M` in the thousands, decode has `M = T` tokens (often 1-64).
- [Kernel Dispatch](kernel-dispatch.md)：The same logical operation has many implementations: a BF16 GEMM can be cuBLAS, FlashInfer, CUTLASS, CuTe-DSL skinny, or a split-K kernel; an RMSNorm can be CUDA, AITER, torch.compile, or native; an
- [Kernel Fusion](kernel-fusion.md)：A transformer block is a chain of small elementwise, normalization, RoPE, and quantization steps around a few large GEMMs and one attention kernel.
- [Memory Access](memory-access.md)：Most inference kernels are memory-bound: the arithmetic is simple, and the achieved HBM bandwidth is set by how the warps touch memory.
- [Runtime Kernels](runtime-kernels.md)：Between the large GEMMs and attention, a serving step runs a long list of small kernels: logits processing (temperature, penalties, bias, min-p, top-k/top-p), sampling, RoPE, RMSNorm
