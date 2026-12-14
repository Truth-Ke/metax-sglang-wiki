# 通用知识 / Mechanisms / attention

- [Attention Algorithms](attention-algorithms.md)：Attention is the only operator whose work grows with context length on every decode step.
- [Attention Architectures](attention-architectures.md)：Every attention architecture trades KV-cache bytes against the key set each token can read.
- [Attention Backend Dispatch](attention-backend-dispatch.md)：A serving engine ships many attention kernels: FlashAttention 2/3/4, FlashInfer, Triton, FlashMLA, CUTLASS MLA, TensorRT-LLM MHA/MLA, AITER, and model-specific sparse kernels.
- [Attention Data Layout](attention-data-layout.md)：Attention kernels are addressed by raw pointers.
- [Attention Kernel Families](attention-kernels.md)：Backend dispatch chooses a kernel family; this page is what those families are.
