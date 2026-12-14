# 通用知识 / Mechanisms / quantization

- [Activation Quantization](activation-quantization.md)：A W8A8 kernel needs both operands in FP8/INT8.
- [Numerical Quality](numerical-quality.md)：Quantization trades bits for bytes, and the operator sees the trade as a distribution shift in logits.
- [Quantization Runtime Compatibility](quant-runtime-compatibility.md)：A quantization recipe is a tuple of decisions - checkpoint format, scale layout, kernel family, GPU architecture, KV dtype, adapter path, speculative draft - and each pair can be incompatible.
- [Quantized Compute](quantized-compute.md)：A quantized checkpoint is useful only if the matrix multiplication consumes the packed values and scales directly.
- [Weight Quantization](weight-quantization.md)：At decode, a batch of `T` tokens reads every weight matrix once per forward, and the kernel is a GEMV whose traffic is the weight bytes.
