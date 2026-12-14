# 通用知识 / Mechanisms / weight-memory

- [GPU Memory Planning](gpu-memory-planning.md)：An engine must divide one HBM budget among weights, KV cache, activation and workspace peaks, CUDA graph pools, allocator fragmentation, and runtime headroom.
- [Weight Loading](weight-loading.md)：A 100B-parameter BF16 checkpoint is ~200 GB that every new replica, restart, or scale-out must move from storage to HBM before the first request.
- [Weight Residency and Offload](weight-residency-offload.md)：Weights are resident in HBM for the life of the engine, and that residency is the largest fixed deduction from the KV-cache budget.
