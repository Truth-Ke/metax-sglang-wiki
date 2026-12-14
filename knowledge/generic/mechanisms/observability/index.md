# 通用知识 / Mechanisms / observability

- [Cache and State Metrics](cache-state-metrics.md)：Two things look like "the cache is working": a high prefix-cache hit rate and a low KV usage.
- [Communication Metrics](communication-metrics.md)：TPOT rises with TP/EP degree but the GPU kernels are unchanged.
- [Diagnosis Maps](diagnosis-maps.md)：A latency regression produces a list of possible causes: queueing, cache miss, prefill compute, collective, kernel, scheduler overhead.
- [End-to-end Metrics](end-to-end-metrics.md)：A user reports "the service is slow".
- [GPU and Kernel Metrics](gpu-kernel-metrics.md)：Throughput is low but the scheduler says the batch is full.
- [Workload Dimensions](workload-dimensions.md)：An aggregate p99 hides the class that is failing.
