# 通用知识 / Concepts

- [Communication Cost](communication-cost.md)：An operator scales tensor parallelism from 1 to 2 GPUs and sees decode TPOT get worse, or scales to 8 and sees throughput plateau despite idle SMs.
- [Inference Request Lifecycle](inference-request-lifecycle.md)：An operator sees TTFT rise while GPU utilization falls, or throughput plateau long before the GPU is saturated.
- [Latency, Throughput, Goodput](latency-throughput-goodput.md)：A benchmark reports a higher tokens/s after a tuning change, but users complain that responses start later and stream in bursts.
- [Memory Hierarchy](memory-hierarchy.md)：Operators see three distinct symptoms that all look like "memory": startup OOM before any request, KV-cache exhaustion (preemption or admission rejection) at a concurrency well below the expected
- [Prefill vs Decode](prefill-vs-decode.md)：A serving system that reports good aggregate tokens/s can still deliver poor TTFT and TPOT because it mixes two workloads with different bottlenecks in one scheduling loop.
- [Roofline and Arithmetic Intensity](roofline-and-arithmetic-intensity.md)：An operator changes batch size, dtype, or quantization and sees throughput move in a direction the FLOP count does not explain.
