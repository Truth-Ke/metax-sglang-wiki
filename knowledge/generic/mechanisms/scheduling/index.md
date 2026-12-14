# 通用知识 / Mechanisms / scheduling

- [Chunked Prefill](chunked-prefill.md)：A long prompt produces one very large prefill step.
- [Continuous Batching](continuous-batching.md)：A static batch runs until its longest sequence finishes.
- [Distributed Scheduling](distributed-scheduling.md)：A deployment with more than one engine replica must decide which replica gets each request, and replicas that run MoE/EP collectives must agree on when to step.
- [Microbatch and Overlap](microbatch-overlap.md)：A synchronous engine alternates: the CPU schedules, the GPU executes, the CPU processes the result, then schedules again.
- [Preemption](preemption.md)：The KV pool fills before the running set can finish.
- [SLO-aware Scheduling](slo-aware-scheduling.md)：A deployment has latency targets: interactive TTFT under a few hundred milliseconds, batch jobs allowed minutes.
- [Scheduling Policies](scheduling-policies.md)：Two engines with identical hardware and load can differ in p99 TTFT because they admit waiting requests in a different order (待验证; no measured 2x figure is recorded).
