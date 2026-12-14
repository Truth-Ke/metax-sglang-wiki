# 通用知识 / Mechanisms / reliability-capacity

- [Admission and Backpressure](admission-backpressure.md)：An inference scheduler's waiting queue is unbounded unless something bounds it.
- [Capacity Planning](capacity-planning.md)：Capacity planning decides how many replicas, which GPU type, which TP/PP degrees, and (for disaggregated serving) what prefill:decode ratio meet an SLO at peak load.
- [Failure and Recovery](failure-recovery.md)：A distributed inference engine fails in ways a single process does not: one rank hits an NCCL timeout, a GPU faults, a scheduler process dies, a KV transfer never completes, or the engine hangs with
