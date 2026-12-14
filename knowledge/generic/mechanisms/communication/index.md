# 通用知识 / Mechanisms / communication

- [Collective Algorithms](collective-algorithms.md)：The primitive is fixed but the algorithm is not: the same all-reduce can run as a ring, a tree, recursive doubling, a one-shot exchange, a two-shot reduce-scatter + all-gather, or a vendor collective.
- [Communication Cost Model](communication-cost.md)：Operators need to know whether a step is compute-bound or communication-bound before changing a flag.
- [Communication Primitives](communication-primitives.md)：TP, EP, CP and PP turn every layer boundary into a rank-group exchange.
- [Communication/Compute Overlap](communication-overlap.md)：A step costs `compute + communication` when the collective is on the critical path, and `max(compute, communication)` when it is not.
- [Interconnect and Network](interconnect-network.md)：Two GPUs can be connected by NVLink, PCIe, an XGMI/UALink fabric, or a NIC path, and the same collective or KV transfer can be much slower on the wrong one (magnitude 待验证).
