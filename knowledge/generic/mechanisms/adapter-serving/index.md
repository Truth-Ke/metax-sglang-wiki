# 通用知识 / Mechanisms / adapter-serving

- [Adapter Memory](adapter-memory.md)：A multi-tenant endpoint serves one base model with dozens of LoRA adapters.
- [Distributed Adapter Serving](distributed-adapters.md)：The base model is tensor-parallel or expert-parallel, but an adapter is a small dense matrix that must be applied to every rank's shard.
- [Heterogeneous Adapter Batching](heterogeneous-batching.md)：A continuous batch contains requests for different adapters.
- [Tenant Isolation](tenant-isolation.md)：Several tenants share one base model and a pool of adapters.
