# 通用知识 / Mechanisms / parallelism

- [Attention Data Parallelism](attention-data-parallelism.md)：Standard TP shards attention heads across the whole TP width.
- [Data Parallelism](data-parallelism.md)：One replica cannot use the whole cluster: TP/PP have saturated, the model already fits, and throughput must grow with request concurrency.
- [Decode Context Parallelism](decode-context-parallelism.md)：Decode attention is KV-bandwidth bound: each step reads the request's whole KV cache, and a single GPU's HBM bandwidth caps tokens/s.
- [Expert Parallelism](expert-parallelism.md)：MoE weights dominate HBM: a DeepSeek-class model has hundreds of experts, and TP-sharding every expert matrix is wasteful because only `top_k` experts are active per token.
- [Parallelism Composition](parallelism-composition.md)：Real deployments combine TP, PP, DP, EP, and context parallelism on one rank set.
- [Pipeline Parallelism](pipeline-parallelism.md)：The model does not fit in the aggregate HBM of one node's TP×DP replicas, or the deployment must cross nodes where TP collectives are too slow.
- [Prefill Context Parallelism](prefill-context-parallelism.md)：Long prompts make prefill the dominant TTFT term, and attention's quadratic work plus the attention workspace do not fit comfortably on one rank.
- [Tensor Parallelism](tensor-parallelism.md)：One layer's weights do not fit on one GPU, or one GPU cannot sustain the per-token compute at the target batch/latency.
- [Topology-aware Parallelism](topology-aware-parallelism.md)：The same TP/PP/DP/EP composition runs at very different speeds depending on which ranks share an NVLink domain, which share a PCIe root complex, and which cross InfiniBand/RoCE.
