# 通用知识 / Mechanisms / input-reduction-adjacent

- [Input Reduction](input-reduction.md)：Prompt tokens set prefill compute, KV growth, and TTFT.
- [Model Cascade](model-cascade.md)：One model size cannot serve a mixed-difficulty workload efficiently: a small model is cheap but fails hard requests, while a large model meets quality but pays full cost on easy traffic.
- [Semantic Cache](semantic-cache.md)：Many production workloads contain near-duplicate requests: the same support question phrased differently, a canonical FAQ, or a shared system prompt with a small variable suffix.
