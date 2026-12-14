# 通用知识 / Mechanisms / moe

- [Combine](combine.md)：Each token has `k` expert outputs produced on `k` different expert rows, often on different EP ranks.
- [Expert Compute](expert-compute.md)：Once tokens are routed, a MoE layer must run `E_local` small FFNs with different row counts.
- [Expert Load Balance](expert-load-balance.md)：Expert popularity is data-dependent and changes with the workload.
- [MoE Pipeline](moe-pipeline.md)：A MoE layer is a serial chain: dispatch (communication), expert GEMM (compute), combine (communication).
- [Router and Expert Selection](router-expert-selection.md)：A sparse MoE layer replaces one dense FFN with `E` experts and lets each token use only `k` of them.
- [Token Dispatch](token-dispatch.md)：After routing, a token's `k` expert rows are scattered: within a rank they are interleaved with every other token's routes, and across ranks they live on the EP owners of those experts.
