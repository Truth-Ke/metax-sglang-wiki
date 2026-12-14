# 通用知识 / Mechanisms / kv-cache-state

- [Eviction and Admission](eviction-admission.md)：Cached KV and active KV draw from one pool.
- [Hybrid KV and Recurrent State](hybrid-state.md)：Modern models mix full attention, sliding-window attention and linear/recurrent layers (Mamba2, Gated DeltaNet, KDA).
- [KV Layout and Addressing](kv-layout-addressing.md)：The attention kernel reads KV through a physical address computed from a logical (layer, block/page, head, token, channel) coordinate.
- [KV Offload and Tiering](cache-offload-tiering.md)：HBM cannot hold every reusable prefix at long context.
- [KV Quantization](kv-quantization.md)：KV bytes grow linearly with context and batch and can exceed the weight footprint at long context.
- [KV Transfer and Connector](kv-transfer-connector.md)：Prefill/decode disaggregation puts the prompt's KV on a prefill worker and the generation on a decode worker.
- [Paged KV Allocation](paged-kv-allocation.md)：A decoder that reserves KV for the worst case of every request must admit only `HBM_kv / (max_model_len * bytes_per_token)` sequences, and early-stopped requests leave their reservation idle.
- [Prefix Cache and Radix Tree](prefix-cache.md)：Repeated prompts recompute the same KV.
- [Recurrent State Pool](recurrent-state-pool.md)：Mamba2, Gated DeltaNet and KDA carry a fixed-size state per request instead of per-token KV.
- [Request KV Lifecycle](kv-lifecycle.md)：Every token of KV has an owner for exactly the interval in which it may be read.
