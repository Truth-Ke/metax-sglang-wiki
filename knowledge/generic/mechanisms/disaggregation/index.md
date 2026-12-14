# 通用知识 / Mechanisms / disaggregation

- [Attention/FFN Disaggregation](afd.md)：Inside a transformer layer, attention and FFN have different scaling: attention grows with context length and KV cache, FFN grows with hidden size and (for MoE) expert count.
- [Encoder-Prefill-Decode Disaggregation](epd.md)：A multimodal request runs a vision/audio encoder, then prefill, then decode.
- [Frontend Disaggregation](frontend-disaggregation.md)：The CPU frontend does chat templating, tokenization, multimodal preprocessing, JSON-schema/tool parsing and detokenization.
- [KV Handoff](kv-handoff.md)：Between prefill and decode, the request's KV cache must move from the worker that computed it to the worker that will read it.
- [Multi-stage Serving](multistage-serving.md)：A model can be a graph of stages with different resource profiles: text encoder → denoiser → VAE decoder for diffusion; encoder → prefill → decode for a VLM; text encoder → AR model → vocoder for
- [Multi-turn P/D](multiturn-pd.md)：In a multi-turn conversation, turn `n+1` repeats turn `n`'s prompt plus the generated tokens.
- [P/D Transfer Optimization](pd-transfer-optimization.md)：A correct handoff can still be slow: per-token slice transfer turns one request into `tokens × layers` small RDMA requests, a layout mismatch forces a gather/scatter on the critical path, or the
- [Prefill/Decode Disaggregation](pd-disaggregation.md)：Colocated prefill and decode interfere: a long prefill inserted into a decode step raises tail ITL, while decode occupancy limits how many prefill tokens a step can take.
