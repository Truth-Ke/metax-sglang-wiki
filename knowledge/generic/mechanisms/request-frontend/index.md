# 通用知识 / Mechanisms / request-frontend

- [CPU Scheduler Critical Path](cpu-scheduler-path.md)：An operator sees GPU utilization below 100% on a small model, TPOT jitter that tracks batch composition rather than context length, and throughput that does not improve when adding GPUs.
- [Chat Template and Tokenization](chat-template-tokenization.md)：Operators see three failure classes from this stage: TTFT dominated by CPU before the first engine step; token counts that differ from what the model was trained on (double BOS, missing generation
- [Detokenization and Postprocess](postprocess-parsing.md)：Operators see garbled characters at stream boundaries, stop strings leaking into the response, reasoning content mixed into visible text, tool calls duplicated or split across chunks, and CPU cost
- [Multimodal Preprocessing](multimodal-preprocess.md)：An operator serving a VLM sees TTFT dominated by time before the LLM prefill, host CPU saturated by image decode/resize, GPU memory spikes from encoder activations, and repeated requests for the same
