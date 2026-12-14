# 通用知识 / Mechanisms / pooling-reranking

- [Non-generation Serving](non-generation-serving.md)：Embedding, classification, scoring, and reranking models do not generate.
- [Pooling](pooling.md)：Embedding and reranking models produce one vector per sequence, but the engine holds a flat `[total_tokens, hidden]` buffer from a variable-length batch.
