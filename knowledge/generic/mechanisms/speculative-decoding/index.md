# 通用知识 / Mechanisms / speculative-decoding

- [Adaptive Speculation](adaptive-speculation.md)：A fixed depth is wrong for most traces: low batch + high acceptance wants more drafts; high batch is target-compute-bound and extra verify rows cost throughput; novel text rejects after the first.
- [Draft Methods](draft-methods.md)：A target decode step emits one token but reads the whole weight matrix and the request's KV cache: HBM-bandwidth bound at small batch, KV/attention bound at large batch.
- [Speculative Runtime Integration](speculative-runtime.md)：Speculation adds a draft stage, extra KV slots, a second model and variable-length verify batches to the scheduler and model runner.
- [Verification and Acceptance](verification-acceptance.md)：Drafting helps only if the target can check many candidates in one forward and commit the longest prefix the target would have produced anyway.
