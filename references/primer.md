# Primer：这个 wiki 怎么读

这是一份 **MetaX（沐曦）MACA sglang 特化知识库**，不是跨引擎的通用手册。内容来自 `MetaX-MACA/sglang` 的 1,522 个沐曦作者提交（逐条 triage），主线是 cr1（`release/v0.5.22-cr1`），并标注 0522（`release/v0.5.22`）的分叉。

## 入口顺序

1. `topic-maca-overview`：分支基线、阅读路径、证据口径。
2. `topic-maca-differences`：cr1 vs 0522、与上游 sglang、与 vLLM-MetaX 的开关对照。
3. 硬件：`hw-c500`、`hw-c550`、`hw-c600u`。
4. 子系统：platform / build / kernels / attention / kv-memory / quantization / moe / spec / pd-hicache / serving / distributed。
5. 部署：`topic-maca-deploy-checklist`，再按症状查 `queries/by-symptom.md`。
6. 证据：`sources/metax/commit-*.md` 与 `data/metax_commits.tsv`。

## 页面地图

| 层 | 页面 |
|---|---|
| 总览 | `topic-maca-overview` |
| 平台/构建/内核 | `topic-maca-platform`、`topic-maca-build`、`topic-maca-kernels` |
| 子系统 | `topic-maca-attention`、`topic-maca-kv-memory`、`topic-maca-quant`、`topic-maca-moe`、`topic-maca-spec`、`topic-maca-pd-hicache`、`topic-maca-serving`、`topic-maca-distributed` |
| 差异/部署 | `topic-maca-differences`、`topic-maca-deploy-checklist` |
| 硬件 | `hw-c500`、`hw-c550`、`hw-c600u` |
| 能力 | `cap-*`（`queries/by-capability.md`） |
| 坑 | `pitfall-*`（`queries/by-symptom.md`） |
| 推荐配置 | `recipe-*` |
| 未验证假设 | `hyp-*`（`queries/by-hypothesis.md`） |
| 提交语料 | `upstream-metax-{attn,build,dist,dspark,memory,misc,moe,pd,quant,server}` |
| 文档来源 | `src-metax-docs`、`doc-main-guide` |

## 回答问题时

- 先给结论，再给分支、开关默认值、代码位置和限制。
- 能力状态按 capability 页的 status；没有能力页的，给 topic 页证据。
- 性能问题先确认是 cr1 还是 0522，再看 `pitfall-*`；未实测的优化建议标“待验证”。
