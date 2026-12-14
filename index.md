# MetaX MACA sglang Wiki — 索引

> 人类入口。Agent 路由读 `SKILL.md`；能力矩阵运行 `python3 scripts/kb.py matrix` 或看
> `queries/by-capability.md`。

## 通用知识（vLLM / SGLang）

- [通用知识入口](knowledge/generic/index.md)：成本模型 + 103 个机制页 + 6 个概念页（TP/PP/DP/EP、KV Cache、调度、attention、MoE、量化、通信、PD、观测等）。
- 查询：`python3 scripts/knowledge_query.py search "<问题>" --platform c500`（通用页 `platforms: [agnostic]`，会与 MetaX 卡一起返回）。

## MetaX 特化

## 从这里开始

| 问题 | 页面 |
|---|---|
| 两条分支差在哪？ | [分支差异](knowledge/metax/topics/differences.md) |
| 总览与阅读路径 | [总览](knowledge/metax/topics/overview.md) |
| 平台检测为什么 `is_cuda()` 为真？ | [平台与设备](knowledge/metax/topics/platform.md) |
| 怎么构建 wheel？ | [构建与工具链](knowledge/metax/topics/build.md) |
| kernel 有哪些硬约束？ | [内核约束](knowledge/metax/topics/kernels.md) |
| attention/indexer 怎么选？ | [attention 与 indexer](knowledge/metax/topics/attention.md) |
| KV 显存怎么算？ | [KV 与显存](knowledge/metax/topics/kv-memory.md) |
| W4A8/W8A8/INT8 怎么配？ | [量化](knowledge/metax/topics/quantization.md) |
| DeepEP/EPLB/SBO | [MoE 与通信](knowledge/metax/topics/moe.md) |
| DSpark 投机 | [投机解码](knowledge/metax/topics/speculative.md) |
| PD/HiCache/Mooncake | [PD 与 HiCache](knowledge/metax/topics/pd-hicache.md) |
| 启动参数与服务行为 | [服务与 runtime](knowledge/metax/topics/serving.md) |
| 分布式与 prefill delayer | [分布式](knowledge/metax/topics/distributed.md) |
| 部署前检查 | [部署清单](knowledge/metax/topics/deploy-checklist.md) |
| 某个功能能不能用？ | [能力矩阵](queries/by-capability.md) |
| 报错了/变慢了 | [坑（按症状）](queries/by-symptom.md) |
| 什么还没验证？ | [假设](queries/by-hypothesis.md) |

## 硬件

- [C500](knowledge/metax/hardware/c500.md)
- [C550](knowledge/metax/hardware/c550.md)
- [C600U](knowledge/metax/hardware/c600u.md)

## 工程经验

- [推荐配置](queries/by-recipe.md)
- [能力矩阵](queries/by-capability.md)
- [公开接口](queries/by-interface.md)
- [坑](queries/by-symptom.md)
- [未验证假设](queries/by-hypothesis.md)

## 证据

- 提交语料：`sources/metax/commit-{attn,build,dist,dspark,memory,misc,moe,pd,quant,server}.md`
- 文档来源：`src-metax-docs`、`doc-main-guide`
- 全量台账：`data/metax_commits.tsv`、`data/commit-ledger-metax.tsv`
- 上游索引：[by-upstream](queries/by-upstream.md)

## Agent 与工具

- [SKILL.md](SKILL.md)
- [CLAUDE.md](CLAUDE.md)
- [设计文档](docs/README.md)（整合稿 + 两份原文快照）
- [schema](references/schema.md)、[primer](references/primer.md)、[示例](references/examples.md)、[模板](references/optimization-template.md)
