# 机器契约

| 规则 | 事实源 |
|---|---|
| 字段白名单/类型/枚举 | `governance/schemas/frontmatter.schema.json` |
| 目录 Profile → OKF type、必填字段 | `governance/schemas/profiles.yaml` |
| domain/technology/platform/branch/status 注册值 | `governance/schemas/registries.yaml` |
| 索引与检索行为 | `scripts/_knowledge_core.py` |
| 查询 CLI/MCP 契约 | `scripts/knowledge_query.py`、`mcp-server/server.py` |

Schema、Profile、Registry、Contract 冲突时先定位唯一事实源，再在同一变更中修正实现与文档；
不要在某张卡或某个消费者里加局部例外。
