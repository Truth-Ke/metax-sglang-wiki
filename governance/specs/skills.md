# Skill 契约

- 对外主入口是 `knowledge-query`：先确认平台，`discover` 健康检查，`search` 只返回定位符，
  Agent 读卡全文并核对来源后再回答。
- CLI：`scripts/knowledge_query.py discover|search`；MCP：`discover|search|read_card`。
- 索引由 `scripts/knowledge_index.py build|verify --level full` 准备；索引缺失/过期时
  Query 与 MCP 都 fail-closed，不扫描全库兜底。
- 平台缺省由 `.metaxwiki/knowledge.env` 的 `METAXWIKI_KNOWLEDGE_PLATFORM` 提供；显式参数优先。
- 本仓暂不提供 ingest/trace producer；知识生产走人工/Agent 编辑 + lint 门禁，避免未审内容入库。
