# 查询示例

```bash
cd <path-to-MetaXWiki>

# 自然语言
python3 scripts/kb.py query "PD peer draft 怎么设"
python3 scripts/kb.py query "W4A8 必须 low_latency 吗"
python3 scripts/kb.py query "HiCache group_bytes 16"
python3 scripts/kb.py query "cr1 和 0522 有什么区别"
python3 scripts/kb.py query "mcoplib ImportError"

# 按类型/标签
python3 scripts/kb.py query --type pitfall --tag oom
python3 scripts/kb.py query --type capability --status partially_supported
python3 scripts/kb.py query --tag pd-disaggregation --type topic

# 精确取页
python3 scripts/kb.py get topic-maca-differences --follow-sources
python3 scripts/kb.py get cap-pd-peer-draft --json
python3 scripts/kb.py get pitfall-pd-swa-mismatch --body-only

# 正则搜索
python3 scripts/kb.py grep "SGLANG_PD_PEER_SPECULATIVE_NUM_DRAFT_TOKENS" --only topics
python3 scripts/kb.py grep "kpool_fp8_index" "index_kpool" --any

# 矩阵与索引
python3 scripts/kb.py matrix
python3 scripts/kb.py status
python3 scripts/kb.py index
python3 scripts/kb.py validate
```

## 典型问题 → 页面

| 问题 | 先看 |
|---|---|
| 这条分支有没有 INT8 KV？ | `cap-int8-kv`、`topic-maca-differences` |
| W4A8 为什么必须 low_latency？ | `cap-w4a8-ll`、`topic-maca-moe` |
| PD 启动报 swa item length mismatch | `pitfall-pd-swa-mismatch`、`recipe-dspark-pd` |
| 导入就 ImportError | `pitfall-mcoplib-import` |
| 想搭 HiCache + Mooncake | `cap-hicache-maca`、`cap-mooncake-ssd`、`recipe-hicache-mooncake` |
| 想确认 C550 能不能跑 FP4 | `hw-c550`、`hyp-c550-fp4` |
