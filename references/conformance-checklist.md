# Wiki 评审检查单（批判性吸收版）

来源：用户提供的“做好一个 wiki 的十个方面”经验，以及 `LMDeployWiki-20261126.tar.gz` 的
`LMDeployWiki/README.md`。本检查单只吸收适用于 **MetaX MACA sglang fork** 的条目：这是一个
厂商分支知识库，不强行套用跨引擎优化 taxonomy，但证据、检索、可维护性、评审流程按同一标准执行。

## 0. 已核实的关键事实（决定评审边界）

- 仓库 `MetaX-MACA/sglang` 的 1,522 条“沐曦作者提交”分布在各发布分支，**不是都在 pinned 分支**：
  - 仅 49 条可达 `release/v0.5.22-cr1`，75 条可达 `release/v0.5.22`，0 条同时可达；
  - 1,398 条只在 `release/v0.5.7`…`v0.5.21`、`main` 等历史分支；
  - 113 条有同 Change-Id 的 pinned 分支副本（`pinned_twin`）。
- 因此每条提交必须标注：`pinned=cr1|0522|both|none`、所在分支、是否有 pinned twin。
- 当前能力/默认值/flag 的结论，只能引用 pinned 分支可达的提交，或引用 pinned 代码中的
  `file:line`；历史分支提交只能作为“该改动曾被引入”的证据，不能当作当前状态。

## 1. 边界与读者

- [ ] README 一句话说清回答哪类问题、给谁看。
- [ ] 明确非目标（不是 upstream 镜像、不是 benchmark 数据库、不替代 checkout）。
- [ ] 明确权威边界：运行时行为以 pinned checkout 为准。
- [ ] 定义页面粒度（一页一个决策问题；小技巧进 pitfall，大主题拆组页+叶子页）。
- [ ] **共性 vs 沐曦特有分离**：
  - `common`：upstream SGLang 通用机制/flag，未被沐曦改动；
  - `metax`：MACA 后端/驱动/硬件/沐曦 patch；
  - `branch`：cr1 与 0522 的差异；
  - `mixed`：同页同时讲两类，必须用显式小节分开并在顶部给对照表。
- [ ] 每页 frontmatter 有 `scope`；`kb.py query --scope common|metax|branch` 可过滤。
- [ ] 有一个 `topic-common-vs-metax` 总览页，作为两张地图的入口。
- [ ] README 给出“共性地图”和“沐曦特有地图”两条导航线，而不是混成一个列表。

## 2. 信息架构

- [ ] 唯一主入口（README/index）且 30 秒能看懂。
- [ ] `sources/ → topics/ → queries/` 三层不混。
- [ ] 组页 + 叶子页，叶子可从组页点达；从首页 ≤3 次点击到任意页。
- [ ] 无孤儿页；无死链；目录深度 ≤3。
- [ ] 稳定 ID 与稳定文件路径；重命名留 alias/redirect。
- [ ] 每页有 related / 上级 / 来源链。

## 3. 页面写作

- [ ] 先瓶颈/机制，再实现，再边界，最后坑；不是 flag 清单搬运。
- [ ] 区分“机制”与“flag 入口”。
- [ ] 不跨分支推断：cr1 有 ≠ 0522 有；历史分支有 ≠ pinned 有。
- [ ] 证据充分就直说；只在 pin 外/未测量处加限定，避免满页“可能”。
- [ ] 性能数字必须带 workload/topology/baseline/metric/concurrency；否则标“待验证”。
- [ ] 命令可复制；术语先定义。

## 4. 证据与版本

- [ ] 每个结论有 pin（commit/tag）与 `verified_at`。
- [ ] 证据分级：source_verified / commit_verified / doc_verified / synthesized。
- [ ] 状态分级唯一且 pin-scoped；`not-found` 写明搜索范围。
- [ ] 每个 present/partial/unsupported 有 landmark（file:line / commit / doc）。
- [ ] file:line 经校验存在且在文件行数内。
- [ ] **每条被引用的提交有可点击 URL**（`https://github.com/MetaX-MACA/sglang/commit/<hash>`）。
- [ ] supersession 可查：revert / remove / replace / deprecate 不得当现状。
- [ ] post-pin 变更单独标注。
- [ ] hypothesis 隔离，写最便宜验证方法。
- [ ] 不复制跨模型/跨 GPU 数字；单次测量标注。

## 5. 数据模型

- [ ] frontmatter 必填字段齐全；ID 前缀规范。
- [ ] 标签在 `data/tags.yaml`；别名只做查询扩展。
- [ ] capability 与 recipe/hypothesis 状态词表不混。
- [ ] scope 结构化（engine/backend/model/hardware/topology）。
- [ ] sources/related/capability_ids 可解析，引用不存在即失败。
- [ ] YAML 的 symptom/root_cause/fix/workload/baseline 进索引。
- [ ] 台账能回答：每条提交的主题、分支、pinned 可达性、pinned twin、supersession、URL。

## 6. 检索与 Agent 接口

- [ ] 查询按问题设计（TTFT、OOM、prefix cache hit 0、PD 报错），不只标题。
- [ ] 索引 symptom/root_cause/fix。
- [ ] 精确模型名/版本 token 不被拆坏（Qwen3-0.6B、DSV4、K3）。
- [ ] 硬件词不淹没内容词；`--hardware` 显式过滤。
- [ ] 别名覆盖 DCP/PD/APC/OOM/TTFT、cr1/0522 等。
- [ ] `--json`/compact 输出可用；结果带 id/path/type/status/score。
- [ ] acceptance query 固定集有 top-k 回归。

## 7. 质量门

- [ ] schema/必填/唯一 ID/引用/标签/链接。
- [ ] file:line 存在与范围；public flag/route 存在。
- [ ] commit coverage 求和、inventory 与 README/SKILL/tests 一致。
- [ ] frontmatter 坏页不得静默消失；重复 YAML key 报错。
- [ ] 索引 freshness。
- [ ] checkout 缺失时 WARN，并说明“0 errors ≠ 全部检查已跑”。
- [ ] freeze_snapshot 在 clean tree 上记录 git_commit/worktree_dirty/hash。

## 8. 评审流程

- [ ] 两轮：第一轮内容/证据/矛盾；第二轮验证修复 + 交叉复核。
- [ ] 按主题分片，多 agent；只读 reviewer；每条 finding 给 URL/file:line/最小修复。
- [ ] 负向优先（先找说错的，再找缺的）。
- [ ] 专门查过度防御与过度断言。
- [ ] 修复逐条 PASS/FAIL 复验；audit 记录谁发现、怎么修。

## 9. 维护与发布

- [ ] 新提交先入台账再读 diff，只更新受影响页面。
- [ ] verified_at 可筛过期页；owner 明确。
- [ ] deprecation：旧页标 superseded + 指向新页，不静默删除。
- [ ] post-pin watch list。
- [ ] 大改后 freeze + manifest hash；引用 snapshot/commit，不引用 dirty tree。
- [ ] README/CHANGELOG 记录本版新增/修正。

## 10. UX 与反模式

- [ ] 首页：是什么/给谁/从哪开始/不是什么。
- [ ] 代码块可复制；表格不过宽；每页显示 pin 与 last verified。
- [ ] 零依赖离线可读；不写 secret/敏感日志。
- [ ] 反模式清单逐条自查：按目录写、跨引擎推断、not-found 无范围、paper 当 measured、
      无 baseline 的倍数、状态词三套、孤儿页、死链、旧 flag、validate 绿即万事大吉。

## 11. 本轮评审的判定词表（逐提交）

- `represented`：页面已覆盖且 file:line/分支正确。
- `important-missing`：真实行为差异/坑未进 wiki。
- `historical-only`：只在历史分支，作为当前依据不成立；若有 pinned twin 需对齐。
- `superseded`：已被 revert/replace，wiki 不得当现状。
- `misclassified`：台账主题错误。
- `scope-out`：纯 CI/docs/build 噪声，明确不进 wiki。
