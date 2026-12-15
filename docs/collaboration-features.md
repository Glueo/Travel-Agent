# 可选的协作增强

> 所有开关**默认关闭**，打开后才生效。
>
> Cat Café（[clowder-ai](https://github.com/zts212653/clowder-ai)）是一个多 Agent 群聊协作项目，本文对照它的设计说明每个机制的来源；表里的 `F` 编号指 clowder-ai 仓库 `docs/features/` 下的功能文档。

## 对照表：Cat Café 的技术点 ↔ 我们的项目

### 基础能力

| Cat Café | 我们这边 | 位置 |
|---|---|---|
| Agent 通过 MCP / CLI 用工具（function calling） | 有界工具循环、结构化错误、重试上限 | `provider.py` |
| Provider 适配层（Claude / Codex / Gemini 各一个 adapter） | 一个 OpenAI 兼容适配 + 各角色独立模型 | `llm.py`、`agents.py` |
| 超时、重试、取消 | 指数退避重试、取消信号、进程超时 | `llm.py`、`process.py` |
| @ 路由 + Worklist + 防乒乓（深度、去重） | 司机 `ask`：深度 1、同问去重、次数上限 | `collab.py` |
| 每个 Agent 只看自己的上下文 | 角色工具隔离、司机只看候选清单 | `roles.py`、`agents.py` |
| 视觉守护 / 每轮注入需求 | 每次修复都重新带上需求卡 | `team.py` |
| 运行证据落盘 | 一次运行一个目录、events.jsonl | `artifacts.py` |
| 质量门禁 | 程序核查（官方 schema + 八项 + 需求卡） | `review.py`、`official.py` |
| 冻结评测、不泄题 | freeze + 代码指纹、隐藏约束只在评测侧 | `compare.py` |
| 群聊 UI + 实时推送 | 群聊界面 + SSE + 回放 | `server.py`、`timeline.py` |
| 并发 + 断点续跑 | batch `--workers`、`--resume` | `batch.py` |

### 可选增强（9 项）

| 编号 | Cat Café 原型 | 我们的实现 | 开关 | 模块 |
|---|---|---|---|---|
| 1 | `MultiMentionOrchestrator`：一次 @ 多个 Agent，pending→running→partial→done/timeout，迟到回复不算 | 司机的 `ask_team`：同时问导游和管家，限时；超时只采用已到的答案，迟到的写进 `asks/NNN-late.json`，不并入候选 | `--parallel-ask`（collab） | `parallel.py`、`team.py`、`collab.py` |
| 2 | route-parallel + stream-merge（并发出发、按完成顺序合并）；QueueProcessor 按 (thread, cat) 的槽位 | 1–3 个司机并行出草稿，谁先完成谁先报；程序只用可见检查择优；同一角色同时只跑一个（RoleSlots） | `--drafts 3` | `parallel.py`、`team.py` |
| 3 | 流式输出、NDJSON 分帧、空闲超时 + 总时限 | SSE 流式接收，把增量拼回普通回复；空闲 60 秒 / 总 300 秒；中途重试会通知界面清空预览 | `--stream` | `llm.py` |
| 4 | Session Chain：85% 预警 / 90% 封存、transcript、`session_search`、bootstrap 交接包、compress/handoff/hybrid | 上下文预算：完整记录永远保留，发给模型的窗口可压缩旧结果或换新会话；交接包由程序从记录里拼出来；模型可用 `session_search` 找回旧数据 | `--context handoff` | `context.py`、`provider.py` |
| 5 | Skills 渐进披露（只给目录，用时加载） | 司机提示词只带「整体结构」+ 技能目录，其余规则用 `load_skill` 按需加载；规则原文仍只在 planner.md 一处 | `--skills` | `skills.py` |
| 6 | 跨家族互审 + LL-003（审查必须有明确立场） | 管家的模型（与司机不同家族）对照用户原话审每一版；每条意见必须原文引用用户的话，引不出来的程序直接丢掉 | `--cross-review` | `crossreview.py`、`prompts/reviewer.md` |
| 7 | 7 槽位经验笔记 + 晋升流水线（草稿→审核→冻结） | 从开发集运行里统计重复问题 → LL-NNN 草稿 → 人工 approve → freeze（哈希）→ 运行时注入司机任务；拒绝评测集运行、拒绝泄题 | `travel lessons`、`--lessons` | `lessons.py` |
| 8 | 载体健康 / 双适配器 | 每个模型一个熔断器（连续 3 次失败断开 60 秒），断开或暂时性错误时换 `[fallbacks]` 里的备用模型；轨迹里记下换了谁 | `--fallback` | `resilience.py` |
| 9 | MCP：「工具的 USB 接口」 | `travel mcp --role guide` 把库存工具作为 MCP 服务器（stdio），任何 MCP 客户端都能用，权限和分页与工具循环相同 | `travel mcp` | `mcp_server.py` |

### 不跟进的（以及原因）

| Cat Café 有 | 为什么不做 |
|---|---|
| 语音 / TTS、PWA、视频 | 产品形态，不是 Agent 核心；对出行规划的评测没有影响 |
| 飞书 / 微信 / GitHub 连接器 | 外部集成，需要账号和审批，与 ChinaTravel 沙盒无关 |
| Redis、插件市场、多用户登录 | 部署规模问题；单机实验用文件和线程就够 |
| 模型投票裁决 | 我们有程序核查，择优用程序打分更可复现（见下面的决定） |

## 设计决定与备选

| 决定 | 选了什么 | 备选 | 理由 |
|---|---|---|---|
| 并发方式 | 线程（ThreadPoolExecutor）+ 锁 + 角色槽位 | asyncio | 现有代码全是同步调用；线程改动小，且 contextvars 复制后界面观察点也能跟进线程 |
| 草稿择优后谁来修 | 主司机的模型修 | 让胜出草稿的模型修 | 修复环节保持和 Workflow 一致，只改变「第一版从哪来」这一个变量 |
| 草稿怎么选 | 程序按可见问题数择优（平手取靠前的） | 让模型投票 | 可复现、不花 token、不会看到隐藏约束 |
| 交接包 | 程序从完整记录拼出（查过什么、最后的草稿和问题） | 让模型写总结 | 程序拼的只含真实发生过的事，不会编；原文可用 session_search 找回 |
| 交叉审查的约束 | 每条意见必须原文引用用户的话，否则丢弃 | 相信审查模型 | 防止审查模型凭空要求（比如用户没说的「五星酒店」） |
| 经验笔记 | 只从开发集学，人工审核 + 冻结哈希后才能用 | 自动晋升 | 防止把评测集的答案「学」进去 |

## 用法

```bash
# 单条样本试开关（都只能和 --mode collab / team 搭配，single 模式只支持 --stream/--context/--fallback）
python -m travel_agent run --mode collab --parallel-ask --cross-review
python -m travel_agent run --mode collab --drafts 3
python -m travel_agent run --mode collab --context handoff --stream

# 新做法的对照实验
python -m travel_agent compare --approaches workflow,workflow-parallel-ask,workflow-handoff,workflow-drafts --repeats 3 --workers 4
```

| 做法 | 内容 |
|---|---|
| `workflow-parallel-ask` | Workflow + 并行互问 + 交叉审查 |
| `workflow-handoff` | Workflow + 会话交接（上下文预算） |
| `workflow-drafts` | Workflow + 三份草稿并行择优 |

### 经验笔记流程

```bash
python -m travel_agent batch --mode collab                       # 先在开发集上跑
python -m travel_agent lessons collect --from runs/batch-<时间>    # 统计重复问题 → LL-NNN 草稿
python -m travel_agent lessons show                              # 人工看
python -m travel_agent lessons approve LL-001 LL-003             # 审核通过
python -m travel_agent lessons freeze                            # 冻结（记哈希）
python -m travel_agent run --mode collab --lessons experiments/lessons.json
```

### MCP：给 Claude Code 等客户端用

```bash
python -m travel_agent mcp --role guide     # stdin/stdout，一行一条 JSON-RPC
```

Claude Code 的项目配置 `.mcp.json` 示例：

```json
{
  "mcpServers": {
    "travel-guide": {
      "command": "python",
      "args": ["-m", "travel_agent", "mcp", "--role", "guide"],
      "cwd": "/path/to/travel-agent"
    }
  }
}
```

### travel.toml 新增（可选）

```toml
# 备用模型：主模型断开时按顺序试备用模型
[fallbacks]
driver = ["kimi-k3", "deepseek-v4.1-flash"]

# 并行草稿：并行草稿用哪些模型；不写则用司机、导游、管家三个模型（三个不同家族）
[drafts]
models = ["glm-5.3", "kimi-k3", "deepseek-v4.1-flash"]
```

## 运行产物新增

| 文件 | 内容 |
|---|---|
| `asks/team-NNN.json` | 一次群问：目标、状态历史、已答、未答 |
| `asks/NNN-late.json` | 迟到的回答（只记录） |
| `drafts/ballot.json` | 每份草稿的模型、完成顺序、可见问题数、胜者 |
| `reviews/vNNN.json` | 交叉审查：结论、采纳的意见、被丢弃的意见 |
| `manifest.json` → `summary.features / parallel` | 打开了哪些开关；最多几个角色同时在跑 |
| 轨迹里的 `<context>` / `<fallback>` | 上下文压缩或交接、模型降级 |
