# Travel Agent Lab：多角色协作的中文旅行规划 Agent
<img width="1669" height="1000" alt="image" src="https://github.com/user-attachments/assets/d7d6e294-948f-42d9-b30a-79dfea586ab4" />

把一句中文出行需求（例如「两个人从上海去杭州玩三天，必须高铁往返，想去西湖，总预算 4000 元」）变成一份可以直接执行、并通过 ChinaTravel 官方核查的结构化行程：车次、景点、三餐、住宿、市内交通和每一项费用。

管家、导游、司机三个 Agent 各用不同的模型、各拿不同的工具，像群成员一样互相 @、提问、提方案、投票，三人达成一致后再交给程序裁判核查。项目用 Python 标准库从零实现了工具循环、多 Agent 调度、消息队列、回调鉴权、上下文管理和评测流水线，没有依赖任何 Agent 框架。

## Agent系统功能

**单 Agent 与工具调用**
- 有界工具循环（`provider.py`）：OpenAI 兼容的 function calling，每次任务限制模型轮数和工具次数；工具错误作为结构化结果回传让模型自我纠正，同一错误限制重试次数；支持取消，完整记录轨迹与 token。
- 流式输出（`llm.py`）：SSE 增量解析，区分空闲超时和总超时；网关瞬时错误（429/5xx、超时）退避重试，全局信号量限制并发请求数。
- 确定性计算交给程序：路线换算成计费交通段（`transport.py`），预算、点名地点、交通方式由程序核对（`review.py`），模型只负责选择和编排。
- 提示词工程：每个角色一份提示词（`prompts/`），有测试守着提示词里不能出现隐藏评测约束。
<img width="1675" height="1001" alt="image" src="https://github.com/user-attachments/assets/a6cc7a0c-ad75-46f7-8a8c-3c9157cdcf56" />

**多 Agent 协作**
- 角色隔离：每个角色只能调用自己的工具（`roles.py`）；导游给出的每个候选都必须能在它引用的那次查询结果里找到，否则被程序删掉，从源头防幻觉。
- 对等群聊（`chatroom.py`，`--mode chat`）：没有固定流程。开场三人并行发言，之后谁叫谁由各自决定；`propose_plan` 提交方案、`vote` 表态，全票通过才交裁判。
- 两种 @：回复行首 @ 进入对方信箱串行处理（`mentions.py`）；`ask` 工具发起异步提问，立即返回编号继续干活，对方答完后自动汇总成新消息，避免互相等待造成死锁（`callbacks.py` 中的提问状态机，含幂等、超时、迟到答复）。
- 消息队列（`mailbox.py`）：唯一入队入口，负责去重合并、跳数上限、每人回合上限、排队上限和防乒乓（同一对角色来回推送超过阈值先警告后阻断）；同一角色串行、不同角色并行；失败的任务放回队首重试一次。
- 回调鉴权：每个回合签发独立的 invocation id 和 token，回合结束即吊销，过期回合的工具调用会被拒绝。
- 职责收窄与分工（Agentic，`--chat-roles strict`，见 [docs/strict-roles.md](docs/strict-roles.md)）：司机只查城际交通、决定顺序和时间；导游查地点并排每日骨架；管家拆预算、选住宿、核算每版花费；伸手用别人的工具会被程序拒绝，并提示该去问谁。相邻地点之间的路线和全部计费字段由程序调用官方 goto 补齐（`division.py` 的 `fill_routes`），结果存成草稿，提交时不必重发整版方案。
- 后台消息调度队列：@、`ask` 和程序通知都先进队列，空出来的角色取走自己的条目开一轮；页面上实时显示每个条目从排队、执行到处理完（或失败回队、被拒）的过程。
- 协作细节：等待条件（`hold_ball`）、假终局检测（说了「交给某某」却没有真正路由时提醒）、新鲜度闸门（提方案前有未读新消息先返回预览）、用户中途插话（加急插队）、私聊提问、结构化交接。
<img width="1672" height="997" alt="image" src="https://github.com/user-attachments/assets/555b5808-2f41-4998-93d7-c85cdcde42e6" />

**上下文与记忆**
- 会话延续（`chatkit.py`）：每个角色保留自己的对话，第一次发言看全量材料，之后只看增量；旧工具结果折叠成摘要；群规常驻系统提示词，保证每轮的提示词前缀逐字不变。
- 按角色配置会话策略：Agentic 里管家每轮全新、只看现状，导游和司机延续会话并分别设封存阈值；回合结束后大段工具参数折叠成摘要；群聊记录按字数预算从新往旧取，长消息保留头尾。
- 上下文预算（`context.py`）：接近上限时压缩或封存会话，并让角色写五段式交接说明，新会话从交接说明接着做。
- 按需加载与检索：Skills 按需展开规则（`skills.py`）；`read_messages`、`search_thread` 先看摘要、需要时再读全文。
- 记忆（`memory.py`、`lessons.py`）：角色笔记本、运行后反思、从开发集运行中归纳经验笔记，人工审核后冻结才能使用，并防止评测题泄漏进经验。

**质量保障与稳健性**
- 三层核查：官方 schema、八项常识检查（事实、时空、费用）、需求卡逐条核对；问题按归属分派给导游或司机修复，全量复核。
- 自查与交叉审查：司机交方案前可调用 `check_plan` 自查；可选让另一模型家族的审查员复核（`crossreview.py`），意见必须引用用户原话。
- 熔断与降级（`resilience.py`）：主模型连续失败时熔断，按顺序切到备用模型。
- 看门狗与断点续跑：回合超时自动中止并重试；运行状态写快照，崩溃后可从断点继续；批量实验支持 `--resume`。

**评测与工程化**
- 评测防泄漏：隐藏约束只在评测子进程里使用，模型和修复环节都看不到；`--feedback oracle` 是有意的作弊对照，产物里会显式标记。
- 实验设计：开发集和冻结评测集分开，冻结时记录提示词和源码指纹；多次重复报告均值和范围，用 bootstrap 置信区间和 McNemar 配对检验判断差异是否显著（`stats.py`）；失败样本计入分母。
- 可观测：每次运行一个目录，保存模型可见输入、完整对话、工具轨迹、每一版行程和核查结果；trace span 与摩擦指标（`telemetry.py`）。
- 产品界面：本地 Web 群聊界面（HTTP + SSE 实时推送，支持回放和插话），兼做评测台：按角色选模型和思考强度、自由输入 / 样本测试 / 批量评测、批量看板（协作过程、通过率、对照组、逐例回放）、实时消息调度队列；停止按钮能打断正在等待的模型调用；MCP 服务器把库存工具和群聊工具开放给外部 MCP 客户端。
- 测试：480 个测试，用假模型和假工具覆盖调度、并发、超时、中断和失败路径。

## 做法与对照

| 做法 | 说明 |
|---|---|
| 单 Agent | 一个规划师模型在工具循环里自己查数据、排行程 |
| 三角色Workflow | 管家整理需求卡 → 导游挑候选 → 司机排行程；核查后按问题归属交回导游或司机修一次 |
| Agentic旅游设计 | 司机排顺序和时间、导游排每日骨架、管家管预算和住宿，三者随时可以互相ask协商，最后投票通过最终行程 |

## 架构

**Workflow**（`--mode workflow`）：固定顺序的三角色流水线。

```text
用户原话 ──► 管家 steward（无工具）──► 需求卡 card.json
                                         │
                       ┌─────────────────┴─────────────────┐
                       ▼                                   ▼
             导游 guide（景点/餐厅/酒店工具）        司机 driver（城际交通/goto 工具）
                 候选清单，每项带 query_id ──────────► 完整行程 plans/v001.json
                                                           │
                       ┌───────────────────────────────────┘
                       ▼
       程序核查：官方 schema + 八项常识检查 + 需求卡逐条核对（review.py）
                       │ 问题按归属分派：数据错→导游，排程/交通/金额→司机
                       ▼
             修复一次 → plans/v002.json → 全量复核
                       │
                       ▼
       评测：官方隐藏约束（只在评测侧，模型和修复环节都看不到）
```

**Agentic**（`--mode agentic`）：没有固定顺序，三人在群聊里协商，程序只管边界、队列和裁判。

```text
              用户原话 / 中途插话
                       │
                       ▼
   ┌────────── 消息调度队列（mailbox.py：去重、跳数、防乒乓）──────────┐
   │        @ 进信箱串行处理；ask 异步提问，答完自动汇总成新消息        │
   ▼                         ▼                                  ▼
 管家 steward             导游 guide                       司机 driver
 需求卡、拆预算、选住宿     查景点餐厅、排每日骨架            城际交通、顺序和时间
   │       越权调用别人的工具 → 程序拒绝，并提示该去问谁（roles.py）    │
   └──────────────► propose_plan 提方案（路线和计费由程序补齐）◄────┘
                                   │
                          vote：三人全票通过（反对要有依据）
                                   │
                                   ▼
        程序裁判：官方 schema + 八项常识检查 + 需求卡核对 → 不过就带着问题回群里再改
```

几条贯穿全项目的设计：

- **工具循环有界**（`provider.py`）：每次任务最多 12 轮模型、40 次工具；工具错误作为结构化结果回传让模型自我纠正，同一错误最多重试 2 次；可取消，完整记录轨迹和 token。
- **确定性计算交给程序**：goto 路线由程序换算成计费交通段（`transport.py`），预算、点名地点、交通方式由程序核对（`review.py`），模型只做选择和编排。
- **评测不泄露**：隐藏约束 hard_logic 只进核查子进程；是否修复、反馈内容都只依据用户可见的规则检查。`--feedback oracle` 是故意的作弊版对照，产物中显式标记。
- **角色隔离**：每个角色只能拿到自己的工具（`roles.py`），司机看不到导游的对话，只看到候选清单；导游的每个候选都必须出现在它引用的那次查询结果里，否则被程序删掉。
- **每次运行可审计**：一次运行一个目录，保存模型可见输入、完整对话、工具轨迹、每一版行程、每一版核查、问题清单和用量。

## 开始使用

### 1. 目录布局

数据集不在本仓库里。把仓库和数据放在同一个父目录下（`travel.toml` 里的 `data_root = "../data"`）：

```text
workspace/
  data/            ChinaTravel 数据与官方代码，自行下载（见下一节）
  travel-agent/    本仓库
```

### 2. 下载数据（ChinaTravel）

本项目的请求、沙盒数据库和官方核查代码都来自 [ChinaTravel](https://github.com/LAMDA-NeSy/ChinaTravel)（南京大学 LAMDA-NeSy）。数据按 CC BY 4.0 发布，官方代码按其仓库许可证；本仓库不再分发它们，请从原处获取：

```bash
cd workspace
mkdir -p data/raw data/upstream/ChinaTravel && cd data/raw
BASE="https://www.modelscope.cn/api/v1/datasets/Cbphcr"
curl -sL "$BASE/ChinaTravel-Sandbox/repo?Revision=master&FilePath=raw/ChinaTravel_sandbox_zh.zip" -o ChinaTravel_sandbox_zh.zip
curl -sL "$BASE/ChinaTravel/repo?Revision=master&FilePath=easy.csv" -o easy.csv
curl -sL "$BASE/ChinaTravel/repo?Revision=master&FilePath=human.csv" -o human.csv
shasum -a 256 ChinaTravel_sandbox_zh.zip easy.csv human.csv
cd .. && unzip -q raw/ChinaTravel_sandbox_zh.zip -d sandbox      # 得到 data/sandbox/database/
```

三个文件的 SHA-256 应为：

| 文件 | SHA-256 |
|---|---|
| `ChinaTravel_sandbox_zh.zip` | `42d95ff7b8f96574d0ee972ca77599258e4854a219617868caeb462b79c715bd` |
| `easy.csv` | `cb0b7940defa8a9b260bac12bee3fb3254678883b40371c3ca8f33c5f37153e3` |
| `human.csv` | `2f0d61e37665a345bd428732ace6e1ce9d6de2af8d292047bcf5cc1c4f9cfc78` |

官方代码：下载 [LAMDA-NeSy/ChinaTravel](https://github.com/LAMDA-NeSy/ChinaTravel) 的 main 分支，解压到 `data/upstream/ChinaTravel/ChinaTravel-main/`，再把它的数据库目录链到沙盒：

```bash
cd workspace/data
ln -s "$(pwd)/sandbox/database" upstream/ChinaTravel/ChinaTravel-main/chinatravel/environment/database
```

`experiments/cases.json` 只记录样本的 split 和 uid（加一句用途说明），不含题面和约束，运行时从上面的 CSV 读取。

### 3. 安装

需要 Python 3.12（依赖锁定的 numpy 1.26.4 和官方核查代码在 numpy 2 下不兼容，3.13 及以上装不上）：

```bash
cd workspace/travel-agent
python3.12 -m venv .venv && source .venv/bin/activate     # 或 conda create -n travel python=3.12
python -m pip install -e '.[dev]'
python -m travel_agent doctor      # 检查依赖、数据哈希、上游代码和 database 链接
python -m travel_agent smoke       # 不调用模型的设施冒烟
```

### 4. 测试

```bash
python -m pytest -q
```

测试用假模型、假工具，不联网、不调用模型。标了 `integration` 的测试要读真实 ChinaTravel 数据和官方代码：没下载数据时它们会自动跳过（30 个），其余 450 个照常运行；数据放好后全部会跑。只想跑不依赖数据的部分可用 `python -m pytest -q -m "not integration"`。

`smoke` 查询五类真实工具，并检查人工构造的空活动负例。退出码 0 表示设施正常、负例被拒绝；报告中的 `plan_passed: false` 是预期结果。

### 5. 接入模型

模型通过任意 OpenAI 兼容的 chat completions 接口调用（OpenAI、DeepSeek、Kimi、智谱等官方接口或本地网关均可），默认地址 `http://127.0.0.1:8787/v1`，用环境变量 `TRAVEL_LLM_BASE_URL` 改成你自己的地址；单次请求超时用 `TRAVEL_LLM_TIMEOUT`（秒）。各角色用哪个模型写在 `travel.toml` 的 `[models]`，模型名按你的网关填写。模型名后面可以加思考强度，例如 `some-model#high`（可选 minimal / low / medium / high），发送时会变成 `reasoning_effort`。需要鉴权的服务把 key 放进环境变量 `TRAVEL_LLM_API_KEY`，会以 `Authorization: Bearer <key>` 发送；key 只从环境变量读取，不写进配置文件和运行产物。例如：

```bash
export TRAVEL_LLM_BASE_URL="https://api.example.com/v1"
export TRAVEL_LLM_API_KEY="sk-..."
```

## 快速开始：跑一条样本

```bash
python -m travel_agent run                       # 单 Agent：一个规划师 + 最多修复 1 次（默认样本，上海→杭州 1 天）
python -m travel_agent run --mode workflow       # Workflow：管家 → 导游 → 司机
python -m travel_agent run --mode agentic        # Agentic：三人群聊协作
```

结果在命令输出的 `run_dir`：`itinerary.md` 是中文行程表，`report.md` 是核查报告和版本历史。

## 群聊界面

```bash
python -m travel_agent serve          # 打开 http://127.0.0.1:8765 ，加 --open 自动开浏览器，--port 换端口
```

在聊天框里输入旅行需求（或从「样本」下拉选一条数据集样本），管家、导游、司机会像群成员一样依次发言、互相 @；每次工具调用、查询结果、核查报告都能点开看完整内容，正在跑的过程通过 SSE 实时推送，左侧可以打开 `runs/` 里的任何一次运行回放（命令行跑的也行）。自由输入的需求没有隐藏约束，按格式和八项检查判定，页面会标明。只用 Python 标准库，没有新增依赖。

页面上有三种模式：Agentic（默认）、Workflow、单 Agent。

- **模型设置**（右上角）：网关地址，每个角色的模型和思考强度，每个角色可以先测一下能不能用。
- **输入框三种用法**：自由输入、样本测试（开发集和冻结评测集）、批量评测。
- **批量评测看板**：进度、协作过程（提问、派活、越权拦截、预算工具调用、提案版本、共识率）、通过率和指标，可以选以前任意一组做对照；点逐例结果的状态就在群聊里回放；运行中可以跟随群聊、可以停止。
- **消息调度队列**（群聊运行时在下方）：每个条目的状态（排队中 → 执行中 → 已处理，失败回队、被拒）、来源、谁派给谁、等了多久，以及三个角色是空闲、执行中还是在等待；执行中的角色可以「停下」。

## 可选的协作增强

并行互问（多目标状态机、限时、迟到不采用）、并行草稿择优（按完成顺序合并 + 角色槽位）、流式输出、会话链（上下文预算、交接包、`session_search`）、Skills 按需加载、跨模型交叉审查、经验笔记、模型降级熔断、MCP 服务器，均可通过命令行开关打开。设计与用法见 [docs/collaboration-features.md](docs/collaboration-features.md)；群聊模式的会话、记忆、审查、可观测等机制见 [docs/chat-mechanisms.md](docs/chat-mechanisms.md)。

## 实验流程

```bash
python -m travel_agent batch                     # 7 条苏杭开发样本，单 Agent
python -m travel_agent batch --mode workflow     # 7 条苏杭开发样本，Workflow
python -m travel_agent batch --mode agentic      # 7 条苏杭开发样本，Agentic
python -m travel_agent freeze --from evaluation  # 冻结 20 条未见评测样本并记下代码指纹（只能一次）
python -m travel_agent compare --approaches single,workflow,agentic --repeats 3 --workers 4   # 三类各跑 3 次
```

所有通过率的分母都是全部样本，没交出行程或出错的样本按未通过计。

## 命令

| 命令 | 行为 |
|---|---|
| `travel doctor` | 检查解释器、依赖版本、数据哈希、上游文件与 database 链接 |
| `travel query [--split human --uid <UID>]` | 输出一条真实请求中模型可见的字段 |
| `travel tools --role guide` / `travel tool <工具名> --args '<JSON>'` | 列举角色允许的库存工具 / 执行一次查询，支持分页、筛选、排序 |
| `travel smoke` | 本地工具＋负例核查的端到端设施实验，不调用模型 |
| `travel evaluate <行程.json>` | 对指定行程运行完整核查 |
| `travel run [--mode single\|workflow\|agentic] [--max-repairs 1] [--feedback user\|oracle] [--model <模型>]` | 为一条样本生成行程并核查、按需修复。最终状态 passed / exhausted（修复用完仍不过）/ invalid（可见检查全过，只有隐藏约束不过）/ failed（没交出行程）/ cancelled / error；退出码 0 通过、1 行程不合格、130 取消、2 错误 |
| `travel batch [--mode ...] [--set development] [--workers N] [--resume <目录>]` | 对 `experiments/cases.json` 中一组样本 run 并汇总到 `runs/batch-<时间>/summary.md`；可并发、可断点续跑 |
| `travel freeze [--from evaluation]` | 把一组样本复制为 frozen_evaluation，记录提示词和源码指纹；已冻结时拒绝 |
| `travel compare [--approaches single,workflow,agentic] [--repeats 3]` | 在冻结集上对照三类系统（可重复 N 次报平均和范围），输出格式、八项、隐藏约束、整例通过率和平均轮数、token、耗时；消融变体见 `compare.py` 的 `APPROACHES` |
| `travel steer [--approaches agentic,workflow] [--after 60]` | 中途改需求对照：Agentic 在运行中途收到改动并调整，Workflow 停下后带着新要求重跑；程序核对改动是否被满足，见 [docs/strict-roles.md](docs/strict-roles.md) |
| `run` / `batch` 的协作增强开关 | `--parallel-ask` `--drafts N` `--stream` `--context none\|compress\|handoff\|hybrid` `--skills` `--cross-review` `--lessons <文件>` `--fallback`，默认全关 |
| `travel mcp [--role guide]` | 把该角色的库存工具作为 MCP 服务器（stdio JSON-RPC）提供给 Claude Code 等客户端 |
| `travel lessons collect\|approve\|archive\|freeze\|show` | 从开发集运行整理经验笔记，人工审核后冻结才能用 |
| `travel serve [--port 8765] [--open]` | 启动群聊界面：选模型和思考强度，自由输入 / 样本测试 / 批量评测，实时观看群聊和调度队列，回放 `runs/` |
| `run` / `batch` 的群聊开关 | `--mode agentic` 是 Agentic（等同 `--mode chat --chat-roles strict`）；只用 `--mode chat` 是不收窄职责的开放群聊；其余 `--chat-*` 开关见 [docs/chat-mechanisms.md](docs/chat-mechanisms.md) |
| `python -m travel_agent.cases [--evaluation]` | 从 easy/human CSV 重新筛出开发集（上海→苏杭 1–3 天），或按规则抽出 20 条评测集 |

全局 `--config` 放在子命令前，配置中的路径相对配置文件解析。

## 目录

```text
travel-agent/
  travel.toml                 数据位置、超时、默认样本、每个角色的模型
  src/travel_agent/
    config.py / data.py       配置与路径边界；CSV 请求、PlannerInput、BenchmarkCase
    roles.py / tools.py       角色工具权限；无状态、按角色受限的库存工具入口
    contracts.py              AgentTask/AgentResult/Provider 契约、RequirementCard 需求卡
    official.py / _worker.py  官方 schema＋八项核查＋DSL 的隔离子进程
    _tool_worker.py           官方库存执行、多条件筛选、分页、缺价归一
    validation.py             项目完整性检查
    llm.py / provider.py      模型调用、回复解析、有界工具循环 ChatProvider
    transport.py / extract.py goto 换算为交通段、从回答中取出 JSON
    prompts/                  planner / steward / guide / driver / chat / reviewer 提示词（不含隐藏约束，有测试守着）
    planner.py                单 Agent 的规划师
    feedback.py               核查报告 → 中文问题清单；oracle 对照模式
    workflow.py               run_single：规划 → 核查 → 有界修复 → 复核
    agents.py                 管家、导游、司机三个角色；候选溯源 ground_candidates
    review.py                 Workflow 审阅：可见检查按 flag 分派、需求卡逐条核对、候选范围
    team.py                   run_team：Workflow 的串行调度、版本号校验、按角色修复
    collab.py                 Workflow 里司机的 check_plan 自查与 ask 提问
    itinerary.py              行程 JSON → 中文行程表
    cases.py / batch.py       样本筛选、批量运行汇总
    compare.py                冻结评测集、单 Agent / Workflow / Agentic 对照（含消融变体）与重复实验
    artifacts.py / process.py 运行目录与事件；JSON 子进程、超时、取消
    diagnostics.py / experiment.py  环境诊断；离线核查与 smoke
    live.py / timeline.py     运行过程的观察点（无观察者时不做事）；事件、消息、产物 → 群聊条目
    server.py / web/          群聊界面的本地服务（HTTP + SSE）与单页前端
    evalboard.py              页面上的模型设置、批量评测与看板数据
    division.py               Agentic 的分工：每日骨架、选住宿、程序补路线和计费（fill_routes）
    steer.py                  中途改需求对照（travel steer）
    parallel.py               多目标问答状态机、角色槽位、按完成顺序收结果
    context.py                上下文预算：压缩 / 交接 / 混合，session_search
    skills.py                 按需加载的规则技能
    crossreview.py            交叉审查（意见必须引用用户原话）
    lessons.py                经验笔记：收集、审核、冻结、防泄题
    resilience.py             熔断器与备用模型
    mcp_server.py             MCP 服务器（stdio）
    features.py               协作增强开关
    chatroom.py               对等群聊：开场、调度、提案投票、裁判、看门狗、快照、职责边界、消息调度队列
    mailbox.py / mentions.py  信箱队列（去重、上限、防乒乓）；@ 解析
    callbacks.py              群聊工具的回调接口与鉴权、异步提问状态机
    chatkit.py / memory.py    会话延续、持球、名单、交接；笔记本、反思、经验
    telemetry.py / stats.py   trace 与摩擦指标；显著性检验
    cli.py / __main__.py      命令入口
  tests/                      单元测试（假模型、假工具）与本地集成测试
  experiments/cases.json      开发样本与冻结评测集
  runs/                       每次运行的独立产物
```

## 致谢与来源

- **数据与官方核查**：[ChinaTravel](https://github.com/LAMDA-NeSy/ChinaTravel)，南京大学 LAMDA-NeSy。请求 CSV 与沙盒数据库按 CC BY 4.0 使用；官方 schema、DSL、八项事实/时空/费用检查与库存工具由 ChinaTravel 官方代码提供，按其仓库许可证使用。本仓库不包含这些数据和代码，只通过薄适配（`official.py`、`_worker.py`、`_tool_worker.py`）在子进程中调用。
- **工程参考**：[Cat Café / Clowder AI](https://github.com/zts212653/clowder-ai)（MIT）。群聊路由、@ 解析、防乒乓、回调工具、会话链、并行调度等机制参照了它的设计，源码注释里写明了对应出处；本仓库是用 Python 重新实现，没有复制它的源码。

## 许可证

本仓库代码按 [MIT](LICENSE) 发布。ChinaTravel 数据（CC BY 4.0）和官方代码不在本仓库内，使用时遵循它们各自的许可证。
