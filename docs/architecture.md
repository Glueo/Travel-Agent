# 架构与边界

## 已实现的数据流

```mermaid
flowchart LR
  CLI[CLI] --> Case[请求加载]
  Case --> Public[PlannerInput]
  Case --> Oracle[评测约束]
  CLI --> Tools[角色工具入口]
  Tools --> Worker[独立上游子进程]
  Plan[计划 JSON] --> Check[完整性与官方核查]
  Oracle --> Check
  Check --> Worker
  Worker --> DB[ChinaTravel 沙盒]
  Check --> Run[运行目录与报告]
```

`PlannerInput` 白名单保存 uid、原话、出发/目的城市、人数和天数；数据加载只使用 `ast.literal_eval` 解析原始约束列表。`BenchmarkCase.constraints` 留给核查端，模型材料应从 `case.planner` 构造。

正式模型工作区应只包含需求卡、允许的库存结果及当前候选。`runs/evaluator/`、原始 CSV、上游 query loader 和隐藏 DSL 对生成侧不可见。当前 `ToolService` 已按角色限制工具，排除了 `china_travel_load_query`、任意命令、split 管理与共享 `next_page`。子进程和 dataclass 本身提供应用层隔离；以后接入带文件/终端能力的 CLI 时，需要实际限制工作目录和文件权限，验证模型无法读取父目录的数据和评测材料。

## 已实现核查

1. 项目 `preflight`：城市、人数与请求一致；天数一致；每日编号连续；行程和每日活动非空。
2. 官方 schema：使用官方 `output_schema.json` 和 jsonschema，返回字段路径与错误。
3. 官方八项核查：activity grounding、intercity、attractions、hotels、restaurants、innercity transport、time、space；分别保存原始 flags、messages 与异常。
4. 官方 DSL：调用 `evaluate_constraints_py` 并保存逐条结果；空约束记 `not_evaluated`。官方 False 同时覆盖约束违反与 DSL 求值错误，当前报告保留该语义。约束列表在计划副本上按官方顺序执行；结束后比较输入，检测到变更则记 `error` 并拒绝通过，保留官方原始结果。
5. 项目通过条件：preflight、schema、八项官方检查和全部提供的 benchmark 约束均通过。运行成功、个别约束通过与整例通过分别报告。

schema 失败时跳过后续语义核查并给出 `not_evaluated`；一个官方检查发生异常时记录 `error`，其余检查继续。原始官方判据保持原样。场景解释限于静态沙盒，语义需求及现实可订性另行审阅。

官方 schema 主要描述字段结构：时间只检查格式，金额未设非负范围，城际 start/end 仅要求出现。细节合法性由事实/时空核查覆盖其支持的范围，后续生成契约需继续细化。DSL 对 result 使用 Python bool 转换，例如非空字符串也为真；当前适配保留官方评分口径，仅接受本地已登记的可信 benchmark 约束。输入前后比较用于检测可观察的最终变更，不是对任意约束程序的无副作用证明。

## 工具约定

每个调用构建独立上游环境；以完整查询和显式 offset 翻页，避免“最近一次查询”被另一个角色覆盖。额外 filters 在完整 DataFrame 上执行，再排序和分页；query_id 绑定查询、附加条件和排序，不包含分页位置。来源快照指纹记录在实验 provenance 中。

`ok`、`empty`、`not_found`、`invalid_input`、`forbidden`、`error`、`timeout`、`cancelled` 分开。票价缺失保持 null。多条件 filters 格式为 `field/op/value`，支持 eq/ne/le/lt/ge/gt/contains。

`goto` 返回的是官方路线估算结构：cost 表示单价性质的费用，缺少 plan 需要的 price、地铁 tickets 或出租车 cars。司机业务适配须结合人数/车辆数构造 plan transport 并按官方计费规则计算总 cost，再进入 schema 与官方核查；当前工具层保留原始估算口径。

角色权限由程序实例持有：导游可查景点/餐饮/住宿/坐标；司机可查往返/通勤/坐标/营业；管家可查询全部库存以核算需求；单 Agent 基线使用 planner 权限。具体角色的写权限与版本合并在后续工作流中实现。

## 运行设施

`process.py` 同时收集 stdout/stderr，超时与取消终止进程组并回收，严格解析 JSON；用于可信的本地 worker。真实云 CLI 的 NDJSON 事件转换、登录验证、流式使用量与工具回传属于后续 Provider。

每次实验生成独立 run_id；`plans/v001.json` 等产物使用排他创建，事件追加写入 `events.jsonl`，manifest 原子替换最终状态。布局：

- `planner/input.json`：生成可见需求。
- `evaluator/case.json`：仅评测侧可见的来源与约束。
- `plans/v001.json`、`input_source.json`：候选及其来源哈希。
- `tools/*.json`：本次工具探测的输入输出。
- `provenance.json`：Python、依赖、原始文件及沙盒/上游树指纹。
- `report.json`、`report.md`：机器/人类可读核查结果。
- `manifest.json`、`events.jsonl`：运行身份、模式、时长与终止状态。

## 业务闭环

Provider 契约位于 `contracts.py`。三角色流水线（`team.py`）：

管家形成需求卡 → 导游提供候选 → 司机提交计划 → 程序核查＋需求卡核对 → 按问题归属交回对应角色修改 → 全量复核。

执行器持有调用预算、修复次数、plan_version 与最终状态。每次提案带 base_version；版本过期必须基于当前计划重新处理。对等群聊模式（`chatroom.py`）去掉了固定顺序，见 [peer-chat.md](peer-chat.md)。
