# 三人对等群聊（Agentic 的第一版：开放群聊）

比方：三个人在一个群里商量行程。谁想叫谁，就在消息开头写「@导游」（把便条塞进对方信箱，排队处理）；
想同时问两个人，就用 ask 工具发一张「问卷」，立刻拿回编号继续干活，等对方都答完，群里会自动贴出「结果汇总」。
三个人都对同一版方案投了赞成票，才交给程序裁判打分。

## 对应 Cat Café 的技术点

`F` 编号指 [clowder-ai](https://github.com/zts212653/clowder-ai) 仓库 `docs/features/` 下的功能文档。

| 我们 | Cat Café | 作用 |
|---|---|---|
| `mentions.py` 行首 @ 解析（去掉代码块、别名、@所有人） | 回复里 @ → A2A 链 | 第一种 @：入队串行 |
| `mailbox.py` Mailbox.enqueue 唯一入口 | InvocationQueue + WorklistRegistry | 去重、合并、深度上限、每人回合上限、防乒乓（2 次警告/4 次阻断） |
| `Mailbox.ready(busy)` + RoleSlots | QueueProcessor processingSlots[(thread,cat)] | 同一角色串行，不同角色并行 |
| `callbacks.py` CallbackHub（invocation id + token，回合结束吊销） | MCP 回调鉴权 | 过期回合的工具调用被拒（stale_invocation） |
| `AskBook` 状态机（幂等、超时、迟到答复记录） | MultiMentionOrchestrator | 第二种 @：异步 ask，汇总作为新消息投递，不会死锁 |
| `propose_plan` + `vote` 全票 → 裁判 | （我们新增） | 共识后再判定，不是固定流水线 |

## 默认上限

总跳数 15、每人回合 8、信箱排队 5、ask 链深 2、每人 ask 4 次、ask 超时 240 秒、最多交裁判 2 次、token 预算 80 万；冷场提醒 2 次后以「无共识」收尾。

## 用法

```bash
python -m travel_agent run --mode chat --uid <样本>
python -m travel_agent run --mode chat --chat-workers 1   # 固定发言顺序的对照（agentic-open-serial）
python -m travel_agent compare --approaches workflow,agentic-open,agentic-open-serial
```

产物：`turns/NNN-角色/`、`proposals/`、`asks/`、`chat/thread.json` 等。群聊 UI 里选「三人对等群聊」。

## 参照 Cat Café 的 4 处细节

| 细节 | Cat Café | 我们的实现 |
|---|---|---|
| 行中 @ 提示 | #417 / #1062：动作词紧挨着 @（请、帮、交接给、看一下……）但不在行首时，群里贴「想交接给 @X？把它放到新一行开头」 | `mentions.inline_handoffs`；群里发一条 `hint`，并在写的人下一回合提醒；永远不据此派单 |
| 新鲜度闸门 | F254：发起 multi_mention 时如有未读新消息，返回 `held` + 预览，读完再改 | `Room.held`：`ask`、`propose_plan` 调用时如有别人新发的消息，返回 `held`（`newer_messages_available`、最多 5 条预览），预览算已读，再调一次即可 |
| 乒乓细节 | F167 Phase D：只算一对一推送；发言超过 200 字或做了实事，同一对的计数重置为 1 | `enqueue(solo=…, substantive=…)`；`MailLimits.long_text = 200` |
| 失败不丢任务 | 失败的目标仍留在队列里，记录失败原因和次数 | `Mailbox.requeue`：回合 failed 时把这批任务放回队首，每项最多重试 1 次（`max_attempts`） |

结果里新增 `requeued`（重排次数）和 `held_calls`（被闸门拦下的调用次数）。

有意不同：问链深度我们是 2（被问的人还能再问第三个人，但不能回头问），Cat Café 是 1（正在回答群问的 Agent 不能再发起群问）。
