"""Switches for the Cat Café-inspired collaboration features, all off by default.

Approaches A-D run with every switch off: nothing here changes what a run does unless
it is asked for on the command line (or by a compare approach that names it).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Any

from .context import STRATEGIES


@dataclass(frozen=True)
class Features:
    parallel_ask: bool = False        # 7.1 ask_team: one question to several roles in parallel
    ask_timeout: float = 240.0        #     seconds before unanswered roles count as missing
    drafts: int = 1                   # 7.2 >1: that many driver drafts in parallel, best one by visible checks
    stream: bool = False              # 7.3 streaming responses with idle / total timeouts
    context: str = "none"             # 7.4 none / compress / handoff / hybrid
    context_budget: int = 24000       #     tokens one model call may carry before the strategy acts
    skills: bool = False              # 7.5 driver rules as load_skill skills (progressive disclosure)
    cross_review: bool = False        # 7.6 the steward's model reviews each plan against the user's words
    lessons: str | None = None        # 7.7 path to a frozen lessons file
    fallback: bool = False            # 7.8 backup models from travel.toml [fallbacks] + circuit breakers

    def __post_init__(self) -> None:
        if self.context not in STRATEGIES:
            raise ValueError(f"context must be one of {STRATEGIES}")
        if not 1 <= self.drafts <= 3:
            raise ValueError("drafts must be 1-3")
        if self.ask_timeout <= 0:
            raise ValueError("ask_timeout must be positive")

    def enabled(self) -> list[str]:
        default = Features()
        return [field.name for field in fields(self)
                if getattr(self, field.name) != getattr(default, field.name)
                and field.name not in ("ask_timeout", "context_budget")]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_args(cls, args: Any) -> "Features":
        return cls(
            parallel_ask=getattr(args, "parallel_ask", False),
            drafts=getattr(args, "drafts", 1) or 1,
            stream=getattr(args, "stream", False),
            context=getattr(args, "context", "none") or "none",
            skills=getattr(args, "skills", False),
            cross_review=getattr(args, "cross_review", False),
            lessons=str(args.lessons) if getattr(args, "lessons", None) else None,
            fallback=getattr(args, "fallback", False),
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "Features":
        return cls(**(data or {}))


def add_arguments(command: Any) -> None:
    """The stage 7 switches on `travel run` and `travel batch`."""
    group = command.add_argument_group("阶段 7（参照 Cat Café，默认全关）")
    group.add_argument("--parallel-ask", action="store_true", help="collab 模式：司机可用 ask_team 同时问导游和管家")
    group.add_argument("--drafts", type=int, default=1, help="team/collab：司机并行出几份草稿（1-3），按可见检查择优")
    group.add_argument("--stream", action="store_true", help="流式接收模型输出（空闲超时 + 总时限）")
    group.add_argument("--context", choices=STRATEGIES, default="none",
                       help="上下文预算策略：compress 折叠旧结果 / handoff 会话交接 / hybrid 先折叠再交接")
    group.add_argument("--skills", action="store_true", help="司机的规则改为按需加载的技能（load_skill）")
    group.add_argument("--cross-review", action="store_true", help="管家的模型对照用户原话交叉审查每版行程")
    group.add_argument("--lessons", help="使用一份已冻结的经验笔记（travel lessons freeze 之后）")
    group.add_argument("--fallback", action="store_true", help="模型连续失败时按 travel.toml [fallbacks] 换备用模型")
