"""CLI for infrastructure checks, local inventory and offline evaluation."""

import argparse
from dataclasses import replace
import json
import os
import sys
from pathlib import Path

from .config import load_config
from .data import load_case
from .diagnostics import doctor
from .experiment import evaluate_file, smoke
from .planner import make_planner
from .roles import ROLE_TOOLS
from .tools import ToolService
from .agents import team_roles
from .batch import run_batch
from .cases import load_case_list
from .compare import APPROACHES, fingerprint, freeze, resolve_approach, run_compare
from .features import Features, add_arguments as add_feature_arguments
from . import lessons as lesson_store
from .team import run_team
from .workflow import run_single


def parser():
    result = argparse.ArgumentParser(description="旅游 Agent 本地实验设施")
    result.add_argument("--config", type=Path, default=Path("travel.toml"))
    commands = result.add_subparsers(dest="command", required=True)
    commands.add_parser("doctor", help="检查 Python、依赖、原始快照和上游路径")
    for name in ("query", "evaluate"):
        command = commands.add_parser(name)
        command.add_argument("--split", choices=["easy", "human"])
        command.add_argument("--uid")
        if name == "evaluate":
            command.add_argument("plan", type=Path)
    commands.add_parser("smoke", help="真实工具查询＋synthetic 负例核查，模型调用为零")
    run = commands.add_parser("run", help="用规划师模型为一条样本生成行程并核查（会真实调用模型）")
    run.add_argument("--split", choices=["easy", "human"])
    run.add_argument("--uid")
    batch = commands.add_parser("batch", help="对 cases.json 里的一组样本逐条 run 并汇总（会真实调用模型）")
    for command in (run, batch):
        command.add_argument("--mode", choices=["single", "workflow", "agentic", "team", "collab", "chat"],
                             default="single",
                             help="single 单 Agent；workflow 管家→导游→司机（司机可自查、可提问）；agentic 三人群聊协作"
                                  "（职责收窄、互相 @ 与提问、三人一致后才判定）。team / collab / chat 是底层写法："
                                  "collab 即 workflow，chat --chat-roles strict 即 agentic")
        command.add_argument("--model", help="single 模式的规划师模型，默认取 travel.toml [models] planner")
        command.add_argument("--max-repairs", type=int, default=1, help="核查不通过时最多修复几次，0 为不修复")
        command.add_argument("--feedback", choices=["user", "oracle"], default="user",
                             help="user 只用格式和八项检查；oracle 额外给出隐藏约束（仅作对照实验，仅 single）")
        add_feature_arguments(command)
        add_chat_arguments(command)
    batch.add_argument("--cases", type=Path, default=Path("experiments/cases.json"))
    batch.add_argument("--set", dest="case_set", default="development")
    batch.add_argument("--resume", type=Path, help="接着跑一个中断的批量目录（runs/batch-…），已完成的样本不再重跑")
    frozen = commands.add_parser("freeze", help="把 development 样本冻结为正式评测集，并记下代码指纹（只能做一次）")
    frozen.add_argument("--cases", type=Path, default=Path("experiments/cases.json"))
    frozen.add_argument("--from", dest="source", default="development")
    compare = commands.add_parser("compare", help="在冻结评测集上对照单 agent、workflow、agentic 三类系统（会真实调用模型）")
    compare.add_argument("--cases", type=Path, default=Path("experiments/cases.json"))
    compare.add_argument("--set", dest="case_set", default="frozen_evaluation")
    compare.add_argument("--approaches", default="single,workflow,agentic",
                         help="逗号分隔：single（单 agent）、workflow、agentic，以及它们的变体，例如 workflow-basic-budget")
    compare.add_argument("--repeats", type=int, default=1, help="每一类在同一批样本上重复跑几次，表里报平均和范围")
    compare.add_argument("--resume", type=Path,
                         help="接着一个 compare 目录（runs/compare-…）跑：只重跑中断的和网关/额度出错的样本")
    steer = commands.add_parser("steer", help="中途改需求对照：Agentic 中途插话 vs Workflow 停下重跑（会真实调用模型）")
    steer.add_argument("--cases", type=Path, default=Path("experiments/steer_cases.json"))
    steer.add_argument("--approaches", default="agentic,workflow",
                       help="agentic（中途插话）、workflow（停下后重跑），逗号分隔")
    steer.add_argument("--after", type=float, default=60.0, help="运行开始后多少秒改需求，默认 60")
    steer.add_argument("--models", help="覆盖 travel.toml 的模型，例如 steward=auto/gpt-6-luna,guide=codex/gpt-6.1-terra,driver=codex/gpt-6.1-sol#high")
    for command in (batch, compare, steer):
        command.add_argument("--workers", type=int, default=1, help="同时跑几条样本，默认 1（逐条）")
        command.add_argument("--gateway-limit", type=int, help="同时发往网关的模型请求上限，默认等于 --workers")
    mcp = commands.add_parser("mcp", help="阶段 7.9：把某个角色的库存工具作为 MCP 服务器（stdio）提供给任意 MCP 客户端")
    mcp.add_argument("--role", choices=ROLE_TOOLS, default="guide")
    mcp.add_argument("--callback", help="阶段 9：群聊回调地址（travel run --chat-callback-port 打开）；"
                                        "凭证取环境变量 TRAVEL_INVOCATION_ID / TRAVEL_CALLBACK_TOKEN")
    notes = commands.add_parser("lessons", help="阶段 7.7：从开发集运行里整理经验笔记（7 槽位），审核、冻结、查看")
    notes.add_argument("action", choices=["collect", "approve", "archive", "freeze", "show", "recall"])
    notes.add_argument("ids", nargs="*", help="approve/archive 的经验编号，例如 LL-001")
    notes.add_argument("--file", type=Path, default=Path("experiments/lessons.json"))
    notes.add_argument("--from", dest="sources", type=Path, nargs="*", default=[],
                       help="collect：运行目录或 batch 目录（只能是开发集的运行）")
    notes.add_argument("--cases", type=Path, default=Path("experiments/cases.json"))
    notes.add_argument("--set", dest="case_set", default="development")
    notes.add_argument("--min-count", type=int, default=2, help="collect：同一类问题至少出现几次才成为候选")
    web = commands.add_parser("serve", help="启动群聊界面（浏览器里看三个角色协作、回放 runs/）")
    web.add_argument("--host", default="127.0.0.1")
    web.add_argument("--port", type=int, default=8765)
    web.add_argument("--open", action="store_true", help="启动后自动打开浏览器")
    catalog = commands.add_parser("tools", help="列举角色允许的库存工具")
    catalog.add_argument("--role", choices=ROLE_TOOLS, default="planner")
    tool = commands.add_parser("tool", help="执行一次可复现库存查询")
    tool.add_argument("name")
    tool.add_argument("--args", default="{}", help="JSON 对象")
    tool.add_argument("--role", choices=ROLE_TOOLS, default="planner")
    tool.add_argument("--offset", type=int, default=0)
    tool.add_argument("--limit", type=int, default=10)
    tool.add_argument("--filters", default="[]", help="JSON 条件列表，每项 field/op/value")
    tool.add_argument("--sort-by")
    return result


def main(argv=None):
    args = parser().parse_args(argv)
    if getattr(args, "mode", None) == "workflow":  # the three kinds, spelled the way the README names them
        args.mode = "collab"
    elif getattr(args, "mode", None) == "agentic":
        args.mode, args.chat_roles = "chat", "strict"
    code = 0
    try:
        config = load_config(args.config)
        config = replace(config, split=getattr(args, "split", None) or config.split, uid=getattr(args, "uid", None) or config.uid)
        if args.command == "serve":
            from .server import serve
            return serve(config, args.host, args.port, open_browser=args.open)
        if args.command == "mcp":
            from .mcp_server import ChatBridgeTools, McpServer
            tools = ToolService(config.upstream_root, role=args.role, timeout=config.timeout_seconds)
            if args.callback:
                tools = ChatBridgeTools(tools, args.callback, os.environ.get("TRAVEL_INVOCATION_ID", ""),
                                        os.environ.get("TRAVEL_CALLBACK_TOKEN", ""))
            return McpServer(tools).serve()
        if args.command == "doctor":
            result = doctor(config)
            code = 0 if result["ready"] else 2
        elif args.command == "query":
            result = load_case(config.data_root, config.split, config.uid).planner.to_dict()
        elif args.command in {"tools", "tool"}:
            service = ToolService(config.upstream_root, role=args.role, timeout=config.timeout_seconds)
            if args.command == "tools":
                result = service.catalog()
            else:
                result = service.call(args.name, json.loads(args.args), offset=args.offset, limit=args.limit,
                                      filters=json.loads(args.filters), sort_by=args.sort_by)
            code = 0 if result["status"] in {"ok", "empty"} else 2
        elif args.command == "smoke":
            result = smoke(config)
            code = 0 if result["status"] == "ok" else 2
        elif args.command == "evaluate":
            result = evaluate_file(config, args.plan)
            code = 0 if result["plan_passed"] else 1 if result["status"] == "ok" else 2
        elif args.command == "lessons":
            result = lessons_command(config, args)
        elif args.command == "run":
            case = load_case(config.data_root, config.split, config.uid)
            features = checked_features(config, args, [{"split": config.split, "uid": config.uid}])
            chat = chat_settings(args)
            if chat is not None and getattr(args, "chat_resume", None):
                chat["resume"] = resolve(config, args.chat_resume)
            run_one = make_runner(args.mode, args.max_repairs, args.feedback, args.model, features=features,
                                  chat=chat)
            result = run_one(config, case)
            code = run_exit_code(result)
        elif args.command == "batch":
            cases = load_case_list(resolve(config, args.cases), args.case_set)
            features = checked_features(config, args, cases)
            run_one = make_runner(args.mode, args.max_repairs, args.feedback, args.model, features=features,
                                  chat=chat_settings(args))
            label = f"{args.case_set} · {args.mode} · 修复 {args.max_repairs} 次 · {args.feedback}"
            if args.mode == "chat":
                label += f" · 并行 {args.chat_workers}"
            if features.enabled():
                label += " · " + "+".join(features.enabled())
            limit_gateway(args)
            result = run_batch(config, cases, run_one, label=label, progress=progress, workers=args.workers,
                               resume=resolve(config, args.resume) if args.resume else None)
        elif args.command == "freeze":
            result = freeze(resolve(config, args.cases), Path(__file__).parent, source=args.source)
        elif args.command == "steer":
            from .steer import load_steer_cases, run_steer
            labels = [resolve_approach(label) for label in args.approaches.split(",") if label.strip()]
            if not labels or any(label not in ("agentic", "workflow") for label in labels):
                raise ValueError("steer 只支持 agentic 和 workflow")
            if args.models:
                from .evalboard import apply_settings
                pairs = dict(item.split("=", 1) for item in args.models.split(",") if "=" in item)
                config = apply_settings(config, {"models": {role: model.strip() for role, model in pairs.items()}})
            limit_gateway(args)
            result = run_steer(config, load_steer_cases(resolve(config, args.cases)), approaches=labels,
                               after=args.after, workers=args.workers, progress=progress)
        elif args.command == "compare":
            path = resolve(config, args.cases)
            cases = load_case_list(path, args.case_set)
            labels = [resolve_approach(label) for label in args.approaches.split(",") if label.strip()]
            if not labels:
                raise ValueError(f"no approaches given; choose from {list(APPROACHES)}")
            runners = {label: make_runner(APPROACHES[label]["mode"], APPROACHES[label]["max_repairs"], "user", None,
                                          APPROACHES[label].get("driver_budget"),
                                          features=Features.from_dict(APPROACHES[label].get("features")),
                                          chat=APPROACHES[label].get("chat"))
                       for label in labels}
            document = json.loads(path.read_text(encoding="utf-8"))
            code_now = fingerprint(Path(__file__).parent)
            if args.case_set == "frozen_evaluation" and document.get("frozen_code") not in (None, code_now):
                print("warning: code or prompts changed since freeze; results.md records both fingerprints",
                      file=sys.stderr)
            limit_gateway(args)
            result = run_compare(config, cases, runners, code={**code_now, "frozen": document.get("frozen_code")},
                                 progress=progress, workers=args.workers, repeats=args.repeats,
                                 resume=resolve(config, args.resume) if args.resume else None)
    except (OSError, ValueError, KeyError) as exc:
        result = {"status": "error", "error": str(exc)}
        code = 2
    except KeyboardInterrupt:
        result = {"status": "cancelled"}
        code = 130
    if isinstance(result, dict) and result.get("status") == "interrupted":
        code = 130
    print(json.dumps({key: value for key, value in result.items() if key != "forced"}, ensure_ascii=False,
                     indent=2, allow_nan=False), flush=True)
    if isinstance(result, dict) and result.get("forced"):
        # a second Ctrl+C: stop waiting for the cases still inside a model call (their
        # threads would otherwise be joined at exit); everything finished is already saved
        sys.stderr.flush()
        os._exit(130)
    return code


def progress(line):
    print(line, file=sys.stderr, flush=True)


def limit_gateway(args):
    """Step 6.5: parallel cases share the gateway through one process-wide limit."""
    if args.workers < 1:
        raise ValueError("--workers must be >= 1")
    from . import llm
    llm.set_concurrency(args.gateway_limit if args.gateway_limit is not None else
                        (args.workers if args.workers > 1 else None))


def resolve(config, path):
    return path if path.is_absolute() else config.project_root / path


def checked_features(config, args, cases):
    """Stage 7 switches from the command line, with the checks that keep experiments honest."""
    features = Features.from_args(args)
    team_only = [name for name in ("drafts", "cross_review", "skills", "lessons", "parallel_ask")
                 if name in features.enabled()]
    if team_only and args.mode == "single":
        raise ValueError(f"{', '.join(team_only)} need --mode team or collab")
    if args.mode == "chat":
        allowed = {"stream", "fallback"}
        extra = [name for name in features.enabled() if name not in allowed]
        if extra:
            raise ValueError(f"--mode chat supports only --stream and --fallback, not {', '.join(extra)}")
    if features.parallel_ask and args.mode != "collab":
        raise ValueError("--parallel-ask needs --mode collab (it is a tool of the collaborating driver)")
    if features.lessons:
        store = lesson_store.load(resolve(config, Path(features.lessons)))
        lesson_store.verify(store)
        lesson_store.check_no_leak(store, cases)
        features = replace(features, lessons=str(resolve(config, Path(features.lessons))))
    return features


def lessons_command(config, args):
    path = resolve(config, args.file)
    if args.action == "recall":  # stage 9 C5: which lessons get used and seem to help
        from .memory import recall_report
        recall = config.runs_dir / "lessons_recall.json"
        data = json.loads(recall.read_text(encoding="utf-8")) if recall.is_file() else {"lessons": {}, "runs": []}
        return {"status": "ok", "file": str(recall), "runs": len(data.get("runs", [])),
                "lessons": recall_report(data)}
    store = lesson_store.load(path)
    if args.action == "collect":
        if not args.sources:
            raise ValueError("collect needs --from <run or batch folder> ...")
        allowed = load_case_list(resolve(config, args.cases), args.case_set)
        store = lesson_store.collect([resolve(config, source) for source in args.sources], allowed,
                                     min_count=args.min_count, existing=store)
    elif args.action in ("approve", "archive"):
        if not args.ids:
            raise ValueError(f"{args.action} needs lesson ids, e.g. LL-001")
        for lesson_id in args.ids:
            lesson_store.set_status(store, lesson_id, "approved" if args.action == "approve" else "archived")
    elif args.action == "freeze":
        lesson_store.freeze(store)
    if args.action != "show":
        lesson_store.save(store, path)
    return {"status": "ok", "file": str(path), "frozen": store.get("frozen", False),
            "lessons": [{"id": lesson["id"], "status": lesson["status"], "family": lesson["family"],
                         "坑": lesson["slots"]["坑"], "触发条件": lesson["slots"]["触发条件"]}
                        for lesson in store["lessons"]]}


def add_chat_arguments(command):
    """Stage 8 (--mode chat): the group chat's scheduling knobs."""
    group = command.add_argument_group("阶段 8 群聊（--mode chat）")
    group.add_argument("--chat-workers", type=int, default=3, help="最多几个角色同时发言（1-3）；1 为固定发言顺序")
    group.add_argument("--chat-ask-timeout", type=float, default=240.0, help="一次群问的时限（秒），到点按已到的回答汇总")
    group.add_argument("--chat-token-budget", type=int, default=800_000, help="一次运行的 token 总预算，0 为不限")
    stage9 = command.add_argument_group("阶段 9 对齐 Cat Café（--mode chat）")
    stage9.add_argument("--chat-session", choices=["continue", "fresh"], default="continue",
                        help="continue：角色的对话跨轮延续（首轮全量、之后只给变化）；fresh：每轮从头开始（阶段 8）")
    stage9.add_argument("--chat-opening", choices=["ideate", "execute"], default="ideate",
                        help="ideate：三人同时开场；execute：管家先开场，再由 @ 叫人")
    stage9.add_argument("--chat-gate", action="store_true", help="交付门禁：一致通过的版本必须有 check_plan 自查通过的记录")
    stage9.add_argument("--chat-review", action="store_true", help="交付前审查：判定前由非提案人用全新上下文对照用户原话审一遍")
    stage9.add_argument("--chat-strict", action="store_true", help="反对必须给依据并引用原文；管家同意前必须写过需求卡")
    stage9.add_argument("--chat-roles", choices=["open", "strict"], default="open",
                        help="strict：职责收窄（agentic 的默认）——司机只能查交通和路线，营业时间/坐标/价格要问导游，"
                             "钱归管家（set_budget / cost_breakdown），只有司机能提交方案；越权会被拒绝并提示去问谁")
    stage9.add_argument("--chat-evidence", action="store_true", help="证据库：可用 search_evidence 搜以前开发样本的运行记录")
    stage9.add_argument("--chat-notebook", action="store_true", help="角色笔记本：write_note，冷启动时看到自己最近的笔记")
    stage9.add_argument("--chat-reflect", action="store_true", help="运行结束后每个角色写一段复盘（多 3 次模型调用）")
    stage9.add_argument("--chat-lessons", type=Path, help="冻结的经验文件：表态/提案前给 1–2 条相关经验提示")
    stage9.add_argument("--chat-turn-timeout", type=float, default=600.0, help="单次发言的墙钟上限（秒），超时停下并重试一次")
    stage9.add_argument("--chat-callback-port", type=int, help="在这个端口提供群聊工具的 HTTP 回调（0 为任意空闲端口）")
    stage9.add_argument("--chat-otel", action="store_true", help="同时把追踪 span 发给 opentelemetry（需已安装）")
    if command.prog.endswith(" run"):
        stage9.add_argument("--chat-resume", type=Path, help="从一个中断的群聊运行目录（含 chat/state.json）接着跑")


def chat_settings(args):
    if getattr(args, "mode", None) != "chat":
        return None
    return {"workers": args.chat_workers, "ask_timeout": args.chat_ask_timeout,
            "token_budget": args.chat_token_budget or None,
            "session": args.chat_session, "opening": args.chat_opening, "gate": args.chat_gate,
            "review": args.chat_review, "strict_objections": args.chat_strict, "evidence": args.chat_evidence,
            "strict_roles": getattr(args, "chat_roles", "open") == "strict",
            "notebook": args.chat_notebook, "reflect": args.chat_reflect,
            "lessons": str(args.chat_lessons) if args.chat_lessons else None,
            "turn_timeout": args.chat_turn_timeout or None, "callback_port": args.chat_callback_port,
            "otel": args.chat_otel}


def make_runner(mode, max_repairs, feedback, model, driver_budget=None, features=None, chat=None):
    """One case -> one outcome, for run, batch and compare alike (models come from travel.toml)."""
    features = features or Features()
    if mode == "chat":
        if feedback != "user":
            raise ValueError("chat mode supports --feedback user only")
        from .chatroom import ChatSettings, chat_roles, run_chat
        options = dict(chat or {})
        resume = options.pop("resume", None)
        settings = ChatSettings(**{**options, "max_submissions": max_repairs + 1})

        def run_one(config, case, cancel=None):
            if settings.lessons:
                path = resolve(config, Path(settings.lessons))
                store = lesson_store.load(path)
                lesson_store.verify(store)
                lesson_store.check_no_leak(store, [{"uid": case.planner.uid}])
            return run_chat(config, case, **chat_roles(config, stream=features.stream, fallback=features.fallback),
                            settings=replace(settings, lessons=str(resolve(config, Path(settings.lessons))))
                            if settings.lessons else settings, cancel=cancel, resume=resume)
        return run_one
    if mode in ("team", "collab"):
        if feedback != "user":
            raise ValueError(f"{mode} mode supports --feedback user only")

        def run_one(config, case, cancel=None):
            return run_team(config, case, **team_roles(config, collaborate=mode == "collab",
                                                       big_driver_budget=driver_budget == "collab" or None,
                                                       features=features),
                            max_repairs=max_repairs, cancel=cancel)
        return run_one

    def run_one(config, case, cancel=None):
        options = {}
        if features.stream or features.context != "none" or features.fallback:
            from .agents import chat_for
            from .context import ContextPolicy
            options = {"chat": chat_for("planner", stream=features.stream,
                                        fallbacks=config.fallbacks_for("planner") if features.fallback else None),
                       "stream": features.stream}
            if features.context != "none":
                options["context"] = ContextPolicy(features.context, budget_tokens=features.context_budget)
        if driver_budget == "team-total":
            from .planner import TEAM_TOTAL_LIMITS
            options["limits"] = TEAM_TOTAL_LIMITS
        planner = make_planner(model or config.model_for("planner"), **options)
        return run_single(config, case, planner, max_repairs=max_repairs, feedback_mode=feedback, cancel=cancel)
    return run_one


def run_exit_code(result):
    """0 passed; 1 the model's plan failed (exhausted/invalid/failed); 130 cancelled; 2 error."""
    if result["plan_passed"]:
        return 0
    if result["status"] in {"exhausted", "invalid", "failed"}:
        return 1
    return 130 if result["status"] == "cancelled" else 2
