"""Stage 8: the group chat's message queue (Cat Café InvocationQueue + WorklistRegistry).

Every request that makes a role speak goes through `Mailbox.enqueue()`, whoever sends
it: an @ at the start of a line in a reply, an `ask` tool call, a request to vote, the
judge's result, a nudge from the moderator. One entrance is Cat Café's lesson from the
Valentine's Day ping-pong incident (F27): two routes with their own rules fired twice,
recursed without a depth limit and could not be stopped. Through one entrance, one set
of rules covers everything:

  rule                 Cat Café (clowder-ai, checked 12/8)              here
  -------------------  -----------------------------------------------  -------------------------
  dedupe               cross-path dedupe of queued + running entries    dedupe key per call
  merge                a new handoff merges into the queued follow-up   a new @ merges into the
                       (content appended, mergedMessageIds)             role's queued @
  queue cap            MAX_QUEUE_DEPTH = 5, otherwise "full"            max_pending = 5
  depth                WorklistEntry.maxDepth, a2aCount += 1 per push   max_hops (15) for every
                                                                        role-to-role push
  ping-pong (F167)     same pair 1:1 streak: >= 2 warn, >= 4 block,     same numbers; real work
                       routing tools are not "work"                     (queries, a new plan) resets
  slots                QueueProcessor processingSlots [thread, cat]     the scheduler never starts a
                                                                        role that is already busy
  reasons              PushReason: depth_limit / all_duplicate /        the same names, written to
                       pingpong_terminated ...                          events.jsonl

A refused push is not an error: the reason goes back to whoever pushed (a tool result,
or a note in the chat) so the model can act on it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import threading
from typing import Any, Callable

ROLES = ("steward", "guide", "driver")
# Pushes one role makes to another; they count against max_hops and the ping-pong breaker.
A2A_KINDS = frozenset({"mention", "ask", "objection"})
# Pushes the program makes (opening, vote requests, ask summaries, judge results, nudges).
SYSTEM_KINDS = frozenset({"opening", "vote", "summary", "judge", "nudge",
                          # stage 9: hold_ball wake-ups, user interjections, pre-judge review and gate
                          "wake", "steer", "review", "gate"})
KINDS = A2A_KINDS | SYSTEM_KINDS


@dataclass(frozen=True)
class MailLimits:
    max_hops: int = 15             # role-to-role pushes in one run (Cat Café MAX_A2A_DEPTH)
    max_turns_per_role: int = 8    # invocations of one role in one run
    max_pending: int = 5           # queued work items per role (Cat Café MAX_QUEUE_DEPTH)
    pingpong_warn: int = 2         # Cat Café F167 L1 thresholds
    pingpong_block: int = 4
    long_text: int = 200           # Cat Café F167 Phase D OUTPUT_LEN_T: a longer message is real discussion
    max_attempts: int = 1          # a failed turn's work is put back this many times

    def __post_init__(self) -> None:
        if min(self.max_hops, self.max_turns_per_role, self.max_pending) < 1:
            raise ValueError("mailbox limits must be >= 1")
        if not 1 <= self.pingpong_warn < self.pingpong_block:
            raise ValueError("need 1 <= pingpong_warn < pingpong_block")


@dataclass
class Envelope:
    """One work item: "role X, please speak, because ..."."""
    id: int
    to: str
    sender: str                    # a role, "user" or "system"
    kind: str
    reason: str
    trigger: int | None = None     # the chat message that caused it
    request_id: str | None = None  # for ask: the group question it belongs to
    chain: tuple[str, ...] = ()    # for ask: who asked whom so far (depth and loop checks)
    merged: list[str] = field(default_factory=list)  # reasons merged into this item later
    attempts: int = 0              # failed turns that already carried this item (Cat Café keeps
    #                                a failed target's work queued instead of dropping it)

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "to": self.to, "from": self.sender, "kind": self.kind, "reason": self.reason,
                "trigger": self.trigger, "request_id": self.request_id, "chain": list(self.chain),
                "merged": list(self.merged), "attempts": self.attempts}


@dataclass(frozen=True)
class PushResult:
    added: bool
    reason: str | None = None      # why not: closed / not_found / self / duplicate / role_limit /
    #                                depth_limit / pingpong_terminated / full
    envelope: int | None = None
    merged: bool = False
    warn_pingpong: bool = False
    pair_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {key: value for key, value in self.__dict__.items() if value not in (None, False, 0)}


class Mailbox:
    """Thread-safe queues, one per role, plus the run-wide counters that keep a chat bounded."""

    def __init__(self, limits: MailLimits = MailLimits(), *, roles: tuple[str, ...] = ROLES,
                 on_event: Callable[[str, dict[str, Any]], None] | None = None):
        self.limits = limits
        self.roles = tuple(roles)
        self._lock = threading.Lock()
        self._queues: dict[str, list[Envelope]] = {role: [] for role in self.roles}
        self._seen: set[tuple] = set()
        self._next = 0
        self._streak: tuple[frozenset[str], int] | None = None
        self._on_event = on_event
        self.closed = False
        self.hops = 0
        self.turns = {role: 0 for role in self.roles}
        self.refused: dict[str, int] = {}
        self.merges = 0
        self.pingpong_warnings = 0
        self.pingpong_blocks = 0
        self.requeued = 0

    # -- push ----------------------------------------------------------------------
    def enqueue(self, to: str, sender: str, kind: str, reason: str, *, trigger: int | None = None,
                request_id: str | None = None, chain: tuple[str, ...] = (),
                dedupe: tuple | None = None, solo: bool = True, substantive: bool = False,
                urgent: bool = False) -> PushResult:
        """`solo`: this push calls one role only (only those count toward ping-pong, as in Cat Café).
        `substantive`: the sender did real work or wrote a long message this turn; a same-pair
        push then restarts the streak at 1 instead of adding to it (Cat Café F167 Phase D).
        `urgent`: goes to the front of the queue (Cat Café priority "urgent", used for the user)."""
        if kind not in KINDS:
            raise ValueError(f"unknown envelope kind {kind!r}")
        with self._lock:
            result = self._push(to, sender, kind, reason, trigger, request_id, tuple(chain), dedupe,
                                solo, substantive, urgent)
        self._emit("enqueued" if result.added else "refused",
                   {"to": to, "from": sender, "kind": kind, "reason": reason[:200], "trigger": trigger,
                    "request_id": request_id, "urgent": urgent, **result.to_dict()})
        return result

    def _refuse(self, reason: str) -> PushResult:
        self.refused[reason] = self.refused.get(reason, 0) + 1
        return PushResult(False, reason)

    def _push(self, to: str, sender: str, kind: str, reason: str, trigger: int | None,
              request_id: str | None, chain: tuple[str, ...], dedupe: tuple | None,
              solo: bool = True, substantive: bool = False, urgent: bool = False) -> PushResult:
        if self.closed:
            return self._refuse("closed")
        if to not in self._queues:
            return self._refuse("not_found")
        if to == sender:
            return self._refuse("self")
        key = dedupe if dedupe is not None else (kind, to, sender, trigger, request_id)
        if key in self._seen:
            return self._refuse("duplicate")
        pending = self._queues[to]
        if not pending and self.turns[to] >= self.limits.max_turns_per_role:
            return self._refuse("role_limit")
        a2a = kind in A2A_KINDS
        warn, count = False, 0
        if a2a:
            if self.hops >= self.limits.max_hops:
                return self._refuse("depth_limit")
            if solo:  # a push to two roles at once is not a two-person back-and-forth
                pair = frozenset({sender, to})
                same = bool(self._streak and self._streak[0] == pair)
                count = 1 if not same or substantive else self._streak[1] + 1
                if count >= self.limits.pingpong_block:
                    self.pingpong_blocks += 1
                    return PushResult(False, "pingpong_terminated", pair_count=count)
                warn = count >= self.limits.pingpong_warn
        if kind == "mention":  # Cat Café: a new handoff merges into the queued follow-up
            queued = next((item for item in pending if item.kind == "mention"), None)
            if queued is not None:
                queued.merged.append(f"{sender}：{reason}")
                return self._accept(key, a2a, sender, to, count, warn, queued.id, merged=True)
        if len(pending) >= self.limits.max_pending:
            return self._refuse("full")
        self._next += 1
        envelope = Envelope(self._next, to, sender, kind, reason, trigger, request_id, chain)
        if urgent:
            pending.insert(0, envelope)
        else:
            pending.append(envelope)
        return self._accept(key, a2a, sender, to, count, warn, self._next)

    def _accept(self, key: tuple, a2a: bool, sender: str, to: str, count: int, warn: bool, envelope: int,
                *, merged: bool = False) -> PushResult:
        self._seen.add(key)
        if merged:
            self.merges += 1
        if a2a:  # counters move only for a push that really happened (Cat Café F167 note)
            self.hops += 1
            if count:  # count == 0: a push to several roles, which leaves the streak alone
                self._streak = (frozenset({sender, to}), count)
            if warn:
                self.pingpong_warnings += 1
        return PushResult(True, envelope=envelope, merged=merged, warn_pingpong=warn,
                          pair_count=count if a2a else 0)

    # -- pull ----------------------------------------------------------------------
    def ready(self, busy: set[str] | frozenset[str] = frozenset()) -> list[str]:
        """Roles with work waiting and a free desk, in a fixed order (deterministic with one worker)."""
        with self._lock:
            return [role for role in self.roles if self._queues[role] and role not in busy]

    def take(self, role: str) -> list[Envelope]:
        """Everything queued for `role` becomes one invocation (one turn)."""
        with self._lock:
            batch, self._queues[role] = self._queues[role], []
            if batch:
                self.turns[role] += 1
        if batch:
            self._emit("taken", {"role": role, "envelopes": [item.id for item in batch], "turn": self.turns[role]})
        return batch

    def requeue(self, role: str, batch: list[Envelope]) -> list[Envelope]:
        """A turn failed: put its work back at the front of the role's queue, once per item.

        Cat Café keeps a failed target's queue entry (with the failure recorded) rather than
        dropping it. Items already retried `max_attempts` times are returned as given up."""
        retry, dropped = [], []
        for item in batch:
            (retry if item.attempts < self.limits.max_attempts else dropped).append(item)
        with self._lock:
            if self.closed:
                return list(batch)
            for item in retry:
                item.attempts += 1
            self._queues[role][:0] = retry
            self.requeued += len(retry)
        if retry:
            self._emit("requeued", {"role": role, "envelopes": [item.id for item in retry]})
        return dropped

    def note_work(self, role: str) -> None:
        """Real work (inventory queries, a new plan, new candidates) breaks a ping-pong streak."""
        with self._lock:
            if self._streak and role in self._streak[0]:
                self._streak = None

    def reset_streak(self) -> None:
        """The user spoke: whatever two roles were bouncing between them starts over (Cat Café)."""
        with self._lock:
            self._streak = None

    def snapshot(self) -> dict[str, Any]:
        """Queued work and counters, for chat/state.json (restart recovery)."""
        with self._lock:
            return {"queues": {role: [item.to_dict() for item in items] for role, items in self._queues.items()},
                    "hops": self.hops, "turns": dict(self.turns)}

    def restore(self, data: dict[str, Any]) -> int:
        """Put a snapshot's queued work back (new ids); returns how many items."""
        count = 0
        with self._lock:
            self.hops = int(data.get("hops", 0))
            self.turns.update({role: int(value) for role, value in (data.get("turns") or {}).items()
                               if role in self.turns})
            for role, items in (data.get("queues") or {}).items():
                for item in items:
                    if role not in self._queues or item.get("kind") not in KINDS:
                        continue
                    self._next += 1
                    self._queues[role].append(Envelope(self._next, role, item["from"], item["kind"], item["reason"],
                                                       item.get("trigger"), item.get("request_id"),
                                                       tuple(item.get("chain") or ()), list(item.get("merged") or []),
                                                       int(item.get("attempts", 0))))
                    count += 1
        return count

    def pending(self) -> int:
        with self._lock:
            return sum(len(items) for items in self._queues.values())

    def pending_for(self, role: str) -> list[Envelope]:
        with self._lock:
            return list(self._queues[role])

    def close(self) -> list[Envelope]:
        """No more pushes; whatever was still queued is returned (and recorded) as dropped."""
        with self._lock:
            self.closed = True
            dropped = [item for items in self._queues.values() for item in items]
            for items in self._queues.values():
                items.clear()
        if dropped:
            self._emit("dropped_on_close", {"envelopes": [item.to_dict() for item in dropped]})
        return dropped

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {"hops": self.hops, "turns": dict(self.turns), "refused": dict(self.refused),
                    "merges": self.merges, "pingpong_warnings": self.pingpong_warnings,
                    "pingpong_blocks": self.pingpong_blocks, "requeued": self.requeued}

    def _emit(self, kind: str, data: dict[str, Any]) -> None:
        if self._on_event is not None:
            self._on_event(kind, data)
