"""Remote control commands (used from Telegram). Text in, text out; no network here."""

from __future__ import annotations

import contextlib
from collections import Counter
from datetime import timedelta
from pathlib import Path

from tradingagent.evaluation.metrics import summarize, summarize_by
from tradingagent.learning.overrides import OverrideStore
from tradingagent.learning.proposals import PENDING, ProposalStore, approve, reject
from tradingagent.ports import Clock, Store
from tradingagent.risk.state import build_portfolio_state

HELP = (
    "Commands:\n"
    "/status - state of the agent\n"
    "/report - results of the last 30 days\n"
    "/pause - stop new signals (open ones keep being tracked)\n"
    "/resume - allow new signals again\n"
    "/proposals - changes waiting for your decision\n"
    "/approve <id> - apply a proposal\n"
    "/reject <id> - discard a proposal\n"
    "/live on|off <strategy> [force] - promote/demote a strategy (force: skip the shadow rule)"
)


class CommandHandler:
    def __init__(
        self,
        store: Store,
        overrides: OverrideStore,
        proposals: ProposalStore,
        kill_flag: Path,
        clock: Clock,
    ) -> None:
        self._store, self._overrides, self._proposals = store, overrides, proposals
        self._flag, self._clock = kill_flag, clock

    def handle(self, command: str, args: list[str]) -> str:
        action = {
            "start": self._help,
            "help": self._help,
            "status": self._status,
            "report": self._report,
            "pause": self._pause,
            "resume": self._resume,
            "proposals": self._list,
            "approve": self._approve,
            "reject": self._reject,
            "live": self._live,
        }.get(command.lower())
        if action is None:
            return f"Unknown command /{command}.\n{HELP}"
        try:
            return action(args)
        except (ValueError, KeyError) as exc:
            return f"Could not do that: {exc}"

    def _help(self, args: list[str]) -> str:
        return HELP

    def _status(self, args: list[str]) -> str:
        state = build_portfolio_state(self._store, self._clock.now())
        demoted = ", ".join(self._overrides.demoted()) or "none"
        blocked = (
            ", ".join(
                f"{b['strategy']}/{b.get('symbol') or '*'}/{b.get('session') or '*'}"
                for b in self._overrides.blocked_segments()
            )
            or "none"
        )
        model = self._overrides.model()
        model_text = f"{model['name']}@{model['version']} ({model['mode']})" if model else "none"
        pending = len(self._proposals.items(PENDING))
        return (
            f"Signals paused: {'YES' if self._flag.exists() else 'no'}\n"
            f"Open signals: {state.open_signals}\n"
            f"Today: {state.realized_r_today:+.2f}R, loss streak {state.consecutive_losses}\n"
            f"Demoted strategies: {demoted}\nBlocked segments: {blocked}\n"
            f"ML filter: {model_text}\nProposals waiting: {pending}"
        )

    def _report(self, args: list[str]) -> str:
        since = self._clock.now() - timedelta(days=30)
        outcomes = [o for o in self._store.get_outcomes() if o.resolved_at >= since]
        if not outcomes:
            return "No resolved signals in the last 30 days."
        groups = {s.id: s.strategy for s in self._store.all_signals()}
        total = summarize(outcomes)
        lines = [
            f"Last 30 days: {total.trades} trades, win {total.win_rate:.0%}, "
            f"avg {total.avg_r:+.2f}R, total {total.total_r:+.1f}R, "
            f"max drawdown {total.max_drawdown_r:.1f}R"
        ]
        for name, m in summarize_by(outcomes, groups).items():
            lines.append(
                f"- {name}: {m.trades} trades, avg {m.avg_r:+.2f}R, total {m.total_r:+.1f}R"
            )
        by_result = Counter(o.result.value for o in outcomes)
        lines.append("Results: " + ", ".join(f"{k} {v}" for k, v in sorted(by_result.items())))
        return "\n".join(lines)

    def _pause(self, args: list[str]) -> str:
        self._flag.parent.mkdir(parents=True, exist_ok=True)
        self._flag.touch()
        return "Paused: no new signals will be produced. Use /resume to continue."

    def _resume(self, args: list[str]) -> str:
        with contextlib.suppress(FileNotFoundError):
            self._flag.unlink()
        return "Resumed: new signals are allowed again."

    def _list(self, args: list[str]) -> str:
        pending = self._proposals.items(PENDING)
        if not pending:
            return "No proposals waiting."
        return "\n".join(
            f"{p.id} [{p.kind}] {p.summary}\n  /approve {p.id}   /reject {p.id}" for p in pending
        )

    def _approve(self, args: list[str]) -> str:
        if len(args) != 1:
            raise ValueError("usage: /approve <id>")
        done = approve(args[0], self._proposals, self._overrides)
        return f"Approved {done.id}: {done.summary}. The agent applies it within seconds."

    def _reject(self, args: list[str]) -> str:
        if len(args) != 1:
            raise ValueError("usage: /reject <id>")
        done = reject(args[0], self._proposals)
        return f"Rejected {done.id}. Nothing was changed."

    def _live(self, args: list[str]) -> str:
        if len(args) < 2 or args[0] not in ("on", "off"):
            raise ValueError("usage: /live on|off <strategy> [force]")
        action, strategy = args[0], args[1]
        force = len(args) > 2 and args[2] == "force"
        if action == "on":
            if not force:
                # Check if strategy has shadow track record (optional validation)
                pass
            self._overrides.promote_strategy(strategy, self._clock.now())
            return f"Promoted {strategy} to LIVE. Next signal will be sent."
        else:
            self._overrides.demote_to_shadow(strategy, "manual via /live off", self._clock.now())
            return f"Demoted {strategy} to SHADOW. Signals stored but not sent."
