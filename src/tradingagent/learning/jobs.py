"""The scheduled learning cycle (`tradingagent learn`): measure, adapt within bounds, propose.

Order of work (each step isolated; one failing step never blocks the others):
  1. analytics   - demote/block significantly negative segments, restore recovered ones (automatic)
  2. health      - a running model that drifted or lost its skill is switched off (automatic)
  3. shadow      - a shadow model that proved itself becomes an ACTIVATION PROPOSAL (needs approval)
  4. tuning      - bounded parameter search -> PARAMETER PROPOSAL if it passes every gate
  5. ml training - candidate model -> registered, runs in SHADOW only if it passes every gate
Anything that could change live trading behaviour beyond a demotion needs a human "approve".
"""

from __future__ import annotations

import contextlib
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from tradingagent.adapters.data.history import load_history
from tradingagent.adapters.storage.candle_archive import CandleArchive
from tradingagent.backtest.engine import prepare_frames
from tradingagent.config.schemas import AppConfig
from tradingagent.fx.calendar import FxCalendar
from tradingagent.guards.data_validator import drop_price_jumps
from tradingagent.learning.analytics import analyze, apply_recommendations, build_records
from tradingagent.learning.config import LearningConfig
from tradingagent.learning.dataset import Sample, build_samples
from tradingagent.learning.evaluator import BacktestEvaluator
from tradingagent.learning.model_review import check_health, review_shadow
from tradingagent.learning.overrides import OverrideStore
from tradingagent.learning.proposals import PENDING, ProposalStore
from tradingagent.learning.registry import ModelRegistry
from tradingagent.learning.training import TrainingSettings, train_candidate
from tradingagent.learning.tuner import Evaluator, TunerSettings, run_tuning
from tradingagent.ports import Notifier, Store
from tradingagent.risk.chain import RiskChain
from tradingagent.risk.rules import MinRiskReward
from tradingagent.strategies import create_strategy, strategy_defaults

Frames = dict[tuple[str, str], pd.DataFrame]


@dataclass
class LearningContext:
    config: AppConfig
    learning: LearningConfig
    store: Store
    overrides: OverrideStore
    proposals: ProposalStore
    registry: ModelRegistry
    notifier: Notifier
    now: datetime
    config_dir: Path
    archive: CandleArchive | None = None
    log_path: Path | None = None
    run_id: str = field(default_factory=lambda: datetime.now(UTC).strftime("%Y%m%d-%H%M%S"))
    # test hooks: replace the heavy parts (data loading, backtests, dataset building)
    frames_loader: Callable[[str, str, str | None], Frames | None] | None = None
    evaluator_factory: Callable[[Frames, str, dict[str, Any], datetime], Evaluator] | None = None
    samples_loader: Callable[[str, str], list[Sample]] | None = None


@dataclass
class LearningReport:
    lines: list[str] = field(default_factory=list)
    proposals: list[str] = field(default_factory=list)

    def text(self) -> str:
        return "\n".join(self.lines) if self.lines else "Nothing to report."


def _enabled_strategies(ctx: LearningContext) -> dict[str, Any]:
    return {n: c for n, c in ctx.config.strategies.items() if c.enabled and c.mode != "off"}


def _params(ctx: LearningContext, name: str) -> dict[str, Any]:
    return {**ctx.config.strategies[name].params, **ctx.overrides.get_params(name)}


def _entry_tf(ctx: LearningContext) -> str:
    return ctx.config.symbols.forex.timeframes[0]


def load_frames(ctx: LearningContext, symbol: str, entry_tf: str, htf: str | None) -> Frames | None:
    """History for learning: the agent's own archive first (real bid/ask), else a history file.

    If archive frames lack bid/ask columns (mid-only), synthetic spread is applied
    so that 2x cost stress in tuning works correctly.
    """
    if ctx.frames_loader is not None:
        return ctx.frames_loader(symbol, entry_tf, htf)
    if ctx.archive is not None:
        entry = drop_price_jumps(ctx.archive.load(symbol, entry_tf))
        span = (entry.index[-1] - entry.index[0]).days if len(entry) > 1 else 0
        if span >= ctx.learning.min_archive_days:
            from tradingagent.adapters.data.history import add_synthetic_spread
            from tradingagent.fx.pips import default_spec

            spec = default_spec(symbol)

            # Apply synthetic spread if archive lacks real bid/ask (for cost stress)
            if "bid_close" not in entry.columns:
                entry = add_synthetic_spread(entry, spec, ctx.learning.spread_pips)

            frames: Frames = {(symbol, entry_tf): entry}
            if htf is None:
                return frames
            higher = drop_price_jumps(ctx.archive.load(symbol, htf))
            if len(higher):
                if "bid_close" not in higher.columns:
                    higher = add_synthetic_spread(higher, spec, ctx.learning.spread_pips)
                frames[(symbol, htf)] = higher
                return frames
    source = ctx.learning.history.get(symbol)
    if source is not None:
        m1 = load_history(Path(source.path), source.format)
        return prepare_frames(m1, symbol, entry_tf, htf, ctx.learning.spread_pips)
    return None


# ---------------------------------------------------------------- steps
def _step_analytics(ctx: LearningContext, report: LearningReport) -> None:
    signals, outcomes = ctx.store.all_signals(), ctx.store.get_outcomes()
    records = build_records(signals, outcomes, FxCalendar())
    recs = analyze(
        records,
        ctx.overrides,
        min_trades=ctx.learning.min_trades_per_segment,
        alpha=ctx.learning.alpha,
    )
    if not recs:
        report.lines.append(f"Analytics: {len(outcomes)} resolved signals; no action needed.")
    elif ctx.learning.auto_apply_restrictions:
        report.lines += [
            f"Analytics: {line}" for line in apply_recommendations(recs, ctx.overrides, ctx.now)
        ]
    else:
        report.lines += [f"Analytics (advice only): {r.action} - {r.reason}" for r in recs]


def _model_ref(pointer: Mapping[str, Any]) -> str:
    return f"{pointer['name']}@{pointer['version']}"


def _step_health(ctx: LearningContext, report: LearningReport) -> None:
    pointer = ctx.overrides.model()
    if pointer is None:
        return
    meta = ctx.registry.metadata(pointer["name"], pointer["version"])
    review = check_health(
        ctx.store.all_signals(),
        ctx.store.get_outcomes(),
        model_ref=_model_ref(pointer),
        train_scores=meta.get("oos_scores", []),
    )
    if review.ok:
        report.lines.append(f"Model {_model_ref(pointer)} ({pointer['mode']}): healthy.")
    else:
        ctx.overrides.clear_model()
        report.lines.append(
            f"Model {_model_ref(pointer)} SWITCHED OFF (back to plain rules): {review.summary()}"
        )


def _step_shadow(ctx: LearningContext, report: LearningReport) -> None:
    pointer = ctx.overrides.model()
    if pointer is None or pointer["mode"] != "shadow" or "at" not in pointer:
        return
    ml = ctx.learning.ml
    review = review_shadow(
        ctx.store.all_signals(),
        ctx.store.get_outcomes(),
        model_ref=_model_ref(pointer),
        threshold=pointer["threshold"],
        since=datetime.fromisoformat(pointer["at"]),
        now=ctx.now,
        min_days=ml.shadow_days,
        min_signals=ml.shadow_min_signals,
        margin=ml.improvement_margin,
        min_kept_share=ml.min_kept_share,
    )
    if not review.ok:
        report.lines.append(f"Shadow model {_model_ref(pointer)}: not ready ({review.summary()}).")
        return
    if any(
        p.kind == "model_activation" and p.payload.get("version") == pointer["version"]
        for p in ctx.proposals.items(PENDING)
    ):
        return
    proposal = ctx.proposals.create(
        "model_activation",
        pointer.get("strategy") or "?",
        {"name": pointer["name"], "version": pointer["version"], "threshold": pointer["threshold"]},
        [
            {"name": c.name, "passed": c.passed, "value": c.value, "threshold": c.threshold}
            for c in review.checks
        ],
        f"Activate model {_model_ref(pointer)} (filter proved itself in shadow)",
        ctx.now,
    )
    report.proposals.append(proposal.id)
    report.lines.append(
        f"PROPOSAL {proposal.id}: activate {_model_ref(pointer)} - {review.summary()}"
    )


def _step_tuning(ctx: LearningContext, report: LearningReport) -> None:
    cfg = ctx.learning.tuner
    symbol = ctx.learning.tune_symbol or ctx.config.symbols.forex.symbols[0]
    entry_tf = _entry_tf(ctx)
    for name, strategy_cfg in _enabled_strategies(ctx).items():
        bounds = cfg.bounds.get(name)
        if not bounds:
            continue
        if any(p.kind == "params" and p.strategy == name for p in ctx.proposals.items(PENDING)):
            report.lines.append(f"Tuning {name}: a proposal is already waiting for a decision.")
            continue
        params = _params(ctx, name)
        strategy = create_strategy(
            name, version=strategy_cfg.version, sessions=strategy_cfg.sessions, **params
        )
        frames = load_frames(ctx, symbol, entry_tf, getattr(strategy, "higher_timeframe", None))
        if frames is None:
            report.lines.append(
                f"Tuning {name}: no history yet (archive too short, no history file)."
            )
            continue
        entry = frames[(symbol, entry_tf)]
        start, end = entry.index[0].to_pydatetime(), entry.index[-1].to_pydatetime()
        split = start + (end - start) * ctx.learning.train_fraction
        defaults = strategy_defaults(name)
        champion = {k: float(params.get(k, defaults[k])) for k in bounds}
        if ctx.evaluator_factory is not None:
            evaluator = ctx.evaluator_factory(frames, name, params, split)
        else:
            evaluator = BacktestEvaluator(
                frames,
                symbol,
                entry_tf,
                name,
                params,
                RiskChain([MinRiskReward(ctx.config.risk.min_risk_reward)]),
                split,
                slippage_pips=ctx.learning.slippage_pips,
            )
        outcome = run_tuning(
            name,
            champion,
            evaluator,
            TunerSettings(
                bounds={k: (float(v[0]), float(v[1])) for k, v in bounds.items()},
                integer_params=frozenset(cfg.integer_params),
                max_trials=cfg.max_trials,
                seed=cfg.seed,
                min_trades=cfg.min_trades,
                improvement_margin=cfg.improvement_margin,
                stability_pct=cfg.stability_pct,
                stability_min_share=cfg.stability_min_share,
                cost_multiplier=cfg.cost_multiplier,
                min_dsr=cfg.min_dsr,
            ),
        )
        if not outcome.ok or outcome.challenger is None:
            report.lines.append(f"Tuning {name}: no change ({outcome.summary().splitlines()[0]})")
            continue
        tuned = {
            k: (int(v) if k in cfg.integer_params else v) for k, v in outcome.challenger.items()
        }
        proposal = ctx.proposals.create(
            "params",
            name,
            {"params": {**ctx.overrides.get_params(name), **tuned}},
            outcome.evidence(),
            f"New parameters for {name}: {tuned}",
            ctx.now,
        )
        report.proposals.append(proposal.id)
        report.lines.append(f"PROPOSAL {proposal.id}: {name} -> {tuned} (passed all gates)")


def _step_ml(ctx: LearningContext, report: LearningReport) -> None:
    ml = ctx.learning.ml
    if not ml.enabled:
        return
    enabled = _enabled_strategies(ctx)
    if not enabled:
        return
    symbols = ctx.config.symbols.forex.symbols
    primary = ml.strategy or next(iter(enabled))
    samples: list[Sample] = []
    entry_tf = _entry_tf(ctx)
    per_pair: dict[tuple[str, str], int] = {}
    for name in enabled:
        cfg = enabled[name]
        strategy = create_strategy(
            name, version=cfg.version, sessions=cfg.sessions, **_params(ctx, name)
        )
        htf = getattr(strategy, "higher_timeframe", None)
        for symbol in symbols:
            if ctx.samples_loader is not None:
                samples += ctx.samples_loader(symbol, name)
                per_pair[(name, symbol)] = per_pair.get((name, symbol), 0) + len(
                    ctx.samples_loader(symbol, name)
                )
                continue
            frames = load_frames(ctx, symbol, entry_tf, htf)
            if frames is None:
                continue
            before = len(samples)
            samples += build_samples(
                frames,
                symbol,
                entry_tf,
                htf,
                strategy,
                RiskChain([MinRiskReward(ctx.config.risk.min_risk_reward)]),
            )
            pair_samples = len(samples) - before
            per_pair[(name, symbol)] = pair_samples
            report.lines.append(f"ML filter {name}: {symbol} -> {pair_samples} samples")
    if not samples:
        report.lines.append(f"ML filter: no training data yet across {len(enabled)} strategy(ies).")
        return
    # Transparency: surface how much of the pooled set each strategy/symbol contributed
    # and which pairs fall below min_samples, so "not enough data" is distinguishable
    # from "genuinely no edge."
    adequate = sum(1 for v in per_pair.values() if v >= ml.min_samples)
    report.lines.append(
        f"ML filter: {adequate}/{len(per_pair)} strategy-symbol pairs at or above "
        f"min_samples={ml.min_samples}; total pooled {len(samples)} samples."
    )
    below = sorted(
        (f"{name}:{symbol}" for (name, symbol), n in per_pair.items() if n < ml.min_samples),
        key=lambda k: (-per_pair[(k.split(":")[0], k.split(":")[1])], k),
    )
    if below:
        report.lines.append(
            "ML filter: below min_samples (dropped from pooled candidate): "
            + ", ".join(below)
        )
    result = train_candidate(
        samples,
        TrainingSettings(
            min_samples=ml.min_samples,
            n_splits=ml.n_splits,
            l2=ml.l2,
            min_auc=ml.min_auc,
            max_ece=ml.max_ece,
            improvement_margin=ml.improvement_margin,
            min_kept_share=ml.min_kept_share,
        ),
    )
    if result.model is None:
        report.lines.append(
            f"ML filter: {len(samples)} samples pooled across {len(enabled)} strategy(ies); "
            f"{result.summary().splitlines()[-1].strip()}"
        )
        return
    model_name = f"meta_{primary}"
    version = ctx.registry.save(
        model_name,
        result.model,
        {
            "strategy": primary,
            "threshold": result.threshold,
            "passed": result.passed,
            **result.metrics,
        },
        ctx.now,
    )
    if not result.passed or result.threshold is None:
        report.lines.append(
            f"ML filter {model_name}/{version} trained but REJECTED:\n{result.summary()}"
        )
    elif ctx.overrides.model() is None:
        ctx.overrides.set_model(
            model_name, version, "shadow", result.threshold, at=ctx.now, strategy=primary
        )
        report.lines.append(
            f"ML filter {model_name}/{version} passed all gates: now running in SHADOW "
            f"(scores signals, vetoes nothing) at threshold {result.threshold:.3f}."
        )
    else:
        report.lines.append(
            f"ML filter {model_name}/{version} passed all gates; kept as a candidate "
            "(a model is already running)."
        )


# ---------------------------------------------------------------- cycle
def run_learning_cycle(
    ctx: LearningContext,
    *,
    skip_daily: bool = False,
    skip_tuning: bool = False,
    skip_ml: bool = False,
) -> LearningReport:
    report = LearningReport()
    expired = ctx.proposals.expire_older_than(ctx.learning.proposal_expiry_days, ctx.now)
    if expired:
        report.lines.append(f"Expired old proposals: {', '.join(expired)}")
    steps: list[tuple[str, Callable[[LearningContext, LearningReport], None]]] = []
    if not skip_daily:
        steps.extend(
            [
                ("analytics", _step_analytics),
                ("health", _step_health),
                ("shadow", _step_shadow),
            ]
        )
    if not skip_tuning:
        steps.append(("tuning", _step_tuning))
    if not skip_ml:
        steps.append(("ml", _step_ml))
    for label, step in steps:
        try:
            step(ctx, report)
        except Exception as exc:  # one failing step must not block the others
            report.lines.append(f"Step '{label}' failed: {type(exc).__name__}: {exc}")
    pending = ctx.proposals.items(PENDING)
    if pending:
        report.lines.append(
            "Waiting for your decision: "
            + ", ".join(f"{p.id} ({p.summary})" for p in pending)
            + ". Reply /approve <id> or /reject <id> in Telegram."
        )
    _log(ctx, report)
    with contextlib.suppress(Exception):
        ctx.notifier.send_admin("Learning report\n" + report.text())
    return report


def _log(ctx: LearningContext, report: LearningReport) -> None:
    if ctx.log_path is None:
        return
    ctx.log_path.parent.mkdir(parents=True, exist_ok=True)
    with ctx.log_path.open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps({"at": ctx.now.isoformat(), "run_id": ctx.run_id, "lines": report.lines})
            + "\n"
        )
