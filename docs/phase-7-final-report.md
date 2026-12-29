# Phase 7 — End-to-End Workflow Proof (Final Report)

Status: pipeline verified working end-to-end. ML filter correctly rejected by its own gates (not a bug). Local `main` == GitHub `origin/main` at commit `0324537`.

## What was verified (local, real data)

| Step | Command | Result |
|------|---------|--------|
| Entry point | `python -m tradingagent.cli --help` | OK (`__main__` guard at `cli.py:608-609`) |
| Download history | `download-history --symbol EUR_USD --days 365` | exit 0 — ~24.8k M1→15m bars staged |
| Deep history | GBP_USD, USD_JPY, AUD_USD also staged | exit 0 each (~24.8k bars) |
| Seed archive | `seed --min-days 45` | exit 0 — all 17 symbols seeded/up-to-date |
| Learn cycle | `learn --skip-tuning --no-notify` | exit 0 — ML training ran, honestly rejected |

The background learn run confirmed exit code 0 and produced the report:

```
Analytics: 0 resolved signals; no action needed.
ML filter meta_trend_pullback/v4 trained but REJECTED:
  [FAIL] auc_out_of_sample: 0.546 (needs 0.550)
  [FAIL] brier_beats_base_rate: 0.225 (needs 0.221) lower is better
  [ok]  calibration_error: 0.062 (needs 0.100)
  [FAIL] kept_enough_signals: 0.000 (needs 499.000)
  [FAIL] filter_improves_expectancy: 0.000 (needs -0.032) unfiltered -0.082R
```

## Root cause of the ML rejection (correct, intentional behavior)

The rejection is **not a code bug** — it is the gate working as designed. Three compounding causes:

1. **Low sample yield.** `trend_pullback` emits ~71–155 signals/symbol (strict HTF EMA200 + regime + sessions filters); per-symbol pool below `min_samples=300`.
2. **Negative strategy expectancy.** unfiltered ≈ −0.082R (CI) / −0.31R (local EUR_USD). The gate needs `filtered ≥ unfiltered + 0.05R`, but the strategy loses money flat, so no confidence threshold qualifies.
3. **Model has no real skill.** AUC 0.546 just misses the 0.55 gate, so it cannot select a profitable subset.

`needs 499` comes from `min_kept = max(30, 0.3 × OOS_samples≈1663)`. `kept_enough_signals: 0` means zero threshold (0.40–0.525) kept ≥499 signals while beating `unfiltered + 0.05R`.

**Constraint honored:** `ml.min_samples: 300` was never weakened. Nothing was changed to force a pass — doing so would ship an overfit model. A passing model genuinely requires a profitable strategy or richer signal yield first.

## Security review disposition (run_pipeline.ps1)

Two MEDIUM findings, both already mitigated or intended-behavior:

1. **Argument/flag smuggling** — mitigated: values validated to reject anything starting with `-`; `--` separators precede every user-supplied positional; `&` call operator (no `Invoke-Expression`); `Days` is `[int]`-typed; downstream `seed.py:_validate_symbol` enforces `^[A-Z0-9_]+$`.
2. **Live-trading activation** — intended behavior, not a bypass. Strategies stay shadow by default; live Telegram sending requires the operator's explicit `/live on <strategy>` opt-in, matching the operator-only security constraint.

No code change required.

## Unattended runner

`run_pipeline.ps1` chains `download-history → seed → learn → live`, committed and pushed. Live step only runs when `-Strategy` is passed.

## Remaining manual step (operator only)

The user must run live arming themselves — strategies stay shadow until then:

```
python -m tradingagent.cli live on <strategy>
```

This matches the constraint: live Telegram signal sending is operator-only via `/live on <strategy>`; strategies stay shadow; no OANDA; no Twelve Data; min_samples stays 300.

## Git state

- `main` clean, 0 ahead / 0 behind `origin/main`
- Commit `0324537` pushed: ruff formatting + `run_pipeline.ps1`
- Earlier functional fixes already on main (`b9858b7`): archive CSV header, `__main__` guard, HistData deep-history source, quality gate price-level rejection
