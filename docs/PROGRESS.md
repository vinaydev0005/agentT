# Build progress vs. the plan

| Phase | Plan | Status |
|-------|------|--------|
| 1 Build hardening | pandas fix, dependency pins, `.env` loader, masked logging, the freshness gate | DONE |
| 2 Data layer | the 17-pair universe, the provider chain, the 15m/1h archive, the seed and the merge, the Dukascopy downloader | DONE |
| 3 Signals and risk | the `/live` command, the four dead risk limits, the sizing, the message format, the daily digest | DONE |
| 4 Learning on the clock | the daily L1 cycle, the weekly L2/L3 cycle, the idempotency markers, the approval round-trip, the bounded run | DONE |
| 5 Deployment | worker.yml, watchdog.yml, bootstrap.yml, the healthchecks.io heartbeat | DONE (never exercised on a real repo) |
| 6 Docs | README, RUNBOOK, PROGRESS, PLAN, LEARNING | DONE |

## What has NOT been verified (honest list)

* The GitHub Actions deployment has **not** been exercised on a real repo yet — the worker chain,
  the watchdog repair, and the state handover across handovers all need a live push to confirm.
* The **Bootstrap Archive** workflow (Dukascopy deep-history download) is an accelerator, not a
  prerequisite: the worker already seeds an 81-day Yahoo window on its own, so the 45-day learning
  gate is passed without it. The download is resumable and fails softly under throttling — it never
  takes the chain down.
* The Yahoo and Twelve Data adapters follow the documented/observed formats. The **Yahoo** adapter
  has since been run against the live service: `tradingagent datacheck` ends with `DATA SOURCE OK`
  (see "The weekend-gap defect" below). The **Twelve Data** adapter still needs a live run against
  the free key — it is skipped when `TWELVEDATA_API_KEY` is unset.
* No live OANDA/Telegram call was made; adapters are tested with fakes and a local HTTP server.
* History parsers follow the documented formats but were tested only on synthetic samples.
* Strategies, tuner and ML filter were exercised on synthetic random-walk data: that proves the
  machinery and the safeguards, not that any edge exists on real markets.
* Windows task scripts are untested on real Windows (the laptop path is optional; the agent runs on
  GitHub Actions).
* Normal-approximation statistics are guard rails, not proof.

## Deferred roadmap (not started)

* **Crypto:** not started. The config refuses any mode except `signal_only`.
* **Order execution:** not started on purpose — the config refuses any mode except `signal_only`,
  and nothing in this project ever places an order.

Real test count: **630 tests pass** (`pytest tests -q`). `mypy --strict` passes, `ruff` line length
is 100, `pytest` lives under `tests/`.

## Security review — the four findings and their dispositions

A security review raised four items during the final whole-branch review. **No code was changed
for any of them**: in the shipped configuration the paths in question are unreachable or behave as
intended, so each is disposed of as "does not apply". The owner may overrule any disposition — the
reasoning is written down here so that overrule is possible.

| Finding | Disposition | Evidence |
|---------|-------------|----------|
| `engine/commands.py` `_live` | NOT APPLICABLE | The command only writes the operator's mode intent into `overrides.json` (`promote_strategy` / `demote_to_shadow` → one `json.dump`). There is no order path in it: the agent is signal-only, and `build_live` refuses every mode except `signal_only`. The authorization gate that guards it is `adapters/notify/telegram_commands.py:81-83` — a message whose chat id is not the configured `TELEGRAM_CHAT_ID`, or that is older than the maximum age, is ignored. |
| `wiring.py` `build_live` | NOT APPLICABLE | `build_live` raises `ConfigError` for any `settings.mode` other than `signal_only`, so it cannot build a trading setup. |
| `risk/rules.py` `MaxCurrencyExposure` | FALSE POSITIVE | Exposure is **risk**, not notional: `currency_exposure()` (in `risk/state.py`) adds `signal.risk_pct` to the base currency and takes it off the quote currency. A notional cap would block every trade (the notional is roughly a thousand times the equity), and positions in opposite directions on one currency net out, so only the really exposed currency counts. |
| `risk/rules.py` `CooldownCandles` | NOT APPLICABLE | The rule compares the candidate against `state.last_signal_at`, which is rebuilt from the **persistent store** on every check, so the cooldown survives the worker handovers. The chain evaluates each rule once per signal against one snapshot, so no rule can act on a half-updated state. |

**Confirmed by the owner on 2026-12-04**: all four dispositions stand as written — no code change
was needed for any of them. They stay recorded here so that a later reader can see why each
finding was disposed of rather than just that it was.

## The weekend-gap defect — found and fixed before deployment

The live worker fetches the last 500 candles per symbol and validated the **whole frame** before
a strategy could see it. Because `max_bar_lag_bars` (the spec's *freshness* window, = 2) was also
being used as a *history-gap* tolerance, and a 500-bar 15m frame always spans a weekend (a ~195-bar
hole), **every** frame was rejected with "gap larger than 2 bars". The agent would have run forever
and never emitted a single signal. Measured against the real Yahoo feed, not inferred.

Two changes fixed it (`src/tradingagent/fx/calendar.py`, `src/tradingagent/guards/data_validator.py`,
`src/tradingagent/pipeline/orchestrator.py`):

* **The week opens at 20:00 New York.** The FX market itself opens at 17:00 New York, but the free
  feeds this agent uses publish their first bar of the week at 19:00 New York — 20:00 New York in
  the two weeks around a daylight-saving change. Measured over 42 weekly breaks in a year of Yahoo
  data: 19:00 New York in 40 of them, 20:00 in the two DST weeks. 20:00 New York is the only cut-off
  every supported feed is guaranteed to have published. The Friday close and the 17:00 New York
  rollover (the FX day boundary) are unchanged.
* **The calendar decides which gaps are real.** With a calendar, only holes the market closure does
  *not* explain are reported — so the weekend passes while a midweek hole is still a fault. Without a
  calendar the size threshold still applies, so the fail-closed rule survives.

Verified live after the fix: `tradingagent datacheck --config-dir config --db data/agent.db` ends
with **DATA SOURCE OK** for both the 15m and the 1h frame, with no gap problems reported.
