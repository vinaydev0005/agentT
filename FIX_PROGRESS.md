# FIX_PROGRESS — agentT 365-day history + learn-only-from-it

Owner directive: make agentT download correct 365-day forex history and learn only
from it (no OANDA). Work directly on `main`, one small commit per fix, failing test
written first, push after every fix. Progress file so a cut-off session can resume.

## Verified findings (root cause, done 2026-12-24)

| # | Finding | Verified at (code) |
|---|---------|--------------------|
| 1 | Workflow's inline verifier reads versioned staging with bare `pd.read_csv` → one column named after the `# format_version: 2` header → KeyError; seed/learn never run | `.github/workflows/full-pipeline.yml` verify step vs `_write_staging` seed.py:247 (header written seed.py:257) vs `_load_staging` seed.py:284 (`comment="#"`) |
| 2 | `_fetch_hour` cost per failed hour: 30s timeout × 6 attempts + 2+4+8+16+32s backoff ≈ 4 min; no circuit breaker, so hours of dead time burn the 310-min budget | `dukascopy_downloader.py` `_fetch_hour` |
| 3 | Oldest-first walk: `current = start` … `current += 1h`; a deadline cut leaves a block near the START of the year, a gap, then Yahoo's 60-day tail | `dukascopy_downloader.py` `download_dukascopy_m1` loop |
| 4 | Dishonest metrics: `actual_days_covered = int((last - first).days)` (first→last span, not coverage); summary `wrote {len(yahoo)} 15m bars` counts Yahoo only; `complete = chunks_ok > 0 or duk_complete` true whenever Yahoo answered | `seed.py` download_history tail (~717-744) |
| 5 | No cache step in `full-pipeline.yml`: staging artifacts + M1 resume files + seeded archive are lost when jobs end | full-pipeline.yml (bootstrap.yml/worker.yml have caches; the daily pipeline does not) |
| 6 | Invented sample estimate `span_days × 96 × TREND_PULLBACK_SIGNAL_RATE(0.05)` compared against min_samples=300 | `seed.py` ~453-463 (constants at 42-48) |
| 7 | ML trains on `tune_symbol` (EUR_USD) only: `symbols = [ctx.learning.tune_symbol] if ctx.learning.tune_symbol else all` | `config/learning.yaml`, `learning/jobs.py` `_step_ml` |

Observed pipeline reality: all 17 pairs got Yahoo 60d; Dukascopy half-failing per
pair (e.g. EUR_USD 191h fetched / 168h empty / 117h failed); staging coverage ~3-4%.

## Phase plan (task list #14-#21)

- Phase 1 (#14) — `verify-staging` CLI replaces the inline workflow check. Status: DONE (38c8ade)
- Phase 2 (#15) — downloader fail-fast: 15s timeout/3 retries, 403=blocked, circuit
  breaker (25 consecutive hour failures or >30% of last 100 → abort `blocked`),
  newest-first walk + resume, contiguity (longest gap-free run ending at the latest
  closed bar, closure-aware via FxCalendar), honest reporting (remaining_days from
  the contiguous run; `complete = duk_complete and not blocked`). Status: DONE (1338067)
- Phase 0 (#16) — `probe-sources.yml` (manual only) + `docs/data-sources.md`.
  Status: DONE. Probe run 51643378379 observed: Dukascopy best 47.2% (USDJPY), below 95% threshold — Dukascopy NOT chosen; HistData unreachable (HTTP 404); Twelve Data errored (InvalidURL); Yahoo trailing 60d FAILED. No source meets the Phase 3 criterion, so docs table records "none proven" and Phase 3 is gated.
- Phase 3 (#17) — implement the deep-history source the probe proves out. Status: GATED — probe run 51643378379 showed no source meets the >= 95% open-hour criterion (Dukascopy best 47.2%, HistData unreachable, Twelve Data errored, Yahoo trailing FAILED). Cannot proceed until a probe passes the gate or the criterion is revisited.
- Phase 4 (#18) — cache `data/history/` in full-pipeline.yml (staging-format-version
  key, restore-before, save-always, disjoint from worker `state-v1-` namespace).
  Status: DONE (next commit)
- Phase 5 (#19) — quality gate before seeding (positivity, OHLC ordering, dupes,
  closures, ≥98% expected bars, failing pairs listed). Status: DONE (`_expected_bar_coverage`
  and `_large_price_jumps` wired into `_seed_one` before archive write).
- Phase 3 deep-history (#17) — measured HistData→Yahoo basis offset replaces hard-coded +0.00000 (Finding 5), applied only on sane level/correlation. Status: DONE (08f160a).
- Phase 1 (kill switch) — status CHANGE: PAUSED at commit be9d4cb. Kill switch fixed: pause at 4 (from risk.yaml consecutive_loss_pause instead of hardcoded 3), counts only live-mode losses (shadow never pauses), persists state to state_dir/kill_switch.json survived restart, one admin message per engagement/release. CI green both Python 3.11 & 3.12.
- Phase 6 (#20) — real sample counts via `build_samples` (delete the 0.05 estimate). Status: DONE — `_step_ml` now logs `ML filter {name}: {symbol} -> {N} samples` per pair per cycle (commit 8c7ad86); real counts appear on every learning run instead of the old `span_days × 96 × 0.05` estimate.
- Phase 2 (signal-flow / shadow alerts) — DONE:
  * `shadow_alerts` / `shadow_alerts_per_day` added to Settings (default off; shadow stays stored & measured, never messaged unless enabled). Commit b4a3e04.
  * Suppression counters per (symbol, timeframe, reason, fx_trading_day) at the three suppression sites (market closed, kill switch engaged, filter blocked); shadow-alert cap per trading day. Commit abb94e9.
  * `format_shadow_digest` renders a "Suppressed:" section sorted by count desc then key, omitted when empty; `send_digest` wires `suppression_counts_for_day(day)`. Commit 61d51d1.
  * `run_shutdown` resets today's suppression and shadow-alert counters after the digest so tomorrow starts fresh; `reconcile_*` accept an explicit `today` for determinism. Commit bf0c512.
  * Security: `ComponentError` no longer interpolates raw exceptions onto the event bus (operator-safe detail; trace in server log). Commit cab23b5.
  * Kill-switch guard retained: live signals are not stored/delivered while engaged; shadow still stores for learning. Verified: 11 new tests pass (unit test_suppression_counting.py 6, integration test_phase2_shadow_alerts.py 5), ruff check/format clean, mypy 116 files clean, full suite 835 passed with only the pre-existing test_orchestrator_fx.py failure remaining.
- Phase 7 (#21) — 2 end-to-end workflow_dispatch runs + final report. Status: IN PROGRESS (run 52587209319 dispatched, seed-and-learn running).

Additional completed work outside the #14-#21 plan:
- Gap policy single source of truth (tradingagent/fx/gaps.py): macro/weekly/holiday/micro-gap classification; `contiguous_days()` anchored at newest bar; used by both history tooling and live validator `(src/tradingagent/fx/calendar.py)`.
- Persistent HTF alert de-duplication (AlertState) keyed on symbol|tf|gap_start|gap_end with 24h re-alert window, stored on disk next to digest state; reconciled (healed keys dropped) at end of each cycle via scheduler.run_shutdown. Replaces in-memory 1-hour cache that flooded Telegram (Finding 6). `src/tradingagent/pipeline/orchestrator.py`.
- CI lint clean locally: ruff check/format, mypy strict, selftest all pass; open CI mypy failure is pre-existing/environmental (fails on runs before this commit too) and not from these changes.

## Commit log (this effort)

- 38c8ade — fix(pipeline): replace inline staging verifier with verify-staging CLI (Finding 1)
- 1338067 — fix(downloader): fail fast, stop on circuit breaker, walk newest-first, report honest coverage (Findings 2, 3, 4)
- c2ffc4b/ad550bc — feat/probe fix(probe): Phase 0 probe-sources workflow + CLI command; Twelve Data header auth
- 8ae05ae — feat(pipeline): cache deep-history staging between full-pipeline runs (Finding 5)
- 08f160a — fix(data): single HTF alert source across restarts; measured HistData offset (Findings 2/5/6): gap policy single source of truth, persistent AlertState dedup with 24h re-alert window, measured HistData→Yahoo basis offset instead of hard-coded +0.00000
- 6cd1967 — fix(pipeline): dedup HTF data-warnings by gap timestamp to stop log spam
- 58e822e — sec(data): harden alert-state path and timestamp parsing
- 8c7ad86 — fix(learning): print per-pair build_samples counts (task #40)
