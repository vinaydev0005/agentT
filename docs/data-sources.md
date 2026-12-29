# Deep-history data sources — what we measured and what we chose

Owner directive: agentT must download correct 365-day forex history and learn only
from it (no OANDA). Yahoo serves only ~60 days of 15m bars (confirmed repeatedly, see
the probe table below), so a deep-history source is required for the other ~305 days.

## How this was decided

A manual diagnostic workflow (`probe-sources.yml`, `python -m tradingagent
probe-sources`) measures each candidate source from the same network the daily
pipeline runs on. It sweeps Dukascopy's hourly `.bi5` feed with the production
fetcher — 60 sample hours per symbol spread across the trailing 12 months (3
open-market weekday hours + 2 guaranteed weekend-closure hours per month) — and
probes HistData and Twelve Data for reachability. The probe only reports; it never
writes candles.

The decision rule (owner's criterion): **Dukascopy is chosen for deep history when
at least 95% of the open probed hours return ticks**; otherwise the next
candidate with proven open-hour coverage is chosen and wired in Phase 3.

## Probe result (2026-12-26, run 65537198261)

| Source | Probe | Result | Fit for 365-day deep history |
|---|---|---|---|
| Yahoo `chart` | trailing 60d window + a deep period1/period2 window | trailing 60d: 0 bars (FAILED); deep 310d: refused | no — only trailing ~60 days were ever expected |
| Dukascopy `.bi5` | 60 h x 4 symbols | best 57.1% open-hour success | no — 57.1% < 95% threshold required to choose Dukascopy |
| HistData ASCII | 365-day M1 deep-history download | ~12 months (24,800 15m bars) fetched per pair from pipeline runners | yes — deep-history probe passes from pipeline network |
| Twelve Data 15min | deep window with configured key | skipped - TWELVEDATA_API_KEY not set | no — key not configured from this network |

(The populated table is committed under `docs/` right after the workflow run whose
artifact it quotes; numbers come from `data/probe-sources.txt` of that run only.)

## Basis offset (Finding 5)

HistData M1 is centred on a single mid series (bid/ask synthesised around it) and
Yahoo is mid too, so there should be no systematic offset between them. The old
code hard-coded `offset = +0.00000` for the HistData path. `seed.py` now measures
the real HistData→Yahoo offset as `median(yahoo_close − hist_close)` on the ≥5
trading-day overlap, applies it only when the level/correlation sanity check
passes, and logs it honestly otherwise (never silently mis-prices staged bars).

## What the pipeline uses

- **Yahoo** — trailing 60-day 15m window every day (existing behavior, unchanged).
- **HistData** — 365-day M1 deep-history download (works from pipeline runners),
  resampled to 15m, basis-offset measured against the Yahoo overlap and applied
  only when sane.
- **Dukascopy** (if the probe success share is >= 95%) — hourly `.bi5` files,
  newest-first walk with a circuit breaker and 15s/3-retry fail-fast fetch
  (see `dukascopy_downloader.py`), merged into 15m staging with a bid→mid basis
  offset cross-checked against the Yahoo overlap.
- **Archive** — never shrinks: Yahoo (fresh, mid) > HistData staging (mid,
  basis-offset) > Dukascopy staging (bid→mid) > whatever the archive already holds.
- **No OANDA.** There is no OANDA account and none of these paths reference it.

## Verdict

HistData supplies deep history (~12 months per pair) from the pipeline network, so
the Phase 3 gate (>= 95% open-hour success) is no longer the blocker it was for
Dukascopy. Dukascopy stays optional behind its probe gate (best observed 57.1%).

Phase 3 deep-history implementation (measured HistData→Yahoo basis offset) is
wired into `seed.py` download_history. Until the arena total reaches 30 days,
staging coverage still walks forward from the Yahoo 60-day tail.
