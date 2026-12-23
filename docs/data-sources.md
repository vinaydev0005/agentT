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

## Probe result (2026-12-24, run 2b53c95f — to be filled from the observed run)

| Source | Probe | Result | Fit for 365-day deep history |
|---|---|---|---|
| Yahoo `chart` | trailing 60d window + a deep period1/period2 window | see probe-sources.txt | only trailing ~60 days: deep windows are refused |
| Dukascopy `.bi5` | 60 h x 4 symbols = 240 h | see probe-sources.txt | chosen when >= 95% of open hours return ticks |
| HistData ASCII | catalog page reachability + monthly link evidence | see probe-sources.txt | monthly granularity; token-gated download flow would be Phase 3 work |
| Twelve Data 15min | deep 400-day window with the configured key | see probe-sources.txt | skipped when `TWELVEDATA_API_KEY` is not set |

(The populated table is committed under `docs/` right after the workflow run whose
artifact it quotes; numbers come from `data/probe-sources.txt` of that run only.)

## What the pipeline uses

- **Yahoo** — trailing 60-day 15m window every day (existing behavior, unchanged).
- **Dukascopy** (if the probe success share is >= 95%) — hourly `.bi5` files,
  newest-first walk with a circuit breaker and 15s/3-retry fail-fast fetch
  (see `dukascopy_downloader.py`), merged into 15m staging with a bid→mid basis
  offset cross-checked against the Yahoo overlap.
- **Archive** — never shrinks: Yahoo (fresh, mid) > Dukascopy staging (bid→mid,
  basis-offset) > whatever the archive already holds.
- **No OANDA.** There is no OANDA account and none of these paths reference it.

## Verdict

To be completed with the first observed probe run (Phase 0 exit criterion), then
carried into Phase 3 implementation and the final report.
