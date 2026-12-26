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
| Yahoo `chart` | trailing 60d window + a deep period1/period2 window | trailing 60d: 0 bars (FAILED); deep 310d: refused; ValueError: naive datetime not allowed; use timezone-aware UTC | no — only trailing ~60 days were ever expected |
| Dukascopy `.bi5` | 60 h x 4 symbols | EURUSD fetched 4/7 open hours (57.1%), USDJPY fetched 0/2 open hours (0.0%), NZDJPY fetched 0/0 open hours (0.0%), USDSEK fetched 0/0 open hours (0.0%); best 57.1% open-hour success | no — 57.1% < 95% threshold required to choose Dukascopy |
| HistData ASCII | catalog page reachability + monthly link evidence | unreachable (HTTP 404) | no — catalog not reachable from this network |
| Twelve Data 15min | deep window with configured key | skipped - TWELVEDATA_API_KEY not set | no — key not configured from this network |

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

No candidate source met the Phase 3 criterion (Dukascopy needed >= 95% open-hour
success; best observed was 57.1% on EURUSD). HistData's catalog is unreachable
and Twelve Data errored/skipped, so no deep-history source is proven from this network.
Phase 3 is gated: implement the deep-history source only when a probe shows a
source at >= 95% open-hour success. Until then the pipeline learns only from the
trailing Yahoo 60-day window it already holds (no OANDA).
