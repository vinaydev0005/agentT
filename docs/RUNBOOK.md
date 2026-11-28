# Runbook: set it up once, then it runs and learns on its own

> Not financial advice. The agent only sends alerts; it never places orders.

## What is automatic, and what stays with you

| Automatic (no action) | Needs ONE tap from you | Only you can do |
|-----------------------|------------------------|-----------------|
| Collect candles into its own archive | Approve/reject a parameter proposal (`/approve <id>`) | Create the Telegram bot and the OANDA practice account |
| Watch data quality, rollover, weekends, news windows | Approve a model activation proposal | Decide when shadow -> live alerts |
| Track every signal until TP/SL; measure R | | Keep the PC on and online during market hours |
| Demote a significantly losing strategy / block a losing pair or session; restore it when its shadow record turns positive | | Decide about any future order execution (not built) |
| Weekly learning: test new parameters and an ML filter on unseen data, propose only what passes every gate | | |
| Switch an ML filter off if it drifts or loses skill | | |
| Restart itself after a crash, reload approved changes without a restart | | |

## Step by step

### Step 1. Install (10 minutes)
```powershell
cd trading-agent
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pytest                                          # should end with all tests passing
tradingagent selftest --config-dir config       # must print SELFTEST PASSED
```

### Step 2. Telegram bot (5 minutes)
1. In Telegram open **@BotFather**, send `/newbot`, follow the prompts, copy the **token**.
2. Open a chat with your new bot, press Start, send any message.
3. Visit `https://api.telegram.org/bot<TOKEN>/getUpdates` in a browser and copy `"chat":{"id":NUMBER}`.
4. Copy `.env.example` to `.env` and fill `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID`.
   Only this chat can control the agent; messages from anyone else are ignored.

### Step 3. Choose the real-time data source (5-15 minutes)
The agent reads the live market by itself every 15 minutes. Pick one source (you can add a second
as an automatic fallback). Test each with `tradingagent datacheck --provider <name>`.

| Source | Account | Cost | Quality | Notes |
|--------|---------|------|---------|-------|
| `yahoo` (default) | none | free | mid prices, small delay | unofficial endpoint: may change or throttle; keep a fallback |
| `twelvedata` | free key at twelvedata.com | free (8 req/min, 800/day) | mid prices | official API; the agent paces itself and caches to stay inside the limits |
| `oanda` | free practice account | free | real bid/ask | best for later learning; availability depends on your country |

* **Start right now with Yahoo (no signup):**
  ```powershell
  tradingagent datacheck --provider yahoo       # fetches live candles and validates them
  tradingagent analyze --provider yahoo         # shows what each strategy sees RIGHT NOW
  ```
  `datacheck` ends with `DATA SOURCE OK` (or tells you what is wrong). `analyze` prints market
  status, candle freshness, indicators and, per strategy, a signal or the reason for none.
* **Add a free fallback (recommended):** register at twelvedata.com, put `TWELVEDATA_API_KEY=...`
  in `.env`, then in `config\symbols.yaml` set `fallback_providers: [twelvedata]`. If Yahoo fails or
  falls behind, the agent switches by itself.
* **OANDA (optional):** create a free fxTrade Practice account, generate a token, put
  `OANDA_API_KEY=...` in `.env`, set `provider: oanda` (or list it first). Record a real response:
  `python scripts\record_oanda_fixture.py EUR_USD 15m tests\fixtures\oanda_real_eur_usd_m15.json`.
* Mid-price sources have no bid/ask; the agent assumes `assumed_spread_pips: 1.0` (change it in
  `symbols.yaml`) so fills and results include a realistic cost. Assumed quotes are never stored in
  the candle archive.
* Keep the same source during the forward test; switching sources changes the data your results
  are measured on.

### Step 4. Free history so learning can start on day one (30 minutes, optional but recommended)
The agent builds its own archive, but that needs about 60 days. To let tuning and the ML filter
start immediately, download one year of EUR/USD **M1** data (HistData.com "ASCII 1 minute", or a
Dukascopy CSV export), save it as `data\EURUSD_M1.csv`, and uncomment in `config\learning.yaml`:
```yaml
history:
  EUR_USD: {path: data/EURUSD_M1.csv, format: histdata}   # or dukascopy / generic
```
Check a few rows against a chart before trusting it (timestamps, decimals).
Quick sanity run: `tradingagent backtest --csv data\EURUSD_M1.csv --format histdata`.

### Step 5. Turn on the real feed in SHADOW mode (5 minutes)
Check `config\symbols.yaml` (`provider:` is your data source from Step 3). Edit `config\strategies.yaml`: for `trend_pullback`
set `enabled: true` and keep `mode: shadow`. Shadow = signals are logged and measured, never sent.
Test once: `tradingagent run --once` (prints "Processed due candles..."), then `tradingagent status`.

### Step 6. Make it automatic (5 minutes)
```powershell
powershell -ExecutionPolicy Bypass -File scripts\windows\install_tasks.ps1
Start-ScheduledTask -TaskName TradingAgent
```
This creates a task that starts the agent at logon and restarts it if it stops, and a weekly
Saturday learning job. (Scripts are untested on real Windows by the author; verify in Task Scheduler.)
Keep the laptop plugged in and awake during market hours (Sun 17:00 - Fri 17:00 New York time),
or use a small VPS later. Logs: `logs\agent.log`, `logs\learn.log`.
From Telegram you can now send `/status`, `/report`, `/pause`, `/resume`, `/proposals`.

### Step 7. Forward test: do nothing for 4-8 weeks
* Do not change settings or strategies. Let it collect signals in shadow.
* Check `/report` weekly. Expect few signals (the strategy is selective).
* If the PC was off or the feed failed you will get `[ADMIN]` alerts; fix the cause, nothing else.

### Step 8. Every Saturday: read one message
The learning job sends a report. It may contain:
* `DEMOTE` / `BLOCK` lines: already applied automatically (a strategy or pair/session moved to shadow).
* `PROPOSAL <id>`: a change that passed every statistical gate. Look at `/proposals`, then reply
  `/approve <id>` or `/reject <id>`. If unsure, reject: nothing changes. Proposals expire in 14 days.
* `ML filter ... SHADOW`: a model started scoring signals without influencing anything.
  After 28 days and 100 scored signals it can become an activation proposal.

### Step 9. Decide about live alerts (after the forward test)
Switch `mode: live` in `strategies.yaml` only if, after at least 100 signals: expectancy is
positive after costs, the drawdown is acceptable, and results are in the same ballpark as the
backtest. Otherwise leave it in shadow; the learning layer will tell you what works.

### Step 10. Maintenance
* Back up the `data\` folder monthly (database, archive, models, overrides).
* Update: unzip a new version over the code, `pip install -e .`, run `pytest` and `selftest`.
* Emergency stop: `/pause` in Telegram, or create an empty file `data\KILL_SWITCH`.

## Commands

| Command | What it does |
|---------|--------------|
| `tradingagent datacheck [--provider NAME]` | test the live data source |
| `tradingagent analyze [--symbol EUR_USD]` | read the live market now and explain what each strategy sees |
| `tradingagent run` / `run --once` | live loop / one pass |
| `tradingagent learn [--skip-tuning] [--skip-ml]` | learning cycle (weekly task) |
| `tradingagent status` / `proposals` / `approve ID` / `reject ID` | same controls as Telegram |
| `tradingagent backtest ...` | replay history (synthetic or real file) |
| `tradingagent selftest` | built-in health check |

## When something goes wrong

| Symptom | Likely cause | Action |
|---------|--------------|--------|
| `Refusing to start: self-test failed` | environment broken | read the FAIL line, run `pytest` |
| `[ADMIN] Data rejected ... stale` | feed delayed | wait; if persistent check provider/clock |
| `[ADMIN] ... HTTP 401` / `apikey is invalid` | wrong/expired key | create a new key/token |
| `daily request budget exhausted` | Twelve Data free cap reached | wait for the next UTC day or use fallback / fewer symbols |
| `Yahoo returned HTTP 429` | Yahoo throttled you | wait, add a fallback source |
| `Approved parameters rejected` | tuned values invalid for the strategy | reject/ignore; report it |
| No Telegram messages | token/chat id wrong, or PC offline | `/status`; check `logs\agent.log` |
| Learning says "no history yet" | archive < 60 days and no history file | do Step 4 |
