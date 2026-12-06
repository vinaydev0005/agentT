# Runbook: set it up once, then it runs and learns on its own

> Not financial advice. The agent only sends alerts; it never places orders.

## What is automatic, and what stays with you

| Automatic (no action) | Needs ONE tap from you | Only you can do |
|-----------------------|------------------------|-----------------|
| Collect candles into its own archive | Approve/reject a parameter proposal (`/approve <id>`) | Create the Telegram bot and the OANDA practice account |
| Watch data quality, rollover, weekends, news windows | Approve a model activation proposal | Decide when shadow -> live alerts |
| Track every signal until TP/SL; measure R | | Keep `ACCOUNT_EQUITY` up to date (it drives position sizing) |
| Demote a significantly losing strategy / block a losing pair or session; restore it when its shadow record turns positive | | Decide about any future order execution (not built) |
| Weekly learning: test new parameters and an ML filter on unseen data, propose only what passes every gate | | |
| Switch an ML filter off if it drifts or loses skill | | |
| Restart itself after a crash, reload approved changes without a restart | | |

## Run it on GitHub Actions (the zero-cost 24/7 setup)

### Step 1. Create a public repo and push `main`

GitHub Actions gives free minutes on **public** repos; private repos get only 2,000 CI minutes a month,
nowhere near enough for 24×7. The agent's chain dispatches itself every ~6 hours, so it needs a public
repo.

```powershell
git init
git add .
git commit -m "initial import"
git remote add origin https://github.com/<you>/<repo>.git
git push -u origin main
```

Do not push `.env`, and never commit a secret value. `.env` is gitignored; secrets live in GitHub
Settings → Secrets and variables → Actions.

### Step 2. Create the Telegram bot

1. In Telegram open **@BotFather**, send `/newbot`, follow the prompts, copy the **token**.
2. Open a chat with your new bot, press Start, send any message.
3. Visit `https://api.telegram.org/bot<TOKEN>/getUpdates` in a browser and copy `"chat":{"id":NUMBER}`.
   Only this chat can control the agent; messages from anyone else are ignored.

### Step 3. Add the GitHub Secrets

Required:
* `TELEGRAM_BOT_TOKEN`
* `TELEGRAM_CHAT_ID`
* `ACCOUNT_EQUITY` — your account balance in the account currency (example: `100`); the position
  sizing is computed from it, so update it whenever the balance changes.

Optional:
* `TELEGRAM_ADMIN_CHAT_ID` — receives admin/learning messages
* `TWELVEDATA_API_KEY` — free at twelvedata.com (a mid-price fallback for when Yahoo is down; OANDA
  is the source with real bid/ask)
* `OANDA_API_KEY` — free practice account (real bid/ask)
* `HEALTHCHECK_URL` — see Step 4.

**No secret value goes in a doc or on a command line.** Secrets are referenced by name; for logs,
`mask_secrets` / `_SENSITIVE_KEYS` mask them and they never leak between tests or the global process
environment.

### Step 3a. (Optional) Check the token without racing the agent

Two URLs, no extra tooling:

    https://api.telegram.org/bot<TOKEN>/getMe              -> {"ok":true,"result":{"username":"..."}}
    https://api.telegram.org/bot<TOKEN>/getUpdates?limit=1  -> result[0].message.chat.id

Use `getMe` to test the **token** — it never consumes anything. Use `getUpdates` only to read
your **chat id**, and only while the agent is not running: the agent polls `getUpdates` itself, so
a message you send can be consumed by the agent before you read it. The `chat.id` in the response
is what goes into the `TELEGRAM_CHAT_ID` secret.

### Step 4. (Optional) Set up healthchecks.io

Create a monitor at healthchecks.io (free: 20 monitors, email alerts). Then:

* Turn the **"IP address changed" alert OFF**. Every handover comes from a different runner IP, so it
  would fire ~4×/day.
* Keep only **"grace period exceeded"**, and set the grace to ~15 minutes — comfortably longer than
  the ~2-minute handover.
* Paste the ping URL as the `HEALTHCHECK_URL` secret. The worker pings it every 300 s, so a broken
  chain gets you an email.

### Step 5. Run the Bootstrap Archive workflow (one-off)

From the Actions tab run **Bootstrap Archive** with the default inputs (`EUR_USD`, `365` days). It
downloads the deep Dukascopy 15m history and stages it in `data/history/` so the next worker merges
it into the archive. M1 is not stored — the staged file is 15m, and M1 is only the in-memory
aggregation step.

The download is **resumable**: Dukascopy throttles hard on bursts of hourly requests, so a partial
run is expected under throttling. Failed hours leave a visible gap in the archive (never a silently
missing bar) and the resume artifact under `data/history/` remembers which hours were already
fetched. A partially downloaded hour counts as covered and is **not** re-fetched on the next run;
if you need to refetch a suspect hour, delete the M1 resume artifact under `data/history/` and
re-run the bootstrap from scratch. **Re-run the Bootstrap Archive (or `tradingagent download-history`) until it reports a complete download.** Each run picks up where the previous one stopped.

### Step 6. Run the 24x7 Signal Worker workflow

From the Actions tab run **24x7 Signal Worker**. It:

1. restores state from the Actions cache (the database, overrides, proposals, models, candle archive,
   kill switch, and the learning markers),
2. seeds the archive with a 60-day Yahoo window (idempotent, merges with priority Yahoo > Dukascopy >
   existing),
3. runs `selftest` (refuses to start if it fails),
4. trades for ~340 minutes in shadow,
5. runs the daily learning phase (and, on Saturdays, the weekly L2/L3 phase),
6. saves state and exits; the `handoff` job dispatches the next run.

The chain self-dispatches every ~6 hours. It never waits on a cron.

### Step 7. Confirm with `/status`

Send `/status` in Telegram. You should see the agent's state. From Telegram you can also send
`/report`, `/pause`, `/resume`, `/proposals`, `/approve <id>`, `/reject <id>`, `/live on
<strategy>` and `/live on <strategy> force`.

**What you should receive.** While every strategy is in shadow mode the agent sends no trade
alerts — that silence is the design, not a fault. It sends one message per trading day:

    [ADMIN] Shadow summary (6 Dec) — 3 signals, win 67%, avg +0.21R, total +0.6R
    [ADMIN] Shadow summary (7 Dec) — no signals.

The summary is sent in the worker's shutdown phase, after the trading day rolls over at 17:00
New York. The worker runs for up to 5 hours 40 minutes before it shuts down, so the summary
arrives at the first shutdown after the rollover — expect it within about six hours of the
rollover, not at 17:00 sharp. **A day with no signals still gets a summary** — that is the
heartbeat that proves the agent is alive. The `[ADMIN]` prefix means it went to
`TELEGRAM_ADMIN_CHAT_ID` (or to your own chat when that secret is not set).

## How the chain works

| Piece | What it does |
|-------|--------------|
| `worker.yml` | Runs the trading loop for ~340 minutes (`timeout-minutes: 355`), then its `handoff` job dispatches the next run (`if: always()` — runs even if the worker failed). The chain never waits on a cron. |
| `watchdog.yml` | Runs every 6 minutes. Counts a run as alive when its status is `in_progress` or `queued`, and also counts a run completed within the last 30 minutes (compared on `updated_at`). If nothing is alive, it dispatches a worker — the repair crew for a failed handoff, not the engine. |
| `bootstrap.yml` | Manual one-off: downloads the deep 15m history with `tradingagent download-history` and leaves it in the cache for the next worker to merge. |

The Actions cache `state-v1-<run_id>-<attempt>` holds: the database, the overrides, the proposals,
the models, the candle archive, the kill switch, and the learning markers. A handover preserves them
— an `/approve` sent during the ~2-minute handover gap is not lost.

The bootstrap keeps a **second, separate cache**, `state-bootstrap-v1-<run_id>-<attempt>`, holding only
the staged history under `data/history/` (the 15m staging file, the M1 resume artifact, the basis
offset). The two caches are deliberately kept apart — different key prefix *and* different path,
because GitHub matches a restore by key prefix and computes the cache version from the path. If they
shared a name, the worker could restore the bootstrap's staging-only cache instead of its own state,
and would come back without the database, the overrides, the pending proposals or the kill switch.
So the worker restores its state from `state-v1-`, and the staged history from
`state-bootstrap-v1-`, in two separate steps.

## Run it on your own machine (optional — for development)

Your laptop does not have to stay on; this path is only for iterating on the code.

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
Same as GitHub Actions Step 2 above. Copy `.env.example` to `.env` and fill `TELEGRAM_BOT_TOKEN` and
`TELEGRAM_CHAT_ID`. Only this chat can control the agent.

### Step 3. Choose the real-time data source (5-15 minutes)
The agent reads the live market by itself every 15 minutes. Pick one source (you can add a second as
an automatic fallback). Test each with `tradingagent datacheck --provider <name>`.

| Source | Account | Cost | Quality | Notes |
|--------|---------|------|---------|-------|
| `yahoo` (default) | none | free | mid prices, small delay | unofficial endpoint: may change or throttle; keep a fallback |
| `twelvedata` | free key at twelvedata.com | free (8 req/min, 800/day) | mid prices | official API; the agent paces itself and caches to stay inside the limits |
| `oanda` | free practice account | free | real bid/ask | best for later learning; availability depends on your country |

* Start right now with Yahoo (no signup):
  ```powershell
  tradingagent datacheck --provider yahoo       # fetches live candles and validates them
  tradingagent analyze --provider yahoo         # shows what each strategy sees RIGHT NOW
  ```
  `datacheck` ends with `DATA SOURCE OK` (or tells you what is wrong). `analyze` prints market
  status, candle freshness, indicators and, per strategy, a signal or the reason for none.
* Add a free fallback (recommended): register at twelvedata.com, put `TWELVEDATA_API_KEY=...`
  in `.env`, then in `config\symbols.yaml` set `fallback_providers: [twelvedata]`. If Yahoo fails or
  falls behind, the agent switches by itself.
* OANDA (optional): create a free fxTrade Practice account, generate a token, put
  `OANDA_API_KEY=...` in `.env`, set `provider: oanda` (or list it first). Record a real response:
  `python scripts\record_oanda_fixture.py EUR_USD 15m tests\fixtures\oanda_real_eur_usd_m15.json`.
* Mid-price sources have no bid/ask, so the agent assumes `assumed_spread_pips: 1.0` (change it in
  `symbols.yaml`) so fills and results include a realistic cost. Assumed quotes are never stored in
  the candle archive.
* Keep the same source during the forward test; switching sources changes the data your results are
  measured on.

### Step 4. Free history so learning can start on day one (30 minutes, optional but recommended)
The agent builds its own archive, but that needs about 45 days (seed minimum). To let tuning and the
ML filter start immediately, run the **Bootstrap Archive** workflow (one-off deep-history download)
or locally:

```powershell
tradingagent download-history --symbol EUR_USD --days 365
```

The staged file is **15m**; M1 is downloaded as an in-memory intermediate and is **not stored**. The
seeder merges it into `data\candles\{SYM}_15m.csv` with priority Yahoo > Dukascopy > existing, and the
archive never shrinks. Check a few rows against a chart before trusting it (timestamps, decimals).

### Step 5. Turn on the real feed in SHADOW mode (5 minutes)
Check `config\symbols.yaml` (`provider:` is your data source from Step 3). The shipped
`config\strategies.yaml` already has both strategies `enabled: true` with `mode: shadow`, so no
edit is needed unless you want to change it. Shadow = signals are logged and measured, never sent.
Test once: `tradingagent run --once` (prints "Processed due candles..."), then `tradingagent status`.

### Step 6. Make it automatic
On GitHub Actions it already is: the worker self-dispatches every ~6 hours and the watchdog repairs a
broken chain. You do not need the laptop. On your own machine you would use Windows Task Scheduler
(`scripts\windows\install_tasks.ps1`), but that path is untested on real Windows.

From Telegram you can now send `/status`, `/report`, `/pause`, `/resume`, `/proposals`.

### Step 7. Forward test: do nothing for 4-8 weeks
* Do not change settings or strategies. Let it collect signals in shadow.
* Check `/report` weekly. Expect few signals (the strategy is selective).
* If the PC was off or the feed failed you will get `[ADMIN]` alerts; fix the cause, nothing else.

### Step 8. Every day / every Saturday: read one message
The daily report arrives after the trading day rolls over (17:00 New York time), once per FX trading
day. The weekly proposal report arrives on Saturday at 04:00 UTC by default (configurable in
`config/learning.yaml` under `weekly:`). It may contain:

* `DEMOTE` / `BLOCK` lines: **already applied automatically** (a strategy or pair/session moved to
  shadow). A demotion to shadow means the strategy is still measured but never sends alerts.
* `PROPOSAL <id>`: a change that passed every statistical gate. **Not applied** — it waits for
  `/approve <id>` (or `tradingagent approve <id>`). Look at `/proposals`, then decide. If unsure,
  reject: nothing changes. Proposals expire after 14 days.
* `ML filter ... SHADOW`: a model started scoring signals without influencing anything. After 28
  shadow days and 100 scored signals it can become an activation proposal (your approval).

### Step 9. Decide about live alerts (after the forward test)
Switch `mode: live` in `config\strategies.yaml` only if, after at least 100 signals: expectancy is
positive after costs, the drawdown is acceptable, and results are in the same ballpark as the
backtest. Otherwise leave it in shadow; the learning layer will tell you what works. Or use
`/live on <strategy>` from Telegram.

**Rule:** if the learning layer demoted a strategy, `/live on <strategy>` is refused — the
learning demotion wins over a promotion. Use `/live on <strategy> force` to override it explicitly;
a plain `/live off` and `/live on` round trip only affects your own intent, never a learning
demotion.

### Step 10. Maintenance
* Back up the `data\` folder monthly (database, archive, models, overrides).
* Update: unzip a new version over the code, `pip install -e .`, run `pytest` and `selftest`.
* Emergency stop: `/pause` in Telegram, or create an empty file `data\KILL_SWITCH`. Both survive the
  handover.

## Commands

| Command | What it does |
|---------|--------------|
| `tradingagent datacheck [--provider NAME]` | test the live data source |
| `tradingagent analyze [--symbol EUR_USD]` | read the live market now and explain what each strategy sees |
| `tradingagent run` / `run --once` / `run --max-minutes 340` | live loop / one pass / bounded worker run |
| `tradingagent seed --min-days 45` | seed and merge the candle archive (idempotent) |
| `tradingagent download-history --symbol EUR_USD --days 365` | one-off deep 15m history download |
| `tradingagent learn [--skip-tuning] [--skip-ml]` | run the learning cycle (weekly, in the worker) |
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
| `Dukascopy returned HTTP 429` / download stops after a few hours | Dukascopy throttled the deep-history download | expected — the download is resumable, re-run `Bootstrap Archive` or `tradingagent download-history` until it reports complete |
| No Telegram messages | token/chat id wrong, or repo not running | open the worker run's log and grep `Telegram remote control`: `DISABLED` names the secret that is missing, `active (bot @...)` means the token is good, `HTTP 401` means the token is wrong, `telegram message from chat ... ignored` means the chat id does not match. Then send `/status` |
| The chain stopped | handoff or watchdog failed | re-dispatch the worker by hand from the Actions tab |
| The worker fails in a couple of minutes, again and again | a startup step failed (install, seed, selftest) — the `handoff` job dispatches the successor even after a failure, so the chain retries in a tight loop | **Actions → 24x7 Signal Worker → Disable workflow** (stop the loop), open the failed run's log, fix the cause, then re-enable and dispatch the worker by hand |
| The cache save failed | Actions cache error | ≤1 cycle of signals lost — it is reported, not hidden; keep going |
| The job hit its 355-minute cap | worker deadline reached | the handoff still dispatches the successor |
| State is far behind | archive shorter than 45 days | the worker logs and reports the gap; it never replays stale bars as fresh |
| `Learning says "no history yet"` | archive shorter than 45 days and no history file | run `tradingagent seed --min-days 45` or the Bootstrap Archive workflow |

Emergency stop: `/pause` in Telegram, or create an empty file `data\KILL_SWITCH`. Both survive the
handover.
