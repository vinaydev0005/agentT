"""Record a REAL OANDA response as a test fixture (run once you have a practice account).

    set OANDA_API_KEY=...            (PowerShell: $env:OANDA_API_KEY="...")
    python scripts/record_oanda_fixture.py EUR_USD 15m tests/fixtures/oanda_real_eur_usd_m15.json

Then run `pytest tests/contract` to confirm the provider parses the real format.
"""

from __future__ import annotations

import os
import sys
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlencode

from tradingagent.adapters.data.oanda_provider import BASE_URLS, GRANULARITY
from tradingagent.adapters.http import default_get


def main() -> int:
    symbol, timeframe, target = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    key = os.environ["OANDA_API_KEY"]
    params = urlencode({"granularity": GRANULARITY[timeframe], "price": "MBA", "count": 100})
    url = f"{BASE_URLS['practice']}/v3/instruments/{symbol}/candles?{params}"
    status, body = default_get(url, {"Authorization": f"Bearer {key}"})
    if status != 200:
        print(f"HTTP {status}")
        return 1
    target.write_text(body, encoding="utf-8")
    print(f"saved {len(body)} bytes at {datetime.now(UTC):%Y-%m-%d %H:%M} UTC -> {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
