"""Test HistData POST download to /get.php"""
from __future__ import annotations

import re
import urllib.parse
import urllib.request

PAGE_URL = (
    "https://www.histdata.com/download-free-forex-historical-data/"
    "?/ascii/1-minute-bar-quotes/EURUSD/2025/1"
)


def main() -> None:
    opener = urllib.request.build_opener(
        urllib.request.HTTPCookieProcessor()
    )
    opener.addheaders = [("User-Agent", "Mozilla/5.0")]

    # 1. GET page → capture tk token
    with opener.open(PAGE_URL, timeout=30) as resp:
        html = resp.read().decode("utf-8", errors="replace")

    m = re.search(r'<form id="file_down"[^>]*>.*?</form>', html, re.DOTALL)
    if not m:
        print("file_down form not found")
        return
    form = m.group(0)

    fields = {}
    for inp in re.findall(r'<input[^>]*>', form):
        name = re.search(r'name="([^"]+)"', inp)
        value = re.search(r'value="([^"]*)"', inp)
        if name:
            fields[name.group(1)] = value.group(1) if value else ""

    print("FORM FIELDS:", fields)

    # 2. POST to /get.php
    post_url = "https://www.histdata.com/get.php"
    data = urllib.parse.urlencode(fields).encode()
    post_req = urllib.request.Request(
        post_url, data=data, headers={"User-Agent": "Mozilla/5.0", "Referer": PAGE_URL}
    )
    try:
        with opener.open(post_req, timeout=60) as resp:
            print("POST STATUS:", resp.status)
            print("FINAL URL:", resp.geturl())
            print("HEADERS:", dict(resp.headers))
            body = resp.read(2000)
            print("BODY START:", body[:500])
    except Exception as e:
        print("POST ERROR:", type(e).__name__, e)


if __name__ == "__main__":
    main()
