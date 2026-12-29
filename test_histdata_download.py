"""Test HistData download mechanism (scrapes the /get.php form fields)."""

from __future__ import annotations

import re
import urllib.parse
import urllib.request

PAGE_URL = (
    "https://www.histdata.com/download-free-forex-historical-data/"
    "?/ascii/1-minute-bar-quotes/EURUSD/2025/1"
)


def main() -> None:
    req = urllib.request.Request(PAGE_URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        html = resp.read().decode("utf-8", errors="replace")

    print("PAGE LEN:", len(html))

    # Find the file_down form and its inputs
    m = re.search(r'<form id="file_down"[^>]*>.*?</form>', html, re.DOTALL)
    if not m:
        print("file_down form not found on page")
        return
    form = m.group(0)
    print("FORM FOUND, len:", len(form))

    inputs = re.findall(r"<input[^>]*>", form)
    print("INPUT FIELDS:")
    for inp in inputs:
        name = re.search(r'name="([^"]+)"', inp)
        value = re.search(r'value="([^"]*)"', inp)
        ftype = re.search(r'type="([^"]*)"', inp)
        print(
            f"  name={name.group(1) if name else None} "
            f"value={value.group(1) if value else None} "
            f"type={ftype.group(1) if ftype else None}"
        )

    # Look for any href/js that triggers the post
    print("\nOnclick handlers in form:")
    for oc in re.findall(r'onclick="([^"]*)"', form)[:10]:
        print("  ", oc[:200])


if __name__ == "__main__":
    main()
