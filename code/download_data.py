#!/usr/bin/env python3
"""Download empirical data for the semi-Markov robust portfolio paper.

Data sources (all reachable from mainland China, no proxy):
  - S&P 500 daily index: Sina Finance US_MinKService.getDailyK (.INX), 2004-01-02 -> now
  - 3-month T-bill (risk-free proxy): FRED DTB3, daily, 1954 -> now

Outputs (CSV in data/):
  - sp500_daily.csv  : date, open, high, low, close, volume
  - tb3m_daily.csv   : date, rate (percent)
"""
import csv
import json
import re
import sys
from datetime import datetime

import requests

DATA = "data"


def fetch_sp500():
    s = requests.Session()
    s.trust_env = False
    h = {"User-Agent": "Mozilla/5.0", "Referer": "https://finance.sina.com.cn/"}
    url = ("https://stock.finance.sina.com.cn/usstock/api/jsonp.php/"
           "IO.XSRV2.CallbackList/US_MinKService.getDailyK")
    r = s.get(url, params={"symbol": ".INX"}, headers=h, timeout=60)
    r.raise_for_status()
    m = re.search(r"CallbackList\((.*)\)", r.text, re.S)
    if not m:
        raise RuntimeError("JSONP wrapper not found")
    data = json.loads(m.group(1))
    rows = []
    for d in data:
        rows.append({
            "date": d["d"],
            "open": float(d["o"]),
            "high": float(d["h"]),
            "low": float(d["l"]),
            "close": float(d["c"]),
            "volume": int(d.get("v", 0) or 0),
        })
    rows.sort(key=lambda x: x["date"])
    return rows


def fetch_tbill():
    s = requests.Session()
    s.trust_env = False
    h = {"User-Agent": "Mozilla/5.0"}
    url = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DTB3"
    r = s.get(url, headers=h, timeout=60)
    r.raise_for_status()
    rows = []
    lines = r.text.strip().splitlines()
    reader = csv.reader(lines)
    next(reader)  # header
    for line in reader:
        if len(line) < 2:
            continue
        date, rate = line[0], line[1]
        if rate in ("", "."):
            continue
        rows.append({"date": date, "rate": float(rate)})
    rows.sort(key=lambda x: x["date"])
    return rows


def write_csv(rows, path, fieldnames):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path}: {len(rows)} rows "
          f"({rows[0]['date']} -> {rows[-1]['date']})")


def main():
    spx = fetch_sp500()
    write_csv(spx, f"{DATA}/sp500_daily.csv",
              ["date", "open", "high", "low", "close", "volume"])
    tb = fetch_tbill()
    write_csv(tb, f"{DATA}/tb3m_daily.csv", ["date", "rate"])


if __name__ == "__main__":
    sys.exit(main())
