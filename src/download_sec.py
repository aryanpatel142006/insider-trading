"""Download the SEC Insider Transactions Data Sets (Forms 3, 4, 5), one ZIP per quarter."""
import sys
import time

import requests

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from config import FIRST_QUARTER, LAST_QUARTER, RAW_SEC, sec_user_agent

BASE = "https://www.sec.gov/files/structureddata/data/insider-transactions-data-sets/{q}_form345.zip"


def quarters(first=FIRST_QUARTER, last=LAST_QUARTER):
    year, q = first
    while (year, q) <= last:
        yield f"{year}q{q}"
        year, q = (year, q + 1) if q < 4 else (year + 1, 1)


def main():
    RAW_SEC.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers["User-Agent"] = sec_user_agent()
    order = list(quarters())
    if "--reverse" in sys.argv:  # lets a second process work from the other end
        order.reverse()
    for q in order:
        path = RAW_SEC / f"{q}_form345.zip"
        if path.exists() and path.stat().st_size > 0:
            continue
        for attempt in range(5):
            r = session.get(BASE.format(q=q), timeout=120)
            if r.status_code == 200:
                tmp = path.with_suffix(".part")
                tmp.write_bytes(r.content)
                tmp.rename(path)
                print(f"{q}: {len(r.content) / 1e6:.1f} MB", flush=True)
                break
            print(f"{q}: HTTP {r.status_code}, retrying", flush=True)
            time.sleep(5 * (attempt + 1))
        time.sleep(0.5)  # stay well under the SEC's 10 requests/second limit


if __name__ == "__main__":
    main()
