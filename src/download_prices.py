"""Download daily prices from Yahoo Finance (yfinance) for every ticker with a purchase event.

Results are cached as one parquet file per batch, so the script can be stopped and resumed.
"""
import sys
import time
from pathlib import Path

import pandas as pd
import yfinance as yf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import RAW_PRICES
from src.db import read_sql

START, END = "2009-01-01", "2026-11-20"
BATCH = 100
PAUSE = 45  # seconds between batches; Yahoo rate-limits bursts


def raw_close_from_splits(close, splits):
    """Undo later splits so the price matches what was actually traded that day.

    yfinance's Close is already adjusted for splits that happened after each date; multiplying
    by the product of every later split ratio gives the price as quoted on that day.
    """
    ratio = splits.fillna(0).replace(0, 1.0)
    later = ratio[::-1].cumprod()[::-1].shift(-1, fill_value=1.0)
    return close * later


def tidy(raw, tickers):
    frames = []
    for t in tickers:
        if t not in raw.columns.get_level_values(0):
            continue
        d = raw[t].dropna(subset=["Adj Close"])
        d = d[d["Adj Close"] > 0]
        if d.empty:
            continue
        splits = d["Stock Splits"] if "Stock Splits" in d else pd.Series(0, index=d.index)
        frames.append(pd.DataFrame({
            "ticker": t,
            "trade_date": d.index.date,
            "adj_close": d["Adj Close"].to_numpy(),
            "raw_close": raw_close_from_splits(d["Close"], splits).to_numpy(),
            "volume": d["Volume"].fillna(0).astype("int64").to_numpy(),
        }))
    return pd.concat(frames) if frames else pd.DataFrame()


def main():
    RAW_PRICES.mkdir(parents=True, exist_ok=True)
    tickers = read_sql("SELECT DISTINCT ticker FROM purchase_events WHERE ticker IS NOT NULL ORDER BY 1")
    tickers = ["SPY"] + [t for t in tickers["ticker"] if t != "SPY"]
    prefix, batch_size = "batch", BATCH
    if "--retry-missing" in sys.argv:
        # Second pass in small batches: Yahoo sometimes drops tickers from large requests.
        have = set()
        for path in RAW_PRICES.glob("*.parquet"):
            have |= set(pd.read_parquet(path, columns=["ticker"])["ticker"].unique())
        tickers = [t for t in tickers if t not in have]
        prefix, batch_size = "retry", 20
        global PAUSE
        PAUSE = 15
    print(f"{len(tickers)} tickers", flush=True)
    for i in range(0, len(tickers), batch_size):
        out = RAW_PRICES / f"{prefix}_{i // batch_size:04d}.parquet"
        if out.exists():
            continue
        batch = tickers[i:i + batch_size]
        # SPY is always in the request as a canary: if even SPY comes back empty, Yahoo is
        # rate-limiting us, so wait and retry instead of saving an empty batch.
        request = batch if "SPY" in batch else batch + ["SPY"]
        wait = 120
        while True:
            try:
                raw = yf.download(request, start=START, end=END, auto_adjust=False, actions=True,
                                  group_by="ticker", threads=True, progress=False)
            except Exception as e:
                print("error", i, e, flush=True)
                raw = pd.DataFrame()
            got = 0
            if "SPY" in raw.columns.get_level_values(0) and raw["SPY"]["Adj Close"].notna().any():
                got = sum(raw[t]["Adj Close"].notna().any() for t in batch
                          if t in raw.columns.get_level_values(0))
                # About half of each full batch is delisted, but an almost empty batch means
                # the network or Yahoo failed partway (DNS errors, sleep, rate limits).
                if len(batch) < 50 or got >= 0.15 * len(batch):
                    break
            print(f"rate limited or network error at {prefix} {i // batch_size} "
                  f"({got}/{len(batch)}); sleeping {wait}s", flush=True)
            time.sleep(wait)
            wait = min(wait * 2, 1800)
        df = tidy(raw, batch)
        df.to_parquet(out, index=False)
        print(f"{prefix} {i // batch_size}: {df['ticker'].nunique() if len(df) else 0}/{len(batch)} tickers, "
              f"{len(df)} rows", flush=True)
        time.sleep(PAUSE)


if __name__ == "__main__":
    main()
