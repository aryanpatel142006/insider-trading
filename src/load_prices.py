"""Load cached price batches and Fama-French factors; build the trading-day calendar from SPY."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import RAW_FACTORS, RAW_PRICES
from src.db import connect, copy_df


def main():
    with connect() as conn:
        conn.execute("TRUNCATE daily_prices, trading_days, market_factors")
        n = 0
        for path in sorted(RAW_PRICES.glob("*.parquet")):
            df = pd.read_parquet(path)
            if df.empty:
                continue
            df = df.drop_duplicates(["ticker", "trade_date"])
            df = df[(df["adj_close"] > 0) & (df["raw_close"] > 0)]
            copy_df(conn, df[["ticker", "trade_date", "adj_close", "raw_close", "volume"]],
                    "daily_prices")
            n += len(df)
        print("price rows:", n)

        # Trading calendar = the days SPY traded.
        conn.execute("""
            INSERT INTO trading_days (trade_date, day_idx)
            SELECT trade_date, (row_number() OVER (ORDER BY trade_date) - 1)::int
            FROM daily_prices WHERE ticker = 'SPY'""")

        ff = pd.read_csv(RAW_FACTORS / "ff3_daily.csv")
        ff = ff[ff["trade_date"] >= "2008-01-01"]
        copy_df(conn, ff, "market_factors")
        conn.execute("ANALYZE daily_prices; ANALYZE trading_days; ANALYZE market_factors")
        print("trading days:", conn.execute("SELECT count(*) FROM trading_days").fetchone()[0])


if __name__ == "__main__":
    main()
