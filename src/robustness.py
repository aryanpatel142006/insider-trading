"""Robustness: abnormal returns at other holding periods and for subsets of purchases."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import ROOT
from src.dataset import load_events
from src.db import connect, copy_df

REPORTS = ROOT / "reports"
HORIZONS = [5, 20, 60, 120]

SQL = """
SELECT u.event_id, h.h,
       (p.adj_close / pe.adj_close) - (s.adj_close / se.adj_close) AS abn
FROM usable_r u
JOIN trading_days te ON te.trade_date = u.entry_date
CROSS JOIN unnest(%s::int[]) AS h(h)
JOIN trading_days tx ON tx.day_idx = te.day_idx + h.h
JOIN LATERAL (SELECT adj_close FROM daily_prices p
              WHERE p.ticker = u.ticker AND p.trade_date BETWEEN tx.trade_date - 10 AND tx.trade_date
              ORDER BY trade_date DESC LIMIT 1) p ON true
JOIN daily_prices pe ON pe.ticker = u.ticker AND pe.trade_date = u.entry_date
JOIN daily_prices s  ON s.ticker = 'SPY' AND s.trade_date = tx.trade_date
JOIN daily_prices se ON se.ticker = 'SPY' AND se.trade_date = u.entry_date
"""


def monthly_t(x, dates):
    m = x.groupby(dates.dt.to_period("M")).mean()
    return stats.ttest_1samp(m, 0.0) if len(m) > 2 else (np.nan, np.nan)


def main():
    df = load_events(verbose=False)
    with connect() as conn:
        conn.execute("DROP TABLE IF EXISTS usable_r")
        conn.execute("CREATE TABLE usable_r (event_id bigint PRIMARY KEY, ticker text, entry_date date)")
        copy_df(conn, df[["event_id", "ticker"]].assign(entry_date=df["entry_date"].dt.date), "usable_r")
        conn.execute("ANALYZE usable_r")
        cur = conn.execute(SQL, (HORIZONS,))
        r = pd.DataFrame(cur.fetchall(), columns=["event_id", "h", "abn"])
        conn.execute("DROP TABLE usable_r")
    r["abn"] = r["abn"].astype(float)
    wide = r.pivot(index="event_id", columns="h", values="abn")
    df = df.set_index("event_id").join(wide)

    q5 = df["log_dollar_vol"] >= df["log_dollar_vol"].quantile(0.8)
    subsets = {
        "All purchases": pd.Series(True, index=df.index),
        "Excluding 10% owners": ~((df["is_ten_pct"] == 1) & (df["is_officer"] == 0) & (df["is_director"] == 0)),
        "CEO purchases": df["is_ceo"] == 1,
        "Cluster buys (2+ other insiders)": df["cluster_30d"] >= 2,
        "Non-routine insiders": df["insider_routine"] == 0,
        "Most liquid 20% of stocks": q5,
        "First purchase in 30 days by that insider": df["insider_buys_30d"] == 0,
    }
    rows = []
    for name, mask in subsets.items():
        part = df[mask]
        for h in HORIZONS:
            x = part[h].dropna()
            t, p = monthly_t(x, part.loc[x.index, "filing_date"])
            rows.append({"subset": name, "horizon_days": h, "n": len(x), "mean_abn_ret": x.mean(),
                         "median_abn_ret": x.median(), "share_beat_market": (x > 0).mean(),
                         "monthly_t_stat": t, "monthly_p_value": p})
    out = pd.DataFrame(rows)
    out.to_csv(REPORTS / "robustness.csv", index=False)
    with pd.option_context("display.float_format", "{:.4f}".format, "display.width", 160):
        print(out.to_string(index=False))


if __name__ == "__main__":
    main()
