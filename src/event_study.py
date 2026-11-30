"""Event study: do stocks beat the market after insider purchases?

Abnormal return = stock return - SPY return, measured from the entry close (first trading day
after the filing). Produces the average cumulative abnormal return (CAR) path from 20 trading
days before entry to 60 after, and t-tests of the 60-day abnormal return overall and by group.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import FIGURES, ROOT
from src.dataset import load_events
from src.db import connect, copy_df

REPORTS = ROOT / "reports"

PATH_SQL = """
SELECT g.grp, k.k, avg(p.adj_close / pe.adj_close - s.adj_close / se.adj_close) AS car,
       count(*) AS n
FROM usable u
JOIN event_features f USING (event_id)
JOIN trading_days te ON te.trade_date = f.entry_date
CROSS JOIN generate_series(-20, 60) AS k(k)
JOIN trading_days tk ON tk.day_idx = te.day_idx + k.k
JOIN daily_prices p  ON p.ticker = f.ticker AND p.trade_date = tk.trade_date
JOIN daily_prices pe ON pe.ticker = f.ticker AND pe.trade_date = f.entry_date
JOIN daily_prices s  ON s.ticker = 'SPY' AND s.trade_date = tk.trade_date
JOIN daily_prices se ON se.ticker = 'SPY' AND se.trade_date = f.entry_date
CROSS JOIN LATERAL (VALUES ('All purchases'),
                           (CASE WHEN u.is_ceo = 1 THEN 'CEO' END),
                           (CASE WHEN u.is_cfo = 1 THEN 'CFO' END),
                           (CASE WHEN u.is_director = 1 AND u.is_officer = 0 THEN 'Director only' END),
                           (CASE WHEN u.cluster_30d >= 2 THEN 'Cluster (3+ insiders)' END)) AS g(grp)
WHERE g.grp IS NOT NULL
GROUP BY g.grp, k.k
ORDER BY g.grp, k.k
"""


def ttest_row(name, x, dates):
    """One-sample t-test of abnormal returns against zero.

    Events overlap heavily (the same company or the same market weeks), so the plain t-test
    overstates certainty. The calendar-month version averages all events filed in a month and
    tests the monthly averages instead, which treats each month as one observation.
    """
    x = pd.Series(x).dropna()
    lo, hi = x.quantile([0.01, 0.99])
    t, p = stats.ttest_1samp(x, 0.0)
    monthly = x.groupby(pd.to_datetime(dates.loc[x.index]).dt.to_period("M")).mean()
    tm, pm = stats.ttest_1samp(monthly, 0.0) if len(monthly) > 2 else (np.nan, np.nan)
    return {"group": name, "n": len(x), "mean_abn_ret": x.mean(), "median_abn_ret": x.median(),
            "winsorized_mean": x.clip(lo, hi).mean(), "share_beat_market": (x > 0).mean(),
            "t_stat": t, "p_value": p, "months": len(monthly), "monthly_t_stat": tm,
            "monthly_p_value": pm}


def role_label(r):
    if r.is_ceo:
        return "CEO"
    if r.is_cfo:
        return "CFO"
    if r.is_officer:
        return "Other officer"
    if r.is_director:
        return "Director only"
    if r.is_ten_pct:
        return "10% owner only"
    return "Other"


def group_tests(df):
    d = df["filing_date"]
    rows = [ttest_row("All purchases", df["abn_ret"], d)]
    roles = df.apply(role_label, axis=1)
    for name in ["CEO", "CFO", "Other officer", "Director only", "10% owner only"]:
        rows.append(ttest_row(f"Role: {name}", df.loc[roles == name, "abn_ret"], d))
    cl = pd.cut(df["cluster_30d"], [-1, 0, 1, np.inf], labels=["alone", "+1 other", "+2 or more"])
    for name in cl.cat.categories:
        rows.append(ttest_row(f"Cluster: {name}", df.loc[cl == name, "abn_ret"], d))
    q = pd.qcut(df["log_dollar_vol"], 5, labels=["Q1 smallest", "Q2", "Q3", "Q4", "Q5 largest"])
    for name in q.cat.categories:
        rows.append(ttest_row(f"Liquidity: {name}", df.loc[q == name, "abn_ret"], d))
    v = pd.qcut(df["log_value"], 5, labels=["Q1 smallest", "Q2", "Q3", "Q4", "Q5 largest"])
    for name in v.cat.categories:
        rows.append(ttest_row(f"Purchase size: {name}", df.loc[v == name, "abn_ret"], d))
    for y, part in df.groupby(df["filing_date"].dt.year):
        rows.append(ttest_row(f"Year: {y}", part["abn_ret"], d))
    return pd.DataFrame(rows)


def car_paths(df):
    with connect() as conn:
        conn.execute("DROP TABLE IF EXISTS usable")
        conn.execute("""CREATE TABLE usable (event_id bigint PRIMARY KEY, is_ceo int, is_cfo int,
                        is_director int, is_officer int, cluster_30d int)""")
        cols = ["event_id", "is_ceo", "is_cfo", "is_director", "is_officer", "cluster_30d"]
        copy_df(conn, df[cols].astype("int64"), "usable")
        conn.execute("ANALYZE usable")
        cur = conn.execute(PATH_SQL)
        out = pd.DataFrame(cur.fetchall(), columns=[d.name for d in cur.description])
        conn.execute("DROP TABLE usable")
    out["car"] = out["car"].astype(float)
    return out


def plot_paths(paths):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    order = ["All purchases", "CEO", "CFO", "Director only", "Cluster (3+ insiders)"]
    for grp in order:
        p = paths[paths["grp"] == grp]
        ax.plot(p["k"], p["car"] * 100, lw=2.2 if grp == "All purchases" else 1.4,
                color="black" if grp == "All purchases" else None, label=grp)
    ax.axvline(0, color="grey", ls="--", lw=1)
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_xlabel("Trading days relative to entry (day 0 = first close after the filing)")
    ax.set_ylabel("Average cumulative abnormal return vs SPY (%)")
    ax.set_title("Stock performance around insider purchases (2010-2025)")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES / "car_path.png", dpi=160)
    plt.close(fig)


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    df = load_events()
    tests = group_tests(df)
    tests.to_csv(REPORTS / "event_study_tests.csv", index=False)
    with pd.option_context("display.float_format", "{:.4f}".format, "display.width", 140):
        print(tests.to_string(index=False))
    paths = car_paths(df)
    paths.to_csv(REPORTS / "car_paths.csv", index=False)
    plot_paths(paths)
    end = paths[(paths["grp"] == "All purchases") & (paths["k"] == 60)]["car"].iloc[0]
    print(f"average CAR at day +60 (all purchases): {end:.4f}")


if __name__ == "__main__":
    main()
