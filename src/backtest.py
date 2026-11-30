"""Backtest on the test period (2022-2025): would following the model have made money?

Each selected purchase becomes a position bought at the entry close (first trading day after the
filing) and sold 60 trading days later. Every day the portfolio holds all open positions in equal
weight; with no open positions it earns the risk-free rate. A 0.1% cost is charged when a
position is opened and again when it is closed.

Strategies: the model's top 10% of scores (threshold = 90th percentile of validation scores),
every insider purchase, and buying and holding SPY.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import FIGURES, ROOT
from src.dataset import load_events
from src.db import connect, copy_df, read_sql
from src.metrics import annualized_sharpe, cagr, max_drawdown

REPORTS = ROOT / "reports"
COST = 0.001

DAILY_SQL = """
SELECT b.event_id, p.trade_date,
       p.adj_close / lag(p.adj_close) OVER (PARTITION BY b.event_id ORDER BY p.trade_date) - 1 AS r
FROM bt_events b
JOIN daily_prices p ON p.ticker = b.ticker
                   AND p.trade_date BETWEEN b.entry_date AND b.exit_date
"""


def position_returns(events):
    with connect() as conn:
        conn.execute("DROP TABLE IF EXISTS bt_events")
        conn.execute("CREATE TEMP TABLE bt_events (event_id bigint PRIMARY KEY, ticker text, "
                     "entry_date date, exit_date date)")
        copy_df(conn, events[["event_id", "ticker", "entry_date", "exit_date"]].assign(
            entry_date=lambda d: d["entry_date"].dt.date, exit_date=lambda d: d["exit_date"].dt.date),
            "bt_events")
        cur = conn.execute(DAILY_SQL)
        r = pd.DataFrame(cur.fetchall(), columns=["event_id", "trade_date", "r"])
    r = r.dropna()
    r["trade_date"] = pd.to_datetime(r["trade_date"])
    r["r"] = r["r"].astype(float)
    # Trading costs: charged on the first and last holding day of each position.
    first = r.groupby("event_id")["trade_date"].transform("min") == r["trade_date"]
    last = r.groupby("event_id")["trade_date"].transform("max") == r["trade_date"]
    r.loc[first, "r"] -= COST
    r.loc[last, "r"] -= COST
    return r


def portfolio(returns, calendar, rf):
    daily = returns.groupby("trade_date")["r"].agg(["mean", "size"])
    daily = daily.reindex(calendar)
    out = daily["mean"].fillna(rf.reindex(calendar).fillna(0.0))
    return out, daily["size"].fillna(0)


def stats_row(name, r, rf, factors, n_positions=None):
    equity = (1 + r).cumprod()
    excess = r - rf.reindex(r.index).fillna(0.0)
    X = sm.add_constant(factors.reindex(r.index)[["mkt_rf", "smb", "hml"]].fillna(0.0))
    fit = sm.OLS(excess, X).fit(cov_type="HAC", cov_kwds={"maxlags": 60})
    return {"strategy": name, "total_return": equity.iloc[-1] - 1, "cagr": cagr(equity, len(r)),
            "ann_volatility": r.std() * np.sqrt(252),
            "sharpe": annualized_sharpe(r, rf.reindex(r.index).fillna(0.0)),
            "max_drawdown": max_drawdown(equity),
            "ff3_alpha_annual": fit.params["const"] * 252, "ff3_alpha_t": fit.tvalues["const"],
            "market_beta": fit.params["mkt_rf"],
            "avg_open_positions": float(n_positions.mean()) if n_positions is not None else np.nan}


def main():
    df = load_events(verbose=False)
    test = df[df["split"] == "test"]
    preds = read_sql("SELECT event_id, score FROM model_predictions WHERE split = 'test'")
    test = test.merge(preds, on="event_id")
    summary = json.loads((REPORTS / "train_summary.json").read_text())
    thr = summary["top10_threshold"]
    picks = test[test["score"] >= thr]
    print(f"test events: {len(test):,}; model picks (score >= {thr:.3f}): {len(picks):,}")

    calendar = pd.to_datetime(read_sql(
        "SELECT trade_date FROM trading_days WHERE trade_date BETWEEN %s AND %s ORDER BY 1",
        (test["entry_date"].min().date(), test["exit_date"].max().date()))["trade_date"])
    factors = read_sql("SELECT * FROM market_factors")
    factors["trade_date"] = pd.to_datetime(factors["trade_date"])
    factors = factors.set_index("trade_date").astype(float)
    rf = factors["rf"]

    r_all = position_returns(test)
    r_picks = r_all[r_all["event_id"].isin(picks["event_id"])]
    spy = read_sql("SELECT trade_date, adj_close FROM daily_prices WHERE ticker = 'SPY' "
                   "ORDER BY trade_date")
    spy["trade_date"] = pd.to_datetime(spy["trade_date"])
    spy_r = spy.set_index("trade_date")["adj_close"].astype(float).pct_change().reindex(calendar)

    p_model, n_model = portfolio(r_picks, calendar, rf)
    p_all, n_all = portfolio(r_all, calendar, rf)
    rows = [stats_row("Model top 10%", p_model, rf, factors, n_model),
            stats_row("All insider purchases", p_all, rf, factors, n_all),
            stats_row("SPY buy and hold", spy_r.fillna(0.0), rf, factors)]
    res = pd.DataFrame(rows)
    res.to_csv(REPORTS / "backtest.csv", index=False)
    with pd.option_context("display.float_format", "{:.4f}".format, "display.width", 160):
        print(res.to_string(index=False))

    curves = pd.DataFrame({name: (1 + r).cumprod() for name, r in [
        ("Model top 10%", p_model), ("All insider purchases", p_all),
        ("SPY buy and hold", spy_r.fillna(0.0))]}, index=calendar)
    curves.rename_axis("trade_date").to_csv(REPORTS / "backtest_equity.csv")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, r in [("Model top 10%", p_model), ("All insider purchases", p_all),
                    ("SPY buy and hold", spy_r.fillna(0.0))]:
        ax.plot(calendar, (1 + r).cumprod(), label=name)
    ax.axhline(1, color="grey", lw=0.8)
    ax.set_ylabel("Growth of $1 (after 0.1% trading costs)")
    ax.set_title("Backtest on the test period")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES / "backtest_equity.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
