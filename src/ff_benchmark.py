"""Fama-French benchmark: abnormal returns relative to each stock's own expected return.

The main event study subtracts SPY's return, which assumes every stock moves one-for-one with the
market. Insider purchases cluster in small, cheap stocks, so this script instead estimates each
stock's Fama-French three-factor loadings (market, size, value) from its daily returns over trading
days -260 to -21 before entry, and uses them to predict the stock's return over the 60-day holding
window. FF-adjusted abnormal return = actual 60-day return - predicted return.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import ROOT
from src.dataset import load_events
from src.db import read_sql
from src.event_study import ttest_row

REPORTS = ROOT / "reports"
EST_START, EST_END = -260, -21   # estimation window, in trading days relative to entry
MIN_OBS = 120                    # need at least this many daily returns in the window
HORIZON = 60
BATCH = 300                      # tickers per price query


def factor_matrix():
    td = read_sql("SELECT trade_date, day_idx FROM trading_days ORDER BY day_idx")
    ff = read_sql("SELECT trade_date, mkt_rf, smb, hml, rf FROM market_factors")
    m = td.merge(ff, on="trade_date", how="left").set_index("day_idx").sort_index()
    m[["mkt_rf", "smb", "hml", "rf"]] = m[["mkt_rf", "smb", "hml", "rf"]].astype(float)
    return td, m


def ticker_returns(prices, td_index):
    """Daily returns of one ticker on the trading-day index (NaN where a price is missing)."""
    s = prices.set_index("day_idx")["adj_close"].astype(float).reindex(td_index)
    return (s / s.shift(1) - 1).to_numpy()


def expected_returns(events, r, F):
    """Predicted 60-day return for each event of one ticker from its FF3 loadings."""
    out = np.full(len(events), np.nan)
    betas = np.full((len(events), 3), np.nan)
    n = len(r)
    for i, e in enumerate(events["entry_idx"].to_numpy()):
        lo, hi = e + EST_START, e + EST_END
        if lo < 1 or e + HORIZON >= n:
            continue
        y = r[lo:hi + 1] - F["rf"][lo:hi + 1]
        X = np.column_stack([np.ones(hi - lo + 1), F["mkt_rf"][lo:hi + 1],
                             F["smb"][lo:hi + 1], F["hml"][lo:hi + 1]])
        ok = ~np.isnan(y) & ~np.isnan(X).any(1)
        if ok.sum() < MIN_OBS:
            continue
        b = np.linalg.lstsq(X[ok], y[ok], rcond=None)[0]
        h = slice(e + 1, e + HORIZON + 1)
        daily = F["rf"][h] + b[1] * F["mkt_rf"][h] + b[2] * F["smb"][h] + b[3] * F["hml"][h]
        if np.isnan(daily).any():
            continue
        out[i] = np.prod(1 + daily) - 1      # alpha is left out on purpose
        betas[i] = b[1:]
    return out, betas


def main():
    df = load_events(verbose=False)   # includes the stock's own 60-day return (ret)
    td, F = factor_matrix()
    idx = dict(zip(pd.to_datetime(td["trade_date"]), td["day_idx"]))
    df["entry_idx"] = df["entry_date"].map(idx)
    Fd = {c: F[c].to_numpy() for c in ["mkt_rf", "smb", "hml", "rf"]}

    exp = pd.Series(np.nan, index=df.index)
    betas = pd.DataFrame(np.nan, index=df.index, columns=["beta_mkt", "beta_smb", "beta_hml"])
    tickers = sorted(df["ticker"].unique())
    for k in range(0, len(tickers), BATCH):
        batch = tickers[k:k + BATCH]
        px = read_sql("""SELECT p.ticker, t.day_idx, p.adj_close FROM daily_prices p
                         JOIN trading_days t USING (trade_date) WHERE p.ticker = ANY(%s)""",
                      (batch,))
        for tk, prices in px.groupby("ticker"):
            ev = df[df["ticker"] == tk]
            e, b = expected_returns(ev, ticker_returns(prices, F.index), Fd)
            exp.loc[ev.index] = e
            betas.loc[ev.index] = b
        print(f"  {min(k + BATCH, len(tickers))}/{len(tickers)} tickers", flush=True)

    df["ff_expected"] = exp
    df = df.join(betas)
    df["ff_abn_ret"] = df["ret"] - df["ff_expected"]
    ok = df["ff_abn_ret"].notna()
    print(f"events with FF3 estimates: {ok.sum():,} of {len(df):,}")

    d = df[ok]
    dates = d["filing_date"]
    rows = []
    subsets = {
        "All purchases": pd.Series(True, index=d.index),
        "CEO purchases": d["is_ceo"] == 1,
        "Cluster buys (2+ other insiders)": d["cluster_30d"] >= 2,
        "Non-routine insiders": d["insider_routine"] == 0,
        "Most liquid 20% of stocks": d["log_dollar_vol"] >= d["log_dollar_vol"].quantile(0.8),
        "Least liquid 20% of stocks": d["log_dollar_vol"] <= d["log_dollar_vol"].quantile(0.2),
    }
    for name, mask in subsets.items():
        part = d[mask]
        for bench, col in [("SPY", "abn_ret"), ("Fama-French 3-factor", "ff_abn_ret")]:
            rows.append({"benchmark": bench, **ttest_row(name, part[col], dates)})
    out = pd.DataFrame(rows)
    out.to_csv(REPORTS / "ff_benchmark.csv", index=False)
    loadings = d[["beta_mkt", "beta_smb", "beta_hml"]].median().to_dict()
    pd.Series({"events": int(ok.sum()), **{f"median_{k}": v for k, v in loadings.items()}}) \
        .to_csv(REPORTS / "ff_loadings.csv", header=["value"])
    with pd.option_context("display.float_format", "{:.4f}".format, "display.width", 160):
        print(out[["benchmark", "group", "n", "mean_abn_ret", "median_abn_ret",
                   "share_beat_market", "monthly_t_stat", "monthly_p_value"]].to_string(index=False))
        print("median loadings:", loadings)


if __name__ == "__main__":
    main()
