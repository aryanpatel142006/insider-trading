"""Return and portfolio math shared by the event study, backtest and tests."""
import numpy as np
import pandas as pd


def entry_date(filing_date, calendar):
    """First trading day strictly after the filing date (calendar: sorted trading dates)."""
    cal = pd.DatetimeIndex(calendar)
    i = cal.searchsorted(pd.Timestamp(filing_date), side="right")
    return cal[i].date() if i < len(cal) else None


def abnormal_return(entry_px, exit_px, mkt_entry, mkt_exit):
    """Stock buy-and-hold return minus the market's over the same window."""
    return (exit_px / entry_px - 1) - (mkt_exit / mkt_entry - 1)


def max_drawdown(equity):
    equity = pd.Series(equity, dtype=float)
    return float((equity / equity.cummax() - 1).min())


def annualized_sharpe(daily_returns, daily_rf=0.0):
    excess = pd.Series(daily_returns, dtype=float) - daily_rf
    sd = excess.std(ddof=1)
    return float(np.sqrt(252) * excess.mean() / sd) if sd > 1e-12 else float("nan")


def cagr(equity, n_days):
    equity = pd.Series(equity, dtype=float)
    return float(equity.iloc[-1] ** (252 / n_days) - 1)


def precision_at_top(y_true, scores, frac=0.10):
    """Share of positives among the top `frac` highest-scored rows."""
    y_true, scores = np.asarray(y_true), np.asarray(scores)
    k = max(1, int(round(len(scores) * frac)))
    top = np.argsort(-scores, kind="stable")[:k]
    return float(y_true[top].mean())
