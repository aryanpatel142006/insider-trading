"""Load the event_features view, apply the universe filters and assign time-based splits."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.db import read_sql

FEATURE_GROUPS = {
    "role": ["is_ceo", "is_cfo", "is_director", "is_officer", "is_ten_pct", "n_owners"],
    "size": ["log_value", "n_trades", "pct_holdings_increase", "filing_lag_days", "trade_span_days"],
    "cluster": ["cluster_30d", "company_buys_365d"],
    "track_record": ["insider_prior_buys", "insider_buys_30d", "insider_routine",
                     "insider_hit_rate", "insider_avg_abn"],
    "stock": ["ret_21", "ret_63", "ret_126", "vol_63", "dist_52w_high", "log_dollar_vol",
              "log_price"],
    "market": ["spy_ret_21", "spy_ret_63"],
}
FEATURES = [f for group in FEATURE_GROUPS.values() for f in group]

TRAIN_END = pd.Timestamp("2019-12-31")
VAL_START, VAL_END = pd.Timestamp("2020-01-01"), pd.Timestamp("2021-12-31")
TEST_START, TEST_END = pd.Timestamp("2022-01-01"), pd.Timestamp("2025-12-31")

MIN_PRICE = 2.0             # skip penny stocks
PRICE_RATIO = (0.5, 2.0)    # reported purchase price must be near the market price that day


def load_events(verbose=True):
    df = read_sql("SELECT * FROM event_features")
    for c in ["filing_date", "entry_date", "exit_date"]:
        df[c] = pd.to_datetime(df[c])
    num = [c for c in df.columns if c not in
           ("accession_number", "ticker", "filing_date", "entry_date", "exit_date")]
    df[num] = df[num].apply(pd.to_numeric, errors="coerce")

    steps = [("events with prices and a 60-day outcome", len(df))]
    df = df[df["entry_raw"] >= MIN_PRICE]
    steps.append((f"entry price >= ${MIN_PRICE:.0f}", len(df)))
    ok = df["price_ratio"].between(*PRICE_RATIO)
    df = df[ok]
    steps.append(("reported price within 0.5x-2x of market close", len(df)))
    df = df[df["n_days_252"] >= 126]
    steps.append(("at least 6 months of price history", len(df)))
    df = df.replace([np.inf, -np.inf], np.nan).sort_values("filing_date").reset_index(drop=True)
    if verbose:
        for name, n in steps:
            print(f"  {name:<50} {n:>8,}")
    df.attrs["filter_steps"] = steps
    return assign_splits(df)


def assign_splits(df):
    """Train 2010-2019, validation 2020-2021, test 2022-2025, by filing date.

    Each label spans 60 trading days, so training events whose exit falls on or after the first
    validation entry are dropped (and the same between validation and test). This leaves a gap
    so no label overlaps the next period.
    """
    split = pd.Series(pd.NA, index=df.index, dtype="object")
    split[df["filing_date"] <= TRAIN_END] = "train"
    split[df["filing_date"].between(VAL_START, VAL_END)] = "val"
    split[df["filing_date"].between(TEST_START, TEST_END)] = "test"
    df = df.assign(split=split)

    first_val_entry = df.loc[df["split"] == "val", "entry_date"].min()
    first_test_entry = df.loc[df["split"] == "test", "entry_date"].min()
    purge = ((df["split"] == "train") & (df["exit_date"] >= first_val_entry)) | \
            ((df["split"] == "val") & (df["exit_date"] >= first_test_entry))
    df.loc[purge, "split"] = "purged"
    return df
