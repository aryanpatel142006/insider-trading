"""Export the small data snapshot the Streamlit app reads, so the demo runs without PostgreSQL.

Writes app/data/events.parquet: one row per modeling event with company and insider names, the
chosen model's score and the realized 60-day returns.
"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import ROOT
from src.dataset import load_events
from src.db import read_sql

OUT = ROOT / "app" / "data"


def role(r):
    if r.is_ceo:
        return "CEO"
    if r.is_cfo:
        return "CFO"
    if r.is_officer:
        return "Officer"
    if r.is_director:
        return "Director"
    if r.is_ten_pct:
        return "10% owner"
    return "Other"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = load_events(verbose=False)
    bundle = joblib.load(ROOT / "reports" / "model.joblib")
    df["score"] = bundle["model"].predict_proba(df[bundle["features"]])[:, 1]
    names = read_sql("SELECT cik, name AS company FROM companies")
    insiders = read_sql("SELECT insider_cik, name AS insider FROM insiders")
    df = df.merge(names, on="cik", how="left").merge(insiders, on="insider_cik", how="left")
    df["role"] = df.apply(role, axis=1)
    df["value_usd"] = np.exp(df["log_value"]).round(0)
    cols = ["filing_date", "ticker", "company", "insider", "role", "value_usd", "cluster_30d",
            "company_buys_365d", "insider_prior_buys", "ret_63", "split", "score", "ret",
            "abn_ret"]
    out = df[cols].copy()
    for c in ["score", "ret", "abn_ret", "ret_63"]:
        out[c] = out[c].astype("float32")
    for c in ["cluster_30d", "company_buys_365d", "insider_prior_buys"]:
        out[c] = out[c].astype("int32")
    out["split"] = out["split"].astype("category")
    out["role"] = out["role"].astype("category")
    out.to_parquet(OUT / "events.parquet", index=False, compression="zstd")
    print(f"wrote {len(out):,} events, {(OUT / 'events.parquet').stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
