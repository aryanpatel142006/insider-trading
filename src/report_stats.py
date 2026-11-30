"""Collect every number the written reports quote into reports/stats.json (no hand-typed numbers)."""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import ROOT
from src.dataset import load_events
from src.db import connect

REPORTS = ROOT / "reports"

COUNTS = {
    "staging_submissions": "SELECT count(*) FROM staging.submission",
    "staging_owners": "SELECT count(*) FROM staging.reporting_owner",
    "staging_transactions": "SELECT count(*) FROM staging.nonderiv_trans",
    "companies": "SELECT count(*) FROM companies",
    "insiders": "SELECT count(*) FROM insiders",
    "filings": "SELECT count(*) FROM filings",
    "amendments": "SELECT count(*) FROM filings WHERE is_amendment",
    "filing_owners": "SELECT count(*) FROM filing_owners",
    "transactions": "SELECT count(*) FROM transactions",
    "purchase_transactions": "SELECT count(*) FROM transactions WHERE trans_code = 'P'",
    "purchase_events": "SELECT count(*) FROM purchase_events",
    "event_tickers": "SELECT count(DISTINCT ticker) FROM purchase_events",
    "price_tickers": "SELECT count(DISTINCT ticker) FROM daily_prices",
    "price_rows": "SELECT count(*) FROM daily_prices",
    "trading_days": "SELECT count(*) FROM trading_days",
    "market_factors": "SELECT count(*) FROM market_factors",
    "public_tables": "SELECT count(*) FROM pg_tables WHERE schemaname = 'public'",
    "staging_tables": "SELECT count(*) FROM pg_tables WHERE schemaname = 'staging'",
    "events_with_prices": "SELECT count(*) FROM event_labels",
    "events_with_outcome": "SELECT count(*) FROM event_labels WHERE abn_ret IS NOT NULL",
    "feature_rows": "SELECT count(*) FROM event_features",
}


def main():
    out = {}
    with connect() as conn:
        for k, q in COUNTS.items():
            out[k] = conn.execute(q).fetchone()[0]
        out["checks"] = conn.execute((ROOT / "sql" / "checks.sql").read_text()).fetchall()
        sizes = conn.execute("""
            SELECT relname, pg_size_pretty(pg_total_relation_size(c.oid))
            FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace
            WHERE n.nspname IN ('public', 'staging') AND c.relkind IN ('r', 'm')
            ORDER BY pg_total_relation_size(c.oid) DESC""").fetchall()
        out["table_sizes"] = sizes
        out["db_size"] = conn.execute(
            "SELECT pg_size_pretty(pg_database_size(current_database()))").fetchone()[0]
    df = load_events(verbose=False)
    out["filter_steps"] = df.attrs["filter_steps"]
    out["splits"] = df["split"].value_counts().to_dict()
    out["date_range"] = [str(df["filing_date"].min().date()), str(df["filing_date"].max().date())]
    for name in ["event_study_tests", "model_results", "ablation", "backtest", "robustness",
                 "ff_benchmark", "calibration", "feature_sets", "car_paths"]:
        path = REPORTS / f"{name}.csv"
        if path.exists():
            d = pd.read_csv(path).astype(object)
            out[name] = d.where(d.notna(), None).to_dict(orient="records")  # NaN is not valid JSON
    path = REPORTS / "ff_loadings.csv"
    if path.exists():
        out["ff_loadings"] = pd.read_csv(path, index_col=0)["value"].to_dict()
    path = REPORTS / "train_summary.json"
    if path.exists():
        out["train_summary"] = json.loads(path.read_text())
    imp = REPORTS / "feature_importance.csv"
    if imp.exists():
        out["feature_importance"] = (pd.read_csv(imp, index_col=0)["importance"]
                                     .sort_values(ascending=False).head(10).to_dict())
    (REPORTS / "stats.json").write_text(json.dumps(out, indent=2, default=str))
    print(json.dumps({k: v for k, v in out.items() if not isinstance(v, (list, dict))}, indent=1))


if __name__ == "__main__":
    main()
