"""Insider purchase explorer:  streamlit run app/streamlit_app.py"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.dataset import FEATURES, load_events
from src.db import read_sql

REPORTS = ROOT / "reports"
FIG = REPORTS / "figures"

st.set_page_config(page_title="Insider Purchase Explorer", layout="wide")


@st.cache_data
def events():
    df = load_events(verbose=False)
    names = read_sql("SELECT cik, name AS company FROM companies")
    insiders = read_sql("SELECT insider_cik, name AS insider FROM insiders")
    df = df.merge(names, on="cik", how="left").merge(insiders, on="insider_cik", how="left")
    bundle = joblib.load(REPORTS / "model.joblib")
    df["score"] = bundle["model"].predict_proba(df[bundle["features"]])[:, 1]
    df["role"] = df.apply(lambda r: "CEO" if r.is_ceo else "CFO" if r.is_cfo else
                          "Officer" if r.is_officer else "Director" if r.is_director else
                          "10% owner" if r.is_ten_pct else "Other", axis=1)
    df["value_usd"] = np.exp(df["log_value"])
    return df, bundle["name"]


df, model_name = events()
st.title("Insider Purchase Explorer")
st.caption(f"{len(df):,} open-market insider purchases, 2010-2025, from SEC Form 4 filings. "
           f"Scores come from the {model_name} model trained on 2010-2019. "
           "Historical research only, not investment advice.")

tab1, tab2, tab3, tab4 = st.tabs(["Latest purchases", "Company lookup", "Event study",
                                  "Model and backtest"])

with tab1:
    c1, c2, c3 = st.columns(3)
    roles = c1.multiselect("Insider role", sorted(df["role"].unique()), default=None)
    min_value = c2.number_input("Minimum purchase size ($)", value=100_000, step=50_000)
    top_only = c3.checkbox("Only the model's top 10%", value=False)
    view = df[df["value_usd"] >= min_value]
    if roles:
        view = view[view["role"].isin(roles)]
    if top_only:
        view = view[view["score"] >= df["score"].quantile(0.9)]
    view = view.sort_values("filing_date", ascending=False).head(300)
    st.dataframe(view[["filing_date", "ticker", "company", "insider", "role", "value_usd",
                       "cluster_30d", "score", "abn_ret"]].rename(columns={
        "filing_date": "Filed", "ticker": "Ticker", "company": "Company", "insider": "Insider",
        "role": "Role", "value_usd": "Value ($)", "cluster_30d": "Other insiders (30d)",
        "score": "Model score", "abn_ret": "Actual 60d vs SPY"}),
        width="stretch", hide_index=True,
        column_config={"Value ($)": st.column_config.NumberColumn(format="$%,.0f"),
                       "Model score": st.column_config.ProgressColumn(min_value=0, max_value=1),
                       "Actual 60d vs SPY": st.column_config.NumberColumn(format="percent")})

with tab2:
    ticker = st.text_input("Ticker", value="AAPL").upper().strip()
    hist = df[df["ticker"] == ticker].sort_values("filing_date", ascending=False)
    if hist.empty:
        st.info("No usable insider purchases for that ticker.")
    else:
        a, b, c = st.columns(3)
        a.metric("Purchases", f"{len(hist):,}")
        b.metric("Beat SPY over 60 days", f"{(hist['abn_ret'] > 0).mean():.0%}")
        c.metric("Average 60-day return vs SPY", f"{hist['abn_ret'].mean():+.1%}")
        st.dataframe(hist[["filing_date", "insider", "role", "value_usd", "score", "abn_ret"]],
                     width="stretch", hide_index=True)

with tab3:
    st.image(str(FIG / "car_path.png"))
    st.dataframe(pd.read_csv(REPORTS / "event_study_tests.csv"), width="stretch",
                 hide_index=True)
    st.image(str(FIG / "abn_ret_by_group.png"))

with tab4:
    st.subheader("Test-period results (2022-2025)")
    st.dataframe(pd.read_csv(REPORTS / "model_results.csv"), width="stretch",
                 hide_index=True)
    st.image(str(FIG / "backtest_equity.png"))
    st.dataframe(pd.read_csv(REPORTS / "backtest.csv"), width="stretch", hide_index=True)
    st.image(str(FIG / "feature_importance.png"))
