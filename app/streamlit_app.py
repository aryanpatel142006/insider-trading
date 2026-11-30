"""Insider Purchase Explorer:  streamlit run app/streamlit_app.py

Reads only the snapshot in app/data/ and the result tables in reports/, so it runs without the
PostgreSQL database (src/export_snapshot.py writes the snapshot).
"""
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "app" / "data"
REPORTS = ROOT / "reports"
REPO = "https://github.com/aryanpatel142006/insider-trading"

st.set_page_config(page_title="Insider Purchase Explorer", page_icon="📈", layout="wide")


@st.cache_data
def events():
    df = pd.read_parquet(DATA / "events.parquet")
    df["year"] = df["filing_date"].dt.year
    return df


@st.cache_data
def table(name):
    return pd.read_csv(REPORTS / f"{name}.csv")


df = events()
tests = table("event_study_tests").set_index("group")
ff = table("ff_benchmark")
models = table("model_results")
bt = table("backtest").set_index("strategy")
all_spy = tests.loc["All purchases"]
all_ff = ff[(ff["benchmark"] == "Fama-French 3-factor") & (ff["group"] == "All purchases")].iloc[0]
lgb = models[(models["model"] == "LightGBM") & (models["split"] == "test")].iloc[0]
top10 = df.loc[df["split"].isin(["val", "test"]), "score"].quantile(0.9)

st.title("Do insider stock purchases predict returns?")
st.caption(f"{len(df):,} open-market purchases by company insiders, 2010–2025, from SEC Form 4 filings, "
           "with what each stock did over the next 60 trading days. Historical research, not investment advice. "
           f"[Code and full report]({REPO})")

m1, m2, m3, m4 = st.columns(4)
m1.metric("Avg 60-day return vs S&P 500", f"{all_spy['mean_abn_ret']:+.2%}",
          f"not significant (p = {all_spy['monthly_p_value']:.2f})", delta_color="off", delta_arrow="off")
m2.metric("Purchases that beat the S&P 500", f"{all_spy['share_beat_market']:.1%}")
m3.metric("Avg 60-day return vs similar stocks", f"{all_ff['mean_abn_ret']:+.2%}",
          f"significant (t = {all_ff['monthly_t_stat']:.1f})", delta_color="off", delta_arrow="off")
m4.metric("Model ROC-AUC on 2022–2025", f"{lgb['roc_auc']:.3f}", "0.500 = coin flip", delta_color="off", delta_arrow="off")

explore, lookup, study, model_tab, about = st.tabs(
    ["Explore purchases", "Company lookup", "What happens after a purchase", "Model and backtest", "About"])

# ---------------------------------------------------------------- explore
with explore:
    c1, c2, c3, c4 = st.columns([2, 2, 2, 1.4])
    years = c1.slider("Filing year", 2010, 2025, (2022, 2025))
    roles = c2.multiselect("Insider role", list(df["role"].cat.categories), placeholder="All roles")
    min_value = c3.select_slider("Minimum purchase size", options=[0, 10_000, 50_000, 100_000, 250_000,
                                 500_000, 1_000_000, 5_000_000], value=100_000,
                                 format_func=lambda v: f"${v:,.0f}")
    top_only = c4.toggle("Model's top 10% only")
    view = df[df["year"].between(*years) & (df["value_usd"] >= min_value)]
    if roles:
        view = view[view["role"].isin(roles)]
    if top_only:
        view = view[view["score"] >= top10]

    s1, s2, s3 = st.columns(3)
    s1.metric("Purchases shown", f"{len(view):,}")
    if len(view):
        s2.metric("Beat the S&P 500 over 60 days", f"{(view['abn_ret'] > 0).mean():.1%}")
        s3.metric("Average 60-day return vs S&P 500", f"{view['abn_ret'].mean():+.2%}")
    st.dataframe(
        view.sort_values("filing_date", ascending=False).head(500)[
            ["filing_date", "ticker", "company", "insider", "role", "value_usd", "cluster_30d", "score", "abn_ret"]],
        hide_index=True, width="stretch", height=430,
        column_config={
            "filing_date": st.column_config.DateColumn("Filed"),
            "ticker": "Ticker", "company": "Company", "insider": "Insider", "role": "Role",
            "value_usd": st.column_config.NumberColumn("Value", format="$%,.0f"),
            "cluster_30d": st.column_config.NumberColumn("Other insiders buying (30d)"),
            "score": st.column_config.ProgressColumn("Model score", min_value=0, max_value=1, format="%.2f"),
            "abn_ret": st.column_config.NumberColumn("Next 60 days vs S&P 500", format="percent"),
        })
    st.caption("Newest 500 matching purchases. Scores for filings before 2020 are in-sample (the model was trained on them); "
               "2020 onward is out-of-sample.")

# ---------------------------------------------------------------- lookup
with lookup:
    tickers = sorted(df["ticker"].dropna().unique())
    ticker = st.selectbox("Ticker", tickers, index=tickers.index("JPM") if "JPM" in tickers else 0)
    hist = df[df["ticker"] == ticker].sort_values("filing_date")
    a, b, c = st.columns(3)
    a.metric("Insider purchases", f"{len(hist):,}")
    a.caption(hist["company"].iloc[0] if len(hist) else "")
    b.metric("Beat the S&P 500 over 60 days", f"{(hist['abn_ret'] > 0).mean():.0%}")
    c.metric("Average 60-day return vs S&P 500", f"{hist['abn_ret'].mean():+.1%}")
    chart = alt.Chart(hist).mark_circle(opacity=0.75).encode(
        x=alt.X("filing_date:T", title="Filing date"),
        y=alt.Y("abn_ret:Q", title="Next 60 days vs S&P 500", axis=alt.Axis(format="%")),
        size=alt.Size("value_usd:Q", title="Purchase value", scale=alt.Scale(range=[30, 600]), legend=None),
        color=alt.Color("role:N", title="Role"),
        tooltip=[alt.Tooltip("filing_date:T", title="Filed"), "insider:N", "role:N",
                 alt.Tooltip("value_usd:Q", title="Value", format="$,.0f"),
                 alt.Tooltip("abn_ret:Q", title="vs S&P 500", format="+.1%")])
    zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color="grey").encode(y="y:Q")
    st.altair_chart(chart + zero, width="stretch")
    st.dataframe(hist.sort_values("filing_date", ascending=False)[
        ["filing_date", "insider", "role", "value_usd", "score", "abn_ret"]],
        hide_index=True, width="stretch",
        column_config={"filing_date": st.column_config.DateColumn("Filed"), "insider": "Insider", "role": "Role",
                       "value_usd": st.column_config.NumberColumn("Value", format="$%,.0f"),
                       "score": st.column_config.ProgressColumn("Model score", min_value=0, max_value=1, format="%.2f"),
                       "abn_ret": st.column_config.NumberColumn("Next 60 days vs S&P 500", format="percent")})

# ---------------------------------------------------------------- event study
with study:
    st.subheader("Average return relative to the S&P 500 around the purchase")
    paths = table("car_paths")
    groups = st.multiselect("Groups", sorted(paths["grp"].unique()), default=["All purchases", "CEO", "CFO"])
    line = alt.Chart(paths[paths["grp"].isin(groups)]).mark_line().encode(
        x=alt.X("k:Q", title="Trading days from the first tradable close after the filing"),
        y=alt.Y("car:Q", title="Cumulative return vs S&P 500", axis=alt.Axis(format="%")),
        color=alt.Color("grp:N", title=None),
        tooltip=[alt.Tooltip("k:Q", title="Day"), alt.Tooltip("grp:N", title="Group"),
                 alt.Tooltip("car:Q", title="vs S&P 500", format="+.2%")])
    rule = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(strokeDash=[4, 4], color="grey").encode(x="x:Q")
    st.altair_chart(line + rule, width="stretch")
    st.markdown("Stocks fall about 4% in the month before insiders buy and jump before an outside investor "
                "can act. After that there is a small first-week gain that fades by day 20.")

    st.subheader("Does the benchmark change the answer?")
    pick = ff.copy()
    pick["benchmark"] = pick["benchmark"].replace({"SPY": "S&P 500 (SPY)", "Fama-French 3-factor": "Similar stocks (Fama-French)"})
    bars = alt.Chart(pick).mark_bar().encode(
        x=alt.X("mean_abn_ret:Q", title="Average 60-day abnormal return", axis=alt.Axis(format="%")),
        y=alt.Y("group:N", title=None, sort=list(pick["group"].unique())),
        yOffset="benchmark:N", color=alt.Color("benchmark:N", title=None),
        tooltip=["group:N", "benchmark:N", alt.Tooltip("mean_abn_ret:Q", title="Mean", format="+.2%"),
                 alt.Tooltip("monthly_t_stat:Q", title="Monthly t", format=".2f"), alt.Tooltip("n:Q", format=",")])
    st.altair_chart(bars, width="stretch")
    st.markdown("Insider-bought stocks are smaller and more value-tilted than the S&P 500. Against stocks with the "
                "same exposures they earn about **+1.2%** over 60 days (significant), but buying them still lagged "
                "the S&P 500 over 2010–2025.")

    st.subheader("Average 60-day return vs the S&P 500 by year")
    yearly = tests[tests.index.str.startswith("Year: ")].reset_index()
    yearly["year"] = yearly["group"].str[6:]
    st.altair_chart(alt.Chart(yearly).mark_bar().encode(
        x=alt.X("year:O", title=None), y=alt.Y("mean_abn_ret:Q", title="Mean", axis=alt.Axis(format="%")),
        color=alt.condition("datum.mean_abn_ret > 0", alt.value("#2e7d32"), alt.value("#c62828")),
        tooltip=["year:O", alt.Tooltip("mean_abn_ret:Q", format="+.2%"), alt.Tooltip("n:Q", format=",")]),
        width="stretch")

# ---------------------------------------------------------------- model and backtest
with model_tab:
    st.subheader("Can a model pick the winners? (test years 2022–2025)")
    show = models[(models["split"] == "test") & models["model"].isin(["Logistic regression", "Random forest", "LightGBM"])]
    st.dataframe(show[["model", "roc_auc", "pr_auc", "precision_top10", "base_rate"]], hide_index=True, width="stretch",
                 column_config={"model": "Model", "roc_auc": st.column_config.NumberColumn("ROC-AUC", format="%.3f"),
                                "pr_auc": st.column_config.NumberColumn("PR-AUC", format="%.3f"),
                                "precision_top10": st.column_config.NumberColumn("Top 10% that beat the S&P 500", format="percent"),
                                "base_rate": st.column_config.NumberColumn("All purchases that beat it", format="percent")})
    st.caption("LightGBM was chosen on the 2020–2021 validation years before looking at the test years.")

    st.subheader("Backtest: buy the model's top 10%, hold 60 days, 0.1% cost each way")
    eq = table("backtest_equity").melt("trade_date", var_name="Strategy", value_name="Growth of $1")
    st.altair_chart(alt.Chart(eq).mark_line().encode(
        x=alt.X("trade_date:T", title=None), y=alt.Y("Growth of $1:Q", scale=alt.Scale(zero=False)),
        color="Strategy:N", tooltip=["trade_date:T", "Strategy:N", alt.Tooltip("Growth of $1:Q", format=".2f")]),
        width="stretch")
    b1, b2, b3 = st.columns(3)
    for col, name in zip((b1, b2, b3), ["Model top 10%", "All insider purchases", "SPY buy and hold"]):
        r = bt.loc[name]
        col.metric(name, f"{r['total_return']:+.1%}", f"Sharpe {r['sharpe']:.2f} · max drawdown {r['max_drawdown']:.0%}",
                   delta_color="off", delta_arrow="off")
    st.markdown(f"The model's top picks beat the S&P 500, but their Fama-French alpha "
                f"({bt.loc['Model top 10%', 'ff3_alpha_annual']:.1%} a year) is **not statistically significant** "
                f"(t = {bt.loc['Model top 10%', 'ff3_alpha_t']:.1f}), and most of the gap comes from two short stretches.")

    st.subheader("What the model looks at")
    imp = table("feature_importance").rename(columns={"Unnamed: 0": "feature"}).sort_values("importance").tail(12)
    st.altair_chart(alt.Chart(imp).mark_bar(color="#3b6ea5").encode(
        x=alt.X("importance:Q", title="Mean |SHAP value|"), y=alt.Y("feature:N", sort="-x", title=None)),
        width="stretch")

# ---------------------------------------------------------------- about
with about:
    st.markdown(f"""
**Data.** Every Form 4 filed with the SEC from 2010 through 2025 (5 million raw transactions), daily prices for
5,157 tickers from Yahoo Finance, and Fama-French factors. A PostgreSQL pipeline cleans and links them into
253,055 open-market purchases; 121,768 pass the filters used here.

**Timing.** A purchase is entered at the close of the first trading day *after* the filing, the first moment an
outside investor could act, and held for 60 trading days.

**Methods.** Event study with t-tests on calendar-month averages (purchases overlap in time), a Fama-French
three-factor benchmark, logistic regression, random forest and LightGBM trained on 2010–2019, chosen on
2020–2021 and tested once on 2022–2025.

**Limitations.** Free price data is missing for many delisted companies, so returns are probably biased upward;
company size is proxied by trading volume; the model's edge is weak and unstable.

[Source code, SQL and full report on GitHub]({REPO})
""")
