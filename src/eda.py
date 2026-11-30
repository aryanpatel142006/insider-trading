"""Exploratory charts of the cleaned purchase events."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import FIGURES, ROOT
from src.dataset import load_events
from src.event_study import role_label

REPORTS = ROOT / "reports"
sns.set_theme(style="whitegrid", context="notebook")


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIGURES / name, dpi=160)
    plt.close(fig)


def bar_mean(ax, df, by, title, order=None):
    g = df.groupby(by, observed=True)["abn_ret"].agg(["mean", "sem", "size"])
    if order is not None:
        g = g.reindex(order)
    ax.bar(g.index.astype(str), g["mean"] * 100, yerr=1.96 * g["sem"] * 100, capsize=3,
           color="#3b6ea5")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_title(title, fontsize=11)
    ax.set_ylabel("Mean 60-day abnormal return (%)")
    ax.tick_params(axis="x", rotation=25)
    for i, n in enumerate(g["size"]):
        ax.annotate(f"n={n:,}", (i, 0), xytext=(0, -14), textcoords="offset points",
                    ha="center", fontsize=7, color="grey")


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    df = load_events(verbose=False)
    df["role"] = df.apply(role_label, axis=1)
    df["year"] = df["filing_date"].dt.year

    # 1. Events per year by role
    fig, ax = plt.subplots(figsize=(8, 4))
    pd.crosstab(df["year"], df["role"]).plot.bar(stacked=True, ax=ax, width=0.85)
    ax.set_xlabel("")
    ax.set_ylabel("Purchase events")
    ax.set_title("Insider purchase events per year (after cleaning)")
    ax.legend(frameon=False, fontsize=8, ncol=3)
    save(fig, "events_per_year.png")

    # 2. Distribution of 60-day abnormal returns
    fig, ax = plt.subplots(figsize=(7, 4))
    x = df["abn_ret"].clip(-1, 1.5) * 100
    ax.hist(x, bins=120, color="#3b6ea5")
    ax.axvline(0, color="black", lw=1)
    ax.axvline(df["abn_ret"].median() * 100, color="#c0392b", ls="--",
               label=f"median {df['abn_ret'].median() * 100:.1f}%")
    ax.axvline(df["abn_ret"].mean() * 100, color="#27ae60", ls="--",
               label=f"mean {df['abn_ret'].mean() * 100:.1f}%")
    ax.set_xlabel("60-day abnormal return vs SPY (%, clipped at -100% / +150%)")
    ax.set_ylabel("Events")
    ax.set_title("Returns after insider purchases are skewed: most lose to SPY, a few win big")
    ax.legend(frameon=False)
    save(fig, "abn_ret_hist.png")

    # 3. Mean abnormal return by group
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    bar_mean(axes[0, 0], df, "role", "By insider role",
             ["CEO", "CFO", "Other officer", "Director only", "10% owner only", "Other"])
    df["cluster"] = pd.cut(df["cluster_30d"], [-1, 0, 1, 2, np.inf],
                           labels=["alone", "+1", "+2", "+3 or more"])
    bar_mean(axes[0, 1], df, "cluster", "By other insiders buying in the last 30 days")
    df["size_q"] = pd.qcut(df["log_dollar_vol"], 5,
                           labels=["Q1 (least liquid)", "Q2", "Q3", "Q4", "Q5 (most liquid)"])
    bar_mean(axes[1, 0], df, "size_q", "By stock liquidity (proxy for company size)")
    df["value_q"] = pd.qcut(df["log_value"], 5,
                            labels=["Q1 (smallest)", "Q2", "Q3", "Q4", "Q5 (largest)"])
    bar_mean(axes[1, 1], df, "value_q", "By dollar size of the purchase")
    save(fig, "abn_ret_by_group.png")

    # 4. Heatmap: year x liquidity quintile
    pivot = df.pivot_table(index="size_q", columns="year", values="abn_ret", aggfunc="mean",
                           observed=True) * 100
    fig, ax = plt.subplots(figsize=(11, 3.6))
    sns.heatmap(pivot, cmap="RdBu", center=0, annot=True, fmt=".1f", annot_kws={"size": 7},
                cbar_kws={"label": "mean abnormal return (%)"}, ax=ax)
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_title("Mean 60-day abnormal return by year and stock liquidity")
    save(fig, "heatmap_year_size.png")

    # 5. Recent momentum before the purchase vs outcome
    df["mom_q"] = pd.qcut(df["ret_126"], 5, labels=["Q1 (fell most)", "Q2", "Q3", "Q4",
                                                    "Q5 (rose most)"])
    fig, ax = plt.subplots(figsize=(6.5, 4))
    bar_mean(ax, df, "mom_q", "By the stock's 6-month return before the purchase")
    save(fig, "abn_ret_by_momentum.png")

    summary = df.groupby("role")["abn_ret"].describe()
    summary.to_csv(REPORTS / "eda_by_role.csv")
    print(summary)


if __name__ == "__main__":
    main()
