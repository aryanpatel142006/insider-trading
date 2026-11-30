"""Draw the database schema (tables, key columns, foreign keys) to reports/figures/schema.png."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import FIGURES
from src.dataset import FEATURES

# name: (x, y, columns); first column(s) marked PK
TABLES = {
    "companies": (0.5, 6.2, ["PK cik", "name", "ticker", "exchange"]),
    "insiders": (0.5, 2.6, ["PK insider_cik", "name"]),
    "filings": (4.0, 6.2, ["PK accession_number", "FK cik", "filing_date", "document_type",
                           "is_amendment"]),
    "filing_owners": (4.0, 2.6, ["PK,FK accession_number", "PK,FK insider_cik", "is_ceo / is_cfo",
                                 "is_director / is_officer", "is_ten_pct, title"]),
    "transactions": (7.5, 6.2, ["PK trans_id", "FK accession_number", "trans_date, trans_code",
                                "shares, price", "shares_owned_after"]),
    "purchase_events": (7.5, 2.6, ["PK event_id", "FK accession_number", "FK cik, FK insider_cik",
                                   "value, shares, n_trades", "role flags, ticker"]),
    "event_labels": (11.0, 2.6, ["PK,FK event_id", "entry_date, exit_date", "ret, spy_ret",
                                 "abn_ret"]),
    "daily_prices": (11.0, 6.2, ["PK ticker", "PK trade_date", "adj_close, raw_close", "volume"]),
    "trading_days": (14.3, 6.2, ["PK trade_date", "day_idx"]),
    "market_factors": (14.3, 3.9, ["PK trade_date", "mkt_rf, smb, hml, rf"]),
    "event_features\n(materialized view)": (11.0, -0.4, ["event_id", f"{len(FEATURES)} features", "label"]),
}
FKS = [("filings", "companies"), ("filing_owners", "filings"), ("filing_owners", "insiders"),
       ("transactions", "filings"), ("purchase_events", "filings"),
       ("purchase_events", "companies"), ("purchase_events", "insiders"),
       ("event_labels", "purchase_events"), ("event_features\n(materialized view)", "event_labels")]
W, ROW = 2.9, 0.32


def box_geom(name):
    x, y, cols = TABLES[name]
    h = ROW * (len(cols) + 1.3)
    return x, y, W, h


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(15, 8.5))
    for name, (x, y, cols) in TABLES.items():
        _, _, w, h = box_geom(name)
        view = "view" in name
        ax.add_patch(FancyBboxPatch((x, y - h), w, h, boxstyle="round,pad=0.02",
                                    fc="#f3f6fb" if not view else "#fdf6e3",
                                    ec="#3b6ea5" if not view else "#b58900", lw=1.4))
        ax.add_patch(FancyBboxPatch((x, y - ROW * 1.3), w, ROW * 1.3, boxstyle="round,pad=0.02",
                                    fc="#3b6ea5" if not view else "#b58900", ec="none"))
        ax.text(x + w / 2, y - ROW * 0.65, name.split("\n")[0], ha="center", va="center",
                color="white", fontsize=10, fontweight="bold")
        for i, c in enumerate(cols):
            bold = c.startswith("PK")
            ax.text(x + 0.1, y - ROW * (1.8 + i), c, fontsize=8.5, va="center",
                    fontweight="bold" if bold else "normal", family="monospace")
    for src, dst in FKS:
        sx, sy, sw, sh = box_geom(src)
        dx, dy, dw, dh = box_geom(dst)
        start = (sx + sw / 2, sy) if sy < dy - dh else (sx, sy - sh / 2)
        end = (dx + dw / 2, dy - dh) if sy < dy - dh else (dx + dw, dy - dh / 2)
        rad = 0.05
        if abs(sy - dy) < 0.1:
            start, end = (sx, sy - sh / 2), (dx + dw, dy - dh / 2)
            if sx - (dx + dw) > W:  # skips over a table: route underneath it
                start, end, rad = (sx + sw / 2, sy - sh), (dx + dw / 2, dy - dh), -0.25
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=12,
                                     color="#555", lw=1.1, connectionstyle=f"arc3,rad={rad}"))
    ax.text(14.3, 2.3, "price_stats: rolling returns,\nvolatility, 52-week high and\n"
            "dollar volume per ticker/day\n(window functions)", fontsize=8.5, va="top",
            style="italic", color="#444")
    ax.text(0.5, -0.9, "staging.submission, staging.reporting_owner,\nstaging.nonderiv_trans, "
            "staging.company_tickers:\nraw SEC text loaded with COPY, never modified",
            fontsize=8.5, va="top", style="italic", color="#444")
    ax.set_xlim(0.2, 17.5)
    ax.set_ylim(-2.0, 6.5)
    ax.axis("off")
    ax.set_title("Database schema (arrows point from foreign key to referenced table)", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIGURES / "schema.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
