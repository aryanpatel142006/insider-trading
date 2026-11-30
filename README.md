<div align="center">

![What happens to a stock around an insider buy](docs/images/price-path.svg)

# Do insider stock purchases predict returns?

**When a CEO buys their own company's stock, should you follow? I tested every insider purchase filed with the SEC
from 2010 to 2025 to find out.**

A PostgreSQL pipeline turns 5 million raw Form 4 transactions into 253,055 clean insider purchases, linked to
16.5 million daily prices. An event study measures what happens after each purchase against two benchmarks, and
three machine learning models are tested the way a trader would use them: only on later years, after trading costs.

<a href="https://insider-purchases.streamlit.app"><img src="https://img.shields.io/badge/%E2%96%B6%20%20Live%20demo-1f6feb?style=for-the-badge" alt="Live demo" height="36"></a>
&nbsp;
<a href="reports/Final_Report.pdf"><img src="https://img.shields.io/badge/Read%20the%20report-57606a?style=for-the-badge" alt="Read the report" height="36"></a>

![Python](https://img.shields.io/badge/Python_3.12-3776ab?logo=python&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL_16-4169e1?logo=postgresql&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-f7931e?logo=scikitlearn&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-2c5b8a)
![SHAP](https://img.shields.io/badge/SHAP-ff0d57)
![Streamlit](https://img.shields.io/badge/Streamlit-ff4b4b?logo=streamlit&logoColor=white)
![Tests](https://img.shields.io/badge/tests-25_passing-2ea44f)

[What I found](#what-i-found) · [How it works](#how-it-works) · [Demo](#try-the-demo) ·
[Engineering](#engineering-highlights) · [Run it](#run-it-locally) · [Full report (PDF)](reports/Final_Report.pdf)

</div>

> Insider purchases do carry information: they beat similar stocks by about 1.2% over 60 days.
> But by the time an outside investor can act, the move is mostly over, and buying them still lagged the S&P 500.
> A 27-feature model finds at most a weak edge.

## Why

Company insiders (officers, directors and owners of more than 10% of the stock) must report every trade in their own
company's shares on an SEC Form 4 within two business days, and the filings are public. Investors read them for a
reason: nobody knows a company better than its CEO, so when a CEO spends their own money on the stock, it feels like
a signal.

The classic studies (Seyhun 1986; Lakonishok and Lee 2001) found that it was. This project asks whether that still
holds for **recent** data, and whether it holds for someone who can only act **after the filing is public**, which is
the only position a regular investor is ever in.

Most of the work is data management. The SEC publishes 64 quarterly archives of related tab-separated files keyed by
CIK numbers instead of tickers; filings get amended, one purchase is split into dozens of lots, tickers change, and
filings land after the close and on weekends.

## What I found

![Results: returns by benchmark and the backtest](docs/images/results.svg)

| Question | Answer |
|---|---|
| Do purchases beat the S&P 500 over 60 days? | **No.** Mean +0.21%, median −1.10%, only 46% beat it. Not significant once overlapping purchases are handled (calendar-month t = 0.15). |
| Is there any short-term drift? | A small one: **+0.19% in the first 5 days** (t = 3.5), gone by day 20. The real move happens earlier: stocks slide about 4% in the month before insiders buy and jump 0.7% before the first tradable close. |
| Do they beat *similar* stocks? | **Yes.** Insider-bought stocks are small and value-tilted (median loadings 0.75 market, 0.53 size, 0.25 value). Against each stock's Fama-French expected return they earn **+1.24% over 60 days** (t = 4.2). |
| Can a model pick the winners? | **Barely.** Best test ROC-AUC 0.536. The model chosen on validation (LightGBM) gets 0.529; its top 10% beat the S&P 500 47.9% of the time, against a 43.3% base rate. |
| Would following the model have paid? | Top picks returned **69.1%** in 2022–2025 against 44.3% for the S&P 500 and 21.8% for every insider buy, after costs. But the Fama-French alpha is **not significant** (t = 1.5). |

The main lesson: correct timing, a complete universe and the right benchmark changed the answer more than the
choice of model did. Details in [`reports/RESULTS.md`](reports/RESULTS.md) and the [full report](reports/Final_Report.pdf).

## How it works

![From raw SEC filings to answers](docs/images/pipeline.svg)

1. **Download.** Every quarterly Form 4 archive from the SEC, daily prices from Yahoo Finance for every ticker with an
   insider purchase, and Fama-French daily factors. Everything is cached and resumable.
2. **Load raw, then clean in SQL.** Files load with `COPY` into an all-text staging schema that is never edited.
   `INSERT … SELECT` parses dates, rejects malformed numbers with regular expressions, drops amendments and builds
   12 keyed tables.
3. **One event per purchase.** All lots in one filing are merged, companies are mapped to tickers through their CIK,
   and entry is set at the close of the **first trading day after the filing**.
4. **Labels and features in SQL.** 60-day returns against the S&P 500, plus 27 features (insider role, purchase size,
   cluster buying, the insider's track record, recent returns, volatility, distance from the 52-week high, liquidity)
   built with window functions and `LATERAL` joins into a materialized view.
5. **Analysis in Python.** Event study with calendar-month t-tests, a Fama-French benchmark, three models with SHAP,
   calibration and an ablation, and a backtest.

### How the model is tested

![How the model is tested: by time, never at random](docs/images/model-testing.svg)

Purchases overlap in time, so a random train/test split would let the model learn from the future. Instead the data
is split by year, events whose 60-day label would spill into the next period are purged, the model and its cutoff are
picked on 2020–2021, and the 2022–2025 test years are scored once.

## Try the demo

**Live:** [insider-purchases.streamlit.app](https://insider-purchases.streamlit.app)

An interactive Streamlit app: browse every purchase with its model score and what the stock did next, look up any
ticker, and explore the event study, benchmarks, model and backtest. It reads a 4 MB snapshot
(`app/data/events.parquet`) and the result tables, so it runs without the database.

![Insider Purchase Explorer](docs/images/demo.png)

```bash
pip install -r app/requirements.txt
streamlit run app/streamlit_app.py
```

## Engineering highlights

- **Staging → normalized ETL in SQL.** Raw data is never modified, so every cleaning step can be re-run or audited
  against the original files.
- **Features in SQL.** `LAG`, rolling `STDDEV` and `MAX` over `ROWS` frames, `LATERAL` joins on a trading-day index,
  and correlated subqueries for cluster buying and each insider's track record, using only purchases whose outcome was
  already known on the filing date.
- **No look-ahead.** Two SQL checks fail the run if any feature uses information dated after the filing.
- **Split reversal.** Yahoo prices are split-adjusted, so the as-traded price is rebuilt by undoing later splits; that
  catches purchases reported at impossible prices (data-entry errors).
- **Resilient downloads.** Yahoo silently returns empty data when it rate-limits. SPY rides along in every request as a
  canary, and an empty batch is retried with growing waits instead of being saved.
- **Honest statistics.** Calendar-month t-tests for overlapping events, a second benchmark, HAC standard errors on the
  backtest alpha, and robustness checks at 5, 20 and 120 days and for six subsets.
- **25 tests.** Hand-computed unit tests (trading-day alignment over weekends and holidays, returns, Sharpe, drawdown,
  split reversal, title regexes, recovery of known factor loadings) and 10 SQL data checks against the real database.
- **Reproducible.** `run_all.py` runs all 21 steps and can resume from any of them; every number in the report is read
  from `reports/stats.json`, which the pipeline writes.

## Run it locally

Requires PostgreSQL and Python 3.12. The raw data (about 860 MB) is downloaded into `data/raw/` on the first run.

```bash
createdb insider
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
export SEC_USER_AGENT="Your Name you@example.com"   # the SEC requires a contact in the User-Agent

.venv/bin/python run_all.py               # everything (the downloads take a while)
.venv/bin/python run_all.py --from train  # resume from any step
.venv/bin/python -m pytest -q tests       # unit tests and SQL data checks
```

**Data sources** (all free):
[SEC Insider Transactions Data Sets](https://www.sec.gov/data-research/sec-markets-data/insider-transactions-data-sets) ·
[SEC CIK → ticker map](https://www.sec.gov/files/company_tickers_exchange.json) ·
Yahoo Finance via [`yfinance`](https://github.com/ranaroussi/yfinance) ·
[Kenneth French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html)

**Rebuilding the report.** `src/report_stats.py` collects every number into `reports/stats.json`, and the report is
built from it with Node.js: `cd reports/build && npm install && node build_final.js`.

<details>
<summary><b>Database tables</b></summary>

| Table | Rows | What it holds |
|---|---|---|
| `staging.*` (4 tables) | 5.0M transactions | Raw SEC files and ticker map, never modified |
| `filings` / `filing_owners` | 3.0M / 3.3M | Form 4 and 4/A filings; who filed, with CEO / CFO / director / 10% owner flags |
| `transactions` | 4.6M | Every non-derivative transaction (code, shares, price, holdings after) |
| `companies` / `insiders` | 13.9k / 178k | Issuers (CIK, current ticker, exchange) and reporting owners |
| `purchase_events` | 253k | Open-market purchases of common stock, lots merged per filing |
| `daily_prices` | 16.5M | Adjusted close, as-traded close and volume per ticker |
| `trading_days` / `market_factors` | 4.5k / 4.7k | Trading calendar (from SPY) and Fama-French daily factors |
| `price_stats` | per ticker-day | Rolling returns, volatility, 52-week high, dollar volume |
| `event_labels` | 151k | Entry and exit dates, 60-day stock, SPY and abnormal returns |
| `event_features` (materialized view) | 151k | One row per event: 27 features and the label |
| `model_predictions` | 49k | Validation and test scores used by the backtest |

</details>

<details>
<summary><b>Repository layout</b></summary>

| Path | Purpose |
|---|---|
| `sql/` | `schema.sql`, `transform.sql`, `events.sql`, `labels.sql`, `features.sql`, `checks.sql` |
| `src/download_*.py`, `src/load_*.py` | Data acquisition and bulk loading |
| `src/event_study.py`, `src/robustness.py`, `src/ff_benchmark.py`, `src/eda.py` | Event study, benchmarks, charts |
| `src/train.py`, `src/model_extras.py`, `src/backtest.py` | Models, calibration and feature sets, backtest |
| `src/export_snapshot.py`, `app/` | Demo data snapshot and the Streamlit app |
| `tests/` | Unit tests and SQL data checks |
| `reports/` | Result tables, figures, `RESULTS.md`, the full report |

</details>

## Limitations

- **Survivorship bias.** Yahoo has no prices for 4,177 of the 9,334 tickers, mostly delisted, acquired or bankrupt
  companies, so only 151k of 253k events could be priced, and returns are probably biased upward.
- **Ticker mapping.** Companies are matched to their current ticker, so firms that changed tickers may be missed.
- **Size proxy.** Historical shares outstanding are not free, so company size is proxied by dollar trading volume.
- **Weak, unstable signal.** Model accuracy drops from validation to test, and the backtest alpha is not significant.
- **Simplified trading.** Closing prices, a flat cost and equal weights; no price impact in illiquid stocks.

## Related work

Seyhun (1986), *Journal of Financial Economics* · Lakonishok and Lee (2001), *Review of Financial Studies* ·
Cohen, Malloy and Pomorski (2012), *Journal of Finance* · Fama and French (1993), *Journal of Financial Economics*

<br>

<sub>Built by Aryan Patel as the final project for CS 210 (Data Management for Data Science) at Rutgers, Fall 2026.
Historical research, not investment advice.</sub>
