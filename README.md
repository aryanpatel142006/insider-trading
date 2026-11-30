<div align="center">

<h1>Do Insider Stock Purchases Predict Returns?</h1>

<h3>When a CEO buys their own stock, should you follow?</h3>

<p>A PostgreSQL pipeline over every SEC Form 4 filed from 2010 to 2025, an event study against two benchmarks,<br>
and machine learning models tested the way a trader would use them: only on later years, after trading costs.</p>

<p>
<img src="https://img.shields.io/badge/Python_3.12-3776ab?style=flat-square&logo=python&logoColor=white" alt="Python 3.12">
<img src="https://img.shields.io/badge/PostgreSQL_16-4169e1?style=flat-square&logo=postgresql&logoColor=white" alt="PostgreSQL 16">
<img src="https://img.shields.io/badge/pandas-150458?style=flat-square&logo=pandas&logoColor=white" alt="pandas">
<img src="https://img.shields.io/badge/scikit--learn-f7931e?style=flat-square&logo=scikitlearn&logoColor=white" alt="scikit-learn">
<img src="https://img.shields.io/badge/LightGBM-2c5b8a?style=flat-square" alt="LightGBM">
<img src="https://img.shields.io/badge/SHAP-ff0d57?style=flat-square" alt="SHAP">
<img src="https://img.shields.io/badge/Streamlit-ff4b4b?style=flat-square&logo=streamlit&logoColor=white" alt="Streamlit">
<img src="https://img.shields.io/badge/tests-25_passing-2ea44f?style=flat-square" alt="25 tests passing">
</p>

<img src="reports/figures/car_path.png" width="80%" alt="Average return relative to SPY from 20 trading days before to 60 days after insider purchases">

<sub>
<a href="#the-question">Question</a> &nbsp;·&nbsp;
<a href="#what-i-found">Findings</a> &nbsp;·&nbsp;
<a href="#how-it-works">Pipeline</a> &nbsp;·&nbsp;
<a href="#interactive-demo">Demo</a> &nbsp;·&nbsp;
<a href="#engineering-highlights">Engineering</a> &nbsp;·&nbsp;
<a href="#run-it">Run it</a> &nbsp;·&nbsp;
<a href="#limitations">Limitations</a> &nbsp;·&nbsp;
<a href="reports/Final_Report.pdf">Full report (PDF)</a>
</sub>

</div>

<br>

## The question

Company insiders (officers, directors and owners of more than 10% of the stock) must report every trade in their own
company's shares to the SEC on a Form 4 within two business days, and the filings are public. A popular belief is
that when an insider spends their own money on the stock, it is about to go up.

This project asks two questions from the point of view of an outside investor, who can only act **after** the filing
is public:

1. Do stocks beat the market in the 60 trading days after an insider purchase becomes public?
2. Can a model learn which purchases are worth following?

Most of the work is data management: the SEC publishes 64 quarterly archives of related tab-separated files keyed by
CIK numbers instead of tickers, filings get amended, one purchase is split into dozens of lots, tickers change, and
filings land after the close and on weekends.

## What I found

**253,055** insider purchases cleaned from **5 million** raw SEC transactions, **121,768** of them in the modeling set,
matched to **16.5 million** daily prices.

| Question | Answer |
|---|---|
| Do purchases beat SPY over 60 days? | **No.** Mean +0.21%, median −1.10%, only 46% beat SPY. Not significant once overlapping events are handled (calendar-month t = 0.15). |
| Is there any short-term drift? | A small one: **+0.19% over the first 5 days** (t = 3.5) that fades by day 20. Most of the move happens before an outsider can act: stocks fall ~4% in the month before insiders buy and jump ~0.7% before the first tradable close. |
| Do they beat *similar* stocks? | **Yes.** Insider-bought stocks are small and value-tilted (median loadings 0.75 market, 0.53 size, 0.25 value). Against each stock's Fama-French expected return they earn **+1.24% over 60 days** (t = 4.2). |
| Can ML pick the winners? | **Barely.** Best test ROC-AUC 0.536; the model chosen on validation (LightGBM) gets 0.529, and its top 10% beat SPY 47.9% of the time vs a 43.3% base rate. |
| Would following the model have made money? | Top picks returned **69.1%** in 2022–2025 vs 44.3% for SPY and 21.8% for all insider buys, after costs, but the Fama-French alpha is **not significant** (t = 1.5). |

<p align="center">
<img src="reports/figures/backtest_equity.png" width="49%" alt="Backtest: growth of $1">
<img src="reports/figures/shap_summary.png" width="40%" alt="SHAP values of the chosen model">
</p>

**Bottom line:** insider filings carry some information relative to similar stocks, but simply buying them would have
lagged the S&P 500 over this period, and a 27-feature model finds at most a weak, unstable edge. Correct timing, a
complete universe and the right benchmark mattered more to the answer than the choice of model. Details in
[`reports/RESULTS.md`](reports/RESULTS.md) and the [full report](reports/Final_Report.pdf).

## How it works

```
SEC quarterly ZIPs ──► staging.* (raw text) ──► companies / insiders / filings /
  (Forms 3, 4, 5)        COPY                    filing_owners / transactions
                                                      │  sql/events.sql
Yahoo Finance prices ──► daily_prices ─┐              ▼
Fama-French factors ──► market_factors │       purchase_events (one row per filing)
                     trading_days ◄────┘              │  sql/labels.sql
                                                      ▼
                                        event_labels (60-day return vs SPY)
                                                      │  sql/features.sql
                                                      ▼
                    price_stats (window functions) ─► event_features (materialized view)
                                                      │
          event study · Fama-French benchmark · models · calibration · backtest · Streamlit app
```

<p align="center"><img src="reports/figures/schema.png" width="85%" alt="Database schema"></p>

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
| `event_features` (materialized view) | 151k | One row per event: 27 features + label |
| `model_predictions` | 49k | Validation and test scores used by the backtest |

**Methods**

- **Timing.** Entry is the close of the first trading day *after* the filing date; exit is 60 trading days later.
- **Event study.** Abnormal return = stock − SPY, tested overall and by role, cluster buying, liquidity, purchase size
  and year, with a calendar-month t-test because events overlap. Robustness at 5, 20 and 120 days.
- **Fama-French benchmark.** Each stock's three-factor loadings are estimated over trading days −260 to −21 and used to
  predict its 60-day return.
- **Models.** Baselines, logistic regression, random forest and LightGBM; expanding-window CV inside 2010–2019, model
  chosen on 2020–2021, scored once on 2022–2025, with events whose label overlaps the next period purged. SHAP,
  feature-group ablation, isotonic calibration and smaller feature sets.
- **Backtest.** Buy the model's top 10% (threshold set on validation), hold 60 days, equal weight, 0.1% cost each way;
  Fama-French three-factor alpha with HAC standard errors.

## Interactive demo

A Streamlit app to browse every purchase with its model score and what the stock did next, look up any ticker,
and explore the event study, benchmarks, model and backtest interactively. It reads a 4 MB snapshot
(`app/data/events.parquet`) and the result tables, so it runs without the database:

```bash
pip install -r app/requirements.txt
streamlit run app/streamlit_app.py
```

<p align="center"><img src="docs/demo.png" width="85%" alt="Insider Purchase Explorer demo"></p>

## Engineering highlights

- **Staging → normalized ETL in SQL.** Raw files load with `COPY` into all-text staging tables; `INSERT … SELECT`
  parses dates like `24-MAR-2010`, rejects malformed numbers with regular expressions and builds keyed tables, so any
  step can be re-run or audited against the originals.
- **Features in SQL.** `LAG`, rolling `STDDEV`/`MAX` over `ROWS` frames, `LATERAL` joins on a trading-day index and
  correlated subqueries for cluster buying and each insider's track record (using only purchases whose outcome was
  already known).
- **No look-ahead.** Two SQL checks fail the build if any feature uses information dated after the filing.
- **Split reversal.** Yahoo prices are split-adjusted, so the as-traded price is rebuilt by undoing later splits to
  catch purchases reported at impossible prices.
- **Resilient downloads.** Yahoo silently returns empty data when rate-limited; SPY rides along in every request as a
  canary, and empty batches are retried with growing waits.
- **Tests.** 25 pytest tests: hand-computed unit tests (trading-day alignment over weekends and holidays, returns,
  Sharpe, drawdown, split reversal, title regexes, recovery of known factor loadings) plus 10 SQL data checks against
  the real database.
- **One command.** `run_all.py` runs all 21 steps in order and can resume from any step; every number in the reports
  is read from `reports/stats.json`, which the pipeline writes.

## Run it

Requires PostgreSQL and Python 3.12. The raw data (~860 MB) is downloaded on the first run into `data/raw/`.

```bash
createdb insider
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
export SEC_USER_AGENT="Your Name you@example.com"   # the SEC requires a contact in the User-Agent

.venv/bin/python run_all.py               # everything (the downloads take a while)
.venv/bin/python run_all.py --from train  # resume from any step
.venv/bin/python -m pytest -q tests       # unit tests + SQL data checks
```

**Data sources** (all free):
[SEC Insider Transactions Data Sets](https://www.sec.gov/data-research/sec-markets-data/insider-transactions-data-sets) ·
[SEC CIK → ticker map](https://www.sec.gov/files/company_tickers_exchange.json) ·
Yahoo Finance via [`yfinance`](https://github.com/ranaroussi/yfinance) ·
[Kenneth French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html)

**Rebuilding the report.** `src/report_stats.py` collects every number into `reports/stats.json`; the report is built
from it with Node.js:

```bash
cd reports/build && npm install && node build_final.js
soffice --headless --convert-to pdf --outdir .. ../Final_Report.docx   # optional, needs LibreOffice
```

| Path | Purpose |
|---|---|
| `sql/` | `schema.sql`, `transform.sql`, `events.sql`, `labels.sql`, `features.sql`, `checks.sql` |
| `src/download_*.py`, `src/load_*.py` | Data acquisition and bulk loading |
| `src/event_study.py`, `src/robustness.py`, `src/ff_benchmark.py`, `src/eda.py` | Event study, benchmarks, charts |
| `src/train.py`, `src/model_extras.py`, `src/backtest.py` | Models, calibration and feature sets, backtest |
| `tests/` | Unit tests and SQL data checks |
| `app/streamlit_app.py`, `app/data/` | Interactive demo and its data snapshot (`src/export_snapshot.py`) |
| `reports/` | Result tables, figures, `RESULTS.md`, final report |

## Limitations

- **Survivorship bias.** Yahoo has no prices for 4,177 of the 9,334 tickers, mostly delisted, acquired or bankrupt
  companies, so only 151k of 253k events could be priced and returns are probably biased upward.
- **Ticker mapping.** Companies are matched to their current ticker, so firms that changed tickers may be missed.
- **Size proxy.** Historical shares outstanding are not free, so company size is proxied by dollar trading volume.
- **Weak, unstable signal.** Model accuracy drops from validation to test, and the backtest alpha is not significant.
- **Simplified trading.** Closing prices, a flat cost and equal weights; no price impact in illiquid stocks.

## Related work

Seyhun (1986), *Journal of Financial Economics* · Lakonishok and Lee (2001), *Review of Financial Studies* ·
Cohen, Malloy and Pomorski (2012), *Journal of Finance* · Fama and French (1993), *Journal of Financial Economics*

<br>

<sub>Built by Aryan Patel as the final project for CS 210 (Data Management for Data Science) at Rutgers, Fall 2026.</sub>
