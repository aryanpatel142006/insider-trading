# Results (final, Dec 2026)

Data: every Form 4 open-market purchase of common stock filed 2010–2025 (253,055 events), of which
151,171 could be matched to Yahoo Finance prices and 121,768 pass the modeling filters.
Abnormal return = stock return − SPY return, from the first close after the filing.

## Event study (`event_study_tests.csv`, `robustness.csv`, `figures/car_path.png`)

| | Value |
|---|---|
| Mean 60-day abnormal return | +0.21% |
| Median 60-day abnormal return | −1.10% |
| Share that beat SPY | 46.3% |
| Plain t-test | t = 3.1 |
| Calendar-month t-test (handles overlapping events) | t = 0.15, p = 0.88 |
| 5-day abnormal return | +0.19% (monthly t = 3.5) |
| Least liquid 20% of stocks, 60 days | −1.9% (monthly t = −3.9) |

- Stocks fall about 4–5% in the four weeks before insiders buy and jump almost 1% between the
  trade and the first tradable close after the filing.
- The small post-filing gain is concentrated in the first week and fades by day 20.
- No subset (CEO buys, cluster buys, non-routine insiders, excluding 10% owners, most liquid stocks)
  beats SPY significantly over 60 days.

## Fama-French benchmark (`ff_benchmark.csv`)

Insider-bought stocks have median loadings of 0.75 (market), 0.53 (size) and 0.25 (value). Against
each stock's own three-factor expected return, the mean 60-day abnormal return is +1.24% (median
+0.20%, 50.8% beat it, monthly t = 4.2) versus +0.22% against SPY on the same 121,256 events. The
loss in the least liquid stocks (−1.9% vs SPY) becomes +0.7% (not significant).

## Models, test set 2022–2025 (`model_results.csv`, `ablation.csv`)

| Model | ROC-AUC | Precision in top 10% | Base rate |
|---|---|---|---|
| Logistic regression | 0.495 | 42.6% | 43.3% |
| Random forest | 0.536 | 49.1% | 43.3% |
| LightGBM (chosen on validation) | 0.529 | 47.9% | 43.3% |

Most important features: price level, dollar volume, cluster buying, recent company purchases,
volatility. Removing stock-history features hurts most (test AUC 0.529 → 0.512).

Calibration (`calibration.csv`): raw LightGBM scores average 48.6% vs a 43.3% actual rate; isotonic
calibration fitted on 2020–2021 cuts expected calibration error from 0.092 to 0.034 (Brier 0.258 → 0.251).
Smaller feature sets (`feature_sets.csv`): top 5/10/15 features give test AUC 0.526/0.530/0.529 vs 0.528 with all 27.

## Backtest, test period (`backtest.csv`, `figures/backtest_equity.png`)

| Strategy | Total return | CAGR | Sharpe | Max drawdown | FF3 alpha / yr |
|---|---|---|---|---|---|
| Model top 10% | 69.1% | 13.3% | 0.45 | −38.0% | 10.4% (t = 1.5) |
| All insider purchases | 21.8% | 4.8% | 0.13 | −30.4% | −0.2% (t = −0.1) |
| SPY buy and hold | 44.3% | 9.1% | 0.35 | −24.5% | −0.4% (t = −0.9) |

After 0.1% cost per trade. The model's alpha is not statistically significant, most of the gap
comes from two short stretches, and survivorship bias likely pushes all insider-purchase returns up.

**Bottom line:** once a filing is public, insider purchases as a group do not beat SPY over 60 days;
there is a small first-week drift. They do beat stocks with similar size and value exposure, so the
filings carry some information, and the model finds at most a weak, unstable edge.
