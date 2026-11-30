// Builds reports/Final_Report.docx from reports/stats.json (every table number comes from there).
//   node reports/build/build_final.js
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, ImageRun,
  WidthType, ShadingType, AlignmentType, BorderStyle, LevelFormat, Footer, PageNumber,
} = require("docx");

const REPORTS = path.resolve(__dirname, "..");
const S = JSON.parse(fs.readFileSync(path.join(REPORTS, "stats.json"), "utf8"));
const FONT = "Arial";
const BODY = 21;
const PAGE_W = 10080; // DXA between 0.75" margins

const fmt = (n) => Number(n).toLocaleString("en-US");
const pct = (x, d = 1) => `${(100 * x).toFixed(d)}%`;
const spct = (x, d = 2) => `${x >= 0 ? "+" : "−"}${Math.abs(100 * x).toFixed(d)}%`;
const num = (x, d = 2) => (x < 0 ? "−" : "") + Math.abs(Number(x)).toFixed(d);

function runs(text, size = BODY) {
  return text.split(/(\*\*[^*]+\*\*|~[^~]+~)/).filter(Boolean).map((t) => {
    if (t.startsWith("**")) return new TextRun({ text: t.slice(2, -2), bold: true, font: FONT, size });
    if (t.startsWith("~") && t.endsWith("~") && t.length > 2)
      return new TextRun({ text: t.slice(1, -1), italics: true, font: FONT, size });
    return new TextRun({ text: t, font: FONT, size });
  });
}
const p = (text, opts = {}) => new Paragraph({ children: runs(text),
  spacing: { after: 90, line: 259 }, alignment: AlignmentType.JUSTIFIED, ...opts });
const h1 = (text) => new Paragraph({
  children: [new TextRun({ text, bold: true, font: FONT, size: 25, color: "1F3864" })],
  spacing: { before: 200, after: 70 }, keepNext: true,
  border: { bottom: { style: BorderStyle.SINGLE, size: 4, color: "8EA9DB", space: 1 } } });
const h2 = (text) => new Paragraph({
  children: [new TextRun({ text, bold: true, font: FONT, size: 22 })],
  spacing: { before: 120, after: 50 }, keepNext: true });
const bullet = (text) => new Paragraph({ children: runs(text), numbering: { reference: "b", level: 0 },
  spacing: { after: 40, line: 259 }, alignment: AlignmentType.JUSTIFIED });
const caption = (text) => new Paragraph({ children: [new TextRun({ text, italics: true, font: FONT, size: 17, color: "444444" })],
  alignment: AlignmentType.CENTER, spacing: { after: 140 } });
const ref = (text) => new Paragraph({ children: runs(text, 18), spacing: { after: 30 },
  indent: { left: 360, hanging: 360 } });

function png(name) {
  const data = fs.readFileSync(path.join(REPORTS, "figures", name));
  return { w: data.readUInt32BE(16), h: data.readUInt32BE(20), data };
}
function image(name, widthIn) {
  const { w, h, data } = png(name);
  const width = widthIn * 96;
  return new ImageRun({ type: "png", data, transformation: { width, height: Math.round(width * h / w) } });
}
const figure = (name, widthIn) => new Paragraph({ alignment: AlignmentType.CENTER,
  spacing: { before: 60, after: 30 }, keepNext: true, children: [image(name, widthIn)] });
// Two figures side by side in a borderless table.
function figurePair(a, wa, b, wb) {
  const none = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };
  const half = PAGE_W / 2;
  const cell = (name, wIn) => new TableCell({ width: { size: half, type: WidthType.DXA },
    borders: { top: none, bottom: none, left: none, right: none },
    children: [new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, children: [image(name, wIn)] })] });
  return new Table({ width: { size: PAGE_W, type: WidthType.DXA }, columnWidths: [half, half],
    rows: [new TableRow({ cantSplit: true, children: [cell(a, wa), cell(b, wb)] })] });
}

const border = { style: BorderStyle.SINGLE, size: 4, color: "A6A6A6" };
function table(rows, widths, opts = {}) {
  const total = widths.reduce((a, b) => a + b, 0);
  return new Table({
    width: { size: total, type: WidthType.DXA }, columnWidths: widths,
    rows: rows.map((r, ri) => new TableRow({ tableHeader: ri === 0, cantSplit: true, children: r.map((t, i) =>
      new TableCell({
        width: { size: widths[i], type: WidthType.DXA },
        borders: { top: border, bottom: border, left: border, right: border },
        margins: { top: 20, bottom: 20, left: 70, right: 70 },
        shading: ri === 0 ? { type: ShadingType.CLEAR, fill: "D9E2F3", color: "auto" } : undefined,
        children: [new Paragraph({ alignment: i > 0 && opts.numeric ? AlignmentType.RIGHT : AlignmentType.LEFT,
          children: runs(ri === 0 ? `**${t}**` : String(t), 17) })],
      })) })),
  });
}

// ---------------------------------------------------------------- numbers
const st = Object.fromEntries(S.event_study_tests.map((r) => [r.group, r]));
const all = st["All purchases"];
const res = S.model_results;
const mr = (model, split) => res.find((r) => r.model === model && r.split === split);
const bt = Object.fromEntries(S.backtest.map((r) => [r.strategy, r]));
const rob = (subset, h) => S.robustness.find((r) => r.subset === subset && r.horizon_days === h);
const ff = (bench, group) => S.ff_benchmark.find((r) => r.benchmark === bench && r.group === group);
const car = (k) => S.car_paths.find((r) => r.grp === "All purchases" && r.k === k).car;
const cal = S.calibration;
const fsets = S.feature_sets;
const abl = Object.fromEntries(S.ablation.map((r) => [r.dropped_group, r]));
const sp = S.splits;
const lgb = mr("LightGBM", "test");
const rf = mr("Random forest", "test");
const modelEvents = S.filter_steps[S.filter_steps.length - 1][1];
const ffAll = ff("Fama-French 3-factor", "All purchases");
const spyAll = ff("SPY", "All purchases");
const tp = S.train_summary.tuning;

// ---------------------------------------------------------------- content
const body = [
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 40 },
    children: [new TextRun({ text: "Do Insider Stock Purchases Predict Returns?", bold: true, font: FONT, size: 32 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 20 },
    children: [new TextRun({ text: "Final Report · CS 210 – Data Management for Data Science · Fall 2026", font: FONT, size: 20 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 140 },
    children: [new TextRun({ text: "Aryan Patel", font: FONT, size: 20, bold: true })] }),

  h1("1. Project Definition"),
  p("Company insiders (officers, directors and owners of more than 10% of the stock) must report every trade in their own company’s shares to the SEC on a Form 4 within two business days, and these filings are public. A common belief among investors is that when an insider spends their own money on the stock, it is about to go up. This project tests that belief from the point of view of an outside investor, who can only act after the filing is public."),
  p("The project had three objectives: (1) build a reproducible PostgreSQL pipeline that turns sixteen years of raw SEC filings into clean, linked tables; (2) measure whether stocks beat the market in the 60 trading days after an insider purchase becomes public; and (3) test whether a machine learning model can tell which purchases are worth following, evaluated the way a trader would use it: only on later years, with a backtest after trading costs."),
  p("Most of the work is a data management problem, which is why it fits CS 210. The SEC data arrives as 64 quarterly archives of related tab-separated files keyed by SEC identifiers (CIK numbers) rather than tickers; filings get amended, one purchase is split into many small lots, tickers change, and filings arrive on weekends and after the close. Solving this used the course’s main topics: data acquisition from several sources, ETL, relational schema design, SQL (joins, window functions, materialized views, constraints, indexing), regular expressions for text cleaning, visualization, and predictive modeling with decision-tree ensembles."),

  h1("2. Novelty and Importance"),
  p("Insider filings are free, but most investors have no easy way to tell a meaningful purchase from a routine one. Seyhun (1986) and Lakonishok and Lee (2001) found that stocks tend to beat the market after insider purchases, especially at small companies, while insider sales carry little information. Cohen, Malloy and Pomorski (2012) showed that “routine” insiders who trade in the same month every year carry little information, while “opportunistic” trades predict returns. Sites such as OpenInsider list recent trades but only filter by simple rules and do not test them."),
  p("This project differs in four ways: it uses recent data (2010–2025), mostly after the classic studies; it combines many signals (who bought, how much, cluster buying, the insider’s track record, recent stock behavior) in one model instead of sorting on one factor at a time; it is a reproducible SQL pipeline that rebuilds every number from one command; and it judges the model strictly out of time, against two benchmarks and after costs."),

  h1("3. Data and Methodology"),
  h2("3.1 Datasets"),
  table([
    ["Source", "Format", "What it provides", "Size used"],
    ["SEC Insider Transactions Data Sets (Forms 3/4/5), sec.gov", "64 quarterly ZIPs of TSV files",
      "Filings, reporting owners and their roles, every non-derivative transaction", `${fmt(S.staging_transactions)} transactions`],
    ["Yahoo Finance via yfinance", "JSON → DataFrame", "Daily adjusted and raw close, volume, splits; SPY as the market",
      `${fmt(S.price_tickers)} tickers, ${fmt(S.price_rows)} rows`],
    ["Kenneth French Data Library", "CSV", "Daily market, size (SMB), value (HML) and risk-free returns", `${fmt(S.market_factors)} days`],
    ["SEC company_tickers_exchange.json", "JSON", "CIK → current ticker and exchange", `${fmt(S.companies)} companies`],
  ], [2900, 1600, 3680, 1900]),
  caption("Table 1. Data sources. All are free and public."),

  h2("3.2 Database design"),
  p(`The database is PostgreSQL 16 (${S.db_size}). Raw files are loaded with COPY into a staging schema of ${S.staging_tables} all-text tables that are never modified, so every cleaning step can be re-run or audited against the original data. Cleaned data then goes into ${S.public_tables} normalized tables with primary keys, foreign keys and CHECK constraints (Figure 1), plus a materialized view that holds the model’s feature table.`),
  figure("schema.png", 6.0),
  caption("Figure 1. Core tables of the database schema (price_stats and model_predictions not shown). Arrows point from a foreign key to the table it references."),
  table([
    ["Table", "Rows", "Contents"],
    ["filings / filing_owners", `${fmt(S.filings)} / ${fmt(S.filing_owners)}`, "Form 4 and 4/A filings (is_amendment is a generated column); who filed, with CEO/CFO/director/10% owner flags"],
    ["transactions", fmt(S.transactions), "Every non-derivative transaction: code, shares, price, holdings after"],
    ["companies / insiders", `${fmt(S.companies)} / ${fmt(S.insiders)}`, "Issuers (CIK, current ticker, exchange) and reporting owners"],
    ["purchase_events", fmt(S.purchase_events), "Open-market purchases of common stock, one event per filing"],
    ["daily_prices", fmt(S.price_rows), "Adjusted close, as-traded close (later splits undone) and volume; PK (ticker, trade_date)"],
    ["trading_days / market_factors", `${fmt(S.trading_days)} / ${fmt(S.market_factors)}`, "Trading calendar with a day index (from SPY); Fama-French daily factors"],
    ["price_stats", "per ticker-day", "Rolling returns, volatility, 52-week high and dollar volume (window functions)"],
    ["event_labels", fmt(S.events_with_outcome), "Entry and exit dates, 60-day stock, SPY and abnormal returns"],
    ["event_features (materialized view)", fmt(S.feature_rows), "One row per event: 27 features and the label"],
    ["model_predictions", fmt(sp.val + sp.test), "Validation and test scores from the chosen model, used by the backtest"],
  ], [2700, 1700, 5680]),
  caption("Table 2. Main tables and row counts."),

  h2("3.3 Data processing"),
  p("The key cleaning decisions were: keep Form 4 only (4/A amendments repeat earlier transactions and are flagged, not counted); a purchase is code P, acquired, price above zero, with a security title containing “common” or “ordinary”; all lots in one filing are merged into one event and joint filers’ role flags are combined; companies are matched to tickers through their CIK, which survives name changes; dates such as “24-MAR-2010” are parsed in SQL and malformed numbers rejected with regular expressions; and CEO/CFO flags come from regular expressions on free-text officer titles. Because yfinance prices are split-adjusted, the as-traded price is rebuilt by undoing later splits so a reported purchase price can be compared with the market that day. Table 3 shows the rows that survive each step."),
  table([
    ["Step", "Rows"],
    ["Raw transactions in staging (all forms and codes)", fmt(S.staging_transactions)],
    ["Clean Form 4 transactions", fmt(S.transactions)],
    ["Open-market purchase transactions (code P)", fmt(S.purchase_transactions)],
    ["Purchase events (lots merged per filing, 2010–2025)", fmt(S.purchase_events)],
    ...S.filter_steps.map(([name, n]) => [name.charAt(0).toUpperCase() + name.slice(1), fmt(n)]),
  ], [7580, 2500], { numeric: true }),
  caption("Table 3. Cleaning funnel. The last row is the modeling dataset."),

  h2("3.4 Methods"),
  p("**Timing.** Entry is the close of the first trading day ~after~ the filing date (a filing can arrive after the close) and exit is 60 trading days later. Stocks with no price within 10 days of the exit are dropped."),
  p("**Event study.** The abnormal return is the stock’s 60-day return minus SPY’s over the same days. Because purchases overlap in time, a plain t-test overstates certainty, so every test is also run on calendar-month averages (one observation per month). As a second benchmark, each stock’s Fama-French three-factor loadings are estimated by regression on its daily returns over trading days −260 to −21, and the abnormal return is the actual return minus the return those loadings predict for the holding period (Fama and French, 1993)."),
  p(`**Machine learning.** The label is 1 if the stock beats SPY over the 60 days. There are 27 features in six groups: insider role, purchase size, cluster buying, the insider’s track record (computed only from earlier purchases whose outcome was already known), the stock’s recent returns, volatility, distance from its 52-week high, price and dollar volume, and the market’s recent return. Data is split by time: train 2010–2019 (${fmt(sp.train)} events), validation 2020–2021 (${fmt(sp.val)}), test 2022–2025 (${fmt(sp.test)}); ${fmt(sp.purged)} events whose 60-day window runs into the next period are purged. Two baselines are compared with logistic regression, random forest and LightGBM (Ke et al., 2017), each tuned by expanding-window cross-validation inside the training years with class weights because only 48% of training purchases beat SPY. The model is chosen on validation ROC-AUC and scored once on the test years with ROC-AUC, PR-AUC, precision among the top 10% of scores and Brier score; SHAP values (Lundberg and Lee, 2017) explain it. The backtest buys the model’s top 10% (threshold set on validation), holds each for 60 days with equal weights and a 0.1% cost each way, and compares with buying every purchase and with holding SPY.`),

  h1("4. Implementation"),
  p("**SQL.** Six SQL scripts build the database: schema.sql (tables, keys, constraints, indexes), transform.sql (staging → normalized tables with INSERT … SELECT, date parsing and type checks), events.sql (merging lots into events with GROUP BY and bool_or), labels.sql (entry and exit prices with LATERAL joins on the trading-day index), features.sql (window functions such as LAG, rolling STDDEV and MAX over ROWS frames for price_stats, correlated subqueries for cluster buying and track records, and the materialized view) and checks.sql. Indexes on (ticker, trade_date), (cik, filing_date) and (insider_cik, filing_date) keep the date-range joins fast on 16.5 million price rows."),
  p("**Python.** Downloaders for the SEC, Yahoo and French data cache every file and resume after failures; Yahoo rate-limits bursts, so SPY is included in each request as a canary and empty batches are retried with growing waits. Pandas, SciPy and seaborn/Matplotlib handle the event study, robustness checks and charts; scikit-learn pipelines (imputation, scaling), LightGBM, SHAP and isotonic calibration handle the models. run_all.py runs all 20 steps in order and can resume from any step, and a Streamlit app lets a user browse purchases with their model scores."),
  p(`**Testing.** pytest runs unit tests on hand-computed examples (next-trading-day alignment across weekends and holidays, abnormal return, Sharpe, drawdown, precision-at-10%, split reversal, the factor file parser, the CEO/CFO regular expressions, and recovery of known Fama-French loadings from synthetic data) plus ${S.checks.length} SQL checks against the real database that must all return zero, including duplicate filings, orphaned foreign keys, impossible prices and two look-ahead checks proving no feature uses information dated after the filing.`),

  h1("5. Results and Evaluation"),
  h2("5.1 Event study"),
  p(`Across ${fmt(all.n)} purchases, the average 60-day return relative to SPY is ${spct(all.mean_abn_ret)}, but the median is ${spct(all.median_abn_ret)} and only ${pct(all.share_beat_market)} beat SPY: a few large winners pull the average up. The plain t-test looks significant (t = ${num(all.t_stat)}), but the calendar-month test is not (t = ${num(all.monthly_t_stat)}, p = ${num(all.monthly_p_value)}). Figure 2 shows the clearest pattern: the stocks insiders buy have fallen about ${(100 * car(-20)).toFixed(1)}% relative to SPY over the previous four weeks, and they rise about ${(-100 * car(-1)).toFixed(1)}% between the day before entry and the entry close, before an outsider can act. After entry there is a small, significant gain over five trading days (${spct(rob("All purchases", 5).mean_abn_ret)}, monthly t = ${num(rob("All purchases", 5).monthly_t_stat)}) that fades by day 20; at 120 days the average is ${spct(rob("All purchases", 120).mean_abn_ret)}. The five-day gain holds in every subset tested except the most liquid stocks, while no subset beats SPY significantly at 60 days.`),
  figure("car_path.png", 4.9),
  caption("Figure 2. Average cumulative return relative to SPY around insider purchases. Day 0 is the first close after the filing."),
  p(`Figure 3 breaks the 60-day result down. CFO purchases do best (${spct(st["Role: CFO"].mean_abn_ret)}) and CEO purchases slightly lag (${spct(st["Role: CEO"].mean_abn_ret)}), but neither is significant by month. The strongest pattern is liquidity: purchases in the least liquid fifth of stocks lose ${spct(-st["Liquidity: Q1 smallest"].mean_abn_ret).slice(1)} to SPY (monthly t = ${num(st["Liquidity: Q1 smallest"].monthly_t_stat)}), and the yearly average swings from ${spct(st["Year: 2019"].mean_abn_ret, 1)} (2019) to ${spct(st["Year: 2020"].mean_abn_ret, 1)} (2020), so results depend heavily on the market environment.`),
  figure("abn_ret_by_group.png", 4.4),
  caption("Figure 3. Mean 60-day abnormal return vs SPY by group, with 95% confidence intervals."),

  h2("5.2 The benchmark matters"),
  p(`SPY assumes every stock moves one-for-one with the large-cap market, but insider-bought stocks are different: their median loadings are ${num(S.ff_loadings.median_beta_mkt)} on the market, ${num(S.ff_loadings.median_beta_smb)} on size and ${num(S.ff_loadings.median_beta_hml)} on value, and small and value stocks lagged large growth stocks over 2010–2025. Measured against stocks with the same exposures (Table 4), the average 60-day abnormal return rises from ${spct(spyAll.mean_abn_ret)} to ${spct(ffAll.mean_abn_ret)}, ${pct(ffAll.share_beat_market)} of purchases beat their benchmark, and the monthly test becomes significant (t = ${num(ffAll.monthly_t_stat)}). The large loss in illiquid stocks disappears, which suggests it was mostly a small-stock effect rather than a bad signal. So insider purchases do contain information relative to similar stocks, but an investor who simply buys them would still have lagged the S&P 500 over this period.`),
  table([
    ["Group", "Events", "Mean vs SPY", "Monthly t", "Mean vs FF3", "Beat FF3", "Monthly t"],
    ...["All purchases", "CEO purchases", "Cluster buys (2+ other insiders)", "Least liquid 20% of stocks", "Most liquid 20% of stocks"].map((g) => {
      const a = ff("SPY", g), b = ff("Fama-French 3-factor", g);
      return [g, fmt(a.n), spct(a.mean_abn_ret), num(a.monthly_t_stat), spct(b.mean_abn_ret), pct(b.share_beat_market), num(b.monthly_t_stat)];
    }),
  ], [3280, 1000, 1200, 1050, 1200, 1100, 1250], { numeric: true }),
  caption(`Table 4. 60-day abnormal returns against SPY and against each stock’s Fama-French three-factor expected return (${fmt(spyAll.n)} events with enough history).`),

  h2("5.3 Machine learning"),
  table([
    ["Model", "Val ROC-AUC", "Test ROC-AUC", "Test PR-AUC", "Test precision, top 10%", "Test Brier"],
    ["Baselines (all beat / majority)", "0.500", "0.500", num(mr("Baseline: every purchase beats the market", "test").pr_auc, 3), pct(mr("Baseline: every purchase beats the market", "test").base_rate), "–"],
    ...["Logistic regression", "Random forest", "LightGBM"].map((m) => [m === "LightGBM" ? "LightGBM (chosen on validation)" : m,
      num(mr(m, "val").roc_auc, 3), num(mr(m, "test").roc_auc, 3), num(mr(m, "test").pr_auc, 3), pct(mr(m, "test").precision_top10), num(mr(m, "test").brier, 3)]),
  ], [3080, 1300, 1300, 1250, 1900, 1250], { numeric: true }),
  caption(`Table 5. Model results. Base rate of beating SPY: ${pct(mr("LightGBM", "val").base_rate)} (validation), ${pct(lgb.base_rate)} (test).`),
  p(`The models only slightly beat chance (Table 5). LightGBM was chosen because it had the best validation ROC-AUC (${num(mr("LightGBM", "val").roc_auc, 3)}); on the test years it reaches ${num(lgb.roc_auc, 3)}, and its top 10% of picks beat SPY ${pct(lgb.precision_top10)} of the time against a base rate of ${pct(lgb.base_rate)}. The random forest does a little better on the test years (${num(rf.roc_auc, 3)}, ${pct(rf.precision_top10)}) but was not chosen, since choosing on test results would be cheating. Logistic regression is no better than chance on the test set, so the useful signal is non-linear. Every model loses accuracy from validation to test, which shows how unstable the relationship is over time. SHAP (Figure 4) shows the model relies mostly on stock characteristics — price level, dollar volume, volatility — plus cluster buying and the company’s recent number of purchases, and the ablation agrees: removing the stock-history features hurts most (test ROC-AUC ${num(abl["none (all features)"].test_roc_auc, 3)} → ${num(abl.stock.test_roc_auc, 3)}), while removing insider role or track record changes almost nothing.`),
  figurePair("roc_test.png", 3.05, "shap_summary.png", 3.1),
  caption("Figure 4. Left: ROC curves on the test years. Right: SHAP values for the chosen LightGBM model."),
  p(`**Calibration and smaller feature sets.** Because of class weighting, LightGBM’s raw scores average ${pct(cal[0].mean_score)} while only ${pct(cal[0].actual_rate)} of test purchases beat SPY. An isotonic calibrator fitted on the validation years fixes most of this (Figure 5, left): the expected calibration error falls from ${num(cal[0].ece, 3)} to ${num(cal[1].ece, 3)} and the Brier score from ${num(cal[0].brier, 3)} to ${num(cal[1].brier, 3)}, while the ranking, and so the top-10% picks, barely change. Retraining on only the 5, 10 or 15 features ranked highest on the training years gives test ROC-AUCs of ${fsets.slice(0, 3).map((r) => num(r.test_roc_auc, 3)).join(", ")} versus ${num(fsets[3].test_roc_auc, 3)} with all 27, so a smaller model generalizes about as well and is easier to explain. (Retraining with all features gives ${num(fsets[3].test_roc_auc, 3)} rather than ${num(lgb.roc_auc, 3)} because multithreaded LightGBM training is not bit-for-bit repeatable.)`),

  h2("5.4 Backtest"),
  table([
    ["Strategy (2022–2025)", "Total return", "CAGR", "Sharpe", "Max drawdown", "FF3 alpha / yr"],
    ...S.backtest.map((r) => [r.strategy, pct(r.total_return), pct(r.cagr), num(r.sharpe), pct(r.max_drawdown),
      `${pct(r.ff3_alpha_annual)} (t = ${num(r.ff3_alpha_t, 1)})`]),
  ], [3080, 1350, 1100, 1000, 1550, 2000], { numeric: true }),
  caption("Table 6. Backtest after a 0.1% cost each way (at entry and at exit). Positions opened in late 2025 close in early 2026."),
  p(`Following the model’s top picks returned ${pct(bt["Model top 10%"].total_return)} after costs (${pct(bt["Model top 10%"].cagr)} a year), against ${pct(bt["SPY buy and hold"].total_return)} for SPY and ${pct(bt["All insider purchases"].total_return)} for buying every purchase (Table 6, Figure 5). Its Sharpe ratio is higher than SPY’s (${num(bt["Model top 10%"].sharpe)} vs ${num(bt["SPY buy and hold"].sharpe)}), but it was more volatile, had a deeper worst drop (${pct(bt["Model top 10%"].max_drawdown)} vs ${pct(bt["SPY buy and hold"].max_drawdown)}), and its Fama-French alpha of ${pct(bt["Model top 10%"].ff3_alpha_annual)} a year is not statistically significant (t = ${num(bt["Model top 10%"].ff3_alpha_t, 1)}). Most of the gap comes from two short stretches, so the result could easily be luck.`),
  figurePair("calibration.png", 2.75, "backtest_equity.png", 3.6),
  caption("Figure 5. Left: calibration of the chosen model on the test years. Right: growth of $1 in the backtest."),

  h1("6. Strengths and Limitations"),
  p("**Strengths.** The whole pipeline is reproducible from raw public data with one command; every number in this report is read from files the pipeline writes; timing is strict (entry only after the filing, purged splits, look-ahead checks in SQL); significance is tested in a way that accounts for overlapping events; and results are checked against two benchmarks, several horizons and many subsets."),
  bullet(`**Survivorship bias.** Yahoo Finance has no prices for ${fmt(S.event_tickers - S.price_tickers)} of the ${fmt(S.event_tickers)} tickers, mostly delisted, acquired or bankrupt companies, so only ${fmt(S.events_with_prices)} of ${fmt(S.purchase_events)} events could be priced. Failed companies are missing, so all returns here are probably biased upward.`),
  bullet("**Ticker mapping.** Companies are matched to their current ticker, so firms that changed tickers or merged may be lost or mismatched."),
  bullet("**Size proxy.** Historical shares outstanding are not freely available, so company size is proxied by dollar trading volume."),
  bullet("**Weak and unstable signal.** Test ROC-AUC is near 0.53 and falls from validation to test; the backtest’s alpha is not significant; and the Fama-French result depends on loadings estimated from one year of noisy daily returns."),
  bullet("**Simplified trading.** The backtest uses closing prices, a flat 0.1% cost each way and equal weights, ignoring the price impact of trading illiquid stocks."),

  h1("7. Changes After the Proposal"),
  bullet(`**More data.** The proposal expected tens of thousands of events; I kept every open-market purchase of common stock, giving ${fmt(S.purchase_events)} events and ${fmt(modelEvents)} in the modeling set.`),
  bullet("**Added from the related work.** Following Cohen, Malloy and Pomorski (2012), I added a “routine insider” flag and a count of the insider’s purchases in the previous 30 days."),
  bullet("**Second t-test and second benchmark.** Overlapping events made the plain t-test misleading, so I added the calendar-month test; and because insider-bought stocks are small and cheap, I added the Fama-French benchmark (Section 5.2), which changed the interpretation of the results."),
  bullet("**Model selection and calibration.** The proposal’s train, validation and test periods were kept. New are purging events whose label overlaps the next period, choosing the model and the top-10% threshold on the validation years only, and, after the interim report, probability calibration and smaller feature sets."),
  bullet("**Size proxy and delivery.** Dollar volume replaced market capitalization (no free history), and the code is delivered as the submitted ZIP with a README instead of a public GitHub repository."),
  bullet(`**Success criterion.** The proposal counted the project a success if the model’s top picks beat both comparisons on the test period. They did on total return and Sharpe ratio, but the alpha is not significant, so I treat this as a weak result, not a working strategy.`),

  h1("8. Conclusion"),
  p("Once an insider purchase is public, buying it does not reliably beat the S&P 500: the 60-day average is close to zero, most purchases lag, and the only robust gain is a small first-week drift. Insider-bought stocks do outperform similar small and value stocks, so the filings carry some information, but most of the price move happens before an outside investor can act. A model using 27 features finds at most a weak, unstable edge. The main lesson is that careful data management — correct timing, a complete universe and the right benchmark — matters more to the answer than the choice of model."),

  h1("References"),
  ref("Cohen, L., Malloy, C. and Pomorski, L. (2012). Decoding inside information. ~Journal of Finance~, 67(3), 1009–1043."),
  ref("Fama, E. F. and French, K. R. (1993). Common risk factors in the returns on stocks and bonds. ~Journal of Financial Economics~, 33(1), 3–56."),
  ref("Ke, G. et al. (2017). LightGBM: A highly efficient gradient boosting decision tree. ~Advances in Neural Information Processing Systems 30~."),
  ref("Lakonishok, J. and Lee, I. (2001). Are insider trades informative? ~Review of Financial Studies~, 14(1), 79–111."),
  ref("Lundberg, S. M. and Lee, S.-I. (2017). A unified approach to interpreting model predictions. ~Advances in Neural Information Processing Systems 30~."),
  ref("OpenInsider. Insider trading screener. openinsider.com."),
  ref("Pedregosa, F. et al. (2011). Scikit-learn: Machine learning in Python. ~Journal of Machine Learning Research~, 12, 2825–2830."),
  ref("Seyhun, H. N. (1986). Insiders’ profits, costs of trading, and market efficiency. ~Journal of Financial Economics~, 16(2), 189–212."),
  ref("U.S. Securities and Exchange Commission. Insider Transactions Data Sets, 2010 Q1–2025 Q4. sec.gov/data-research/sec-markets-data/insider-transactions-data-sets; company_tickers_exchange.json."),
  ref("French, K. R. Data Library: Fama/French 3 Factors (daily). mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html."),
  ref("Yahoo Finance daily prices, accessed through the yfinance Python library (github.com/ranaroussi/yfinance)."),
  ref("Software: PostgreSQL 16, Python 3.12, psycopg, pandas, NumPy, SciPy, scikit-learn, LightGBM, SHAP, statsmodels, Matplotlib, seaborn, Streamlit, pytest."),
];

const doc = new Document({
  creator: "Aryan Patel",
  title: "Do Insider Stock Purchases Predict Returns? Final Report",
  numbering: { config: [{ reference: "b", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•",
    alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 360, hanging: 240 } } } }] }] },
  styles: { default: { document: { run: { font: FONT, size: BODY } } } },
  sections: [{
    properties: { page: { size: { width: 12240, height: 15840 },
      margin: { top: 1080, bottom: 1080, left: 1080, right: 1080 } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER,
      children: [new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: 16, color: "666666" })] })] }) },
    children: body,
  }],
});
Packer.toBuffer(doc).then((buf) => {
  fs.writeFileSync(path.join(REPORTS, "Final_Report.docx"), buf);
  console.log("wrote Final_Report.docx");
});
