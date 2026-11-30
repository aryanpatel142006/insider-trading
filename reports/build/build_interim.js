// Builds reports/Interim_Report.docx from reports/stats.json and reports/narrative.json.
//   node reports/build/build_interim.js
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, ImageRun,
  WidthType, ShadingType, AlignmentType, BorderStyle, LevelFormat,
} = require("docx");

const REPORTS = path.resolve(__dirname, "..");
const S = JSON.parse(fs.readFileSync(path.join(REPORTS, "stats.json"), "utf8"));
const N = JSON.parse(fs.readFileSync(path.join(REPORTS, "narrative.json"), "utf8"));
const FONT = "Arial";
const BODY = 22;
const PAGE_W = 10240; // DXA between margins

const fmt = (n) => Number(n).toLocaleString("en-US");
const pct = (x, d = 1) => `${(100 * x).toFixed(d)}%`;

function runs(text, size = BODY) {
  return text.split(/(\*\*[^*]+\*\*)/).filter(Boolean).map((t) =>
    t.startsWith("**")
      ? new TextRun({ text: t.slice(2, -2), bold: true, font: FONT, size })
      : new TextRun({ text: t, font: FONT, size }));
}
const p = (text, opts = {}) => new Paragraph({ children: runs(text),
  spacing: { after: 100, line: 264 }, alignment: AlignmentType.JUSTIFIED, ...opts });
const h1 = (text) => new Paragraph({
  children: [new TextRun({ text, bold: true, font: FONT, size: 26, color: "1F3864" })],
  spacing: { before: 220, after: 80 }, keepNext: true,
  border: { bottom: { style: BorderStyle.SINGLE, size: 4, color: "8EA9DB", space: 1 } } });
const h2 = (text) => new Paragraph({
  children: [new TextRun({ text, bold: true, font: FONT, size: 23 })],
  spacing: { before: 140, after: 60 }, keepNext: true });
const bullet = (text) => new Paragraph({ children: runs(text), numbering: { reference: "b", level: 0 },
  spacing: { after: 50, line: 264 } });
const caption = (text) => new Paragraph({ children: [new TextRun({ text, italics: true, font: FONT, size: 18, color: "444444" })],
  alignment: AlignmentType.CENTER, spacing: { after: 160 } });

function pngSize(file) {
  const b = fs.readFileSync(file);
  return { w: b.readUInt32BE(16), h: b.readUInt32BE(20), data: b };
}
function figure(name, widthIn = 6.6) {
  const { w, h, data } = pngSize(path.join(REPORTS, "figures", name));
  const width = widthIn * 96;
  return new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 80, after: 40 }, keepNext: true,
    children: [new ImageRun({ type: "png", data, transformation: { width, height: Math.round(width * h / w) } })] });
}

const border = { style: BorderStyle.SINGLE, size: 4, color: "A6A6A6" };
function table(rows, widths, opts = {}) {
  const total = widths.reduce((a, b) => a + b, 0);
  return new Table({
    width: { size: total, type: WidthType.DXA }, columnWidths: widths,
    rows: rows.map((r, ri) => new TableRow({ tableHeader: ri === 0, children: r.map((t, i) =>
      new TableCell({
        width: { size: widths[i], type: WidthType.DXA },
        borders: { top: border, bottom: border, left: border, right: border },
        margins: { top: 30, bottom: 30, left: 80, right: 80 },
        shading: ri === 0 ? { type: ShadingType.CLEAR, fill: "D9E2F3", color: "auto" } : undefined,
        children: [new Paragraph({ alignment: i > 0 && opts.numeric ? AlignmentType.RIGHT : AlignmentType.LEFT,
          children: runs(ri === 0 ? `**${t}**` : String(t), 18) })],
      })) })),
  });
}

// ---------------------------------------------------------------- content
const st = Object.fromEntries((S.event_study_tests || []).map((r) => [r.group, r]));
const all = st["All purchases"];
const res = S.model_results || [];
const bt = S.backtest || [];

const body = [
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 40 },
    children: [new TextRun({ text: "Interim Report: Do Insider Stock Purchases Predict Returns?", bold: true, font: FONT, size: 30 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 20 },
    children: [new TextRun({ text: "CS 210 – Data Management for Data Science – Fall 2026", font: FONT, size: 20 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 160 },
    children: [new TextRun({ text: "Aryan Patel", font: FONT, size: 20, bold: true })] }),

  h1("1. Progress Summary"),
  p(N.summary),
  ...N.done.map(bullet),

  h1("2. Data Acquisition"),
  p(`**SEC Insider Transactions Data Sets.** I downloaded all 64 quarterly ZIP files from 2010 Q1 through 2025 Q4 from sec.gov (about 10 MB each). Each ZIP holds several tab-separated files; I use three of them: SUBMISSION (one row per filing), REPORTINGOWNER (who filed) and NONDERIV_TRANS (the stock transactions). Together they contain ${fmt(S.staging_submissions)} filings, ${fmt(S.staging_owners)} reporting-owner rows and ${fmt(S.staging_transactions)} transactions. The SEC requires every automated request to identify itself, so the downloader sends a User-Agent with my contact email and pauses between requests.`),
  p(`**Stock prices.** Daily prices come from Yahoo Finance through the yfinance library for every ticker that has at least one insider purchase (${fmt(S.event_tickers)} tickers), plus SPY as the market benchmark. Prices were found for ${fmt(S.price_tickers)} tickers (${fmt(S.price_rows)} rows); most of the rest belong to companies that were delisted or acquired, which Yahoo does not keep. Yahoo rate-limits large downloads, so the downloader includes SPY in every request as a canary: if SPY comes back empty, the batch is retried after a growing wait instead of being saved empty.`),
  p("**Fama-French factors and tickers.** Daily market, size, value and risk-free returns come from the Kenneth French Data Library, and the SEC’s company_tickers_exchange.json maps each company’s CIK number to its current ticker and exchange."),

  h1("3. Database Design"),
  p("The database is PostgreSQL 16. Raw files are first loaded with COPY into a separate staging schema where every column is text and nothing is changed, so any cleaning step can be re-run or audited against the original data. Cleaned data then goes into normalized tables with primary keys, foreign keys and CHECK constraints (Figure 1)."),
  figure("schema.png", 6.8),
  caption("Figure 1. Database schema. Arrows point from a foreign key to the table it references."),
  table([
    ["Table", "Rows", "Purpose"],
    ["filings", fmt(S.filings), "One row per Form 4 / 4/A filing; is_amendment is a generated column"],
    ["filing_owners", fmt(S.filing_owners), "Who filed; CEO/CFO flags parsed from the title with regular expressions"],
    ["transactions", fmt(S.transactions), "Every non-derivative transaction (code, shares, price, holdings after)"],
    ["companies / insiders", `${fmt(S.companies)} / ${fmt(S.insiders)}`, "Issuers (CIK, current ticker) and reporting owners"],
    ["purchase_events", fmt(S.purchase_events), "Open-market purchases of common stock, one event per filing"],
    ["daily_prices", fmt(S.price_rows), "Adjusted close, as-traded close (later splits undone) and volume"],
    ["trading_days / market_factors", fmt(S.trading_days), "Trading calendar built from SPY; Fama-French daily factors"],
    ["event_labels", fmt(S.events_with_outcome), "Entry/exit dates and 60-day return vs SPY for each event"],
    ["event_features (mat. view)", fmt(S.feature_rows), "One row per usable event: features + label"],
  ], [2600, 1500, 6140]),
  caption("Table 1. Main tables and their row counts."),
  p(`The whole database is ${S.db_size}. Indexes on (cik, filing_date), (insider_cik, filing_date), (ticker, trade_date) and the trading-day index keep the date-range joins fast. Features are computed in SQL: window functions (LAG, rolling STDDEV, MAX and AVG over ROWS frames) build a price_stats table of returns, volatility, distance from the 52-week high and dollar volume for every ticker and day, and LATERAL joins pick the latest value on or before each filing date. Correlated subqueries count cluster buying and compute each insider’s past success rate using only purchases whose 60-day outcome was already known on the filing date.`),

  h1("4. Cleaning and Transformation"),
  p("The main cleaning decisions were:"),
  bullet("**Form 4 only, no amendments.** Form 4/A amendments repeat transactions from the original filing, so they are kept in the filings table (flagged) but excluded from events."),
  bullet("**What counts as a purchase.** Transaction code P (open-market or private purchase), acquired, price above zero, and a security title containing “common” or “ordinary”."),
  bullet("**One event per filing.** A purchase is often reported as many small lots; all lots in one filing are merged (total shares, total value, average price). Joint filings by several owners (for example a fund and its manager) are merged and their role flags combined."),
  bullet("**Text and type cleanup.** Dates like “24-MAR-2010” are parsed in SQL; rows with malformed numbers are rejected by regular expressions; tabs, newlines and backslashes inside free-text fields are removed before COPY; blank company or insider names fall back to the SEC name or the CIK."),
  bullet("**Tickers.** Companies are matched to their current ticker through their CIK, which follows a company through name changes, and fall back to the symbol on the filing."),
  bullet("**Split adjustment.** yfinance prices are already adjusted for later stock splits, so to compare a reported purchase price with the market I rebuild the as-traded price by multiplying by every later split ratio."),
  bullet("**Timing.** The entry price is the close of the first trading day after the filing date (a filing can arrive after the close), so the study never assumes trading on information before it was public."),
  p("Table 2 shows how many rows survive each step."),
  table([
    ["Step", "Rows"],
    ["Raw transactions in staging (all forms and codes)", fmt(S.staging_transactions)],
    ["Clean Form 4 transactions", fmt(S.transactions)],
    ["Purchase transactions (code P)", fmt(S.purchase_transactions)],
    ["Purchase events (lots merged per filing, 2010–2025)", fmt(S.purchase_events)],
    ...S.filter_steps.map(([name, n]) => [name.charAt(0).toUpperCase() + name.slice(1), fmt(n)]),
  ], [7640, 2600], { numeric: true }),
  caption("Table 2. Rows remaining after each cleaning step. The last rows form the modeling dataset."),

  h1("5. Testing and Data Checks"),
  p("Two kinds of tests run with one pytest command. Unit tests check the pure functions with hand-computed examples: next-trading-day alignment for Fridays, weekends and holidays; abnormal return, drawdown, Sharpe ratio and precision-at-top-10%; the split reversal (a 4-for-1 split); the Fama-French file parser; and the CEO/CFO title regular expressions. The SQL checks in Table 3 run against the real database and must all return zero."),
  table([["Check", "Failures"], ...S.checks.map(([name, n]) => [name.charAt(0).toUpperCase() + name.slice(1), String(n)])],
    [8640, 1600], { numeric: true }),
  caption("Table 3. Database checks. The two leakage checks confirm that no feature uses information from after the filing date."),

  h1("6. Preliminary Results"),
  h2("Event study"),
  p(N.event_study),
  figure("car_path.png", 6.3),
  caption("Figure 2. Average cumulative return relative to SPY around insider purchases. Day 0 is the first close after the filing; values left of 0 show where the price was relative to that close."),
  h2("Models"),
  p(N.models),
  table([
    ["Model (test set, 2022–2025)", "ROC-AUC", "PR-AUC", "Precision, top 10%", "Base rate"],
    ...res.filter((r) => r.split === "test").map((r) => [r.model, Number(r.roc_auc).toFixed(3),
      Number(r.pr_auc).toFixed(3), pct(r.precision_top10), pct(r.base_rate)]),
  ], [4240, 1400, 1400, 1800, 1400], { numeric: true }),
  caption("Table 4. Test-set results. Base rate = share of purchases that beat SPY."),
  h2("Backtest"),
  p(N.backtest),
  table([
    ["Strategy (test period)", "Total return", "CAGR", "Sharpe", "Max drawdown", "FF3 alpha / yr"],
    ...bt.map((r) => [r.strategy, pct(r.total_return), pct(r.cagr), Number(r.sharpe).toFixed(2),
      pct(r.max_drawdown), `${pct(r.ff3_alpha_annual)} (t=${Number(r.ff3_alpha_t).toFixed(1)})`]),
  ], [3040, 1400, 1200, 1100, 1600, 1900], { numeric: true }),
  caption("Table 5. Backtest after a 0.1% trading cost per trade. Alpha is from a Fama-French three-factor regression."),

  h1("7. Changes Since the Proposal"),
  ...N.changes.map(bullet),

  h1("8. Remaining Work (through Dec 8)"),
  ...N.remaining.map(bullet),
  p("**Code.** Everything is in one repository: sql/ (schema, transform, events, labels, features, checks), src/ (download, load, event study, EDA, training, backtest), tests/, app/ (Streamlit) and run_all.py, which runs the pipeline end to end and can resume from any step.", { spacing: { before: 120, after: 100, line: 264 }, alignment: AlignmentType.JUSTIFIED }),
];

const doc = new Document({
  creator: "Aryan Patel",
  title: "Interim Report: Do Insider Stock Purchases Predict Returns?",
  numbering: { config: [{ reference: "b", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•",
    alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 360, hanging: 240 } } } }] }] },
  styles: { default: { document: { run: { font: FONT, size: BODY } } } },
  sections: [{ properties: { page: { size: { width: 12240, height: 15840 },
    margin: { top: 1080, bottom: 1080, left: 1000, right: 1000 } } }, children: body }],
});
Packer.toBuffer(doc).then((buf) => {
  fs.writeFileSync(path.join(REPORTS, "Interim_Report.docx"), buf);
  console.log("wrote Interim_Report.docx");
});
