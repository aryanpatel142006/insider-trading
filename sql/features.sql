-- Model features. Every feature uses only information available on the filing date:
-- prices up to the last close on or before the filing date, and other filings filed on or
-- before that date. The leakage check in sql/checks.sql verifies this.

-- 1. Rolling price statistics per ticker (window functions over each ticker's history).
DROP TABLE IF EXISTS price_stats CASCADE;
CREATE TABLE price_stats AS
WITH r AS (
    SELECT ticker, trade_date, adj_close, raw_close, volume,
           ln(adj_close / lag(adj_close) OVER w) AS log_ret
    FROM daily_prices
    WINDOW w AS (PARTITION BY ticker ORDER BY trade_date)
)
SELECT ticker, trade_date, adj_close, raw_close,
       adj_close / lag(adj_close, 21)  OVER w - 1                       AS ret_21,
       adj_close / lag(adj_close, 63)  OVER w - 1                       AS ret_63,
       adj_close / lag(adj_close, 126) OVER w - 1                       AS ret_126,
       stddev_samp(log_ret) OVER (w ROWS BETWEEN 62 PRECEDING AND CURRENT ROW) * sqrt(252) AS vol_63,
       adj_close / max(adj_close) OVER (w ROWS BETWEEN 251 PRECEDING AND CURRENT ROW) - 1 AS dist_52w_high,
       avg(raw_close * volume) OVER (w ROWS BETWEEN 19 PRECEDING AND CURRENT ROW)       AS dollar_vol_20,
       count(*) OVER (w ROWS BETWEEN 251 PRECEDING AND CURRENT ROW)                     AS n_days_252
FROM r
WINDOW w AS (PARTITION BY ticker ORDER BY trade_date);
ALTER TABLE price_stats ADD PRIMARY KEY (ticker, trade_date);
ANALYZE price_stats;

-- 2. One row per usable event: features + label.
DROP MATERIALIZED VIEW IF EXISTS event_features;
CREATE MATERIALIZED VIEW event_features AS
WITH base AS (
    SELECT e.*, l.entry_date, l.exit_date, l.entry_raw, l.ret, l.spy_ret, l.abn_ret,
           l.trade_day_raw
    FROM purchase_events e
    JOIN event_labels l USING (event_id)
    WHERE l.abn_ret IS NOT NULL
)
SELECT b.event_id, b.accession_number, b.cik, b.ticker, b.insider_cik,
       b.filing_date, b.entry_date, b.exit_date,
       -- who bought
       b.is_ceo::int AS is_ceo, b.is_cfo::int AS is_cfo, b.is_director::int AS is_director,
       b.is_officer::int AS is_officer, b.is_ten_pct::int AS is_ten_pct, b.n_owners,
       -- how much
       ln(b.value)                                   AS log_value,
       b.n_trades,
       CASE WHEN b.shares_owned_after IS NULL THEN NULL
            WHEN b.shares_owned_after - b.shares <= 0 THEN 10          -- brand-new position
            ELSE least(b.shares / (b.shares_owned_after - b.shares), 10) END AS pct_holdings_increase,
       (b.filing_date - b.last_trans_date)           AS filing_lag_days,
       (b.last_trans_date - b.first_trans_date)      AS trade_span_days,
       -- cluster buying: other insiders at the same company in the last 30 days
       (SELECT count(DISTINCT o.insider_cik) FROM purchase_events o
         WHERE o.cik = b.cik AND o.insider_cik <> b.insider_cik
           AND o.filing_date BETWEEN b.filing_date - 30 AND b.filing_date) AS cluster_30d,
       (SELECT count(*) FROM purchase_events o
         WHERE o.cik = b.cik AND o.filing_date >= b.filing_date - 365
           AND o.filing_date < b.filing_date)                               AS company_buys_365d,
       -- insider track record: only earlier buys whose 60-day outcome was already known
       (SELECT count(*) FROM purchase_events o
         WHERE o.insider_cik = b.insider_cik AND o.filing_date < b.filing_date) AS insider_prior_buys,
       (SELECT count(*) FROM purchase_events o
         WHERE o.insider_cik = b.insider_cik AND o.cik = b.cik
           AND o.filing_date >= b.filing_date - 30 AND o.filing_date < b.filing_date) AS insider_buys_30d,
       -- "routine" insider (Cohen, Malloy & Pomorski 2012): bought in this same calendar
       -- month in each of the previous three years
       ((SELECT count(DISTINCT extract(year FROM o.filing_date)) FROM purchase_events o
          WHERE o.insider_cik = b.insider_cik
            AND extract(month FROM o.filing_date) = extract(month FROM b.filing_date)
            AND extract(year FROM o.filing_date) BETWEEN extract(year FROM b.filing_date) - 3
                                                    AND extract(year FROM b.filing_date) - 1) = 3)::int
                                                     AS insider_routine,
       tr.hit_rate                                   AS insider_hit_rate,
       tr.avg_abn                                    AS insider_avg_abn,
       -- the stock, as of the last close on or before the filing date
       ps.ret_21, ps.ret_63, ps.ret_126, ps.vol_63, ps.dist_52w_high,
       ln(nullif(ps.dollar_vol_20, 0))               AS log_dollar_vol,
       ln(ps.raw_close)                              AS log_price,
       b.avg_price / nullif(b.trade_day_raw, 0)      AS price_ratio,   -- reported vs market price
       ps.n_days_252,
       -- the market
       spy.ret_21                                    AS spy_ret_21,
       spy.ret_63                                    AS spy_ret_63,
       -- outcome
       b.entry_raw, b.ret, b.spy_ret, b.abn_ret,
       (b.abn_ret > 0)::int                          AS label
FROM base b
JOIN LATERAL (
    SELECT * FROM price_stats p
    WHERE p.ticker = b.ticker AND p.trade_date <= b.filing_date
    ORDER BY p.trade_date DESC LIMIT 1) ps ON true
JOIN LATERAL (
    SELECT * FROM price_stats p
    WHERE p.ticker = 'SPY' AND p.trade_date <= b.filing_date
    ORDER BY p.trade_date DESC LIMIT 1) spy ON true
LEFT JOIN LATERAL (
    SELECT avg((l2.abn_ret > 0)::int) AS hit_rate, avg(l2.abn_ret) AS avg_abn
    FROM purchase_events o JOIN event_labels l2 USING (event_id)
    WHERE o.insider_cik = b.insider_cik AND l2.exit_date <= b.filing_date
      AND l2.abn_ret IS NOT NULL) tr ON true
WHERE ps.trade_date >= b.filing_date - 10;   -- skip stocks with no recent price before the filing

CREATE UNIQUE INDEX ON event_features (event_id);
CREATE INDEX ON event_features (filing_date);
