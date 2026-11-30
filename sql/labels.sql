-- Outcome of each purchase event.
-- Entry: close of the first trading day AFTER the filing date (the filing may arrive after the
-- close, so the filing day itself is not tradable for an outside investor).
-- Exit: close 60 trading days after entry. Abnormal return = stock return - SPY return.

DROP TABLE IF EXISTS event_labels CASCADE;

CREATE TABLE event_labels AS
WITH e AS (
    SELECT pe.event_id, pe.ticker, pe.filing_date, pe.last_trans_date, pe.avg_price,
           (SELECT min(day_idx) FROM trading_days td WHERE td.trade_date > pe.filing_date) AS entry_idx
    FROM purchase_events pe
    WHERE pe.ticker IS NOT NULL
)
SELECT e.event_id,
       en.trade_date                         AS entry_date,
       en.adj_close                          AS entry_px,
       en.raw_close                          AS entry_raw,
       ex.trade_date                         AS exit_date,
       ex.adj_close                          AS exit_px,
       ex.adj_close / en.adj_close - 1       AS ret,
       s_ex.adj_close / s_en.adj_close - 1   AS spy_ret,
       (ex.adj_close / en.adj_close) - (s_ex.adj_close / s_en.adj_close) AS abn_ret,
       tr.raw_close                          AS trade_day_raw
FROM e
JOIN trading_days td_en ON td_en.day_idx = e.entry_idx
JOIN trading_days td_ex ON td_ex.day_idx = e.entry_idx + 60
-- the stock's own entry price: first close on or within 5 days after the entry day
JOIN LATERAL (
    SELECT trade_date, adj_close, raw_close FROM daily_prices p
    WHERE p.ticker = e.ticker AND p.trade_date BETWEEN td_en.trade_date AND td_en.trade_date + 5
    ORDER BY trade_date LIMIT 1) en ON true
-- exit: last close on or before the exit day, but not more than 10 days stale (else delisted)
LEFT JOIN LATERAL (
    SELECT trade_date, adj_close FROM daily_prices p
    WHERE p.ticker = e.ticker AND p.trade_date BETWEEN td_ex.trade_date - 10 AND td_ex.trade_date
    ORDER BY trade_date DESC LIMIT 1) ex ON true
JOIN daily_prices s_en ON s_en.ticker = 'SPY' AND s_en.trade_date = en.trade_date
LEFT JOIN daily_prices s_ex ON s_ex.ticker = 'SPY' AND s_ex.trade_date = ex.trade_date
-- close on the (last) trade date, to sanity-check the reported purchase price
LEFT JOIN LATERAL (
    SELECT raw_close FROM daily_prices p
    WHERE p.ticker = e.ticker AND p.trade_date BETWEEN e.last_trans_date - 5 AND e.last_trans_date
    ORDER BY trade_date DESC LIMIT 1) tr ON true;

ALTER TABLE event_labels ADD PRIMARY KEY (event_id);
ALTER TABLE event_labels ADD FOREIGN KEY (event_id) REFERENCES purchase_events(event_id);
ANALYZE event_labels;
