-- Data quality and leakage checks. Each row is a check; `failures` must be 0.
SELECT 'duplicate accession numbers in filings' AS check_name,
       count(*) - count(DISTINCT accession_number) AS failures FROM filings
UNION ALL
SELECT 'transactions pointing to a missing filing',
       count(*) FROM transactions t LEFT JOIN filings f USING (accession_number)
       WHERE f.accession_number IS NULL
UNION ALL
SELECT 'events with more than one row per filing',
       count(*) - count(DISTINCT accession_number) FROM purchase_events
UNION ALL
SELECT 'events filed before their trade date',
       count(*) FROM purchase_events WHERE filing_date < last_trans_date
UNION ALL
SELECT 'non-positive prices',
       count(*) FROM daily_prices WHERE adj_close <= 0 OR raw_close <= 0
UNION ALL
SELECT 'entry date not after filing date (look-ahead)',
       count(*) FROM event_labels l JOIN purchase_events e USING (event_id)
       WHERE l.entry_date <= e.filing_date
UNION ALL
SELECT 'exit date not after entry date',
       count(*) FROM event_labels WHERE exit_date <= entry_date
UNION ALL
SELECT 'insider track record uses an outcome not yet known (leakage)',
       count(*) FROM event_features f
       JOIN purchase_events o ON o.insider_cik = f.insider_cik
       JOIN event_labels l ON l.event_id = o.event_id
       WHERE f.insider_hit_rate IS NOT NULL AND o.filing_date < f.filing_date
         AND l.exit_date > f.filing_date
         -- such events exist, but must not be counted: recompute the hit rate without them
         AND f.insider_hit_rate IS DISTINCT FROM (
             SELECT avg((l2.abn_ret > 0)::int) FROM purchase_events o2
             JOIN event_labels l2 USING (event_id)
             WHERE o2.insider_cik = f.insider_cik AND l2.exit_date <= f.filing_date
               AND l2.abn_ret IS NOT NULL)
UNION ALL
SELECT 'stock features dated after the filing (leakage)',
       count(*) FROM event_features f
       WHERE NOT EXISTS (SELECT 1 FROM price_stats p
                         WHERE p.ticker = f.ticker AND p.trade_date <= f.filing_date)
UNION ALL
SELECT 'every SPY trading day has a market factor row (through factor end)',
       count(*) FROM trading_days t LEFT JOIN market_factors m USING (trade_date)
       WHERE m.trade_date IS NULL
         AND t.trade_date <= (SELECT max(trade_date) FROM market_factors)
         AND t.trade_date >= (SELECT min(trade_date) FROM market_factors);
