-- One purchase event per Form 4 filing: all open-market purchases of common stock
-- reported in that filing, merged together. Amendments (4/A) are excluded because they
-- repeat transactions already reported in the original filing.

DROP TABLE IF EXISTS purchase_events CASCADE;

CREATE TABLE purchase_events AS
WITH buys AS (
    SELECT t.accession_number, f.cik, f.filing_date, t.trans_date,
           t.shares, t.price, t.shares_owned_after
    FROM transactions t
    JOIN filings f USING (accession_number)
    WHERE t.trans_code = 'P'
      AND t.acquired_disposed = 'A'
      AND t.price > 0
      AND NOT f.is_amendment
      AND t.security_title ~* '(common|ordinary)'
      AND f.filing_date BETWEEN DATE '2010-01-01' AND DATE '2025-12-31'
),
per_filing AS (
    SELECT accession_number, cik, filing_date,
           min(trans_date)                      AS first_trans_date,
           max(trans_date)                      AS last_trans_date,
           count(*)                             AS n_trades,
           sum(shares)                          AS shares,
           sum(shares * price)                  AS value,
           sum(shares * price) / sum(shares)    AS avg_price,
           max(shares_owned_after)              AS shares_owned_after
    FROM buys
    GROUP BY accession_number, cik, filing_date
),
owners AS (
    SELECT accession_number,
           min(insider_cik)   AS insider_cik,
           count(*)           AS n_owners,
           bool_or(is_ceo)      AS is_ceo,
           bool_or(is_cfo)      AS is_cfo,
           bool_or(is_director) AS is_director,
           bool_or(is_officer)  AS is_officer,
           bool_or(is_ten_pct)  AS is_ten_pct
    FROM filing_owners
    GROUP BY accession_number
)
SELECT row_number() OVER (ORDER BY p.filing_date, p.accession_number) AS event_id,
       p.*, c.ticker, o.insider_cik, o.n_owners,
       o.is_ceo, o.is_cfo, o.is_director, o.is_officer, o.is_ten_pct
FROM per_filing p
JOIN owners o USING (accession_number)
JOIN companies c USING (cik)
WHERE p.filing_date >= p.last_trans_date                 -- a filing cannot precede its trade
  AND p.filing_date - p.first_trans_date <= 365;         -- drop obviously broken dates

ALTER TABLE purchase_events ADD PRIMARY KEY (event_id);
ALTER TABLE purchase_events ADD CONSTRAINT pe_accession UNIQUE (accession_number);
ALTER TABLE purchase_events ADD FOREIGN KEY (accession_number) REFERENCES filings(accession_number);
ALTER TABLE purchase_events ADD FOREIGN KEY (cik) REFERENCES companies(cik);
ALTER TABLE purchase_events ADD FOREIGN KEY (insider_cik) REFERENCES insiders(insider_cik);
CREATE INDEX ON purchase_events (cik, filing_date);
CREATE INDEX ON purchase_events (insider_cik, filing_date);
CREATE INDEX ON purchase_events (ticker);
ANALYZE purchase_events;
