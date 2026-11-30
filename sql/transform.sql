-- Clean staging rows into the normalized tables.
-- Only Forms 4 and 4/A are used: they report transactions within two business days.

TRUNCATE companies, insiders, filings, filing_owners, transactions CASCADE;

-- One current ticker per CIK from the SEC mapping; prefer major exchanges, then the shortest symbol.
CREATE TEMP TABLE sec_ticker AS
SELECT DISTINCT ON (cik::bigint) cik::bigint AS cik, upper(ticker) AS ticker, exchange, name
FROM staging.company_tickers
WHERE ticker <> '' AND cik ~ '^[0-9]+$'
ORDER BY cik::bigint, (exchange IN ('NYSE', 'Nasdaq')) DESC, length(ticker), ticker;

CREATE TEMP TABLE sub AS
SELECT DISTINCT ON (accession_number)
       accession_number,
       to_date(filing_date, 'DD-MON-YYYY')      AS filing_date,
       to_date(period_of_report, 'DD-MON-YYYY') AS period_of_report,
       document_type,
       issuer_cik::bigint                      AS cik,
       nullif(trim(issuer_name), '')           AS issuer_name,
       nullif(upper(trim(issuer_symbol)), '')  AS issuer_symbol
FROM staging.submission
WHERE document_type IN ('4', '4/A') AND issuer_cik ~ '^[0-9]+$'
ORDER BY accession_number, source_quarter DESC;

-- Companies: latest reported name/symbol, overridden by the SEC's current ticker when known.
INSERT INTO companies (cik, name, ticker, exchange)
SELECT l.cik, coalesce(l.issuer_name, t.name, 'CIK ' || l.cik), coalesce(t.ticker, l.issuer_symbol),
       t.exchange
FROM (SELECT DISTINCT ON (cik) cik, issuer_name, issuer_symbol
      FROM sub ORDER BY cik, (issuer_name IS NULL), filing_date DESC) l
LEFT JOIN sec_ticker t USING (cik);

INSERT INTO filings (accession_number, cik, filing_date, period_of_report, document_type)
SELECT accession_number, cik, filing_date, period_of_report, document_type FROM sub;

INSERT INTO insiders (insider_cik, name)
SELECT DISTINCT ON (o.owner_cik::bigint) o.owner_cik::bigint,
       coalesce(nullif(trim(o.owner_name), ''), 'CIK ' || o.owner_cik)
FROM staging.reporting_owner o
JOIN sub s USING (accession_number)
WHERE o.owner_cik ~ '^[0-9]+$'
ORDER BY o.owner_cik::bigint, (nullif(trim(o.owner_name), '') IS NULL), s.filing_date DESC;

INSERT INTO filing_owners (accession_number, insider_cik, is_director, is_officer, is_ten_pct,
                           is_ceo, is_cfo, title)
SELECT DISTINCT ON (o.accession_number, o.owner_cik::bigint)
       o.accession_number, o.owner_cik::bigint,
       coalesce(o.relationship ILIKE '%director%', false),
       coalesce(o.relationship ILIKE '%officer%', false),
       coalesce(o.relationship ILIKE '%tenpercent%', false),
       coalesce(o.title ~* '(chief executive|\mceo\M)', false),
       coalesce(o.title ~* '(chief financial|\mcfo\M)', false),
       nullif(trim(o.title), '')
FROM staging.reporting_owner o
JOIN sub s USING (accession_number)
WHERE o.owner_cik ~ '^[0-9]+$'
ORDER BY o.accession_number, o.owner_cik::bigint;

INSERT INTO transactions (trans_sk, accession_number, security_title, trans_date, trans_code, shares, price,
                          acquired_disposed, shares_owned_after, direct_indirect)
SELECT DISTINCT ON (t.accession_number, t.trans_sk::bigint)
       t.trans_sk::bigint, t.accession_number, nullif(trim(t.security_title), ''),
       to_date(t.trans_date, 'DD-MON-YYYY'),
       t.trans_code,
       t.shares::numeric,
       nullif(t.price, '')::numeric,
       nullif(t.acquired_disposed, ''),
       nullif(t.shares_owned_after, '')::numeric,
       nullif(t.direct_indirect, '')
FROM staging.nonderiv_trans t
JOIN sub s USING (accession_number)
WHERE t.trans_sk ~ '^[0-9]+$'
  AND t.trans_code ~ '^[A-Z]$'
  AND t.shares ~ '^[0-9]*\.?[0-9]+$' AND t.shares::numeric > 0
  AND (t.price = '' OR t.price ~ '^[0-9]*\.?[0-9]+$')
  AND (t.shares_owned_after = '' OR t.shares_owned_after ~ '^[0-9]*\.?[0-9]+$')
  AND t.acquired_disposed IN ('A', 'D', '')
  AND t.trans_date ~ '^[0-9]{2}-[A-Z]{3}-[0-9]{4}$'
ORDER BY t.accession_number, t.trans_sk::bigint, t.source_quarter DESC;

ANALYZE companies; ANALYZE insiders; ANALYZE filings; ANALYZE filing_owners; ANALYZE transactions;
