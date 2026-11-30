-- Insider purchase study: PostgreSQL schema.
-- Raw SEC files land in staging tables (all text, untouched); cleaned rows go into the
-- normalized tables below via sql/transform.sql.

DROP SCHEMA IF EXISTS staging CASCADE;
CREATE SCHEMA staging;

CREATE TABLE staging.submission (
    accession_number   text,
    filing_date        text,
    period_of_report   text,
    document_type      text,
    issuer_cik         text,
    issuer_name        text,
    issuer_symbol      text,
    source_quarter     text
);

CREATE TABLE staging.reporting_owner (
    accession_number   text,
    owner_cik          text,
    owner_name         text,
    relationship       text,
    title              text,
    source_quarter     text
);

CREATE TABLE staging.nonderiv_trans (
    accession_number   text,
    trans_sk           text,
    security_title     text,
    trans_date         text,
    trans_code         text,
    shares             text,
    price              text,
    acquired_disposed  text,
    shares_owned_after text,
    direct_indirect    text,
    source_quarter     text
);

CREATE TABLE staging.company_tickers (
    cik      text,
    ticker   text,
    name     text,
    exchange text
);

-- ---------------------------------------------------------------- core tables

DROP TABLE IF EXISTS event_labels, purchase_events, transactions, filing_owners,
    filings, insiders, daily_prices, market_factors, trading_days, companies CASCADE;

CREATE TABLE companies (
    cik       bigint PRIMARY KEY,
    name      text NOT NULL,
    ticker    text,               -- current ticker (SEC mapping), else latest reported symbol
    exchange  text,
    sic       integer
);

CREATE TABLE insiders (
    insider_cik bigint PRIMARY KEY,
    name        text NOT NULL
);

CREATE TABLE filings (
    accession_number text PRIMARY KEY,
    cik              bigint NOT NULL REFERENCES companies(cik),
    filing_date      date   NOT NULL,
    period_of_report date,
    document_type    text   NOT NULL,
    is_amendment     boolean GENERATED ALWAYS AS (document_type LIKE '%/A') STORED
);

-- A filing can list more than one reporting owner (joint filings).
CREATE TABLE filing_owners (
    accession_number text   NOT NULL REFERENCES filings(accession_number),
    insider_cik      bigint NOT NULL REFERENCES insiders(insider_cik),
    is_director      boolean NOT NULL,
    is_officer       boolean NOT NULL,
    is_ten_pct       boolean NOT NULL,
    is_ceo           boolean NOT NULL,
    is_cfo           boolean NOT NULL,
    title            text,
    PRIMARY KEY (accession_number, insider_cik)
);

CREATE TABLE transactions (
    trans_id           bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    trans_sk           bigint NOT NULL,           -- SEC's row key within the filing data set
    accession_number   text NOT NULL REFERENCES filings(accession_number),
    security_title     text,
    trans_date         date NOT NULL,
    trans_code         char(1) NOT NULL,
    shares             numeric NOT NULL CHECK (shares > 0),
    price              numeric CHECK (price >= 0),
    acquired_disposed  char(1) CHECK (acquired_disposed IN ('A', 'D')),
    shares_owned_after numeric CHECK (shares_owned_after >= 0),
    direct_indirect    char(1),
    UNIQUE (accession_number, trans_sk)
);

CREATE TABLE trading_days (
    trade_date date PRIMARY KEY,
    day_idx    integer NOT NULL UNIQUE    -- 0, 1, 2, ... in calendar order
);

CREATE TABLE daily_prices (
    ticker     text    NOT NULL,
    trade_date date    NOT NULL,
    adj_close  double precision NOT NULL CHECK (adj_close > 0),
    raw_close  double precision CHECK (raw_close > 0),   -- as traded that day (undoes later splits)
    volume     bigint,
    PRIMARY KEY (ticker, trade_date)
);

CREATE TABLE market_factors (
    trade_date date PRIMARY KEY,
    mkt_rf     double precision NOT NULL,
    smb        double precision NOT NULL,
    hml        double precision NOT NULL,
    rf         double precision NOT NULL
);

CREATE INDEX ON filings (cik, filing_date);
CREATE INDEX ON filing_owners (insider_cik);
CREATE INDEX ON transactions (accession_number);
CREATE INDEX ON transactions (trans_code);
CREATE INDEX ON daily_prices (trade_date);
