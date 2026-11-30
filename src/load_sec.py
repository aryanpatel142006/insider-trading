"""Load the raw SEC quarterly files into staging tables, untouched (all columns as text)."""
import json
import sys
import time
import zipfile
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import RAW_SEC, sec_user_agent
from src.db import connect, copy_df, run_sql_file

FILES = {
    "SUBMISSION.tsv": ("staging.submission", {
        "ACCESSION_NUMBER": "accession_number", "FILING_DATE": "filing_date",
        "PERIOD_OF_REPORT": "period_of_report", "DOCUMENT_TYPE": "document_type",
        "ISSUERCIK": "issuer_cik", "ISSUERNAME": "issuer_name",
        "ISSUERTRADINGSYMBOL": "issuer_symbol"}),
    "REPORTINGOWNER.tsv": ("staging.reporting_owner", {
        "ACCESSION_NUMBER": "accession_number", "RPTOWNERCIK": "owner_cik",
        "RPTOWNERNAME": "owner_name", "RPTOWNER_RELATIONSHIP": "relationship",
        "RPTOWNER_TITLE": "title"}),
    "NONDERIV_TRANS.tsv": ("staging.nonderiv_trans", {
        "ACCESSION_NUMBER": "accession_number", "NONDERIV_TRANS_SK": "trans_sk",
        "SECURITY_TITLE": "security_title", "TRANS_DATE": "trans_date",
        "TRANS_CODE": "trans_code", "TRANS_SHARES": "shares",
        "TRANS_PRICEPERSHARE": "price", "TRANS_ACQUIRED_DISP_CD": "acquired_disposed",
        "SHRS_OWND_FOLWNG_TRANS": "shares_owned_after",
        "DIRECT_INDIRECT_OWNERSHIP": "direct_indirect"}),
}


def load_quarter(conn, path):
    quarter = path.name.split("_")[0]
    with zipfile.ZipFile(path) as z:
        for member, (table, cols) in FILES.items():
            with z.open(member) as f:
                df = pd.read_csv(f, sep="\t", dtype=str, usecols=list(cols),
                                 quoting=3, on_bad_lines="warn", encoding_errors="replace")
            df = df.rename(columns=cols)[list(cols.values())]
            df["source_quarter"] = quarter
            copy_df(conn, df, table)
    return quarter


def load_company_tickers(conn):
    url = "https://www.sec.gov/files/company_tickers_exchange.json"
    cache = RAW_SEC / "company_tickers_exchange.json"
    if not cache.exists():
        for attempt in range(5):
            try:
                r = requests.get(url, headers={"User-Agent": sec_user_agent()}, timeout=60)
                r.raise_for_status()
                cache.write_bytes(r.content)
                break
            except requests.RequestException as e:
                print("retrying ticker list:", e, flush=True)
                time.sleep(10 * (attempt + 1))
    js = json.loads(cache.read_text())
    df = pd.DataFrame(js["data"], columns=js["fields"]).rename(columns={"cik": "cik"})
    df = df[["cik", "ticker", "name", "exchange"]].astype(str)
    copy_df(conn, df, "staging.company_tickers")
    return len(df)


def main():
    run_sql_file("schema.sql")
    with connect() as conn:
        for path in sorted(RAW_SEC.glob("*_form345.zip")):
            print("loaded", load_quarter(conn, path), flush=True)
        print("company tickers:", load_company_tickers(conn))


if __name__ == "__main__":
    main()
