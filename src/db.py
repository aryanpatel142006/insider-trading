"""Small helpers around psycopg for running SQL files and bulk loading DataFrames."""
import io
import sys
from pathlib import Path

import pandas as pd
import psycopg

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import DB_URL, ROOT


def connect():
    return psycopg.connect(DB_URL, autocommit=True)


def run_sql_file(name, conn=None):
    sql = (ROOT / "sql" / name).read_text()
    own = conn is None
    conn = conn or connect()
    try:
        conn.execute(sql)
    finally:
        if own:
            conn.close()


def copy_df(conn, df, table):
    """Bulk load a DataFrame with COPY (columns must match the table's column order)."""
    df = df.copy()
    for c in [c for c in df.columns if pd.api.types.is_string_dtype(df[c])]:
        # COPY text format treats tabs, newlines and backslashes specially.
        df[c] = df[c].str.replace(r"[\t\r\n\\]", " ", regex=True)
    buf = io.StringIO()
    df.to_csv(buf, index=False, header=False, sep="\t", na_rep="\\N")
    buf.seek(0)
    cols = ", ".join(df.columns)
    with conn.cursor() as cur:
        with cur.copy(f"COPY {table} ({cols}) FROM STDIN WITH (FORMAT text)") as copy:
            while data := buf.read(1 << 20):
                copy.write(data)


def read_sql(query, params=None):
    with connect() as conn:
        cur = conn.execute(query, params)
        cols = [d.name for d in cur.description]
        return pd.DataFrame(cur.fetchall(), columns=cols)
