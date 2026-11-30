"""Download daily Fama-French 3 factors from the Kenneth French Data Library."""
import io
import sys
import zipfile
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import RAW_FACTORS

URL = ("https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
       "F-F_Research_Data_Factors_daily_CSV.zip")


def parse(text):
    """The CSV has a text preamble and a copyright footer; keep only YYYYMMDD rows."""
    rows = [line.split(",") for line in text.splitlines()
            if line[:8].strip().isdigit() and len(line.split(",")) == 5]
    df = pd.DataFrame(rows, columns=["date", "mkt_rf", "smb", "hml", "rf"])
    df["trade_date"] = pd.to_datetime(df["date"].str.strip(), format="%Y%m%d").dt.date
    for c in ["mkt_rf", "smb", "hml", "rf"]:
        df[c] = df[c].astype(float) / 100  # file is in percent
    return df[["trade_date", "mkt_rf", "smb", "hml", "rf"]]


def main():
    RAW_FACTORS.mkdir(parents=True, exist_ok=True)
    r = requests.get(URL, timeout=60)
    r.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        text = z.read(z.namelist()[0]).decode("latin-1")
    df = parse(text)
    df.to_csv(RAW_FACTORS / "ff3_daily.csv", index=False)
    print(len(df), "days,", df["trade_date"].min(), "to", df["trade_date"].max())


if __name__ == "__main__":
    main()
