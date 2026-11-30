import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.download_factors import parse
from src.download_prices import raw_close_from_splits
from src.download_sec import quarters


def test_quarters_wraps_year():
    assert list(quarters((2010, 3), (2011, 2))) == ["2010q3", "2010q4", "2011q1", "2011q2"]


def test_raw_close_undoes_later_split():
    # A 4-for-1 split on day 3: the split-adjusted close before it is 1/4 of what traded.
    close = pd.Series([100.0, 101.0, 25.5, 26.0])
    splits = pd.Series([0.0, 0.0, 4.0, 0.0])
    assert raw_close_from_splits(close, splits).tolist() == [400.0, 404.0, 25.5, 26.0]


def test_raw_close_two_splits():
    close = pd.Series([10.0, 10.0, 10.0])
    splits = pd.Series([0.0, 2.0, 3.0])
    assert raw_close_from_splits(close, splits).tolist() == [60.0, 30.0, 10.0]


def test_factor_file_parse_skips_preamble_and_footer():
    text = ("This file was created by ...\n\n,Mkt-RF,SMB,HML,RF\n"
            "20240102,  -0.71,  -0.32,   0.71,  0.021\n"
            "20240103,  -1.04,  -0.80,   0.24,  0.021\n\nCopyright 2025 Kenneth R. French\n")
    df = parse(text)
    assert len(df) == 2
    assert df["mkt_rf"].iloc[0] == pytest.approx(-0.0071)
    assert str(df["trade_date"].iloc[1]) == "2024-01-03"
