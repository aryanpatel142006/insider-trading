import datetime as dt
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.metrics import (abnormal_return, annualized_sharpe, cagr, entry_date, max_drawdown,
                         precision_at_top)

# Trading days around Thanksgiving 2025 (Thu 11/27 market closed) and a weekend.
CAL = [dt.date(2025, 11, d) for d in (21, 24, 25, 26, 28)] + [dt.date(2025, 12, 1)]


def test_entry_is_next_trading_day_not_same_day():
    assert entry_date(dt.date(2025, 11, 24), CAL) == dt.date(2025, 11, 25)


def test_friday_filing_enters_monday():
    assert entry_date(dt.date(2025, 11, 21), CAL) == dt.date(2025, 11, 24)


def test_weekend_filing_enters_monday():
    assert entry_date(dt.date(2025, 11, 22), CAL) == dt.date(2025, 11, 24)


def test_holiday_is_skipped():
    assert entry_date(dt.date(2025, 11, 26), CAL) == dt.date(2025, 11, 28)


def test_filing_after_calendar_end():
    assert entry_date(dt.date(2025, 12, 1), CAL) is None


def test_abnormal_return_hand_computed():
    # stock 50 -> 54 (+8%), market 400 -> 408 (+2%): beats the market by 6 points
    assert abnormal_return(50, 54, 400, 408) == pytest.approx(0.06)


def test_max_drawdown():
    assert max_drawdown([1.0, 1.2, 0.9, 1.1, 1.3]) == pytest.approx(0.9 / 1.2 - 1)


def test_sharpe_constant_returns_is_nan():
    assert np.isnan(annualized_sharpe([0.001] * 10))


def test_sharpe_sign():
    r = pd.Series([0.01, -0.005, 0.012, 0.0, 0.004])
    assert annualized_sharpe(r) > 0
    assert annualized_sharpe(-r) < 0


def test_cagr_one_year_double():
    assert cagr([1.0, 2.0], 252) == pytest.approx(1.0)


def test_precision_at_top():
    y = [1, 0, 1, 0, 0, 0, 0, 0, 0, 1]
    s = [0.9, 0.8, 0.7, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.2]
    assert precision_at_top(y, s, frac=0.2) == pytest.approx(0.5)
