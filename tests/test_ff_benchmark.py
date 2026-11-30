import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.ff_benchmark import EST_START, HORIZON, expected_returns


def synthetic(n=600, seed=0):
    rng = np.random.default_rng(seed)
    F = {"mkt_rf": rng.normal(0.0004, 0.01, n), "smb": rng.normal(0, 0.005, n),
         "hml": rng.normal(0, 0.005, n), "rf": np.full(n, 0.0001)}
    return F


def test_recovers_loadings_and_expected_return():
    F = synthetic()
    b = (1.5, 0.5, -0.3)
    r = F["rf"] + b[0] * F["mkt_rf"] + b[1] * F["smb"] + b[2] * F["hml"]
    e = 400
    exp, betas = expected_returns(pd.DataFrame({"entry_idx": [e]}), r, F)
    assert np.allclose(betas[0], b)
    h = slice(e + 1, e + HORIZON + 1)
    assert np.isclose(exp[0], np.prod(1 + r[h]) - 1)


def test_skips_events_without_enough_history():
    F = synthetic()
    r = F["rf"] + F["mkt_rf"]
    r[: 400 + EST_START + 150] = np.nan      # only ~90 returns left in the estimation window
    exp, _ = expected_returns(pd.DataFrame({"entry_idx": [400]}), r, F)
    assert np.isnan(exp[0])
