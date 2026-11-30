"""Follow-ups to the chosen model: probability calibration and smaller feature sets.

Calibration: LightGBM is trained with class weighting, so its scores are not real probabilities.
An isotonic calibrator is fitted on the validation years and applied to the test years.
Feature sets: features are ranked by LightGBM split gain on the training years only (never the
test set), and the model is retrained on the top k to see whether fewer features generalize better.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import FIGURES, ROOT
from src.dataset import FEATURES, load_events
from src.metrics import precision_at_top
from src.train import fit_and_score, make_model

REPORTS = ROOT / "reports"
TOP_K = (5, 10, 15)


def ece(y, p, bins=10):
    """Expected calibration error: average gap between predicted and actual rate, by score decile."""
    q = pd.qcut(p, bins, labels=False, duplicates="drop")
    d = pd.DataFrame({"y": y, "p": p, "q": q}).groupby("q")
    return float((d["p"].mean() - d["y"].mean()).abs().mul(d.size() / len(y)).sum())


def main():
    params = json.loads((REPORTS / "train_summary.json").read_text())["tuning"]["lgbm"]["params"]
    df = load_events(verbose=False)
    train, val, test = (df[df["split"] == s] for s in ("train", "val", "test"))
    yva, yte = val["label"].to_numpy(), test["label"].to_numpy()

    model, p_val, p_test, _ = fit_and_score("lgbm", params, train, val, test, FEATURES)
    iso = IsotonicRegression(out_of_bounds="clip").fit(p_val, yva)
    c_test = iso.predict(p_test)
    cal = pd.DataFrame([
        {"scores": "LightGBM raw", "mean_score": p_test.mean(), "actual_rate": yte.mean(),
         "brier": brier_score_loss(yte, p_test), "ece": ece(yte, p_test),
         "roc_auc": roc_auc_score(yte, p_test)},
        {"scores": "Isotonic-calibrated (fit on 2020-2021)", "mean_score": c_test.mean(),
         "actual_rate": yte.mean(), "brier": brier_score_loss(yte, c_test),
         "ece": ece(yte, c_test), "roc_auc": roc_auc_score(yte, c_test)},
    ])
    cal.to_csv(REPORTS / "calibration.csv", index=False)

    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    for name, p in [("Raw LightGBM", p_test), ("Isotonic-calibrated", c_test)]:
        frac, mean = calibration_curve(yte, p, n_bins=10, strategy="quantile")
        ax.plot(mean, frac, marker="o", label=name)
    ax.plot([0, 1], [0, 1], color="grey", ls="--", lw=1, label="Perfect calibration")
    ax.set_xlim(0.2, 0.8)
    ax.set_ylim(0.2, 0.8)
    ax.set_xlabel("Predicted probability of beating SPY")
    ax.set_ylabel("Actual share that beat SPY")
    ax.set_title("Calibration on the test set (2022-2025)")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES / "calibration.png", dpi=160)
    plt.close(fig)

    gain = pd.Series(model.booster_.feature_importance("gain"), index=FEATURES)
    ranked = gain.sort_values(ascending=False).index.tolist()
    rows = []
    for k in TOP_K + (len(FEATURES),):
        feats = ranked[:k]
        _, pv, pt, _ = fit_and_score("lgbm", params, train, val, test, feats)
        rows.append({"n_features": k, "features": ", ".join(feats) if k < len(FEATURES) else "all",
                     "val_roc_auc": roc_auc_score(yva, pv), "test_roc_auc": roc_auc_score(yte, pt),
                     "test_precision_top10": precision_at_top(yte, pt, 0.10)})
    fs = pd.DataFrame(rows)
    fs.to_csv(REPORTS / "feature_sets.csv", index=False)
    with pd.option_context("display.float_format", "{:.4f}".format, "display.width", 200,
                           "display.max_colwidth", 90):
        print(cal.to_string(index=False))
        print(fs.to_string(index=False))


if __name__ == "__main__":
    main()
