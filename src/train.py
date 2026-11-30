"""Train and evaluate models that predict whether a purchase beats SPY over the next 60 days.

Baselines, logistic regression, random forest and LightGBM are tuned with time-ordered
cross-validation inside the training years, compared on the validation years, and the chosen
setup is scored once on the untouched test years. Also runs a feature-group ablation and SHAP.
"""
import json
import sys
from pathlib import Path

import joblib
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import FIGURES, ROOT
from src.dataset import FEATURE_GROUPS, FEATURES, load_events
from src.db import connect, copy_df
from src.metrics import precision_at_top

REPORTS = ROOT / "reports"
SEED = 42


def make_model(kind, params):
    if kind == "logreg":
        return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                             LogisticRegression(C=params["C"], class_weight="balanced",
                                                max_iter=2000))
    if kind == "rf":
        return make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                             RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                                    n_jobs=-1, random_state=SEED, **params))
    if kind == "lgbm":
        return lgb.LGBMClassifier(n_estimators=params["n_estimators"],
                                  learning_rate=params["learning_rate"],
                                  num_leaves=params["num_leaves"],
                                  min_child_samples=params["min_child_samples"],
                                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                  reg_lambda=1.0, is_unbalance=True, random_state=SEED,
                                  verbose=-1)
    raise ValueError(kind)


GRIDS = {
    "logreg": [{"C": c} for c in (0.01, 0.1, 1.0)],
    "rf": [{"max_depth": d, "min_samples_leaf": m} for d in (6, 12) for m in (50, 200)],
    "lgbm": [{"n_estimators": n, "learning_rate": 0.03, "num_leaves": l, "min_child_samples": m}
             for n in (200, 500) for l in (15, 31) for m in (100, 400)],
}


def cv_score(kind, params, X, y):
    """Mean ROC-AUC over expanding-window folds in time order (data is sorted by date)."""
    aucs = []
    for tr, va in TimeSeriesSplit(n_splits=4, gap=500).split(X):
        m = make_model(kind, params).fit(X.iloc[tr], y.iloc[tr])
        aucs.append(roc_auc_score(y.iloc[va], m.predict_proba(X.iloc[va])[:, 1]))
    return float(np.mean(aucs))


def evaluate(y, p, threshold):
    pred = (p >= threshold).astype(int)
    return {"roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
            "base_rate": float(np.mean(y)), "precision_top10": precision_at_top(y, p, 0.10),
            "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred, zero_division=0),
            "f1": f1_score(y, pred, zero_division=0), "brier": brier_score_loss(y, p)}


def best_f1_threshold(y, p):
    grid = np.quantile(p, np.linspace(0.05, 0.95, 91))
    return float(max(grid, key=lambda t: f1_score(y, (p >= t).astype(int), zero_division=0)))


def fit_and_score(kind, params, train, val, test, features):
    m = make_model(kind, params).fit(train[features], train["label"])
    p_val = m.predict_proba(val[features])[:, 1]
    p_test = m.predict_proba(test[features])[:, 1]
    thr = best_f1_threshold(val["label"].to_numpy(), p_val)
    return m, p_val, p_test, thr


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    df = load_events()
    print(df["split"].value_counts().to_string())
    train, val, test = (df[df["split"] == s].copy() for s in ("train", "val", "test"))
    ytr, yva, yte = train["label"], val["label"], test["label"]

    results, tuned, preds = [], {}, {}

    # Baselines
    majority = int(ytr.mean() >= 0.5)
    for name, pv, pt in [
        ("Baseline: every purchase beats the market", np.ones(len(val)), np.ones(len(test))),
        ("Baseline: always predict the majority class",
         np.full(len(val), majority, float), np.full(len(test), majority, float)),
    ]:
        for split, y, p in [("val", yva, pv), ("test", yte, pt)]:
            pred = p.astype(int)
            results.append({"model": name, "split": split, "roc_auc": 0.5,
                            "pr_auc": float(np.mean(y)), "base_rate": float(np.mean(y)),
                            "precision_top10": float(np.mean(y)),
                            "precision": precision_score(y, pred, zero_division=0),
                            "recall": recall_score(y, pred, zero_division=0),
                            "f1": f1_score(y, pred, zero_division=0), "brier": np.nan})

    # Tuned models
    names = {"logreg": "Logistic regression", "rf": "Random forest", "lgbm": "LightGBM"}
    for kind, grid in GRIDS.items():
        scores = [(cv_score(kind, g, train[FEATURES], ytr), g) for g in grid]
        cv_auc, params = max(scores, key=lambda s: s[0])
        tuned[kind] = {"params": params, "cv_auc": cv_auc}
        print(f"{names[kind]}: best CV AUC {cv_auc:.4f} with {params}", flush=True)
        model, p_val, p_test, thr = fit_and_score(kind, params, train, val, test, FEATURES)
        preds[kind] = (model, p_val, p_test, thr)
        for split, y, p in [("val", yva, p_val), ("test", yte, p_test)]:
            results.append({"model": names[kind], "split": split, **evaluate(y, p, thr)})

    res = pd.DataFrame(results)
    res.to_csv(REPORTS / "model_results.csv", index=False)
    with pd.option_context("display.float_format", "{:.4f}".format, "display.width", 160):
        print(res.to_string(index=False))

    # Model choice uses validation only.
    val_auc = {k: roc_auc_score(yva, v[1]) for k, v in preds.items()}
    best = max(val_auc, key=val_auc.get)
    print("chosen model (validation ROC-AUC):", names[best])
    model, p_val, p_test, thr = preds[best]

    # Ablation: drop one feature group at a time from the chosen model.
    abl = []
    for group, cols in [("none (all features)", [])] + list(FEATURE_GROUPS.items()):
        feats = [f for f in FEATURES if f not in cols]
        _, pv, pt, _ = fit_and_score(best, tuned[best]["params"], train, val, test, feats)
        abl.append({"dropped_group": group, "val_roc_auc": roc_auc_score(yva, pv),
                    "test_roc_auc": roc_auc_score(yte, pt),
                    "test_precision_top10": precision_at_top(yte, pt, 0.10)})
    abl = pd.DataFrame(abl)
    abl.to_csv(REPORTS / "ablation.csv", index=False)
    print(abl.to_string(index=False))

    # Save predictions (to CSV and to the database) for the backtest.
    out = pd.concat([
        val[["event_id"]].assign(split="val", score=p_val),
        test[["event_id"]].assign(split="test", score=p_test)])
    out["model"] = names[best]
    out.to_csv(REPORTS / "predictions.csv", index=False)
    with connect() as conn:
        conn.execute("""DROP TABLE IF EXISTS model_predictions;
            CREATE TABLE model_predictions (event_id bigint PRIMARY KEY REFERENCES purchase_events,
                split text NOT NULL, score double precision NOT NULL, model text NOT NULL)""")
        copy_df(conn, out[["event_id", "split", "score", "model"]], "model_predictions")

    # ROC curves on the test set
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for kind, (_, _, pt, _) in preds.items():
        fpr, tpr, _ = roc_curve(yte, pt)
        ax.plot(fpr, tpr, label=f"{names[kind]} (AUC {roc_auc_score(yte, pt):.3f})")
    ax.plot([0, 1], [0, 1], color="grey", ls="--", lw=1, label="Random (0.500)")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves, test set (2022-2025)")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES / "roc_test.png", dpi=160)
    plt.close(fig)

    # Feature importance: SHAP for tree models, coefficients for logistic regression
    if best in ("lgbm", "rf"):
        sample = test[FEATURES].sample(min(3000, len(test)), random_state=SEED)
        if best == "lgbm":
            explainer = shap.TreeExplainer(model)
            sv = explainer.shap_values(sample)
        else:
            imp = model[:-1]
            Xs = pd.DataFrame(imp.transform(sample)[:, :len(FEATURES)], columns=FEATURES)
            sv = shap.TreeExplainer(model[-1]).shap_values(Xs, check_additivity=False)
            sample = Xs
        sv = sv[1] if isinstance(sv, list) else sv
        sv = sv[..., 1] if sv.ndim == 3 else sv
        imp = pd.Series(np.abs(sv).mean(0), index=FEATURES).sort_values()
        plt.figure()
        shap.summary_plot(sv, sample, show=False, max_display=15)
        plt.title("SHAP values, test set")
        plt.tight_layout()
        plt.savefig(FIGURES / "shap_summary.png", dpi=160)
        plt.close()
    else:
        coef = model[-1].coef_[0][:len(FEATURES)]
        imp = pd.Series(np.abs(coef), index=FEATURES).sort_values()
    imp.to_csv(REPORTS / "feature_importance.csv", header=["importance"])
    fig, ax = plt.subplots(figsize=(6, 6))
    imp.tail(15).plot.barh(ax=ax, color="#3b6ea5")
    ax.set_xlabel("Mean |SHAP value|" if best != "logreg" else "|standardized coefficient|")
    ax.set_title(f"Top features ({names[best]})")
    fig.tight_layout()
    fig.savefig(FIGURES / "feature_importance.png", dpi=160)
    plt.close(fig)

    joblib.dump({"model": model, "features": FEATURES, "name": names[best]},
                REPORTS / "model.joblib")

    summary = {"chosen_model": names[best], "tuning": tuned, "threshold_f1": thr,
               "top10_threshold": float(np.quantile(p_val, 0.90)),
               "splits": df["split"].value_counts().to_dict(),
               "filters": df.attrs["filter_steps"]}
    (REPORTS / "train_summary.json").write_text(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
