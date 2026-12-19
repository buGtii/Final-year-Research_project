"""
Phishing website detection: training, evaluation and SHAP explanations.

Usage
-----
    python src/main.py --data data/phishing.csv --target Result
    python src/main.py --data data/phishing.csv --drop level_0 index   # drop row-ID column
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split

from data import load_and_clean
from evaluate import evaluate, plot_confusion, plot_roc
from explain import shap_report
from models import SEED, build_models


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="path to the Kaggle phishing CSV")
    ap.add_argument("--target", default="Result", help="target column name")
    ap.add_argument("--drop", nargs="*", default=["level_0"], help="columns to drop")
    ap.add_argument("--out", default="results", help="output directory")
    ap.add_argument("--dep-x", default="index", help="feature for the SHAP dependence plot")
    ap.add_argument("--dep-color", default="web_traffic", help="interaction feature (colour)")
    args = ap.parse_args()

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    X, y = load_and_clean(args.data, args.target, args.drop)
    print(f"Shape: {X.shape} | class counts: {y.value_counts().to_dict()}")

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, stratify=y, random_state=SEED)
    print(f"Train: {len(X_tr)} | Test: {len(X_te)}")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    rows, fitted = [], {}
    for name, (estimator, grid) in build_models().items():
        if grid:
            search = GridSearchCV(estimator, grid, cv=cv, scoring="f1", n_jobs=-1).fit(X_tr, y_tr)
            model, best = search.best_estimator_, search.best_params_
        else:
            model, best = estimator.fit(X_tr, y_tr), {}
        fitted[name] = model
        rows.append(evaluate(name, model, X_te, y_te))
        print(f"{name}: best params = {best}")
        plot_confusion(name, model, X_te, y_te, out)
        plot_roc(name, model, X_te, y_te, out)

    table = pd.DataFrame(rows).round(6)
    table.to_csv(out / "metrics_table1.csv", index=False)
    print("\n", table.to_string(index=False))

    shap_report(fitted["XGBoost"], X_te, out, args.dep_x, args.dep_color)


if __name__ == "__main__":
    main()
