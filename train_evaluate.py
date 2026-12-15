"""
Phishing Website Detection: training, evaluation and SHAP explanations.

Pipeline
--------
1. Load Kaggle CSV, impute (median / mode), label-encode nominal columns
2. Stratified 80/20 train-test split
3. Train Logistic Regression (L2), Random Forest, Naive Bayes, XGBoost
4. Report Accuracy / Precision / Recall / F1 / ROC-AUC, confusion matrices, ROC curves
5. SHAP (TreeExplainer) for the XGBoost model: summary, bar, dependence, force plots

Usage
-----
    python src/train_evaluate.py --data data/phishing.csv --target Result
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from xgboost import XGBClassifier

SEED = 42


def load_and_clean(path: str, target: str, drop_cols: list[str]) -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(path)
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])

    # Missing values: median for numeric, mode for categorical
    for col in df.columns:
        if df[col].isna().any():
            if pd.api.types.is_numeric_dtype(df[col]):
                df[col] = df[col].fillna(df[col].median())
            else:
                df[col] = df[col].fillna(df[col].mode().iloc[0])

    # Encoding: binary/numeric indicators are kept, nominal columns are label-encoded
    for col in df.select_dtypes(include="object").columns:
        if col != target:
            df[col] = LabelEncoder().fit_transform(df[col])

    # Kaggle labels are {-1, 1}; map to {0, 1} (1 == positive class used for all metrics)
    y = (df[target] == 1).astype(int)
    X = df.drop(columns=[target])
    return X, y


def build_models() -> dict:
    """Each entry: (estimator, param_grid)."""
    return {
        "LogisticRegression": (
            make_pipeline(StandardScaler(), LogisticRegression(penalty="l2", max_iter=2000)),
            {"logisticregression__C": [0.1, 1, 10]},
        ),
        "RandomForest": (
            RandomForestClassifier(random_state=SEED, n_jobs=-1),
            {"n_estimators": [200, 400], "max_depth": [None, 20]},
        ),
        "NaiveBayes": (GaussianNB(), {}),
        "XGBoost": (
            XGBClassifier(eval_metric="logloss", random_state=SEED, n_jobs=-1),
            {"n_estimators": [200, 400], "max_depth": [4, 6], "learning_rate": [0.05, 0.1]},
        ),
    }


def evaluate(name, model, X_test, y_test) -> dict:
    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]
    return {
        "Model": name,
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred),
        "Recall": recall_score(y_test, pred),
        "F1": f1_score(y_test, pred),
        "ROC_AUC": roc_auc_score(y_test, proba),
    }


def plot_confusion(name, model, X_test, y_test, out: Path):
    cm = confusion_matrix(y_test, model.predict(X_test))
    fig, ax = plt.subplots(figsize=(4, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
    ax.set(title=f"{name} Confusion Matrix", xlabel="Predicted", ylabel="Actual")
    fig.tight_layout()
    fig.savefig(out / f"cm_{name}.png", dpi=300)
    plt.close(fig)


def plot_roc(name, model, X_test, y_test, out: Path):
    fig, ax = plt.subplots(figsize=(5, 4))
    RocCurveDisplay.from_estimator(model, X_test, y_test, name=name, ax=ax)
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    fig.tight_layout()
    fig.savefig(out / f"roc_{name}.png", dpi=300)
    plt.close(fig)


def shap_report(model, X_test: pd.DataFrame, out: Path, dep_x: str, dep_color: str):
    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(X_test)

    plt.figure()
    shap.summary_plot(sv, X_test, show=False)
    plt.tight_layout(); plt.savefig(out / "shap_summary.png", dpi=300, bbox_inches="tight"); plt.close()

    plt.figure()
    shap.summary_plot(sv, X_test, plot_type="bar", show=False)
    plt.tight_layout(); plt.savefig(out / "shap_bar.png", dpi=300, bbox_inches="tight"); plt.close()

    if dep_x in X_test.columns:
        plt.figure()
        shap.dependence_plot(
            dep_x, sv, X_test, show=False,
            interaction_index=dep_color if dep_color in X_test.columns else "auto",
        )
        plt.tight_layout(); plt.savefig(out / "shap_dependence.png", dpi=300, bbox_inches="tight"); plt.close()

    shap.force_plot(explainer.expected_value, sv[0], X_test.iloc[0], matplotlib=True, show=False)
    plt.savefig(out / "shap_force.png", dpi=300, bbox_inches="tight"); plt.close()

    imp = pd.Series(np.abs(sv).mean(axis=0), index=X_test.columns).sort_values(ascending=False)
    imp.to_csv(out / "shap_global_importance.csv", header=["mean_abs_shap"])
    print("\nTop-10 SHAP features:\n", imp.head(10).round(4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="path to Kaggle phishing CSV")
    ap.add_argument("--target", default="Result", help="target column name")
    ap.add_argument("--drop", nargs="*", default=["level_0"],
                    help="columns to drop. Add 'index' / 'Index' to remove the row-ID column "
                         "(recommended, see README 'Notes')")
    ap.add_argument("--out", default="results")
    ap.add_argument("--dep-x", default="index")
    ap.add_argument("--dep-color", default="web_traffic")
    args = ap.parse_args()

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    X, y = load_and_clean(args.data, args.target, args.drop)
    print(f"Shape: {X.shape} | class counts: {y.value_counts().to_dict()}")

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=SEED
    )
    print(f"Train: {len(X_tr)} | Test: {len(X_te)}")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    rows, fitted = [], {}
    for name, (est, grid) in build_models().items():
        if grid:
            search = GridSearchCV(est, grid, cv=cv, scoring="f1", n_jobs=-1).fit(X_tr, y_tr)
            model, best = search.best_estimator_, search.best_params_
        else:
            model, best = est.fit(X_tr, y_tr), {}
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
