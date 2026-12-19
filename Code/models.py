"""Model definitions and hyper-parameter grids."""
from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

SEED = 42


def build_models() -> dict:
    """Return {name: (estimator, param_grid)} for the four classifiers."""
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
