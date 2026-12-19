"""Data loading and preprocessing."""
from __future__ import annotations

import pandas as pd
from sklearn.preprocessing import LabelEncoder


def load_and_clean(path: str, target: str, drop_cols: list[str]) -> tuple[pd.DataFrame, pd.Series]:
    """Load the Kaggle CSV, impute missing values, encode nominal columns.

    Returns the feature matrix X and the binary target y (values 0/1).
    """
    df = pd.read_csv(path)
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])

    # Missing values: median for numeric, mode for categorical
    for col in df.columns:
        if df[col].isna().any():
            if pd.api.types.is_numeric_dtype(df[col]):
                df[col] = df[col].fillna(df[col].median())
            else:
                df[col] = df[col].fillna(df[col].mode().iloc[0])

    # Binary/numeric indicators are kept; nominal columns are label-encoded
    for col in df.select_dtypes(include="object").columns:
        if col != target:
            df[col] = LabelEncoder().fit_transform(df[col])

    # Kaggle labels are {-1, 1}; map to {0, 1} (1 is the positive class for all metrics)
    y = (df[target] == 1).astype(int)
    X = df.drop(columns=[target])
    return X, y
