"""SHAP explanations for the XGBoost model (summary, bar, dependence)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap


def shap_report(model, X_test: pd.DataFrame, out: Path, dep_x: str, dep_color: str):
    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(X_test)

    importance = pd.Series(np.abs(sv).mean(axis=0), index=X_test.columns).sort_values(ascending=False)
    importance.to_csv(out / "shap_global_importance.csv", header=["mean_abs_shap"])

    plt.figure()
    shap.summary_plot(sv, X_test, show=False)
    plt.tight_layout(); plt.savefig(out / "shap_summary.png", dpi=300, bbox_inches="tight"); plt.close()

    plt.figure()
    shap.summary_plot(sv, X_test, plot_type="bar", show=False)
    plt.tight_layout(); plt.savefig(out / "shap_bar.png", dpi=300, bbox_inches="tight"); plt.close()

    # Dependence plot: fall back to the most important feature if dep_x is absent
    x_feat = dep_x if dep_x in X_test.columns else importance.index[0]
    plt.figure()
    shap.dependence_plot(
        x_feat, sv, X_test, show=False,
        interaction_index=dep_color if dep_color in X_test.columns else "auto",
    )
    plt.tight_layout(); plt.savefig(out / "shap_dependence.png", dpi=300, bbox_inches="tight"); plt.close()

    print("\nTop-10 features by mean |SHAP|:\n", importance.head(10).round(4))
