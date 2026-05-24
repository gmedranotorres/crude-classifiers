"""
PCA analysis for the WTI direction-prediction project.

Provides exploratory PCA (explained variance, component loadings) and a
helper to transform features into principal components for modeling.

All PCA is fit on the TRAINING portion only to avoid look-ahead bias,
then applied to the test set using the training-fitted transform.

Usage:
    from src.pca_analysis import run_pca_analysis
    run_pca_analysis(df, feature_cols)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def fit_pca_on_train(
    df: pd.DataFrame,
    feature_cols: list[str],
    test_fraction: float = 0.2,
    n_components: int | None = None,
) -> tuple[PCA, StandardScaler]:
    """
    Fit a StandardScaler and PCA on the training portion of the data only.

    Returns the fitted (pca, scaler) so they can be applied to any split.
    """
    split_idx = int(len(df) * (1 - test_fraction))
    X_train = df[feature_cols].iloc[:split_idx].values

    scaler = StandardScaler().fit(X_train)
    X_scaled = scaler.transform(X_train)

    pca = PCA(n_components=n_components).fit(X_scaled)
    return pca, scaler


def explained_variance_table(pca: PCA) -> pd.DataFrame:
    """Return a dataframe of individual and cumulative explained variance."""
    evr = pca.explained_variance_ratio_
    return pd.DataFrame({
        "component": [f"PC{i+1}" for i in range(len(evr))],
        "explained_variance": evr,
        "cumulative_variance": np.cumsum(evr),
    })


def loadings_table(pca: PCA, feature_cols: list[str], n_components: int = 4) -> pd.DataFrame:
    """
    Return the loadings (how each original feature contributes to each PC)
    for the first `n_components` components.
    """
    n = min(n_components, pca.components_.shape[0])
    return pd.DataFrame(
        pca.components_[:n].T,
        index=feature_cols,
        columns=[f"PC{i+1}" for i in range(n)],
    )


def top_features_per_component(
    pca: PCA, feature_cols: list[str], n_components: int = 4, top_k: int = 3
) -> dict[str, list[tuple[str, float]]]:
    """For each component, return the top_k features by absolute loading."""
    loadings = loadings_table(pca, feature_cols, n_components)
    out = {}
    for pc in loadings.columns:
        top = loadings[pc].abs().sort_values(ascending=False).head(top_k)
        out[pc] = [(feat, float(loadings.loc[feat, pc])) for feat in top.index]
    return out


def n_components_for_variance(pca: PCA, threshold: float = 0.90) -> int:
    """How many components are needed to reach `threshold` cumulative variance."""
    cum = np.cumsum(pca.explained_variance_ratio_)
    return int(np.argmax(cum >= threshold) + 1)


def run_pca_analysis(
    df: pd.DataFrame,
    feature_cols: list[str],
    test_fraction: float = 0.2,
) -> dict:
    """
    Run the full exploratory PCA and print a summary. Returns a dict of
    results (explained variance table, loadings, top features) for use in
    a notebook or report.
    """
    pca, scaler = fit_pca_on_train(df, feature_cols, test_fraction)

    evr_table = explained_variance_table(pca)
    loadings = loadings_table(pca, feature_cols, n_components=4)
    top_feats = top_features_per_component(pca, feature_cols, n_components=4)
    n_90 = n_components_for_variance(pca, 0.90)
    n_95 = n_components_for_variance(pca, 0.95)

    print("=== Explained variance ===")
    print(evr_table.to_string(index=False))
    print(f"\nComponents for 90% variance: {n_90}")
    print(f"Components for 95% variance: {n_95}")
    print("\n=== Top features per component ===")
    for pc, feats in top_feats.items():
        feat_str = ", ".join(f"{name} ({val:+.2f})" for name, val in feats)
        print(f"  {pc}: {feat_str}")

    return {
        "pca": pca,
        "scaler": scaler,
        "explained_variance": evr_table,
        "loadings": loadings,
        "top_features": top_feats,
        "n_components_90": n_90,
        "n_components_95": n_95,
    }


if __name__ == "__main__":
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    data_path = root / "data" / "processed" / "merged_dataset.csv"
    df = pd.read_csv(data_path, parse_dates=["date"]).set_index("date")

    feature_cols = [
        "w_1", "w_2", "w_3", "w_4", "w_5", "w_6", "w_10",
        "gdelt_oil_news_count", "gdelt_oil_avg_tone",
        "gdelt_geopolitical_oil_tone", "gdelt_geopolitical_oil_count",
        "gdelt_geopolitical_oil_share",
        "lag_return_1", "lag_return_5", "rolling_vol_5",
    ]

    run_pca_analysis(df, feature_cols)