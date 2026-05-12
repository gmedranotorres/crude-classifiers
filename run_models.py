"""
Train and evaluate the three linear models on the merged dataset.
Saves timestamped results to data/results/ so each run is preserved.
"""

import warnings
from datetime import datetime
from pathlib import Path

import pandas as pd

from src.linear_models import all_models
from src.evaluation import run_comparison

warnings.filterwarnings("ignore")
pd.set_option('display.float_format', '{:.4f}'.format)

RESULTS_DIR = Path("data/results")


def main():
    df = pd.read_csv(
        "data/processed/merged_dataset.csv",
        parse_dates=["date"],
    ).set_index("date")

    feature_cols = [
        'w_1', 'w_2', 'w_3', 'w_4', 'w_5', 'w_6', 'w_10',
        'gdelt_oil_news_count', 'gdelt_oil_avg_tone',
        'gdelt_geopolitical_oil_tone', 'gdelt_geopolitical_oil_count',
        'gdelt_geopolitical_oil_share',
        'lag_return_1', 'lag_return_5', 'rolling_vol_5',
    ]

    print(f"Dataset: {df.shape}, date range {df.index.min().date()} to {df.index.max().date()}")
    print(f"Class balance: {df['target'].value_counts(normalize=True).to_dict()}\n")

    models = all_models()
    results, fitted = run_comparison(df, models, feature_cols)

    print("=== Results ===")
    print(results.to_string(index=False))

    print("\n=== Best hyperparameters ===")
    for name, model in fitted.items():
        print(f"  {name}: {model.best_params}")

    # --- Save timestamped outputs ---
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = RESULTS_DIR / f"linear_models_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)

    # 1. Metrics table
    results.to_csv(run_dir / "results.csv", index=False)

    # 2. Coefficients table (one column per model)
    coef_table = pd.DataFrame({
        name: model.get_coefficients() for name, model in fitted.items()
    })
    coef_table.to_csv(run_dir / "coefficients.csv")

    # 3. Best hyperparameters
    best_params = pd.DataFrame([
        {"model": name, **model.best_params}
        for name, model in fitted.items()
    ])
    best_params.to_csv(run_dir / "best_params.csv", index=False)

    # 4. Run summary (dataset shape, date range, features used)
    summary = {
        "timestamp": timestamp,
        "dataset_rows": len(df),
        "date_range_start": str(df.index.min().date()),
        "date_range_end": str(df.index.max().date()),
        "class_balance_up": float(df['target'].mean()),
        "n_features": len(feature_cols),
        "features": ", ".join(feature_cols),
    }
    pd.DataFrame([summary]).to_csv(run_dir / "run_summary.csv", index=False)

    print(f"\nAll outputs saved -> {run_dir}/")
    print(f"  results.csv")
    print(f"  coefficients.csv")
    print(f"  best_params.csv")
    print(f"  run_summary.csv")

    print("\n=== L1 Lasso coefficients (sorted by magnitude) ===")
    coefs = fitted['L1 Lasso'].get_coefficients()
    print(coefs.to_string())
    nonzero = (coefs != 0).sum()
    print(f"\nFeatures retained: {nonzero}/{len(coefs)}")


if __name__ == "__main__":
    main()