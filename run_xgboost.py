# XGBoost model

from datetime import datetime
from pathlib import Path

import pandas as pd

from src.evaluation import (
    run_comparison,
    time_ordered_split,
    confusion_matrix_df,
)

from src.xgboost_model import XGBoostModel


# The results will be saved in this folder
RESULTS_DIR = Path("data/results")


def main():

    # 1. Load dataset
    df = pd.read_csv(
        "data/processed/merged_dataset.csv",
        parse_dates=["date"]
    )

    df = df.set_index("date")

    # 2. Choose features
    feature_cols = [
        "w_1", "w_2", "w_3", "w_4", "w_5", "w_6", "w_10",
        "gdelt_oil_news_count",
        "gdelt_oil_avg_tone",
        "gdelt_geopolitical_oil_tone",
        "gdelt_geopolitical_oil_count",
        "gdelt_geopolitical_oil_share",
        "lag_return_1",
        "lag_return_5",
        "rolling_vol_5",
        "cum_return_10",
        "cum_return_20",
        "ma_cross",
        "rolling_vol_10",
        "rolling_vol_20",
    ]

    # 3. Print basic dataset information
    print("Dataset shape:", df.shape)
    print("Date range:", df.index.min().date(), "to", df.index.max().date())
    print("Class balance:")
    print(df["target"].value_counts(normalize=True))
    print()

    # 4. Load XGBoost model
    model = XGBoostModel()

    # 5. Train and evaluate
    results, fitted_models = run_comparison(
        df,
        [model],
        feature_cols
    )

    # 6. Print results
    print("Results")
    print(results)
    print()

    # 7. Print best hyperparameters
    xgb = fitted_models["XGBoost"]
    print("Best Hyperparameters")
    print(xgb.best_params)

    # 8. Create output folder
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_folder = RESULTS_DIR / f"xgboost_{timestamp}"
    output_folder.mkdir(parents=True, exist_ok=True)

    # 9. Save results
    results.to_csv(
        output_folder / "results.csv",
        index=False
    )

    # 10. Save best hyperparameters
    best_params_df = pd.DataFrame([{"model": "XGBoost", **xgb.best_params}])
    best_params_df.to_csv(
        output_folder / "best_params.csv",
        index=False
    )

    # 11. Save feature importance
    feature_importance = xgb.get_feature_importance().reset_index()
    feature_importance.columns = ["feature", "importance"]

    feature_importance.to_csv(
        output_folder / "xgboost_feature_importance.csv",
        index=False
    )

    print()
    print("XGBoost Feature Importance")
    print(feature_importance)

    # 12. Create test split and save confusion matrix
    split = time_ordered_split(df, feature_cols)
    y_pred = xgb.predict(split.X_test)

    cm = confusion_matrix_df(split.y_test, y_pred)
    cm.to_csv(output_folder / "xgboost_confusion_matrix.csv")

    print()
    print("XGBoost Confusion Matrix")
    print(cm)

    # 13. Save summary
    summary = {
        "timestamp": timestamp,
        "dataset_rows": len(df),
        "date_range_start": str(df.index.min().date()),
        "date_range_end": str(df.index.max().date()),
        "class_balance_up": df["target"].mean(),
        "number_of_features": len(feature_cols),
        "features": ", ".join(feature_cols),
        "main_metric": "roc_auc",
        "model": "XGBoost Classifier",
    }

    pd.DataFrame([summary]).to_csv(
        output_folder / "run_summary.csv",
        index=False
    )

    # 14. Final message
    print()
    print("All outputs saved in:")
    print(output_folder)


if __name__ == "__main__":
    main()
