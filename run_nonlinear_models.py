"""
Train and evaluate a Random Forest model on the merged WTI dataset.
Save results, best parameters, feature importance, confusion matrix, and summary.
"""

from datetime import datetime
from pathlib import Path

import pandas as pd

from src.evaluation import (
    run_comparison,
    time_ordered_split,
    confusion_matrix_df,
)

from src.nonlinear_models import all_models


# Folder where results will be saved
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
    ]

    # 3. Print basic dataset information
    print("Dataset shape:", df.shape)
    print("Date range:", df.index.min().date(), "to", df.index.max().date())
    print("Class balance:")
    print(df["target"].value_counts(normalize=True))
    print()

    # 4. Load nonlinear models
    models = all_models()

    # 5. Train and evaluate models
    results, fitted_models = run_comparison(
        df,
        models,
        feature_cols
    )

    # 6. Print results
    print("Results")
    print(results)
    print()

    # 7. Print best hyperparameters
    print("Best Hyperparameters")
    for model_name, model in fitted_models.items():
        print(model_name, model.best_params)

    # 8. Create output folder
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_folder = RESULTS_DIR / f"nonlinear_models_{timestamp}"
    output_folder.mkdir(parents=True, exist_ok=True)

    # 9. Save results
    results.to_csv(
        output_folder / "results.csv",
        index=False
    )

    # 10. Save best hyperparameters
    best_params_list = []

    for model_name, model in fitted_models.items():
        row = {"model": model_name}
        row.update(model.best_params)
        best_params_list.append(row)

    best_params = pd.DataFrame(best_params_list)

    best_params.to_csv(
        output_folder / "best_params.csv",
        index=False
    )

    # 11. Get Random Forest model
    random_forest = fitted_models["Random Forest"]

    # 12. Save Random Forest feature importance
    feature_importance = random_forest.get_feature_importance()
    feature_importance = feature_importance.reset_index()
    feature_importance.columns = ["feature", "importance"]

    feature_importance.to_csv(
        output_folder / "random_forest_feature_importance.csv",
        index=False
    )

    print()
    print("Random Forest Feature Importance")
    print(feature_importance)

    # 13. Create test split again
    split = time_ordered_split(
        df,
        feature_cols
    )

    # 14. Predict on test set
    y_pred = random_forest.predict(split.X_test)

    # 15. Create and save confusion matrix
    confusion_matrix = confusion_matrix_df(
        split.y_test,
        y_pred
    )

    confusion_matrix.to_csv(
        output_folder / "random_forest_confusion_matrix.csv"
    )

    print()
    print("Random Forest Confusion Matrix")
    print(confusion_matrix)

    # 16. Save summary
    summary = {
        "timestamp": timestamp,
        "dataset_rows": len(df),
        "date_range_start": str(df.index.min().date()),
        "date_range_end": str(df.index.max().date()),
        "class_balance_up": df["target"].mean(),
        "number_of_features": len(feature_cols),
        "features": ", ".join(feature_cols),
        "main_metric": "roc_auc",
        "model": "Random Forest Classifier",
    }

    summary_df = pd.DataFrame([summary])

    summary_df.to_csv(
        output_folder / "run_summary.csv",
        index=False
    )

    # 17. Final message
    print()
    print("All outputs saved in:")
    print(output_folder)


if __name__ == "__main__":
    main()