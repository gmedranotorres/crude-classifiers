# Predicting Next-Day WTI Direction with Market Data and Oil News

A team project for Machine Learning for Public Policy (CAPP 30254) at the University of Chicago, spring 2026. The original repository is private to the course. This public copy keeps the full commit history, so each teammate's work appears under their own name.

## Team

- [María Hernández Velástegui](https://github.com/mariahernandezv)
- [Brenda Jocelyn Sánchez Mendoza](https://github.com/jocelynsanchezm)
- [Gabriela Norley Medrano Torres](https://github.com/gmedranotorres)
- [Luis Emilio Santos Burgoa Suchomlinow](https://github.com/suchomlinow)

## Abstract

This project studies a simple but difficult question: can we predict whether the price of West Texas Intermediate (WTI) crude oil will go up or down on the next trading day? We combine daily market and macro-financial variables with daily oil-news variables to build a binary classification dataset. The market side includes Brent prices, volatility indexes, the stock market, the dollar, and interest rates. The news side comes from GDELT and measures oil-news volume, tone, and geopolitical oil-news coverage. We also engineer extra price-based features such as lagged returns, rolling volatility, cumulative returns, and moving-average signals.

We compare linear and non-linear machine learning methods on the same time-ordered train/test split. The final comparison includes L1 logistic regression, L2 logistic regression, Elastic Net, Random Forest, XGBoost, and a small neural network, along with simple baselines. The main result is that the data do contain some predictive signal, but the signal is weak overall. The neural network reaches the best AUC-ROC at about 0.582, while L1 Lasso gives the best accuracy at about 0.576. A simple error analysis shows that performance is somewhat stronger during high-volatility periods and especially on days with especially high geopolitical oil-news coverage. The project suggests that recent momentum, macro-financial conditions, and oil-news intensity matter, but that next-day WTI direction remains a hard forecasting problem.

## Results

The data cover 1,281 trading days, from February 2021 to December 2025, with 20 features. Every model is trained on the earlier 80% of days and tested on the last 20% (257 days), so no future information leaks into training. Results from the final run (`data/results/all_models_20260525_152831/`):

| Model | Accuracy | Balanced accuracy | AUC-ROC |
| --- | --- | --- | --- |
| Neural network (MLP) | 0.545 | 0.538 | **0.582** |
| L2 logistic regression (Ridge) | 0.537 | 0.552 | 0.578 |
| XGBoost | 0.521 | 0.538 | 0.572 |
| L1 logistic regression (Lasso) | **0.576** | **0.576** | 0.571 |
| Elastic Net | 0.541 | 0.546 | 0.571 |
| Random forest | 0.518 | 0.534 | 0.566 |
| Baseline: always up | 0.471 | 0.500 | n/a |
| Baseline: coin flip | 0.486 | 0.486 | n/a |
| Baseline: momentum | 0.482 | 0.481 | n/a |

Every model beats the three baselines, but no model is far above 0.5: next-day direction is hard to predict.

![Neural network predictions versus true outcomes](report/neural_network_truth_vs_prediction.png)


## Reproducible Workflow

The official pipeline used in the report and presentation is the
`run_all_models.py` workflow. It runs the full final comparison with baselines,
linear models, Random Forest, XGBoost, and the neural network.

The S&P 500 (S&P Dow Jones Indices) and the VIX and OVX volatility indexes (Cboe)
are licensed data that can't be shared, so this repository doesn't include them
or the merged dataset built from them. Download them again from FRED with a free
API key ([request one here](https://fred.stlouisfed.org/docs/api/api_key.html)),
then rebuild the dataset and run the models:

```bash
# 1. Download the FRED series for the same dates as the report
FRED_API_KEY=your_key uv run python src/fred_api.py --start-date 2021-01-01 --end-date 2025-12-31

# 2. Merge FRED and GDELT and build the features (data/processed/merged_dataset.csv)
uv run python src/preprocessing.py

# 3. Train and compare all models
uv run python run_all_models.py
```

The GDELT files in `data/gdelt/` are included, so step 1 needs only the FRED key.


## Data Sources

The project uses two main data sources.

1. Federal Reserve Economic Data (FRED)
   - Used for WTI, Brent, OVX, VIX, S&P 500, the broad U.S. dollar index, and the 10-year Treasury yield
   - Website: [https://fred.stlouisfed.org/](https://fred.stlouisfed.org/)
   - API documentation: [https://fred.stlouisfed.org/docs/api/fred/overview.html](https://fred.stlouisfed.org/docs/api/fred/overview.html)

2. GDELT Project, Global Knowledge Graph (GKG)
   - Used for oil-news counts, average tone, geopolitical oil-news tone, geopolitical oil-news counts, and geopolitical oil-news share
   - Main site: [https://www.gdeltproject.org/](https://www.gdeltproject.org/)
   - GKG documentation: [https://data.gdeltproject.org/documentation/GDELT-Global_Knowledge_Graph_Codebook-V2.pdf](https://data.gdeltproject.org/documentation/GDELT-Global_Knowledge_Graph_Codebook-V2.pdf)

## Code Organization

We organize the repository as follows:

```text
project-crude_classifiers/
├── data/                              # raw, processed, and saved results
│   ├── fred/
│   ├── gdelt/
│   ├── processed/
│   └── results/
├── report/                            # final paper source and report figures
│   ├── project_report.tex
│   ├── wti_price_timeline.png
│   └── neural_network_truth_vs_prediction.png
├── presentation/                      # final slide deck source
│   └── project_presentation.tex
├── src/
│   ├── fred_api.py                    # FRED data fetcher
│   ├── gdelt.py                       # GDELT BigQuery extractor
│   ├── preprocessing.py               # merge FRED + GDELT, build target
│   ├── features.py                    # exploratory 15-feature subset
│   ├── evaluation.py                  # train/test split and metrics
│   ├── linear_models.py               # L1, L2, and Elastic Net models
│   ├── nonlinear_models.py            # Random Forest + XGBoost wrapper
│   ├── random_forest.py               # exploratory RF workflow
│   ├── svm.py                         # exploratory SVM workflow
│   ├── run_walk_forward.py            # exploratory walk-forward validation
│   ├── xgboost_model.py               # XGBoost model
│   ├── neural_network.py              # PyTorch MLP model
│   ├── pca_analysis.py                # exploratory PCA diagnostics
│   ├── download_google_trends.py      # optional unused Google Trends experiment
│   ├── plot_wti_intro.py              # introduction figure
│   ├── plot_results_truth.py          # prediction vs truth figure
│   └── error_analysis.py              # conditional error analysis
├── exploratory/                       # exploratory notebook
│   └── nonlinear_models.ipynb
├── run_all_models.py                  # unified final model comparison
├── pyproject.toml
├── uv.lock
└── README.md
```
