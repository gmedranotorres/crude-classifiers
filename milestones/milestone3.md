# Milestone 3: Linear Models for WTI Direction Prediction

## Project recap

Our research question asks whether global risk indicators, oil-market variables, and oil-related geopolitical news can predict whether the price of WTI crude oil will go up on the next trading day. Our target is binary: 1 if WTI closes higher tomorrow than today, 0 otherwise. Features w_1 through w_10 come from FRED (market and energy variables) and GDELT (oil-related news counts, average tone, and a geopolitical-tension feature derived from coverage mentioning Iran, Ukraine, war, conflict, or sanctions), with the WTI–Brent spread included as a derived feature.

## Models we plan to train and compare

The prompt asks for a linear model and notes we should pick the best among multiple candidates. We plan to train three linear classifiers, all built on logistic regression but with different regularizers:

1. **Logistic regression with L1 (Lasso) regularization** — our interpretation-first model. L1 drives weak coefficients to exactly zero, which gives us automatic feature selection. This matters for our project because several features are correlated by construction: Brent and the WTI-Brent spread, VIX and OVX, and the three GDELT features all share underlying signal. L1 lets the model tell us which of these actually carry predictive information.

2. **Logistic regression with L2 (Ridge) regularization** — our stability-first baseline. L2 shrinks all coefficients but rarely to zero, and tends to handle correlated features more gracefully than L1. We expect this model to retain all 10 features at reduced magnitudes and serve as a benchmark for what the linear model class can do without being forced to drop features.

3. **Logistic regression with Elastic Net regularization** — a compromise between L1 and L2 controlled by the `l1_ratio` parameter. Often the best practical choice when features are correlated, at the cost of a second hyperparameter to tune.

We will also compare against three simple baselines: always predicting "up" (the majority class — WTI is up roughly 52% of trading days historically), a coin flip, and a naive momentum baseline that predicts the same direction as the previous day. Beating these by a meaningful margin is what we'd consider a real result.

We expect Elastic Net or L2 to be our likely final pick given how correlated our features are, but the comparison will determine the actual choice.

## Why logistic regression as the base model

Our target is binary, and logistic regression is the standard linear classifier for that setup. Unlike a linear probability model (OLS on a 0/1 target), logistic regression produces predicted probabilities bounded in [0, 1], which lets us threshold the decision and report calibrated probabilities. The model is linear in its weights — the log-odds of the target are a linear combination of the features — which satisfies the milestone requirement.

## Hyperparameter selection

The main hyperparameter for L1 and L2 is the regularization strength `C` (the inverse of λ in scikit-learn). We will search over a log-spaced grid `[0.001, 0.01, 0.1, 1, 10, 100]`. Elastic Net adds a second hyperparameter, `l1_ratio`, which we'll search over `[0.1, 0.3, 0.5, 0.7, 0.9]`.

We will use **time-series cross-validation** (`sklearn.model_selection.TimeSeriesSplit`) rather than random k-fold. Random k-fold leaks future information into past validation folds, which is a well-known pitfall in financial machine learning. Time-series CV trains on `[1..t]` and validates on `[t+1..t+k]`, rolling forward as if the model were predicting one step ahead. We'll score each model on AUC-ROC during cross-validation and use `LogisticRegressionCV` (or `GridSearchCV` for Elastic Net) to handle the search.

All features will be standardized (z-scored) on the training portion only before fitting, so that the regularization penalty applies uniformly across features regardless of scale. Without standardization, large-scale features like the S&P 500 index level would be penalized far less than small-scale features like GDELT average tone, which ranges roughly -2 to 2.

## How we'll describe and interpret the model

Logistic regression models the log-odds of a next-day price increase as a linear combination of features. After standardization, the coefficients have clean interpretations:

- **Sign of a coefficient** indicates the direction of association. A positive coefficient on OVX would mean higher oil volatility today is associated with a higher probability of an up-day tomorrow.
- **Magnitude** indicates relative importance, since features are now on a common scale.
- **A coefficient of exactly zero** under L1 means the feature was dropped — we plan to discuss which features L1 retains and what that suggests about which signals matter for daily WTI direction.
- **Exponentiating a coefficient** gives the odds ratio for a one-standard-deviation change in that feature.

We'll present coefficients in a table sorted by magnitude, with sign and the corresponding feature, so a reader can see at a glance which variables the model relied on.

## Evaluation metrics

Daily price direction is a hard problem, and accuracy alone can be misleading because of mild class imbalance. We'll report several metrics, all on a held-out time-ordered test set (the most recent ~20% of our data, never used in training or cross-validation):

- **Accuracy**, alongside the always-up baseline accuracy for context
- **Balanced accuracy**, to account for class imbalance
- **AUC-ROC** as our primary metric, since it measures ranking quality independent of the classification threshold
- **F1 score** as a complement to AUC
- **Confusion matrix** as a visual summary

The model with the best out-of-sample AUC will be our final linear model.

## Code organization

We're organizing the project into logically separated Python modules under `src/`, with a thin notebook used only for exploration and presentation:

```
project-crude_classifiers/
├── data/                       # raw and processed data (gitignored)
├── milestones/                 # write-ups, including this file
├── notebooks/
│   └── milestone3_analysis.ipynb
├── src/
│   ├── __init__.py
│   ├── fred_api.py             # FRED data fetcher
│   ├── gdelt.py                # GDELT BigQuery extractor
│   ├── reading_query.py        # BigQuery → parquet helper
│   ├── preprocessing.py        # merge FRED + GDELT, build target
│   ├── features.py             # derived features (lags, rolling vol)
│   ├── models.py               # model classes (L1, L2, Elastic Net)
│   └── evaluation.py           # metrics, time-series CV, baselines
├── tests/
│   └── test_features.py        # unit tests for derived features
├── main.py                     # entry point tying it all together
├── pyproject.toml
└── README.md
```

The notebook imports from `src/` — all logic lives in `.py` modules. Each model is wrapped in a small class exposing `.fit()`, `.predict()`, `.predict_proba()`, and `.get_coefficients()` so the evaluation code can treat all three uniformly. That also positions us well to plug in non-linear models in later milestones without rewriting the evaluation harness.

## Status as of this milestone

Data fetching is complete. `src/fred_api.py` pulls our FRED features and the WTI series, and `src/gdelt.py` extracts daily GDELT aggregates via BigQuery, with `src/reading_query.py` as a helper to download tables to Parquet. Preprocessing has been scaffolded but not finalized — we are waiting on the merged GDELT outputs to land in our `data/` directory before running the full pipeline end-to-end. Modeling and evaluation modules exist as stubs.

Our next steps, in order: merge FRED and GDELT into a single trading-day dataframe; run exploratory analysis on the training portion only; train the three models with time-series cross-validation; and produce the comparison in the analysis notebook.

## Iterations from earlier milestones

We proposed Google Trends as a retail-attention feature. We implemented the pull, but Google's API returned monthly granularity for our 2018–2024 window, which is too coarse for daily prediction. We considered chunking the query into shorter windows and rescaling, but concluded the engineering effort was not justified given that GDELT already captures news-driven attention in our feature set. We've removed Google Trends and noted the limitation here. If we have time later in the project, we may revisit it with a shorter window.
