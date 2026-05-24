# Predicting Next-Day WTI Direction with Market Data and Oil News

## Team

- María Hernández Velástegui
- Brenda Jocelyn Sánchez Mendoza
- Gabriela Norley Medrano Torres
- Luis Emilio Santos Burgoa Suchomlinow

## Final Abstract

This project studies a simple but difficult question: can we predict whether the price of West Texas Intermediate (WTI) crude oil will go up or down on the next trading day? We combine daily market and macro-financial variables with daily oil-news variables to build a binary classification dataset. The market side includes Brent prices, volatility indexes, the stock market, the dollar, and interest rates. The news side comes from GDELT and measures oil-news volume, tone, and geopolitical oil-news coverage. We also engineer extra price-based features such as lagged returns, rolling volatility, cumulative returns, and moving-average signals.

We compare linear and non-linear machine learning methods on the same time-ordered train/test split. The final comparison includes L1 logistic regression, L2 logistic regression, Elastic Net, Random Forest, XGBoost, and a small neural network, along with simple baselines. The main result is that the data do contain some predictive signal, but the signal is weak overall. The neural network reaches the best AUC-ROC at about 0.582, while L1 Lasso gives the best accuracy at about 0.576. A simple error analysis shows that performance is somewhat stronger during high-volatility periods and especially on days with especially high geopolitical oil-news coverage. The project suggests that recent momentum, macro-financial conditions, and oil-news intensity matter, but that next-day WTI direction remains a hard forecasting problem.

## Project Screenshot

This is one of the final project outputs used in the report.

![Neural network predictions versus true outcomes](report/neural_network_truth_vs_prediction.png)

## Full Pipeline

The final project pipeline has five main stages:

1. `Raw data collection`
   - `src/fred_api.py` downloads the market and macro-financial series from FRED.
   - `src/gdelt.py` creates daily oil-news features from GDELT through BigQuery.

2. `Preprocessing and feature engineering`
   - `src/preprocessing.py` aligns dates, merges FRED and GDELT, builds the target, and creates derived variables such as `cum_return_10`, `cum_return_20`, `ma_cross`, `rolling_vol_10`, and `rolling_vol_20`.

3. `Model comparison`
   - `run_all_models.py` runs all baselines and all final model families on the same feature set and the same time-ordered split.
   - The final trained models are L1 Lasso, L2 Ridge, Elastic Net, Random Forest, XGBoost, and a neural network.

4. `Interpretation and diagnostics`
   - The project saves coefficients, feature importance tables, confusion matrices, and PCA summaries.
   - `src/error_analysis.py` does a simple conditional error analysis for the neural network.

5. `Reporting`
   - The final paper-style report is in `report/project_report.tex`.
   - The compiled PDF is in `report/project_report.pdf`.

## How To Run The Project

The fastest way to reproduce the main project workflow from the data already stored in this repository is:

```bash
uv sync
uv run python src/preprocessing.py
uv run python run_all_models.py
```

What these commands do:

- `uv sync`
  - installs the project dependencies from `pyproject.toml` and `uv.lock`
- `uv run python src/preprocessing.py`
  - rebuilds `data/processed/merged_dataset.csv`
- `uv run python run_all_models.py`
  - runs the full final model comparison and saves a new timestamped folder in `data/results/`

If you also want the extra conditional error analysis used in the final report, run:

```bash
uv run python src/error_analysis.py
```

## Optional Raw Data Refresh

The repository already includes raw and processed data, so the three commands above are enough for normal reproduction.

If you want to rebuild the raw inputs from the original sources, the pipeline is:

- run `src/fred_api.py` for the FRED series
- run `src/gdelt.py` for the GDELT daily news aggregates
- then run preprocessing and the model runner again

Notes:

- `src/fred_api.py` needs a FRED API key, usually through `FRED_API_KEY`
- `src/gdelt.py` needs valid Google BigQuery credentials and a working credential path in that script

## Main Outputs

Important output locations in the repository:

- `data/processed/merged_dataset.csv`
- `data/results/`
- `report/project_report.tex`
- `report/project_report.pdf`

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
   - BigQuery access example: [https://blog.gdeltproject.org/complex-queries-combining-events-eventmentions-and-gkg/](https://blog.gdeltproject.org/complex-queries-combining-events-eventmentions-and-gkg/)

## Repository Structure

```text
.
├── data/
├── report/
├── src/
├── run_all_models.py
├── run_models.py
├── run_nonlinear_models.py
└── README.md
```
