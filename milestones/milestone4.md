# Milestone 4: Nonlinear Model Plan

So far, we have made solid progress on the project. We already collected the FRED features and the GDELT news data, built a merged processed dataset, and created the target for next-day WTI direction. Right now the processed dataset has 1,296 observations from 2021-01-12 to 2025-12-30. We also finished most of the Milestone 3 pipeline. The repository now has preprocessing code, linear model code, evaluation code, and saved results from our first linear-model run. The linear models only did a little better than simple baselines: L2 Ridge had the highest test AUC at 0.547, and L1 Lasso dropped 10 of 15 features, keeping mainly lagged WTI returns, the 10-year Treasury yield, Brent price, and one of the GDELT news-count features. Most of the GDELT sentiment variables were driven to zero, which suggests that daily news tone may carry little marginal signal beyond what is already in price and macro variables.

## Random Forest proposal

For our nonlinear model, we plan to use a Random Forest classifier. We picked this model because the relationship between oil prices, market risk, and geopolitical news probably is not fully linear. A Random Forest we believe can capture interactions between variables and nonlinear patterns without us having to manually specify them. It is also robust to feature scaling and to correlated features, which is helpful because several of our variables are correlated by construction (Brent and the WTI-Brent spread, VIX and OVX, the GDELT geopolitical features).

Our plan is to train the Random Forest on the same processed dataset and compare it directly against our linear models. We want to tune a few main hyperparameters, especially the number of trees, maximum tree depth, and minimum number of samples needed to split a node. We will tune using the same `TimeSeriesSplit` cross-validation strategy we used in Milestone 3, so the comparison against our linear models is fair.

## How we will interpret the model

We plan to interpret the Random Forest in two complementary ways. First, we will report feature importance based on the average improvement in split quality each feature contributes across all trees. This tells us globally which features the model relies on most. Second, we will compare the Random Forest's important features against what L1 Lasso selected in Milestone 3. Agreement between the two methods strengthens our confidence in any feature we identify as important, while disagreement is itself informative: if Random Forest finds a feature important that L1 dropped (for example, GDELT geopolitical tone), it suggests the feature contributes through nonlinear interactions rather than a direct linear association. If the nonlinear model performs noticeably better than our linear models, that would also support the idea that the signals in our data depend on thresholds or interactions that logistic regression cannot capture.

## Performance metrics

To evaluate performance, we will use the same metrics as in Milestone 3 so the comparison is straightforward. Our main metric will be AUC-ROC, and we will also report accuracy, balanced accuracy, F1 score, and the confusion matrix. All metrics will be computed on the same held-out 2025 test set we used for the linear models.

## Code organization

Our code is organized around the main steps of the project. The repository has a `src/` directory containing `preprocessing.py` (data pipeline), `linear_models.py` (L1, L2, Elastic Net wrappers), `evaluation.py` (time-series cross-validation, baselines, metrics, and a `run_comparison()` function), and a thin `run_models.py` driver script that loads the merged dataset and produces the timestamped results. Our plan is to keep this structure and add a new `src/nonlinear_models.py` module containing the Random Forest. The new class will follow the same `.fit() / .predict() / .predict_proba()` interface as our linear models so it plugs into our existing evaluation framework without restructuring. The main difference is that we will expose `.get_feature_importance()` instead of `.get_coefficients()`, since trees do not have coefficients in the same sense.

## Neural network

Per the milestone guidance, we will pick a neural network architecture that aligns with our tabular feature set and binary classification target once the topic has been covered in class. We plan to use PyTorch rather than scikit-learn for this task. The neural network will use the same held-out 2025 test set and the same metrics as our other models, ensuring all model families are compared on equal footing.

## Expanded scope for our four-person team

Because our team has four members, we think it makes sense to expand the project in a way that still fits our research question. Our main idea is to go beyond basic model comparison and add a deeper analysis of when the models work well and when they do not. In particular, we want to do error analysis by looking at different market conditions, such as high-volatility periods, calmer periods, and days with especially high geopolitical oil-news coverage. This would help us understand whether the model is learning a useful pattern or only doing well in certain parts of the data.
