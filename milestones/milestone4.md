# Milestone 4: Nonlinear Model Plan

So far, we have made solid progress on the project. We already collected the FRED features and the GDELT news data, built a merged processed dataset, and created the target for next-day WTI direction. Right now the processed dataset has 1,296 observations from 2021-01-12 to 2025-12-30. We also finished most of the Milestone 3 pipeline. The repository now has preprocessing code, linear model code, evaluation code, and saved results from our first linear-model run. The linear models only did a little better than simple baselines.

## Random Forest proposal

For our nonlinear model, we plan to use a Random Forest classifier. We picked this model because the relationship between oil prices, market risk, and geopolitical news probably is not fully linear. A Random Forest we believe can capture interactions between variables and nonlinear patterns without us having to manually specify them.

Our plan is to train the Random Forest on the same processed dataset and compare it directly against our linear models. We want to tune a few main hyperparameters, especially the number of trees, maximum tree depth, and minimum number of samples needed to split a node.

We want to see which variables the model relies on the most when predicting whether WTI will go up the next day. We also want to compare those important features with what we saw in the linear models. If the nonlinear model performs better, that would suggest the signals in our data may depend on thresholds or interactions that logistic regression could not capture well.

To evaluate performance, we will use the same metrics as in Milestone 3 so the comparison is straightforward. Our main metric will be AUC-ROC, and we will also report accuracy, balanced accuracy, F1 score, and the confusion matrix.

Our code is organized around the main steps of the project. As we move into Milestone 4, our plan is to keep the same structure defined in milestone 3 and add a nonlinear-model module.

## Expanded scope for our four-person team

Because our team has four members, we think it makes sense to expand the project in a way that still fits our research question. Our main idea is to go beyond basic model comparison and add a deeper analysis of when the models work well and when they do not. In particular, we want to do error analysis by looking at different market conditions, such as high-volatility periods, calmer periods, and days with especially high geopolitical oil-news coverage. This would help us understand whether the model is learning a useful pattern or only doing well in certain parts of the data.
