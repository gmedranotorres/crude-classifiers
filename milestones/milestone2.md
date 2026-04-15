Our updated research question is: can global risk indicators, oil-market variables, and oil-related geopolitical news predict whether the price of WTI crude oil will increase on the next trading day?

For Milestone 2, we plan to build a daily dataset using publicly available time-series data from FRED (Federal Reserve Bank of St. Louis) and GDELT Project. FRED provides market and energy variables from sources such as the U.S. Energy Information Administration, CBOE, and other financial providers, while GDELT provides large-scale global news coverage. The target variable will be the next-day direction of WTI crude oil prices. Our initial features will be:

- `w_1`: Brent crude price
- `w_2`: OVX oil volatility index
- `w_3`: VIX market volatility index
- `w_4`: S&P 500 index
- `w_5`: broad U.S. dollar index
- `w_6`: 10-year Treasury yield
- `w_7`: GDELT daily count of oil-related news articles
- `w_8`: GDELT average tone of oil-related news
- `w_9`: GDELT geopolitical tension feature based on oil-related coverage mentioning Iran, war, conflict, or sanctions
- `w_10`: WTI-Brent spread as an extracted feature

Since these variables are available at the daily level over multiple years, the merged dataset should contain well above the 500 observations required for the project. In preprocessing, we will merge all sources by trading day, inspect which dates are missing because of market holidays or reporting gaps, convert all predictors to consistent numeric formats, and standardize units where needed.