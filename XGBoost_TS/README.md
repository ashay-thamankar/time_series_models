# XGBoost for Time Series Forecasting

## 1. Introduction

XGBoost (Extreme Gradient Boosting) is an optimized gradient-boosted decision-tree library. It is widely used for regression and classification tasks. For time series forecasting, XGBoost is used as a supervised machine-learning model: historical observations and other explanatory variables are transformed into features, and the model learns to predict a future target.

Unlike ARIMA, SARIMA, or exponential smoothing, XGBoost does not have an inherent time-series structure. It does not automatically know that one row comes before another. We must provide temporal context through feature engineering.

This repository example uses daily retail demand and demonstrates:

- Lag features
- Rolling-window statistics
- Calendar and cyclical features
- Known-in-advance promotion information
- Chronological train/validation/test splits
- XGBoost regression
- MAE, RMSE, WMAPE, and bias
- Feature importance
- Recursive multi-step forecasting

## 2. What is XGBoost?

XGBoost stands for **Extreme Gradient Boosting**. It builds an ensemble of decision trees sequentially. Each new tree is trained to improve the predictions made by the existing ensemble by reducing the chosen loss function.

For regression, the model prediction can be viewed conceptually as an additive ensemble:

$$
\hat{y}_i = \sum_{k=1}^{K} f_k(x_i), \quad f_k \in \mathcal{F}
$$

where:

- $x_i$ is the feature vector for observation $i$
- $f_k$ is the prediction from tree $k$
- $K$ is the number of trees
- $\hat{y}_i$ is the final prediction

The training objective balances prediction error and model complexity:

$$
\mathcal{L} = \sum_i l(y_i, \hat{y}_i) + \sum_k \Omega(f_k)
$$

Here, $l$ is the loss function and $\Omega$ penalizes overly complex trees. Regularization helps control overfitting.

### Gradient boosting intuition

1. Start with an initial prediction.
2. Calculate the errors (more precisely, gradients of the loss).
3. Train a new tree to improve the current predictions.
4. Add the new tree's contribution, scaled by the learning rate.
5. Repeat for the configured number of boosting rounds.

XGBoost includes regularization, shrinkage, row/column subsampling, and efficient tree-building algorithms. See the official [XGBoost documentation](https://xgboost.readthedocs.io/en/stable/).

## 3. How do we use XGBoost for time series?

A time series is converted into a tabular supervised-learning dataset.

Suppose daily demand is:

| Date | Demand |
|---|---:|
| Monday | 100 |
| Tuesday | 110 |
| Wednesday | 105 |
| Thursday | 120 |

For a one-step-ahead model, the row for Thursday can use earlier demand values as predictors:

| Target date | Lag 1 | Lag 2 | Lag 3 | Target |
|---|---:|---:|---:|---:|
| Thursday | 105 | 110 | 100 | 120 |

The model learns a mapping:

$$
\hat{y}_t = f(y_{t-1}, y_{t-2}, \ldots, X_t)
$$

where $X_t$ can contain calendar variables and external information known for time $t$.

The target is the value to forecast. Features must only contain information available when the forecast is created.

## 4. Feature engineering

Feature engineering is one of the most important parts of tree-based time-series forecasting.

### 4.1 Lag features

Lag features provide historical target values to the model.

$$
Lag_k(t) = y_{t-k}
$$

Examples:

- `lag_1`: yesterday's demand
- `lag_7`: demand seven days ago (same weekday last week)
- `lag_14`: demand two weeks ago
- `lag_28`: demand four weeks ago

Lags should reflect the data frequency and business cycles. For weekly data, lags 1, 2, 4, 13, and 52 may be useful. For hourly data, lags 1, 24, and 168 may capture short-term, daily, and weekly patterns.

### 4.2 Rolling-window features

Rolling features summarize recent history.

Rolling mean:

$$
RollingMean_w(t) = \frac{1}{w}\sum_{j=1}^{w} y_{t-j}
$$

Rolling standard deviation:

$$
RollingStd_w(t) = Std(y_{t-1}, \ldots, y_{t-w})
$$

Other useful statistics include rolling minimum, maximum, median, and sum.

**Leakage prevention:** shift the target before calculating rolling statistics. In pandas:

```python
shifted = df["demand"].shift(1)
df["rolling_mean_7"] = shifted.rolling(7).mean()
```

This ensures that the feature for date $t$ does not include the target $y_t$ itself.

### 4.3 Calendar features

Calendar features allow the model to learn systematic demand differences:

- Day of week
- Day of month
- Week of year
- Month
- Quarter
- Weekend indicator
- Public holiday indicator
- Payday or month-end indicator

Cyclical variables can represent repeating calendar patterns smoothly:

$$
DayOfWeekSin = \sin(2\pi \cdot dow/7)
$$

$$
DayOfWeekCos = \cos(2\pi \cdot dow/7)
$$

Sine and cosine encode the cyclical relationship between the end and beginning of a cycle. For example, Sunday and Monday are adjacent in the weekly cycle.

### 4.4 External / exogenous features

External variables can explain demand changes that are not captured by demand history alone:

- Price and discount
- Promotion flag or promotion depth
- Holiday and event indicators
- Weather
- Marketing activity
- Store opening hours
- Inventory availability
- Product lifecycle information

Only use values that are genuinely available at the forecast origin. For example, a future promotion plan may be known, while actual future weather is not. If a future feature is unknown, it must be forecast separately, scenario-based, or omitted.

## 5. XGBoost model and important parameters

The example uses `XGBRegressor` with a squared-error objective.

```python
from xgboost import XGBRegressor

model = XGBRegressor(
    objective="reg:squarederror",
    n_estimators=700,
    learning_rate=0.03,
    max_depth=5,
    min_child_weight=5,
    subsample=0.85,
    colsample_bytree=0.85,
    reg_lambda=5.0,
    random_state=42,
    n_jobs=-1,
    tree_method="hist"
)
```

| Parameter | Meaning | Practical effect |
|---|---|---|
| `n_estimators` | Number of boosting trees | More trees can improve fit but may overfit |
| `learning_rate` | Contribution of each tree | Smaller values generally require more trees |
| `max_depth` | Maximum depth of each tree | Controls tree complexity |
| `min_child_weight` | Minimum child-node weight | Larger values make splitting more conservative |
| `subsample` | Fraction of training rows sampled per tree | Adds randomness and can reduce overfitting |
| `colsample_bytree` | Fraction of features sampled per tree | Adds feature-level randomness |
| `reg_lambda` | L2 regularization | Penalizes large leaf weights |
| `reg_alpha` | L1 regularization | Can encourage sparse leaf weights |
| `objective` | Learning objective | `reg:squarederror` is a common regression objective |
| `tree_method` | Tree construction algorithm | `hist` is an efficient histogram-based method |

These parameters should be tuned using time-aware validation. Do not assume one parameter set is best for every dataset.

## 6. Forecasting strategies

A key design decision is how to generate multiple future predictions.

### 6.1 One-step-ahead rolling forecast

At each time step, predict the next period using actual observations available up to that point. Once the actual demand arrives, it can be used to forecast the next day.

Example:

- Predict Tuesday using Monday's actual demand.
- Once Tuesday's actual demand is known, predict Wednesday.
- Continue in the same way.

This is suitable when forecasts are refreshed frequently and actuals arrive between forecast steps.

### 6.2 Recursive multi-step forecast

For a forecast horizon of several future periods from one origin, future actual values are not available. The model predicts the first future period, then uses its own prediction to construct features for the next period.

$$
\hat{y}_{t+1} = f(X_{t+1})
$$

$$
\hat{y}_{t+2} = f(\hat{y}_{t+1}, y_t, y_{t-1}, \ldots)
$$

The process repeats for the full horizon.

**Limitation:** prediction errors can accumulate because earlier predictions become inputs to later predictions.

### 6.3 Direct forecasting

A separate model can be trained for each horizon:

- Model 1 predicts $y_{t+1}$
- Model 2 predicts $y_{t+2}$
- Model 7 predicts $y_{t+7}$

This avoids feeding predictions back as lags, but requires more models and horizon-specific training examples.

### 6.4 Multi-output forecasting

A model can be trained to predict several future periods simultaneously, if the chosen estimator and setup support the desired multi-output strategy. This can model horizon outputs jointly, but it requires careful target construction and validation.

## 7. Train, validation, and test strategy

Time-series data must be split chronologically.

Example:

- Training: earliest observations through December 2023
- Validation: January–March 2024
- Test: April–June 2024

Do not randomly shuffle observations into training and test sets. A random split can let the model train on future periods and evaluate on earlier periods, producing an unrealistic estimate of forecasting performance.

For more robust evaluation, use rolling-origin or expanding-window validation. Each fold trains on the past and validates on a later period. Scikit-learn's [time-series lagged-feature example](https://scikit-learn.org/stable/auto_examples/applications/plot_time_series_lagged_features.html) explains why time-aware splitting matters.

### Match evaluation to deployment

The example notebook evaluates validation and test as **rolling one-step-ahead forecasts**, where previous actual demand becomes available each day. Its 30-day future forecast is **recursive**, because actual future demand is unavailable.

These are different forecast tasks and should not be confused. If a business issues a 30-day forecast once per month, validate using a 30-day fixed-origin strategy. If it refreshes tomorrow's forecast every day, rolling one-step evaluation may be appropriate.

## 8. Evaluation metrics

### Mean Absolute Error (MAE)

$$
MAE = \frac{1}{n}\sum_{t=1}^{n}|y_t-\hat{y}_t|
$$

Measures average absolute error in the target's units.

### Root Mean Squared Error (RMSE)

$$
RMSE = \sqrt{\frac{1}{n}\sum_{t=1}^{n}(y_t-\hat{y}_t)^2}
$$

Penalizes large errors more heavily than MAE.

### Weighted Mean Absolute Percentage Error (WMAPE)

$$
WMAPE = \frac{\sum_t |y_t-\hat{y}_t|}{\sum_t |y_t|}\times 100
$$

Useful for aggregating absolute error relative to total actual volume. It is unsuitable or unstable when the denominator is zero or very small, and may be difficult to interpret for signed targets.

### Bias

$$
Bias = \frac{1}{n}\sum_{t=1}^{n}(\hat{y}_t-y_t)
$$

- Positive bias: over-forecasting
- Negative bias: under-forecasting
- Bias near zero: average errors balance, but individual errors may still be large

Always compare against relevant baselines, especially naive and seasonal-naive forecasts.

## 9. Feature importance and explainability

XGBoost provides feature-importance measures such as:

- **Weight:** how often a feature is used in splits
- **Gain:** average loss reduction from splits using a feature
- **Cover:** number/weight of observations affected by those splits

Feature importance helps identify which inputs the fitted model relied on. It does not establish causality. Correlated features (for example, `lag_7` and `rolling_mean_7`) can share importance. For deeper interpretation, consider permutation importance or SHAP values, computed on a temporally held-out dataset.

## 10. Applying XGBoost to multiple item-location time series

Retail and supply-chain forecasting commonly involves many item-location combinations.

A practical global-model approach:

1. Sort data by item, location, and date.
2. Create lag and rolling features independently within each item-location group.
3. Add item, location, category, lifecycle, and calendar features.
4. Combine rows from eligible series into one training dataset.
5. Train a global XGBoost model across the panel.
6. Evaluate at the required business aggregation levels.

Example of group-safe lag creation:

```python
df = df.sort_values(["item", "location", "date"])

df["lag_1"] = (
    df.groupby(["item", "location"])["demand"].shift(1)
)

df["lag_7"] = (
    df.groupby(["item", "location"])["demand"].shift(7)
)

df["rolling_mean_7"] = (
    df.groupby(["item", "location"])["demand"]
      .transform(lambda s: s.shift(1).rolling(7).mean())
)
```

Never calculate lags across item-location boundaries. Otherwise, the end of one series can incorrectly become a feature for another.

### Global model vs local model

| Approach | Description | Consideration |
|---|---|---|
| Local model | Train one model per item-location | Can capture series-specific patterns but may have little data per series |
| Global model | Train one model across many series | Shares information and scales well, but needs series identifiers or metadata |
| Segmented models | Train models for groups of similar series | Balances pooling and specialization |

For intermittent demand, cold-start products, and sparse series, evaluate whether XGBoost is appropriate. Croston-family methods or pooled/hybrid approaches may be stronger baselines.

## 11. Advantages

- Captures nonlinear relationships and feature interactions.
- Handles mixed feature types after suitable encoding.
- Can incorporate external regressors.
- Does not require the target series to be stationary in the same way as classical ARIMA models.
- Often performs well on large tabular datasets and panel forecasting problems.
- Offers regularization and feature-importance tools.
- Can model complex effects such as promotion × weekday interactions.

## 12. Limitations

- Requires thoughtful feature engineering.
- Does not automatically model temporal order or seasonality.
- Recursive multi-step forecasts can accumulate errors.
- Future external variables must be known or separately estimated.
- Can overfit without time-aware validation and regularization.
- Standard tree models do not extrapolate a smooth trend beyond patterns represented in training data particularly well.
- Large panel datasets can require substantial memory and careful feature generation.
- Feature importance is not causal explanation.

## 13. When should we use XGBoost?

Good candidates include:

- Retail demand affected by promotions, price, holidays, and calendar effects.
- Demand forecasting across many item-location combinations.
- Forecasting with nonlinear relationships and interactions.
- Problems with rich tabular data and external regressors.
- Forecasting where a global model can learn shared patterns across series.

It may be less attractive when the dataset is very small, there are very few explanatory variables, the series is highly intermittent, or a simple statistical baseline already performs well.

## 14. XGBoost vs traditional time-series models

| Aspect | ARIMA / SARIMA | XGBoost |
|---|---|---|
| Temporal structure | Built into model | Supplied through engineered features |
| Nonlinear relationships | Limited in standard form | Captures nonlinear splits and interactions |
| External variables | Supported by ARIMAX/SARIMAX | Added as features |
| Stationarity | Often important | Not a strict general requirement |
| Interpretability | Coefficients and diagnostics | Feature importance / SHAP |
| Multi-step forecasts | Model-based recursion | Recursive, direct, or multi-output strategy |
| Panel forecasting | Separate or specialized approaches | Global models are natural |

No model is universally best. Compare models using the same forecast origin, horizon, target aggregation, and evaluation metric.

## 15. Notebook workflow

Python Implementation: [Notebook Link](https://github.com/ashay-thamankar/time_series_models/blob/main/XGBoost_TS/XGBoost_for_Time_Series_Forecasting.ipynb) contains:

1. Synthetic daily retail demand generation
2. Time-series visualization
3. Lag feature engineering
4. Rolling-window feature engineering
5. Calendar and cyclical features
6. Chronological train/validation/test split
7. XGBoost model training
8. MAE, RMSE, WMAPE, and bias evaluation
9. Validation and test forecast plots
10. Feature-importance analysis
11. Recursive 30-day forecast
12. Practical limitations and next experiments

## 17. Key takeaway

**XGBoost turns time-series forecasting into a supervised learning problem.** Its forecasting strength comes from carefully designed lag, rolling, calendar, and external features. The most important practical disciplines are preventing leakage, evaluating chronologically, and matching the forecast strategy to how predictions will actually be used.
