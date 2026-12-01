# LightGBM for Time Series Forecasting

## 1. Introduction

LightGBM (Light Gradient Boosting Machine) is a gradient-boosting framework based on decision trees. It is designed for efficient training on large tabular datasets and is used for regression, classification, and ranking.

For time-series forecasting, LightGBM is used as a supervised machine-learning model. Historical observations are transformed into features such as lags, rolling statistics, calendar variables, and external drivers. The model learns the relationship between these features and a future target.

**LightGBM is not inherently time-aware.** It does not automatically understand chronological order. Temporal information must be supplied through causal feature engineering, and evaluation must respect time.

Official documentation: https://lightgbm.readthedocs.io/en/stable/

## 2. What is LightGBM?

LightGBM builds an ensemble of decision trees sequentially. Each new tree attempts to improve the predictions made by the existing ensemble by reducing the chosen loss function.

A conceptual additive model is:

$$
\\hat{y}_i = \\sum_{k=1}^{K} f_k(x_i)
$$

where $x_i$ is the feature vector, $f_k$ is the prediction from tree $k$, and $K$ is the number of trees.

The training objective balances prediction loss and model complexity:

$$
\\mathcal{L} = \\sum_i l(y_i, \\hat{y}_i) + \\sum_k \\Omega(f_k)
$$

Here, $l$ is the loss function and $\\Omega$ is a regularization term.

## 3. How LightGBM works

### 3.1 Histogram-based learning

LightGBM groups continuous feature values into discrete bins and evaluates candidate splits using those bins rather than checking every possible threshold. This can reduce memory usage and speed up split finding. The number of bins can be controlled using `max_bin`.

### 3.2 Leaf-wise tree growth

LightGBM grows trees leaf-wise (best-first) by default. At each step, it expands the leaf that gives the largest reduction in the objective. This can reduce loss efficiently, but may create deep, asymmetric trees and overfit, particularly on small datasets. Control complexity using `num_leaves`, `max_depth`, `min_child_samples`, and regularization.

### 3.3 Gradient-based One-Side Sampling (GOSS)

GOSS prioritizes observations with larger gradients, which tend to be examples the current model is fitting less well. It samples a subset of observations with smaller gradients and reweights the sampled observations. Intuitively, it retains informative high-gradient observations while reducing the data used for split finding.

### 3.4 Exclusive Feature Bundling (EFB)

In sparse datasets, some features are rarely nonzero at the same time. EFB bundles mutually exclusive features together to reduce the effective feature space and training cost.

GOSS and EFB are LightGBM efficiency techniques, not time-series features. Temporal information still comes from feature engineering.

## 4. Converting a time series into supervised learning

Suppose daily demand is 100, 110, 105, and 120 from Monday to Thursday. For a one-step-ahead forecast, the Thursday row can use previous demand values:

| Target date | Lag 1 | Lag 2 | Lag 3 | Target |
|---|---:|---:|---:|---:|
| Thursday | 105 | 110 | 100 | 120 |

The model learns:

$$
\\hat{y}_t = f(y_{t-1}, y_{t-2}, \\ldots, X_t)
$$

where $X_t$ contains calendar variables and external information known at forecast creation time.

## 5. Feature engineering

### 5.1 Lag features

Lag features provide historical target values:

$$
Lag_k(t) = y_{t-k}
$$

Examples: `lag_1` (previous day's demand), `lag_7` (same weekday last week), `lag_14`, and `lag_28`. Choose lags based on data frequency and business cycles. For hourly demand, lags 1, 24, and 168 may represent recent, daily, and weekly patterns.

### 5.2 Rolling-window features

Rolling statistics summarize recent history.

$$
RollingMean_w(t) = \\frac{1}{w}\\sum_{j=1}^{w} y_{t-j}
$$

$$
RollingStd_w(t) = Std(y_{t-1}, \\ldots, y_{t-w})
$$

Other options include rolling minimum, maximum, median, and sum.

**Prevent leakage by shifting before rolling:**

```python
shifted = df["demand"].shift(1)
df["rolling_mean_7"] = shifted.rolling(7).mean()
```

This ensures that the feature for date $t$ does not include target $y_t$.

### 5.3 Calendar features

Calendar features can capture day of week, day of month, week of year, month, quarter, weekend, public holidays, payday, and local events.

Cyclical encoding represents repeating patterns smoothly:

$$
DOW_{sin} = \\sin(2\\pi \\cdot dow/7)
$$

$$
DOW_{cos} = \\cos(2\\pi \\cdot dow/7)
$$

### 5.4 External variables

Potential external drivers include price, discount, promotion flag/depth, holidays, weather, marketing activity, store opening hours, inventory availability, and product lifecycle information.

Only use values genuinely available at forecast creation time. A planned promotion calendar may be known for future dates; actual future weather generally is not. Unknown future inputs must be forecast separately, scenario-based, or excluded.

## 6. LightGBM model and important parameters

The notebook uses `LGBMRegressor` from LightGBM's scikit-learn API.

```python
from lightgbm import LGBMRegressor

model = LGBMRegressor(
    objective="regression",
    boosting_type="gbdt",
    n_estimators=3000,
    learning_rate=0.03,
    num_leaves=31,
    max_depth=-1,
    min_child_samples=25,
    subsample=0.85,
    subsample_freq=1,
    colsample_bytree=0.85,
    reg_alpha=0.0,
    reg_lambda=5.0,
    random_state=42,
    n_jobs=-1
)
```

| Parameter | Meaning | Practical impact |
|---|---|---|
| `boosting_type` | Boosting algorithm (`gbdt`, `dart`, `rf`) | `gbdt` is the standard gradient-boosting choice |
| `n_estimators` | Maximum boosting iterations | More trees can improve fit but may overfit |
| `learning_rate` | Contribution of each tree | Smaller values often require more trees |
| `num_leaves` | Maximum leaves per tree | Main control on tree complexity |
| `max_depth` | Maximum tree depth | Limits deep trees |
| `min_child_samples` | Minimum observations in a leaf | Larger values make the model more conservative |
| `subsample` | Fraction of rows sampled | Adds randomness and can reduce overfitting |
| `subsample_freq` | Frequency of row sampling | Must be positive to activate bagging |
| `colsample_bytree` | Fraction of features sampled per tree | Can reduce overfitting |
| `reg_alpha` | L1 regularization | Penalizes leaf weights |
| `reg_lambda` | L2 regularization | Penalizes large leaf weights |
| `max_bin` | Maximum bins per feature | Influences speed and split resolution |
| `random_state` | Random seed | Supports reproducibility |

Because LightGBM grows trees leaf-wise, `num_leaves` is an important complexity parameter. When `max_depth` is positive, a useful upper bound is:

$$
num\\_leaves \\leq 2^{max\\_depth}
$$

This is a practical guideline, not a guarantee against overfitting.

## 7. Early stopping

Early stopping monitors a metric on a validation set. If the metric does not improve for a configured number of boosting rounds, training stops.

```python
from lightgbm import early_stopping, log_evaluation

model.fit(
    X_train, y_train,
    eval_set=[(X_valid, y_valid)],
    eval_metric="l1",
    callbacks=[
        early_stopping(100, first_metric_only=True),
        log_evaluation(200)
    ]
)
```

The best iteration is available through `model.best_iteration_`. Use a validation period that occurs after the training period. Repeatedly tuning against one validation period can overfit it; rolling-origin validation is more robust.

## 8. Forecasting strategies

### 8.1 Rolling one-step-ahead

Predict the next period using actual observations available up to that point. When the actual arrives, it becomes available for the next prediction. This is suitable when forecasts are refreshed frequently and actuals arrive between forecast steps.

### 8.2 Recursive multi-step forecasting

For a fixed-origin forecast, future actuals are unavailable. Predict the first future period, append the prediction to history, and use it to construct the next period's features.

$$
\\hat{y}_{t+1} = f(X_{t+1})
$$

$$
\\hat{y}_{t+2} = f(\\hat{y}_{t+1}, y_t, y_{t-1}, \\ldots)
$$

Repeat for the full horizon. Errors can accumulate because predictions become future input features.

### 8.3 Direct forecasting

Train separate models for different horizons, such as one model for $t+1$, another for $t+7$, and another for $t+30$. This avoids feeding predictions back as lags but requires horizon-specific training examples and models.

### 8.4 Multi-output forecasting

A multi-output approach predicts several future periods together. It requires a target matrix and a compatible estimator or wrapper. It can learn relationships between horizons but needs careful validation.

## 9. Chronological train / validation / test strategy

Example: training through December 2023, validation January–March 2024, and test April–June 2024. Do not randomly shuffle time-series observations. Random splitting can allow training data to contain future observations relative to test rows.

For robust model selection, use rolling-origin or expanding-window validation. Each fold trains on past observations and validates on a later time window.

**Match evaluation to deployment:** the notebook's validation/test predictions are rolling one-step-ahead forecasts, where prior actual demand becomes available each day. Its future 30-day forecast is recursive and fixed-origin. These are different tasks. If the business issues one 30-day forecast at the beginning of a month, validate using a fixed-origin 30-day horizon.

## 10. Evaluation metrics

### Mean Absolute Error (MAE)

$$
MAE = \\frac{1}{n}\\sum_{t=1}^{n}|y_t-\\hat{y}_t|
$$

Average absolute error in target units.

### Root Mean Squared Error (RMSE)

$$
RMSE = \\sqrt{\\frac{1}{n}\\sum_{t=1}^{n}(y_t-\\hat{y}_t)^2}
$$

Penalizes large errors more heavily than MAE.

### Weighted Mean Absolute Percentage Error (WMAPE)

$$
WMAPE = \\frac{\\sum_t |y_t-\\hat{y}_t|}{\\sum_t |y_t|}\\times 100
$$

Useful for total absolute error relative to total actual volume. It is unstable when the denominator is zero or very small and is not suitable for signed targets.

### Bias

$$
Bias = \\frac{1}{n}\\sum_{t=1}^{n}(\\hat{y}_t-y_t)
$$

Positive bias indicates over-forecasting; negative bias indicates under-forecasting. Near-zero average bias does not mean individual errors are small.

Always compare against naive and seasonal-naive baselines.

## 11. Feature importance

LightGBM offers `split` importance (number of times a feature is used in a split) and `gain` importance (total objective improvement attributed to splits using the feature). Gain is often useful for ranking features by their contribution to loss reduction.

Importance is model-relative and does not prove causality. Correlated lag and rolling features can divide importance. For deeper interpretation, consider permutation importance or SHAP on temporally held-out data.

## 12. Applying LightGBM to item-location series

Supply-chain forecasting often contains many item-location combinations. A global model can learn across multiple series, provided features are constructed independently within each series.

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

Never calculate lags across item-location boundaries.

| Approach | Description | Consideration |
|---|---|---|
| Local model | One model per item-location | Can specialize but may have limited data |
| Global model | One model across many series | Shares information and scales well |
| Segmented model | Models for groups of similar series | Balances pooling and specialization |

Include item, location, category, lifecycle, and other metadata where useful. Keep categorical mappings consistent between training and inference. LightGBM supports categorical features when represented appropriately, including pandas categorical columns. For intermittent demand and cold-start items, compare with Croston-family methods and other pooled approaches.

## 13. LightGBM vs XGBoost

| Aspect | LightGBM | XGBoost |
|---|---|---|
| Tree growth | Leaf-wise by default | Common tree methods grow level-wise; other policies available |
| Efficiency techniques | Histogram, GOSS, EFB | Histogram and other optimized algorithms |
| Complexity control | `num_leaves`, `max_depth`, `min_child_samples` | `max_depth`, `min_child_weight`, regularization |
| Categorical data | Native categorical feature support | Categorical support with suitable configuration |
| Time awareness | Requires engineered time features | Requires engineered time features |

Neither algorithm is universally better. Compare using identical features, forecast origins, horizons, and metrics.

## 14. Advantages

- Efficient training on large tabular datasets.
- Captures nonlinear relationships and feature interactions.
- Supports external variables.
- Can work well for global models across many series.
- Offers regularization and early stopping.
- Provides feature-importance measures.
- Supports categorical features when correctly configured.

## 15. Limitations

- Does not automatically understand time or seasonality.
- Requires careful feature engineering.
- Leaf-wise growth can overfit without complexity controls.
- Recursive forecasts can accumulate errors.
- Future external variables must be known or estimated.
- Tree models generally do not extrapolate smooth trends beyond patterns represented in training data particularly well.
- Feature importance is not causal explanation.
- A more complex model does not guarantee better forecasting accuracy.

## 16. When should we use LightGBM?

Good candidates include retail demand influenced by promotions, prices, holidays, and calendar effects; large item-location panels; forecasting with nonlinear relationships; rich tabular data and external regressors; and global forecasting where related series can share information.

It may be less attractive when the dataset is very small, the series is highly intermittent, there are few useful explanatory features, or a simple statistical model already performs well.

## 17. Notebook workflow

Python Implementation: [Notebook Link](https://github.com/ashay-thamankar/time_series_models/blob/main/LightGBM_TS/LightGBM_for_Time_Series_Forecasting.ipynb) contains synthetic daily retail-demand generation, visualization, lag and rolling feature engineering, calendar features, chronological splits, LightGBM training and early stopping, metrics, forecast plots, gain-based feature importance, and a recursive 30-day forecast.

## 18. Key takeaway

**LightGBM makes gradient-boosted decision trees efficient for large tabular forecasting problems.** Forecast quality depends on causal lag and rolling features, suitable calendar and external variables, appropriate tree complexity, and validation that mirrors the operational forecast process.
