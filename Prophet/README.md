# Prophet for Time Series Forecasting

## 1. Introduction

**Prophet** is an open-source forecasting procedure originally developed by Facebook (now Meta). It is designed for business time series that may contain strong seasonal patterns, trend changes, holidays, and other calendar effects. It provides an interpretable decomposition and a relatively straightforward workflow.

Prophet is not a universal forecasting solution. It may be less suitable for intermittent/zero-heavy demand, very short histories, highly irregular dynamics, or problems where information should be shared across many related series.

## 2. Core model intuition

A simplified representation is:

$$
y(t) = g(t) + s(t) + h(t) + \beta^T x(t) + \epsilon_t
$$

- $y(t)$: observed target.
- $g(t)$: trend.
- $s(t)$: seasonal component.
- $h(t)$: holiday/event effects.
- $x(t)$: external regressors, such as promotion or price.
- $\beta$: regressor coefficients.
- $\epsilon_t$: remaining error.

In **additive mode**, component effects are added to the trend:

$$
y(t) = g(t) + s(t) + h(t) + \beta^T x(t) + \epsilon_t
$$

In **multiplicative mode**, seasonal and holiday effects scale with the trend level. Conceptually:

$$
y(t) = g(t)(1+s(t)+h(t)) + \beta^T x(t) + \epsilon_t
$$

This is an intuition-level representation; implementation details are more nuanced.

- Additive: seasonal amplitude is approximately constant.
- Multiplicative: seasonal amplitude grows or shrinks with the series level.

Choose using business understanding and time-based validation. Multiplicative seasonality generally requires positive target values.

## 3. Trend component

The trend captures long-term direction. Prophet supports linear and logistic growth.

### 3.1 Linear growth

The linear trend is piecewise linear. Its slope may change at selected changepoints. A simplified expression is:

$$
g(t) = (k + a(t)^T\delta)t + (m + a(t)^T\gamma)
$$

- $k$: initial growth rate.
- $m$: offset.
- $\delta$: slope changes at changepoints.
- $a(t)$: indicator vector for changepoints that have occurred.
- $\gamma$: adjustments that maintain continuity.

Prophet automatically places candidate changepoints in the historical training period and regularizes their effect.

### 3.2 Logistic growth

Logistic growth can represent a series approaching a meaningful saturation limit:

$$
g(t) = \frac{C}{1+\exp(-k(t-m))}
$$

Here, $C$ is the carrying capacity, $k$ controls growth rate, and $m$ controls the midpoint. Prophet requires a `cap` column in both training and prediction data. An optional `floor` defines a lower bound. Only use a cap grounded in a real constraint, such as capacity or market size.

## 4. Changepoints and trend flexibility

Business trends may change because of pricing, distribution expansion, product launches, supply disruptions, or market shifts.

| Parameter | Purpose |
|---|---|
| `changepoint_prior_scale` | Controls how much the trend can change |
| `n_changepoints` | Number of candidate changepoints |
| `changepoint_range` | Fraction of history used to place automatic changepoints |
| `changepoints` | Optional manually supplied changepoint dates |

A larger `changepoint_prior_scale` permits more flexibility. Too large may overfit noise; too small may miss genuine changes. Tune it on validation data.

## 5. Seasonality component

Seasonality captures repeating patterns: weekly, yearly, daily (for sub-daily data), or custom cycles.

Prophet represents seasonality using a Fourier series:

$$
s(t) = \sum_{n=1}^{N}\left[
a_n\cos\left(\frac{2\pi nt}{P}\right)
+b_n\sin\left(\frac{2\pi nt}{P}\right)
\right]
$$

- $P$: seasonal period.
- $N$: Fourier order.
- $a_n,b_n$: learned coefficients.

Higher Fourier order permits more complex seasonal shapes but can overfit. Custom seasonality can be added:

```python
model.add_seasonality(name="monthly", period=30.5, fourier_order=5)
```

A repeating 30.5-day pattern is not identical to a calendar-month effect. Month-end and holiday effects may need separate treatment.

## 6. Holidays and events

Prophet accepts a holiday dataframe containing `holiday` and `ds`. Optional columns include `lower_window`, `upper_window`, and event-specific `prior_scale`.

```python
holidays = pd.DataFrame({
    "holiday": ["holiday_event", "holiday_event"],
    "ds": pd.to_datetime(["2024-12-25", "2025-12-25"]),
    "lower_window": [-1, -1],
    "upper_window": [1, 1]
})
model = Prophet(holidays=holidays)
```

Use the correct country, region, retailer, and business calendar. The same event can increase demand for one category and reduce it for another.

## 7. Additional regressors

Regressors can explain variation beyond trend, seasonality, and holidays. Examples include promotions, price, discount, marketing, planned closure, weather, and availability indicators.

```python
model = Prophet()
model.add_regressor("promo", standardize=False)
model.fit(train[["ds", "y", "promo"]])

future = future_dates[["ds", "promo"]]
forecast = model.predict(future)
```

**Critical:** every added regressor must have values for future prediction dates. Prophet does not automatically know future promotions, prices, or weather. Use approved plans, justified scenarios, a separately forecast regressor, or omit the variable.

Only use information that would genuinely be available at forecast-generation time. Using realized future regressor values during backtesting causes leakage and overstates performance.

## 8. Uncertainty intervals

Prophet returns:
- `yhat`: point forecast.
- `yhat_lower`: lower uncertainty bound.
- `yhat_upper`: upper uncertainty bound.

Set the nominal interval width:

```python
model = Prophet(interval_width=0.95)
```

Intervals are not guarantees. Evaluate their empirical coverage on historical holdout periods. A nominal 95% interval should be checked to see how often actual values fall inside it.

## 9. Important parameters

| Parameter | Description |
|---|---|
| `growth` | `linear` or `logistic` trend |
| `seasonality_mode` | `additive` or `multiplicative` |
| `yearly_seasonality` | Enables/configures yearly seasonality |
| `weekly_seasonality` | Enables/configures weekly seasonality |
| `daily_seasonality` | Enables/configures daily seasonality |
| `changepoint_prior_scale` | Trend flexibility |
| `seasonality_prior_scale` | Seasonal flexibility |
| `holidays_prior_scale` | Holiday-effect flexibility |
| `interval_width` | Prediction interval width |
| `n_changepoints` | Candidate changepoint count |
| `changepoint_range` | Portion of history used for automatic changepoints |

Defaults are a starting point, not a guarantee of good forecasts.

## 10. End-to-end workflow

1. Understand the target, granularity, units, and aggregation level.
2. Prepare dates and rename the target columns to `ds` and `y`.
3. Check missing dates, duplicate timestamps, invalid values, outliers, and stockout effects.
4. Explore trend, weekly/yearly seasonality, events, and structural changes.
5. Build an appropriate public-holiday and business-event calendar.
6. Add only useful regressors with future values available at forecast time.
7. Split chronologically into training, validation, and test periods.
8. Fit a baseline Prophet model.
9. Tune flexibility and model choices using validation data.
10. Inspect components and residual behavior.
11. Evaluate once on an untouched test set.
12. Refit using available history and prepare future regressors for deployment.
13. Monitor accuracy, bias, interval coverage, and data quality.

## 11. Evaluation metrics

### Mean Absolute Error (MAE)

$$
MAE = \frac{1}{n}\sum_{t=1}^{n}|y_t-\hat{y}_t|
$$

Average absolute error in target units.

### Root Mean Squared Error (RMSE)

$$
RMSE = \sqrt{\frac{1}{n}\sum_{t=1}^{n}(y_t-\hat{y}_t)^2}
$$

Penalizes larger misses more heavily than MAE.

### Weighted Mean Absolute Percentage Error (WMAPE)

$$
WMAPE = \frac{\sum_{t=1}^{n}|y_t-\hat{y}_t|}
{\sum_{t=1}^{n}|y_t|}\times 100
$$

Scales total absolute error by total actual volume. It is undefined when the denominator is zero.

### Bias

One common convention is:

$$
Bias = \frac{1}{n}\sum_{t=1}^{n}(\hat{y}_t-y_t)
$$

Positive bias indicates over-forecasting; negative bias indicates under-forecasting. Document the sign convention used.

## 12. Retail and supply-chain applications

Potential use cases include store/category demand with weekly and yearly patterns, holiday-sensitive demand, and forecasts influenced by known promotions.

Limitations to consider:

1. **Intermittent demand:** Prophet is not specifically designed for sparse, zero-heavy demand. Compare Croston-family methods or global models.
2. **Many related series:** thousands of independent Prophet fits can be expensive and do not automatically share information across items or locations.
3. **Future regressors:** future promotion, price, and weather values must be known or separately forecast.
4. **Stockouts:** sales can be lower than true demand when inventory is unavailable. Prophet does not automatically correct lost sales.
5. **Hierarchy:** independent forecasts may not sum across item, category, location, and region; reconciliation may be needed.
6. **Structural breaks:** sudden business changes may require suitable changepoints, regressors, or retraining.
7. **Calendar effects:** event impacts vary by market, region, retailer, and category.
8. **Complexity:** interpretable components do not guarantee better accuracy.

Benchmark Prophet against seasonal-naive, ETS, ARIMA/SARIMA, and suitable ML methods using identical backtesting windows.

## 13. Prophet vs ARIMA/SARIMA

| Aspect | Prophet | ARIMA / SARIMA |
|---|---|---|
| Trend | Piecewise trend with changepoints | Differencing and autoregressive structure |
| Seasonality | Fourier-based components | Seasonal differencing and seasonal AR/MA terms |
| Holidays | Built-in holiday framework | Usually external variables/custom modeling |
| Regressors | Directly supported | Supported in ARIMAX/SARIMAX |
| Interpretability | Trend, seasonal, holiday components | Coefficients and residual structure |
| Selection | Business-friendly configuration | Order identification and diagnostics |

Neither is universally superior. Select through backtesting on the target series.

## 14. Installation

```bash
pip install prophet pandas numpy matplotlib
```

Current package import:

```python
from prophet import Prophet
```

Older tutorials may use `fbprophet`; current projects should generally use `prophet`. If installation fails, check Python and dependency compatibility in the environment.

## 15. Notebook contents

Python Implementation: [Notebook Link](https://github.com/ashay-thamankar/time_series_models/blob/main/Prophet/Prophet_Forecasting.ipynb) contains:

- Synthetic daily retail demand with trend, weekly/yearly seasonality, promotions, and holidays.
- Custom holiday calendar.
- Chronological train/validation/test split.
- MAE, RMSE, WMAPE, and bias.
- Prophet with an external promotion regressor.
- Validation and test forecasts with uncertainty intervals.
- Trend and seasonal component plots.
- Additive vs multiplicative seasonality comparison.
- Optional logistic growth.
- 90-day future forecast.
- Retail and supply-chain considerations.

## 16. Key takeaways

- Prophet decomposes a series into trend, seasonality, holidays, regressors, and residual error.
- It is useful for calendar-rich business series and interpretable component analysis.
- Changepoint and seasonality prior scales control flexibility.
- Future regressor values must be supplied at prediction time.
- Uncertainty intervals should be evaluated empirically.
- It is not purpose-built for intermittent demand or joint learning across thousands of related series.
- Use chronological validation, an untouched test set, and strong baselines before production selection.

