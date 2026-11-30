# VAR and VARMAX for Multivariate Time Series Forecasting

## 1. Introduction

Many forecasting problems involve several connected time series. In retail and supply-chain planning, demand, inventory, price, promotions, and related product categories can influence one another over time.

A univariate model forecasts one target series. A **multivariate time series model** forecasts several related variables together and can learn relationships between them.

This guide covers:

1. **VAR — Vector Autoregression**
2. **VARMAX — Vector Autoregressive Moving-Average with Exogenous Regressors**

The accompanying notebook builds a synthetic monthly retail example and walks through data preparation, stationarity checks, lag selection, model fitting, validation, diagnostics, test evaluation, and future forecasting.

---

## 2. Multivariate time series: endogenous and exogenous variables

A univariate series contains one observation at each time:

$$y_1, y_2, \ldots, y_T$$

A multivariate series contains a vector of observations at each time:

$$\mathbf{y}_t = \begin{bmatrix} y_{1,t}\\ y_{2,t}\\ \vdots\\ y_{k,t} \end{bmatrix}$$

For example:

$$\mathbf{y}_t = \begin{bmatrix} \mathit{DemandGrowth}_t\\ \mathit{InventoryChange}_t\\ \mathit{PriceChange}_t \end{bmatrix}$$

**Endogenous variables** are modeled jointly. Their past values can help predict every variable in the system.

**Exogenous variables** are external predictors supplied to the model. Examples include planned promotion intensity, known holidays, planned price actions, and weather forecasts.

A crucial operational point: when an exogenous variable is used, its future values must be available when the forecast is generated. Use known plans, scenarios, or separately generated forecasts. Do not accidentally use future realized values that would not have been known at the forecast origin.

---

# Part A — VAR (Vector Autoregression)

## 3. What is VAR?

**Vector Autoregression (VAR)** is a multivariate forecasting model. Each endogenous variable is represented as a linear function of lagged values of all endogenous variables.

A standard VAR($p$) model is:

$$\mathbf{y}_t = \mathbf{c} + A_1\mathbf{y}_{t-1} + A_2\mathbf{y}_{t-2} + \cdots + A_p\mathbf{y}_{t-p} + \mathbf{u}_t$$

Where:

* $\mathbf{y}_t$: vector of $k$ endogenous variables at time $t$.
* $\mathbf{c}$: vector of intercepts.
* $A_i$: $k \times k$ coefficient matrix for lag $i$.
* $p$: autoregressive lag order.
* $\mathbf{u}_t$: vector of innovations / error terms.

### 3.1 How the coefficient matrix works

Consider two variables: demand and inventory.

$$\begin{bmatrix} \mathit{Demand}_t\\ \mathit{Inventory}_t \end{bmatrix} = \begin{bmatrix} c_1\\ c_2 \end{bmatrix} + \begin{bmatrix} a_{11} & a_{12}\\ a_{21} & a_{22} \end{bmatrix} \begin{bmatrix} \mathit{Demand}_{t-1}\\ \mathit{Inventory}_{t-1} \end{bmatrix} + \begin{bmatrix} u_{1,t}\\ u_{2,t} \end{bmatrix}$$

This represents two equations:

$$\mathit{Demand}_t = c_1 + a_{11}\mathit{Demand}_{t-1} + a_{12}\mathit{Inventory}_{t-1} + u_{1,t}$$

$$\mathit{Inventory}_t = c_2 + a_{21}\mathit{Demand}_{t-1} + a_{22}\mathit{Inventory}_{t-1} + u_{2,t}$$

Demand uses its own past value and past inventory. Inventory uses its own past value and past demand. This cross-variable structure is the central idea behind VAR.

### 3.2 How VAR works

1. Select related endogenous variables.
2. Align them to the same frequency and timestamps.
3. Handle missing observations and outliers.
4. Check stationarity.
5. Select lag order $p$.
6. Fit the VAR system.
7. Forecast all endogenous variables together.
8. Evaluate forecast errors and residual diagnostics.

### 3.3 Selecting the lag order

The lag order determines how many past time steps enter the model.

* VAR(1): one previous time step.
* VAR(2): two previous time steps.
* VAR(6): six previous time steps.

Information criteria commonly used for lag selection include:

* **AIC — Akaike Information Criterion**
* **BIC — Bayesian Information Criterion**
* **HQIC — Hannan-Quinn Information Criterion**
* **FPE — Final Prediction Error**

Lower values are preferred among the candidate models compared. BIC generally penalizes model complexity more strongly than AIC.

Information criteria are a starting point, not the final decision. Check validation forecast performance, stability, and residual autocorrelation.

### 3.4 Stationarity in VAR

Classical VAR models are generally applied to stationary endogenous variables. A stationary series has statistical properties such as its mean, variance, and autocovariance that do not change systematically over time.

A series with a strong trend or unit root may need transformation or differencing.

Common approaches:

* First difference: $\Delta y_t = y_t - y_{t-1}$
* Log transformation for positive-valued series.
* Log difference: $\Delta\log(y_t)$, often interpreted as approximate percentage growth.
* Seasonal differencing when seasonal unit roots are present.

The Augmented Dickey-Fuller (ADF) test is one common diagnostic. Its null hypothesis is that the series has a unit root. A small p-value provides evidence against that null. Interpret the test alongside plots, domain knowledge, and other diagnostics.

**Important:** If non-stationary variables are cointegrated, differencing them may discard long-run relationships. A Vector Error Correction Model (VECM) may be more appropriate.

### 3.5 VAR assumptions and considerations

* Endogenous variables should generally be stationary in a standard VAR.
* The system should be stable.
* Variables should share a consistent time frequency.
* Enough observations are needed to estimate the coefficients.
* Residuals should not retain substantial autocorrelation.
* Relationships should be reasonably stable over the training period.

The number of parameters grows quickly. With $k$ variables and $p$ lags, the lag coefficient count is approximately $k^2 p$, plus deterministic terms. Adding many variables can therefore lead to overfitting and unstable estimates.

---

# Part B — VARMAX

## 4. What is VARMAX?

**VARMAX** stands for **Vector Autoregressive Moving-Average with Exogenous Regressors**.

It extends the VAR framework by allowing:

1. Autoregressive terms from lagged endogenous variables.
2. Moving-average terms from lagged innovations.
3. Exogenous predictors.

A simplified VARMAX($p,q$) representation is:

$$\mathbf{y}_t = \mathbf{c} + \sum_{i=1}^{p} A_i\mathbf{y}_{t-i} + \sum_{j=1}^{q} M_j\boldsymbol{\epsilon}_{t-j} + B\mathbf{x}_t + \boldsymbol{\epsilon}_t$$

Where:

* $\mathbf{y}_t$: vector of endogenous variables.
* $p$: autoregressive order.
* $A_i$: autoregressive coefficient matrices.
* $q$: moving-average order.
* $M_j$: moving-average coefficient matrices.
* $\mathbf{x}_t$: vector of exogenous predictors.
* $B$: coefficient matrix linking exogenous predictors to the endogenous variables.
* $\boldsymbol{\epsilon}_t$: innovation vector.

This is a conceptual representation. Software implementations may use state-space parameterizations, and details such as trend treatment and restrictions depend on the implementation.

### 4.1 Autoregressive component

The AR component uses previous endogenous observations. Current demand growth, for example, may depend on lagged demand growth, inventory change, and price change.

### 4.2 Moving-average component

The MA component uses previous innovations / forecast errors. It can represent short-term error dependence that is not fully captured by autoregressive terms.

### 4.3 Exogenous component

Exogenous variables are external inputs that may explain changes in the endogenous series.

| Endogenous variables | Possible exogenous variables |
| --- | --- |
| Demand growth | Promotion intensity |
| Inventory change | Holiday indicator |
| Price change | Planned price action |
| Category sales growth | Weather forecast |

If promotion intensity is used during training, future promotion values must be supplied at prediction time.

### 4.4 Understanding VARMAX order

VARMAX is commonly described using two orders:

$$\text{VARMAX}(p,q)$$

* $p$: autoregressive order.
* $q$: moving-average order.

Examples:

* VARMAX(1,0): AR component only; with exogenous predictors, this is a VARX-style specification.
* VARMAX(1,1): one AR lag and one MA lag.
* VARMAX(2,1): two AR lags and one MA lag.

Compare a small number of plausible orders using validation performance, information criteria, convergence, and residual diagnostics. Higher orders add parameters and can make estimation harder.

### 4.5 Estimation and convergence

In `statsmodels`, VARMAX is estimated using a state-space framework and maximum likelihood.

Potential issues include:

* Convergence warnings.
* Sensitivity to initialization.
* Large parameter counts.
* Different variable scales.
* Overly complex model orders.
* Limited observations relative to model size.

If fitting is unstable, reduce the number of variables or model order, check stationarity and outliers, consider scaling, and review optimizer convergence. A converged optimizer alone does not prove that the model is adequate.

---

## 5. VAR vs VARMAX

| Feature | VAR | VARMAX |
| --- | --- | --- |
| Multiple endogenous variables | Yes | Yes |
| Lagged endogenous values | Yes | Yes |
| Moving-average error terms | No | Yes |
| Exogenous predictors | Not in standard VAR | Yes |
| Complexity | Usually lower | Usually higher |
| Estimation | Relatively straightforward | Can be more demanding |
| Future exogenous inputs needed | No | Yes, when exogenous variables are used |

VARMAX is not automatically better. Prefer it only when the added structure improves out-of-sample performance or provides useful explanatory value.

---

## 6. Notebook example: synthetic retail / supply-chain data

The notebook generates monthly data with three endogenous variables:

* `demand_growth`
* `inventory_change`
* `price_change`

And two exogenous variables:

* `promotion_intensity`
* `holiday_index`

The example uses a synthetic multivariate autoregressive process with cross-variable relationships. These are stationary indicators, not raw demand or inventory levels. This distinction matters: real level series often need transformations or differencing before using standard VAR / VARMAX.

Python Implementation: [Notebook Link](https://github.com/ashay-thamankar/time_series_models/blob/main/VAR_VARMAX/VAR_and_VARMAX_Forecasting.ipynb) contains:

### Workflow

1. Generate synthetic data.
2. Visualize the endogenous series.
3. Run ADF stationarity checks.
4. Split chronologically into train, validation, and test.
5. Select a VAR lag using information criteria.
6. Fit VAR and forecast validation.
7. Fit VARMAX(1,1) with promotion and holiday predictors.
8. Forecast validation using future exogenous inputs.
9. Compare validation metrics.
10. Refit using train + validation.
11. Evaluate once on the held-out test period.
12. Generate a 12-month future forecast.

### Evaluation metrics

**Mean Absolute Error (MAE)**

$$\text{MAE} = \frac{1}{n}\sum_{t=1}^{n}\vert{}y_t - \hat{y}_t\vert{}$$

**Root Mean Squared Error (RMSE)**

$$\text{RMSE} = \sqrt{\frac{1}{n}\sum_{t=1}^{n}(y_t - \hat{y}_t)^2}$$

**Weighted Mean Absolute Percentage Error (WMAPE)**

$$\text{WMAPE} = \frac{\sum_{t=1}^{n}\vert{}y_t - \hat{y}_t\vert{}}{\sum_{t=1}^{n}\vert{}y_t\vert{}}\times 100$$

**Bias**

$$\text{Bias} = \frac{1}{n}\sum_{t=1}^{n}(\hat{y}_t - y_t)$$

The notebook's target variables are signed indicators and can be close to zero. WMAPE can therefore be unstable or difficult to interpret for this example. MAE and RMSE are more meaningful for these transformed targets. For actual non-negative demand levels, choose metrics appropriate to the target scale.

---

## 7. Residual diagnostics

A model should not be selected solely because it has a low validation error.

### Stability

A stable VAR system has dynamics that do not explode over time. The `statsmodels` VAR results object provides an `is_stable()` check.

### Residual autocorrelation

Residuals should ideally not contain substantial remaining serial correlation. The notebook uses the Ljung-Box test per equation as a practical univariate residual check. A multivariate Portmanteau test can also be used for system-level analysis.

### Residual variance and distribution

Inspect residual time plots, outliers, changing variance, distribution shape, and cross-correlation between residual series.

### VARMAX convergence

Review optimizer convergence and warnings. A converged optimizer does not by itself establish that the model is correctly specified.

---

## 8. Advantages of VAR

1. Captures lagged relationships across variables.
2. Forecasts multiple related variables jointly.
3. Coefficient matrices provide an interpretable representation of lagged effects.
4. Supports additional analysis such as impulse response functions and forecast error variance decomposition.
5. Provides a relatively direct multivariate extension of autoregressive modeling.

## 9. Limitations of VAR

1. Standard VAR generally requires stationary endogenous variables.
2. Parameter count grows rapidly with the number of variables and lags.
3. Short histories can lead to overfitting.
4. Linear relationships may not capture nonlinear business dynamics.
5. Structural breaks can make historical relationships unreliable.
6. Standard VAR does not directly include external predictors.
7. Predictive lag relationships do not automatically imply causality.

## 10. Advantages of VARMAX

1. Models multiple endogenous variables jointly.
2. Includes autoregressive and moving-average components.
3. Supports exogenous predictors.
4. Can represent richer dynamic relationships than standard VAR.
5. Useful when known external drivers influence multiple time series.

## 11. Limitations of VARMAX

1. More complex to estimate than VAR.
2. Can have convergence and initialization difficulties.
3. Requires future exogenous values when exogenous variables are used.
4. Can have a high parameter count for large systems.
5. Still requires suitable stationarity and model specification.
6. Greater complexity does not guarantee better forecast accuracy.

---

## 12. Supply-chain and retail use cases

### Demand and inventory relationship

Model demand growth and inventory-change indicators jointly to understand how their past movements relate.

### Related product categories

Forecast multiple categories together when their demand patterns are connected.

### Promotions and holidays

Use VARMAX to include planned promotion intensity and known holiday calendars as external predictors.

### Price and demand dynamics

Model lagged relationships between price changes and demand changes.

### Connected operational indicators

Forecast several related KPIs when their joint dynamics matter to planning.

---

## 13. Production considerations

* Start with a small set of business-relevant endogenous variables.
* Align all series to the same frequency and timestamps.
* Handle missing observations and outliers carefully.
* Test for stationarity and consider cointegration.
* Select lag orders using information criteria and validation.
* Use chronological evaluation; do not shuffle observations.
* Keep the test set untouched until model decisions are finalized.
* Compare with simple and univariate baselines.
* Supply realistic future exogenous inputs to VARMAX.
* Evaluate accuracy by target, horizon, product segment, and business hierarchy.
* Monitor for changes in relationships over time.

### VAR, VECM, or VARMAX?

* **VAR:** use when endogenous series are stationary and lagged relationships are important.
* **VECM:** consider when level series are non-stationary but cointegrated, so long-run equilibrium relationships matter.
* **VARMAX:** consider when joint endogenous dynamics, moving-average terms, and external predictors are useful.

---

## 14. Key takeaways

* VAR is a multivariate extension of autoregressive modeling.
* VAR uses lagged values of all endogenous variables to forecast each variable.
* VARMAX adds moving-average error terms and optional exogenous regressors.
* Stationarity, lag selection, stability, and residual diagnostics are essential.
* Future exogenous values must be supplied when forecasting with VARMAX.
* Multivariate models are useful when variables genuinely interact, but they need enough data and careful validation.
* Always benchmark against simpler forecasting methods.

## 15. References

* [Statsmodels — VAR documentation](https://www.statsmodels.org/stable/vector_ar.html)
* [Statsmodels — VARMAX API documentation](https://www.statsmodels.org/stable/generated/statsmodels.tsa.statespace.varmax.VARMAX.html)
* [Statsmodels — VARMAX example](https://www.statsmodels.org/stable/examples/notebooks/generated/statespace_varmax.html)