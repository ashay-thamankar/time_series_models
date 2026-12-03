# N-BEATS for Time Series Forecasting

## 1. Introduction

N-BEATS is a deep neural network architecture introduced by Boris N. Oreshkin and colleagues in 2020. Unlike recurrent neural networks (RNNs), LSTMs, or models built around attention, the core N-BEATS architecture uses **fully connected feed-forward networks** arranged in residual blocks.

The architecture was designed to learn useful forecasting representations directly from historical values, without requiring hand-crafted time-series features such as explicit lag variables or moving averages.

N-BEATS is particularly interesting because it has two important configurations:

1. **Generic N-BEATS** — learns flexible representations without forcing the model to separate the forecast into named components.
2. **Interpretable N-BEATS** — uses structured basis functions to represent components such as trend and seasonality.

The model produces a forecast for a fixed horizon from a fixed-length historical input window.

### Why N-BEATS?

Traditional statistical models often rely on assumptions about trend, seasonality, or autocorrelation. Deep-learning models can learn more flexible relationships, but may require substantial data and careful tuning.

N-BEATS offers:
- A feed-forward architecture that is comparatively straightforward to implement.
- Residual learning across multiple blocks.
- Direct multi-step forecasting.
- An interpretable configuration with trend and seasonality basis expansions.
- A strong neural forecasting benchmark for univariate time series.

It is not automatically better than ARIMA, ETS, Prophet, LSTM, or simpler baselines. Model selection should be based on time-based backtesting.

---

## 2. Core intuition

N-BEATS processes a fixed-length historical window, called the **backcast input**, and predicts a fixed-length future window.

For example:

- Lookback window: previous 90 days.
- Forecast horizon: next 30 days.

Each block receives a residual representation of the input and generates two outputs:

1. **Backcast** — the part of the input history that the block attempts to explain.
2. **Forecast** — the block's contribution to the future forecast.

The backcast is subtracted from the residual input. The forecast contribution is added to the running forecast.

A simplified representation for block $l$ is:

$$
h_l = f_l(x_l)
$$

$$
\hat{x}_l = g_l^{backcast}(h_l)
$$

$$
\hat{y}_l = g_l^{forecast}(h_l)
$$

$$
x_{l+1} = x_l - \hat{x}_l
$$

The total forecast is:

$$
\hat{y} = \sum_{l=1}^{L}\hat{y}_l
$$

Where:

- $x_l$: residual input to block $l$.
- $f_l$: fully connected neural network inside the block.
- $h_l$: hidden representation.
- $\hat{x}_l$: backcast reconstruction.
- $\hat{y}_l$: forecast contribution.
- $L$: total number of blocks.

The equations are a conceptual description of the architecture. Implementations may vary in their stack and block configuration.

### Simple intuition

Imagine the input is daily retail demand.

- The first block may explain a broad portion of the historical pattern.
- The next block receives what remains unexplained.
- Later blocks attempt to explain additional residual structure.
- Each block contributes to the final future forecast.

The model therefore learns through a sequence of residual refinements.

---

## 3. N-BEATS architecture

The main architecture is organized into:

1. Blocks
2. Stacks
3. A sequence of stacks

### 3.1 Fully connected layers

Each block contains a multilayer perceptron (MLP), typically made of:
- Fully connected layers.
- Non-linear activation functions such as ReLU.
- A backcast coefficient output.
- A forecast coefficient output.

The MLP transforms the historical input into parameters used by the backcast and forecast basis expansions.

### 3.2 Backcast and forecast

The **backcast** attempts to represent the part of the historical input that the block explains.

The **forecast** represents the block's contribution to future values.

The model subtracts the backcast from the current residual input:

$$
x_{l+1}=x_l-\hat{x}_l
$$

It adds the forecast to the running prediction:

$$
\hat{y}=\hat{y}+\hat{y}_l
$$

This residual structure allows later blocks to focus on patterns not already explained by earlier blocks.

### 3.3 Stacks

A stack groups blocks that use a particular type of basis expansion.

The two commonly discussed configurations are:

- Generic stacks.
- Interpretable stacks.

The interpretable configuration is especially useful for understanding the trend and seasonal contributions.

---

## 4. Generic N-BEATS

Generic N-BEATS does not impose a specific trend or seasonal structure on the output.

Instead, it learns flexible backcast and forecast representations from the data.

### Characteristics

- Uses learned representations rather than fixed trend/seasonality basis functions.
- Can represent complex patterns.
- Does not directly provide the same component-level interpretation as the interpretable configuration.
- Can be useful when the series does not follow a simple trend-plus-seasonality structure.

### When to consider it

- The series has complex or changing patterns.
- A flexible univariate neural forecasting model is desired.
- Component-level decomposition is not a primary requirement.

---

## 5. Interpretable N-BEATS

Interpretable N-BEATS constrains the forecast using predefined basis functions.

The two commonly used components are:

1. Trend.
2. Seasonality.

The model learns coefficients for these bases rather than directly generating every forecast point independently.

### 5.1 Trend basis

Trend represents the long-term direction of a time series.

Examples:
- Gradually increasing product demand.
- Declining sales for a discontinued product.
- Long-term growth in customer activity.

A polynomial trend basis can be written as:

$$
T(t)=\sum_{i=0}^{p}a_i t^i
$$

Where:

- $t$: normalized time.
- $p$: polynomial degree.
- $a_i$: learned coefficients.

For example, a degree-3 trend basis contains:

$$
1,\ t,\ t^2,\ t^3
$$

The network learns the coefficients used to combine these basis functions.

A low-dimensional polynomial basis provides a smooth representation, but may not capture every abrupt structural change.

### 5.2 Seasonality basis

Seasonality represents repeating patterns.

Examples:
- Weekly retail demand patterns.
- Annual demand cycles.
- Repeating monthly or quarterly patterns.

A Fourier basis uses sine and cosine functions:

$$
S(t)=a_0+\sum_{k=1}^{K}
\left[
a_k\cos(2\pi kt)+b_k\sin(2\pi kt)
\right]
$$

Where:

- $K$: number of harmonics.
- $a_k,b_k$: learned coefficients.
- $t$: normalized time.

The combination of sine and cosine functions can represent repeating cycles with different shapes.

### 5.3 Combined forecast

The interpretable forecast can be viewed conceptually as:

$$
\hat{y}(t)=T(t)+S(t)
$$

In the notebook, the trend and seasonality stacks each contain multiple residual blocks. Their forecast contributions are summed to create the final prediction.

**Important:** The notebook is an educational implementation of the interpretable architecture. It uses polynomial trend and Fourier seasonality bases. It should not be treated as a reproduction of every configuration or training detail in the original research implementation.

---

## 6. N-BEATS workflow

The notebook follows this workflow:

1. Generate a synthetic daily demand series.
2. Visualize the historical series.
3. Define lookback and forecast horizon.
4. Split the data chronologically into training, validation, and test periods.
5. Scale the data using training-period statistics only.
6. Create sliding windows.
7. Build trend and seasonality stacks.
8. Train the model using a neural-network optimizer.
9. Select the checkpoint with the best validation loss.
10. Generate validation and test predictions.
11. Calculate forecasting metrics.
12. Compare the model with a seasonal-naive baseline.
13. Forecast the next 30 days.

### 6.1 Lookback window

The lookback window is the amount of historical information given to the model.

For example:

$$
X_t=[y_{t-89},y_{t-88},...,y_t]
$$

With a lookback of 90, the model receives the previous 90 observations.

A longer lookback can provide more historical context, but it also increases the input size and may introduce irrelevant older patterns.

### 6.2 Forecast horizon

The horizon is the number of future time steps predicted at once.

For example:

$$
\hat{Y}_t=[\hat{y}_{t+1},\hat{y}_{t+2},...,\hat{y}_{t+30}]
$$

With a horizon of 30, the model predicts the next 30 daily observations in one forward pass.

N-BEATS is therefore a **direct multi-horizon forecasting model** in this setup, rather than recursively feeding each one-step prediction back into the model.

### 6.3 Sliding-window training

A long time series is converted into multiple supervised examples.

For every valid time position:
- Input: the preceding lookback observations.
- Target: the following forecast-horizon observations.

The model learns from these historical input-target pairs.

Overlapping windows are common in time-series neural-network training. However, validation and test windows must be constructed chronologically so that no future target values enter training.

### 6.4 Scaling

Neural networks often train more reliably when inputs are on a comparable numerical scale.

The notebook standardizes the target:

$$
z_t=\frac{y_t-\mu_{train}}{\sigma_{train}}
$$

Where:
- $\mu_{train}$: training-period mean.
- $\sigma_{train}$: training-period standard deviation.

The mean and standard deviation are calculated only from training data. They are then reused for validation, test, and future inference.

Predictions are transformed back to the original units before calculating business-facing metrics.

---

## 7. Important hyperparameters

| Parameter | Meaning | Practical consideration |
|---|---|---|
| `LOOKBACK` | Number of historical observations | Match the amount of useful historical context |
| `HORIZON` | Number of future observations | Match the business forecast horizon |
| `hidden_size` | Width of the MLP hidden layers | Larger values increase model capacity and computation |
| `num_blocks_per_stack` | Number of residual blocks in each stack | More blocks increase model depth |
| `theta_backcast` | Number of backcast basis coefficients | Controls the backcast representation |
| `theta_forecast` | Number of forecast basis coefficients | Controls the forecast representation |
| `BATCH_SIZE` | Number of windows per training batch | Affects memory use and optimization |
| `EPOCHS` | Maximum number of training passes | Monitor validation loss to avoid overfitting |
| `learning_rate` | Optimizer step size | Tune if training is unstable or too slow |

These values are starting points for the demonstration, not universal optimal settings.

### Tuning suggestions

Try:
- Lookback windows of 30, 60, 90, and 180.
- Horizons matching the actual business requirement.
- Different hidden sizes such as 128, 256, and 512.
- Different block counts.
- Different trend polynomial degrees and seasonal harmonic counts.
- Multiple random seeds.

Use validation backtesting to select the configuration. Keep the final test period untouched until model selection is complete.

---

## 8. Evaluation metrics

Forecasting models should be evaluated using multiple metrics because each metric highlights a different type of error.

### 8.1 Mean Absolute Error (MAE)

$$
MAE=\frac{1}{n}\sum_{t=1}^{n}|y_t-\hat{y}_t|
$$

- Measures average absolute forecast error.
- Expressed in the same units as the target.
- Easy to interpret.
- Less sensitive to large errors than RMSE.

### 8.2 Root Mean Squared Error (RMSE)

$$
RMSE=\sqrt{\frac{1}{n}\sum_{t=1}^{n}(y_t-\hat{y}_t)^2}
$$

- Penalizes larger errors more heavily.
- Useful when large misses are especially costly.
- Can be strongly affected by outliers.

### 8.3 Weighted Mean Absolute Percentage Error (WMAPE)

$$
WMAPE=
\frac{\sum_{t=1}^{n}|y_t-\hat{y}_t|}
{\sum_{t=1}^{n}|y_t|}
\times 100
$$

- Scales absolute error by total actual volume.
- Often useful for aggregate demand forecasting.
- Requires a non-zero denominator.
- High-volume observations have more influence than low-volume observations.

### 8.4 Bias

The notebook uses this convention:

$$
Bias=\frac{1}{n}\sum_{t=1}^{n}(\hat{y}_t-y_t)
$$

- Positive bias indicates over-forecasting.
- Negative bias indicates under-forecasting.
- Near-zero bias does not necessarily mean the forecast is accurate; positive and negative errors can cancel.

### Important evaluation note

The notebook evaluates overlapping 30-day windows. This gives multiple rolling forecast origins, but the same actual date can appear in more than one forecast window. For a production comparison, define the business's exact forecast-origin and scoring policy, and evaluate all candidate models under identical conditions.

---

## 9. N-BEATS vs other forecasting models

| Aspect | N-BEATS | ARIMA / SARIMA | Prophet | LSTM |
|---|---|---|---|---|
| Model type | Feed-forward deep learning | Statistical | Additive regression-style model | Recurrent neural network |
| Main learning mechanism | Residual blocks and basis expansion | Autoregression, differencing, moving-average errors | Trend, seasonality, holidays, regressors | Recurrent hidden state |
| Multi-step forecast | Direct multi-horizon in this setup | Often recursive or model-specific | Direct prediction over future dates | Often recursive or direct, depending on design |
| Trend/seasonality | Explicit in interpretable variant | Captured through model structure | Explicit components | Learned implicitly |
| External regressors | Not part of this basic univariate implementation | Supported in ARIMAX/SARIMAX | Supported | Can be added in suitable architectures |
| Data requirements | Usually benefits from substantial training data | Can work well on shorter individual series | Business-friendly with sufficient history | Often benefits from substantial data |
| Interpretability | Component interpretation in interpretable variant | Coefficients and diagnostics | Trend and seasonal components | Generally limited |

No model is universally best. Benchmark using the same data, forecast horizon, data cutoffs, and evaluation metrics.

---

## 10. Advantages of N-BEATS

1. **Feed-forward architecture:** It does not require recurrent state updates across time steps.
2. **Direct multi-step forecasting:** It can produce the full forecast horizon in one model pass.
3. **Residual learning:** Later blocks work with the residual input left by earlier blocks.
4. **Interpretable configuration:** Trend and seasonality stacks provide a useful component-level view.
5. **Flexible representation:** The generic configuration can learn patterns without predefined trend/seasonality bases.
6. **Useful benchmark:** It is a strong deep-learning architecture to include when comparing univariate forecasting approaches.

---

## 11. Limitations and practical considerations

### 11.1 Data requirements

Deep-learning models can require more data and tuning than simpler statistical models. A short history may not be sufficient to train a large architecture reliably.

### 11.2 Computational cost

Training involves neural-network optimization over many sliding windows. Large datasets, long lookbacks, wide hidden layers, and many blocks increase computation and memory requirements.

### 11.3 Univariate implementation

This notebook uses only the target's historical values. It does not use promotions, prices, weather, inventory, or other external variables.

If external information is essential, evaluate an architecture that explicitly supports known or observed covariates, or an appropriate N-BEATS extension.

### 11.4 Fixed input and output lengths

The model is configured with a fixed lookback and forecast horizon. Changing the business horizon generally requires changing the architecture and retraining.

### 11.5 Intermittent demand

Sparse, zero-heavy demand may be difficult to forecast accurately with a standard neural model. Compare against intermittent-demand methods such as Croston-family approaches and suitable business baselines.

### 11.6 Structural changes

Promotions, assortment changes, stockouts, price changes, and supply disruptions can create patterns that a univariate model cannot explain from history alone.

### 11.7 No prediction intervals in this example

The notebook produces point forecasts. It does not provide calibrated uncertainty intervals. If forecast uncertainty is important, use an appropriate probabilistic forecasting approach and evaluate interval coverage.

### 11.8 Interpretability is constrained

The interpretable configuration provides trend and seasonality basis contributions, but these should not automatically be interpreted as causal business drivers.

---

## 12. Retail and supply-chain use cases

Potential applications include:

- Daily or weekly product demand forecasting.
- Store-level or category-level demand forecasting.
- Forecasting series with smooth trends and repeating seasonal patterns.
- Benchmarking neural forecasting against statistical methods.
- Forecasting where a fixed lookback and horizon are operationally appropriate.

For real retail demand, consider:
- Stockouts and lost sales.
- Product launches and end-of-life behavior.
- Promotions and price changes.
- Store closures and opening hours.
- Calendar and holiday effects.
- Hierarchical consistency across item, category, store, and region.
- Intermittent and low-volume demand.

The notebook's synthetic example does not model these operational complexities.

---

## 13. Notebook contents

Python Implementation: [Notebook Link](https://github.com/ashay-thamankar/time_series_models/blob/main/N-BEATS/NBEATS_Forecasting.ipynb) includes:

1. Library installation and imports.
2. Synthetic retail-demand generation.
3. Time-series visualization.
4. Chronological train/validation/test split.
5. Training-only standardization.
6. Sliding-window dataset preparation.
7. N-BEATS trend and seasonality basis functions.
8. Fully connected residual blocks and stacks.
9. Model training and validation-loss tracking.
10. MAE, RMSE, WMAPE, and bias evaluation.
11. Seasonal-naive baseline comparison.
12. Test forecast visualization.
13. Next 30-day forecast.
14. Practical considerations and references.

---

## 14. References

- Oreshkin, B. N., Carpov, D., Chapados, N., and Bengio, Y. (2020). **N-BEATS: Neural basis expansion analysis for interpretable time series forecasting.**
- Research paper: https://arxiv.org/abs/1905.10437
- PyTorch documentation: https://pytorch.org/docs/stable/index.html

---

## 15. Key takeaways

- N-BEATS is a deep-learning architecture built from fully connected residual blocks.
- Each block produces a backcast and a forecast contribution.
- The backcast is subtracted from the residual input, while forecast contributions are summed.
- Generic N-BEATS learns flexible representations.
- Interpretable N-BEATS uses basis functions such as polynomial trend and Fourier seasonality.
- It supports direct multi-step forecasting for a configured horizon.
- Performance must be validated against strong baselines using chronological backtesting.
- The architecture is not automatically suitable for every demand series, especially sparse or highly event-driven series.

**N-BEATS demonstrates how neural networks can learn time-series forecasts through residual refinement and basis expansion, without relying on recurrent layers.**
