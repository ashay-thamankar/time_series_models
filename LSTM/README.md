# LSTM for Time Series Forecasting

## 1. Introduction

**Long Short-Term Memory (LSTM)** is a recurrent neural network (RNN) architecture designed to learn dependencies in sequential data. It was developed to address the difficulty basic RNNs have learning long-range relationships, often associated with vanishing gradients.

For forecasting, an LSTM processes historical observations in time order and learns a representation useful for predicting future values.

Common applications include retail demand, supply-chain planning, energy load, traffic, industrial sensors, and other sequential signals. LSTM is not automatically better than ARIMA, exponential smoothing, Prophet, or gradient-boosted trees. Its value depends on data volume, signal complexity, feature quality, horizon, and operating constraints.

## 2. RNN versus LSTM

A feed-forward network does not inherently carry information from one time step to the next. An RNN processes a sequence and passes a hidden state forward. A basic RNN can struggle to preserve information over long sequences.

LSTM introduces a **cell state** (memory) and gates that regulate information flow.

### LSTM components

1. **Forget gate:** decides how much of the previous cell state to retain.
2. **Input gate:** controls how much new information is written.
3. **Candidate cell state:** proposes new content for memory.
4. **Cell state:** carries information through the sequence.
5. **Output gate:** controls what is exposed as the hidden state.

Sigmoid gate outputs are between 0 and 1. Values near zero suppress information; values near one allow more information through.

## 3. LSTM equations

Let `x_t` be the input, `h_(t-1)` the previous hidden state, `C_(t-1)` the previous cell state, `sigma` the sigmoid function, and `tanh` the hyperbolic tangent.

Forget gate:

$$f_t = \\sigma(W_f [h_{t-1}, x_t] + b_f)$$

Input gate:

$$i_t = \\sigma(W_i [h_{t-1}, x_t] + b_i)$$

Candidate memory:

$$\\tilde{C}_t = \\tanh(W_C [h_{t-1}, x_t] + b_C)$$

Cell-state update:

$$C_t = f_t * C_{t-1} + i_t * \\tilde{C}_t$$

Output gate and hidden state:

$$o_t = \\sigma(W_o [h_{t-1}, x_t] + b_o)$$

$$h_t = o_t * \\tanh(C_t)$$

The cell state provides a path for information to persist. The gates learn what to forget, add, and expose.

## 4. How LSTM forecasting works

1. Collect and order historical observations.
2. Split chronologically into train, validation, and test periods.
3. Fit preprocessing transformations on training data only.
4. Convert the series into sliding windows.
5. Train the LSTM to predict the next observation or a future horizon.
6. Tune using validation data.
7. Evaluate on the untouched test set.
8. Generate future forecasts using a clearly defined strategy.
9. Monitor accuracy, bias, and drift.

### Sliding-window example

With a lookback of five:

| Input | Target |
|---|---:|
| 10, 12, 13, 11, 14 | 15 |
| 12, 13, 11, 14, 15 | 16 |
| 13, 11, 14, 15, 16 | 17 |

The model learns a mapping from a fixed-length history to a target value.

## 5. LSTM input shape

Keras LSTM expects a 3D tensor:

`(samples, time_steps, features)`

Example: `(1000, 28, 1)` means 1,000 examples, 28 historical time steps per example, and one feature at each time step.

For multivariate input, the feature dimension can contain demand, price, promotion, weather, inventory, and other variables. Keep the time order intact.

## 6. Scaling and leakage

Neural networks often benefit from scaled inputs. Common options include MinMax scaling, standardization, and robust scaling.

Fit the scaler only on training data:

```python
scaler.fit(train_data)
train_scaled = scaler.transform(train_data)
validation_scaled = scaler.transform(validation_data)
test_scaled = scaler.transform(test_data)
```

Fitting on the complete dataset lets future distribution information influence preprocessing. That is data leakage. Inverse-transform predictions before reporting metrics in original business units.

## 7. Example architecture

The companion notebook uses:

```python
model = Sequential([
    Input(shape=(LOOKBACK, 1)),
    LSTM(64, return_sequences=False),
    Dropout(0.20),
    Dense(32, activation="relu"),
    Dense(1)
])
```

| Layer | Purpose |
|---|---|
| Input | Specifies time steps and features |
| LSTM(64) | Learns sequential representation |
| Dropout(0.20) | Regularizes training |
| Dense(32, ReLU) | Learns a nonlinear mapping |
| Dense(1) | Produces next-step forecast |

`return_sequences=False` returns the final LSTM output, suitable for the notebook's many-to-one prediction task. In a stacked LSTM, an earlier recurrent layer usually needs `return_sequences=True` to pass a full sequence to the next LSTM layer.

## 8. Hyperparameters

| Parameter | Meaning | Consideration |
|---|---|---|
| Lookback | Historical time steps | Reflect relevant patterns; tune |
| Units | Hidden-state size | More units increase capacity and compute |
| Layers | Number of recurrent layers | Deep models can overfit |
| Dropout | Regularization | Tune on validation data |
| Learning rate | Optimizer step size | Too high can destabilize training |
| Batch size | Samples per update | Affects optimization and runtime |
| Epochs | Training passes | Use early stopping |
| Loss | Training objective | MSE is common for continuous targets |

Do not tune against the test set.

## 9. Forecasting strategies

### One-step
Use the latest lookback window to predict the next time step.

### Recursive / iterated
Predict one step, append the prediction to the input window, remove the oldest value, and repeat. It is simple, but errors can accumulate as predictions become inputs.

### Direct
Train separate horizon-specific models or a model that directly predicts a specified horizon. This avoids recursive feedback but may require more models or training examples.

### Multi-output / sequence-to-sequence
Predict several future steps jointly. This can represent the horizon jointly but requires a more involved architecture and training setup.

The notebook demonstrates recursive 30-day forecasting.

## 10. Evaluation metrics

Evaluate predictions after inverse scaling.

**MAE**

$$MAE = \\frac{1}{n}\\sum_{t=1}^{n}|y_t-\\hat{y}_t|$$

Average absolute error in the target's original units.

**RMSE**

$$RMSE = \\sqrt{\\frac{1}{n}\\sum_{t=1}^{n}(y_t-\\hat{y}_t)^2}$$

Penalizes large errors more strongly than MAE.

**WMAPE**

$$WMAPE = \\frac{\\sum_{t=1}^{n}|y_t-\\hat{y}_t|}{\\sum_{t=1}^{n}|y_t|}\\times 100$$

Useful for aggregating absolute error relative to total actual volume. It can be unsuitable for signed targets and unstable when the denominator is zero or very small.

**Bias**

$$Bias = \\frac{1}{n}\\sum_{t=1}^{n}(\\hat{y}_t-y_t)$$

Positive bias indicates over-forecasting on average; negative bias indicates under-forecasting.

Evaluate by forecast horizon and relevant business segments, not just one aggregate score.

## 11. Exogenous variables and multivariate LSTM

Potential demand drivers include price, discount, promotion, holidays, weather, inventory availability, and product lifecycle.

A multivariate input has shape `(samples, lookback, features)`. If there are 28 time steps and five features, the input shape is `(samples, 28, 5)`.

For future forecasting, future values of external features must be known, supplied as a scenario, or forecast separately. Do not accidentally use future actuals unavailable at the forecast origin.

## 12. Advantages

- Learns nonlinear sequential relationships.
- Can use temporal context over multiple time steps.
- Supports univariate and multivariate inputs.
- Can incorporate external drivers.
- Flexible architectures support different forecast horizons.

## 13. Limitations

- Often needs more data than simpler methods.
- Training and tuning can be computationally expensive.
- Less interpretable than many classical methods.
- Sensitive to preprocessing and data quality.
- Recursive forecasting can accumulate error.
- More complex models do not necessarily forecast better.

## 14. LSTM compared with other approaches

| Model | Strength | Consideration |
|---|---|---|
| Seasonal Naive | Simple baseline | Repeats a previous seasonal cycle |
| ETS / Holt-Winters | Trend and seasonality | Less flexible for complex nonlinear patterns |
| ARIMA / SARIMA | Autocorrelation and differencing | Requires specification and diagnostics |
| Prophet | Trend, seasonality, holidays | Component-based approach |
| XGBoost / LightGBM | Nonlinear feature interactions | Requires lag/calendar feature engineering |
| LSTM | Learns sequential nonlinear patterns | Requires careful preparation and tuning |

Use identical forecast origins, horizons, data splits, and metrics for fair comparisons.

## 15. Retail and supply-chain considerations

LSTM may be useful when there is sufficient history, nonlinear temporal structure, and value in sequential context or multiple drivers.

Also account for:
- Stock-outs and censored sales
- Promotions, price changes, and holidays
- New product introductions and lifecycle
- Intermittent or sparse demand
- Item-location hierarchy and aggregation
- Forecast bias and operational cost of errors

For intermittent demand, Croston-family methods or other specialized approaches may be more suitable than a standard LSTM.

## 16. Notebook contents

Python Implementation: [Notebook Link](https://github.com/ashay-thamankar/time_series_models/blob/main/LSTM/LSTM_for_Time_Series_Forecasting.ipynb) includes synthetic daily demand generation, chronological splits, train-only scaling, sliding windows, LSTM training, validation/test metrics, plots, residual analysis, and recursive 30-day forecasting.

TensorFlow installation depends on operating system, Python version, and hardware. Consult the official TensorFlow installation guidance if installation fails.

## 17. Key takeaways

- LSTM is a gated recurrent network for sequential data.
- Its forget, input, and output gates regulate cell-state memory.
- Sliding windows turn a time series into supervised examples.
- Fit preprocessing on training data only.
- Use chronological validation and keep test data untouched.
- Recursive forecasts can accumulate errors.
- Compare LSTM with statistical and machine-learning baselines.

**Core lesson:** LSTM offers a flexible way to learn temporal patterns, but forecast quality still depends on data, features, validation design, and the business context.
