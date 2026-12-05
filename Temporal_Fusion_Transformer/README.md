# 📈 Temporal Fusion Transformer (TFT) — Multi-Horizon Time Series Forecasting

The **Temporal Fusion Transformer (TFT)** is an attention-based deep learning architecture for **interpretable, multi-horizon, probabilistic forecasting**. It was introduced by Lim, Arık, Loeff & Pfister (Google Cloud AI & University of Oxford) and published in the *International Journal of Forecasting* (2021).

---

## 📚 Table of Contents

1. [What is a Temporal Fusion Transformer?](#1-what-is-a-temporal-fusion-transformer)
2. [Why TFT? The problems it solves](#2-why-tft-the-problems-it-solves)
3. [The three types of inputs](#3-the-three-types-of-inputs)
4. [Architecture in detail](#4-architecture-in-detail)
5. [Interpretability](#5-interpretability)
6. [Training: loss, normalization and windows](#6-training-loss-normalization-and-windows)
7. [Hyper-parameters guide](#7-hyper-parameters-guide)
8. [Strengths and limitations](#8-strengths-and-limitations)
9. [When to use (and not use) TFT](#9-when-to-use-and-not-use-tft)
10. [TFT vs other forecasting models](#10-tft-vs-other-forecasting-models)
11. [About this implementation](#11-about-this-implementation)
12. [Quick start](#12-quick-start)
13. [Results](#13-results)
14. [Practical tips & common pitfalls](#14-practical-tips--common-pitfalls)
15. [FAQ](#15-faq)
16. [References](#16-references)

---

## 1. What is a Temporal Fusion Transformer?

TFT is a **global, sequence-to-sequence forecasting model** that combines:

- **LSTM layers** for local, short-range temporal processing,
- **Multi-head self-attention** for long-range dependencies,
- **Gated Residual Networks (GRNs)** and **Gated Linear Units (GLUs)** to adaptively skip unnecessary components,
- **Variable Selection Networks (VSNs)** to learn which input features matter, and
- **Quantile regression** to output a full predictive distribution rather than a single number.

The name "*Fusion*" comes from the way the model **fuses heterogeneous information** — static metadata, historical observations, and known future events — into a single forecast, while remaining interpretable.

```
Past observations ┐
Known future info ├──►  TFT  ──►  P10 / P50 / P90 forecasts for the next H steps
Static metadata   ┘             +  variable importance  +  attention patterns
```

---

## 2. Why TFT? The problems it solves

Real-world forecasting problems (retail demand, energy load, traffic, finance, healthcare) rarely look like a single clean series. They typically have:

| Real-world challenge | How TFT handles it |
|---|---|
| **Many related series** (stores × products) | One **global** model with static covariates (series identity / metadata) |
| **Multiple input types** (static, known future, past-only) | Dedicated input pathways for each type |
| **Known future events** (holidays, promotions, price plans) | Fed directly to the decoder as *known future inputs* |
| **Many irrelevant features** | Variable Selection Networks suppress noisy inputs |
| **Need for uncertainty** | Quantile outputs → prediction intervals |
| **Need for trust / explainability** | Built-in variable importance and attention interpretation |
| **Multi-step forecasts** | Direct multi-horizon strategy (all steps predicted at once, no error accumulation) |
| **Long-range + local patterns** | LSTM (local) + attention (long-range) |

---

## 3. The three types of inputs

Understanding input types is the single most important concept for using TFT correctly.

| Input type | Symbol | Known in the future? | Varies over time? | Examples |
|---|---|:---:|:---:|---|
| **Static covariates** | $s$ | ✅ (constant) | ❌ | store ID, product category, region, sensor type |
| **Known future inputs** | $x_t$ | ✅ | ✅ | day of week, month, holiday flag, planned price, planned promotion, forecasted weather |
| **Observed (past-only) inputs** | $z_t$ | ❌ | ✅ | the target itself, actual weather, footfall, competitor activity |

Each type can be **continuous** (real-valued) or **categorical** (embedded). Formally, for each series $i$ and time $t$, with look-back window $k$ and horizon $\tau_{max}$:

$$
\hat{y}_i(q, t, \tau) = f_q\big(\tau,\; y_{i,t-k:t},\; z_{i,t-k:t},\; x_{i,t-k:t+\tau},\; s_i\big)
$$

where $\tau \in \{1, \dots, \tau_{max}\}$ is the forecast step and $q$ the quantile level. Note that **known future inputs $x$ extend into the forecast horizon** ($t+\tau$), while observed inputs $y, z$ stop at $t$.

---

## 4. Architecture in detail

### 4.1 High-level diagram

```
                                   Quantile forecasts  ŷ(q, t+τ)
                                              ▲
                                  ┌───────────┴───────────┐
                                  │   Dense (per quantile) │
                                  └───────────▲───────────┘
                                  ┌───────────┴───────────┐
                                  │ Gate + Add & Norm      │◄── skip from LSTM output
                                  └───────────▲───────────┘
                                  ┌───────────┴───────────┐
                                  │ Position-wise GRN      │
                                  └───────────▲───────────┘
                                  ┌───────────┴───────────┐
                                  │ Gate + Add & Norm      │
                                  │ Interpretable          │
                                  │ Multi-Head Attention   │ (causal mask)
                                  └───────────▲───────────┘
                                  ┌───────────┴───────────┐
          static context  c_e ───►│ Static Enrichment GRN  │
                                  └───────────▲───────────┘
                                  ┌───────────┴───────────┐
                                  │ Gate + Add & Norm      │
                                  └───────────▲───────────┘
   c_h, c_c (initial states) ───► ┌───────────┴───────────┐
                                  │ LSTM Encoder → Decoder │
                                  └──▲─────────────────▲──┘
                          ┌──────────┴───────┐  ┌──────┴──────────┐
                          │ VSN (past inputs)│  │ VSN (known future)│
                          └──────────▲───────┘  └──────▲──────────┘
                                     │                  │
                      past: y, z, x  │                  │  future: x
                                     │                  │
   Static covariates s ──► Static VSN ──► 4 × GRN ──► c_s, c_c, c_h, c_e
```

### 4.2 Gating mechanisms — GLU and GRN

Two building blocks are used *everywhere* in TFT, giving the model the flexibility to **skip layers it does not need** (useful for small or noisy datasets).

**Gated Linear Unit (GLU)** — controls how much of a signal passes through:

$$
\text{GLU}(\gamma) = \sigma(W_4 \gamma + b_4) \odot (W_5 \gamma + b_5)
$$

**Gated Residual Network (GRN)** — non-linear processing with an optional context vector $c$, a skip connection and layer normalisation:

$$
\text{GRN}(a, c) = \text{LayerNorm}\big(a + \text{GLU}(\eta_1)\big)
$$

$$
\eta_1 = W_1 \eta_2 + b_1, \qquad \eta_2 = \text{ELU}(W_2 a + W_3 c + b_2)
$$

If the GLU gate outputs values near 0, the GRN collapses to an identity mapping (`a` is passed through unchanged) — the network effectively "turns off" that non-linear block.

### 4.3 Variable Selection Networks (VSN)

Every input group (static, past, future) has its own VSN. For each variable $j$ it learns a **selection weight**, so the model can emphasise relevant features and ignore noisy ones:

$$
v_{\chi_t} = \text{Softmax}\big(\text{GRN}(\Xi_t, c_s)\big), \qquad
\tilde{\xi}_t = \sum_{j} v_{\chi_t}^{(j)} \, \tilde{\xi}_t^{(j)}
$$

- $\Xi_t$ is the concatenation of all (embedded / linearly transformed) variables at time $t$,
- $c_s$ is the static context vector,
- $\tilde{\xi}_t^{(j)}$ is variable $j$ after its **own** GRN (feature-wise non-linear processing).

📌 The weights $v$ are exactly what we plot as **variable importance** (see [Interpretability](#5-interpretability)).

### 4.4 Static covariate encoders

Static metadata is encoded by the static VSN and then passed through **four separate GRNs**, producing four context vectors that condition different parts of the network:

| Context | Used for |
|---|---|
| $c_s$ | Conditioning the variable selection networks |
| $c_c$ | Initialising the LSTM **cell** state |
| $c_h$ | Initialising the LSTM **hidden** state |
| $c_e$ | **Enriching** temporal features after the LSTM (static enrichment layer) |

This lets series-level information (e.g. "this is a beverage in Mumbai") shape *how* the model reads history and forms predictions.

### 4.5 Sequence-to-sequence LSTM layer (local processing)

Past inputs (selected by the VSN) feed an **LSTM encoder**; known future inputs feed an **LSTM decoder** that continues from the encoder's final state:

$$
\big(h_t, c_t\big) = \text{LSTM}\big(\tilde{\xi}_t, (h_{t-1}, c_{t-1})\big), \quad (h_0, c_0) = (c_h, c_c)
$$

A gated skip connection merges the LSTM output with the input embedding:

$$
\tilde{\phi}(t, n) = \text{LayerNorm}\big(\tilde{\xi}_{t+n} + \text{GLU}(\phi(t, n))\big)
$$

The LSTM acts as a **positional encoder** (the model learns order from the recurrence) and captures **short-term / local** patterns such as day-to-day dynamics.

### 4.6 Static enrichment layer

Temporal features are enriched with the static context $c_e$:

$$
\theta(t, n) = \text{GRN}\big(\tilde{\phi}(t, n),\; c_e\big)
$$

### 4.7 Interpretable multi-head attention

Self-attention lets every forecast step look directly at **any** past step — capturing **long-range dependencies** (weekly / yearly cycles, past events) that LSTMs struggle to retain.

$$
\text{Attention}(Q, K, V) = A(Q, K)\,V, \qquad A(Q,K) = \text{Softmax}\!\left(\frac{QK^\top}{\sqrt{d_{attn}}}\right)
$$

Standard multi-head attention uses *different* value projections per head, so attention weights from different heads cannot be averaged meaningfully. TFT instead **shares the value projection $W_V$ across all heads** and averages head outputs:

$$
\text{InterpretableMultiHead}(Q, K, V) = \tilde{H}\, W_H, \qquad
\tilde{H} = \frac{1}{m} \sum_{h=1}^{m} A\big(Q W_Q^{(h)}, K W_K^{(h)}\big)\, V W_V
$$

Because all heads operate on the same values, the **averaged attention matrix is directly interpretable** as "how much each past time step contributes to the forecast at step $t+\tau$".

A **causal mask** ensures each position attends only to earlier positions (no information leakage from the future).

### 4.8 Position-wise feed-forward & final gating

The attention output is gated, normalised and passed through another GRN, then merged with the LSTM output through a final skip connection:

$$
\delta(t,n) = \text{LayerNorm}\big(\theta(t,n) + \text{GLU}(\beta(t,n))\big)
$$

$$
\psi(t,n) = \text{GRN}(\delta(t,n)), \qquad
\tilde{\psi}(t,n) = \text{LayerNorm}\big(\tilde{\phi}(t,n) + \text{GLU}(\psi(t,n))\big)
$$

### 4.9 Quantile outputs

Instead of a single point forecast, TFT outputs several **quantiles** at each forecast step with a separate linear layer per quantile:

$$
\hat{y}(q, t, \tau) = W_q\, \tilde{\psi}(t, \tau) + b_q
$$

The original paper uses $q \in \{0.1, 0.5, 0.9\}$. `pytorch-forecasting` defaults to seven quantiles: **2%, 10%, 25%, 50%, 75%, 90%, 98%**. The 50% quantile is the **median forecast**; pairs such as (10%, 90%) form an 80% prediction interval.

---

## 5. Interpretability

TFT is designed to be *understood*, not just used. It provides three kinds of insight **without** any external explainability tool:

| Insight | Source | Question it answers |
|---|---|---|
| **Variable importance** | VSN selection weights | *Which static / past / future features drive forecasts?* |
| **Persistent temporal patterns** | Attention weights averaged over time | *Which past lags matter? Is there weekly or yearly seasonality?* |
| **Regime / event analysis** | Attention weights around specific events | *Does the pattern change during promotions, holidays, shocks?* |

Example reading of an attention plot: peaks every 7 steps → the model learned **weekly seasonality**; a peak at a specific lag → an important recurring event.

> ⚠️ Attention and selection weights explain *what the model uses*, which is not the same as *causal* effect. Treat them as hypotheses to validate, not proof.

---

## 6. Training: loss, normalization and windows

### 6.1 Quantile (pinball) loss

TFT is trained by minimising the quantile loss summed over quantiles and forecast steps:

$$
\mathcal{L}(\Omega, W) = \sum_{y_t \in \Omega} \sum_{q \in \mathcal{Q}} \sum_{\tau=1}^{\tau_{max}} \frac{QL\big(y_t,\, \hat{y}(q, t-\tau, \tau),\, q\big)}{M\,\tau_{max}}
$$

$$
QL(y, \hat{y}, q) = q\,(y - \hat{y})_+ + (1 - q)\,(\hat{y} - y)_+
$$

- Under-predictions are penalised with weight $q$, over-predictions with $1-q$.
- For $q = 0.9$ the model is punished 9× more for under-forecasting → it learns a **high** estimate; for $q=0.1$ the opposite.
- For $q = 0.5$ this is equivalent to **MAE**.

### 6.2 Sliding windows

The model is trained on many overlapping windows: `max_encoder_length` steps of history + `max_prediction_length` steps of future targets. Using a variable encoder length (`min_encoder_length < max_encoder_length`) acts as data augmentation.

### 6.3 Per-series normalization

Series of different magnitudes are scaled **per group** (e.g. `GroupNormalizer`). The scale and centre are optionally added as static features (`add_target_scales=True`) so the model still knows each series' magnitude. A `softplus` transformation keeps forecasts for non-negative targets (sales, counts) positive.

### 6.4 Regularisation & stability

- **Dropout** inside GRNs and attention
- **Gradient clipping** (≈ 0.1) — essential for stable attention + LSTM training
- **Early stopping** on validation loss
- **Learning-rate reduction on plateau**

---

## 7. Hyper-parameters guide

| Parameter | Typical range | Effect | Tuning tips |
|---|---|---|---|
| `hidden_size` | 16 – 256 | Overall model capacity (most important) | Start at 16–64; increase only with lots of data |
| `attention_head_size` | 1 – 4 | Number of attention heads | 2–4 is usually enough |
| `lstm_layers` | 1 – 2 | Depth of local processing | 1 is usually sufficient |
| `dropout` | 0.1 – 0.3 | Regularisation | Increase if overfitting (small data) |
| `hidden_continuous_size` | ≤ `hidden_size` | Width of per-variable processing for continuous inputs | ~ `hidden_size` / 2 |
| `learning_rate` | 1e-3 – 0.1 | Optimiser step size | Use the LR finder |
| `max_encoder_length` | 1 – several × seasonal period | Look-back window | Cover ≥ 1–2 full seasonal cycles |
| `max_prediction_length` | Business requirement | Forecast horizon | Fixed by the use-case |
| `gradient_clip_val` | 0.01 – 1 | Stability | 0.1 is a robust default |
| `batch_size` | 32 – 256 | Gradient noise | Larger batches on GPU |
| `loss` | `QuantileLoss`, `MAE`, `RMSE`, … | Point vs probabilistic output | Use `QuantileLoss` for intervals |

`pytorch-forecasting` also includes an **Optuna tuner** (`optimize_hyperparameters`) for automated search.

---

## 8. Strengths and limitations

### ✅ Strengths
- **State-of-the-art accuracy** on several real-world benchmark datasets (electricity, traffic, volatility, retail) in the original paper
- **Native support for static, known-future and past-only covariates**
- **Probabilistic forecasts** (quantiles) out-of-the-box
- **Interpretable** — variable importance and temporal attention
- **Global model** — shares strength across many related series, helpful for new / short series
- **Direct multi-horizon** — no recursive error accumulation
- **Robust to irrelevant features** thanks to gating and variable selection

### ⚠️ Limitations
- **Data-hungry** — transformers generally need a reasonable amount of data; with a single short series, classical models often win
- **Heavier compute** than ARIMA / ETS / Prophet; GPU recommended for large datasets
- **Many hyper-parameters** and sensitive to learning rate / normalization choices
- **Fixed horizon** — a trained model forecasts up to `max_prediction_length` steps
- **Needs future covariates** at inference time (calendar, price, promotions) — if they are unavailable, those inputs cannot be used
- **Attention ≠ causality** — interpretation shows correlation / usage, not causal impact
- **Regular sampling expected** — gaps must be handled/filled (a contiguous `time_idx` is required by default)
- **Quantile crossing** can occasionally occur (e.g. P90 < P50 for a step); sort or post-process if needed

---

## 9. When to use (and not use) TFT

**Use TFT when…**

- You have **many related time series** (hundreds to millions of rows overall)
- You have **rich covariates**, especially **known future** ones (holidays, prices, promotions, planned events, weather forecasts)
- You need **uncertainty estimates** for decisions (inventory, staffing, energy dispatch, risk)
- You need to **explain** forecasts to stakeholders
- Your horizon is **multi-step** (days to weeks)

**Prefer simpler models when…**

- You have **one short series** with no covariates → ARIMA / ETS / Prophet
- You need a **fast baseline** or have **tight latency / compute** limits
- Interpretability must be **fully transparent / statistical** (e.g. regulated reporting) → classical statistical models
- Data is **extremely small or very noisy** with no exploitable structure

---

## 10. TFT vs other forecasting models

| Aspect | ARIMA / ETS | Prophet | LSTM / DeepAR | N-BEATS / N-HiTS | **TFT** |
|---|:---:|:---:|:---:|:---:|:---:|
| Handles many series (global model) | ❌ (one per series) | ❌ (one per series) | ✅ | ✅ | ✅ |
| Known-future covariates | ⚠️ (ARIMAX only) | ✅ (regressors / holidays) | ⚠️ (varies) | ⚠️ (limited / variant-dependent) | ✅ **native** |
| Static metadata | ❌ | ❌ | ⚠️ | ⚠️ | ✅ **native** |
| Probabilistic output | ✅ (intervals) | ✅ (intervals) | ✅ (DeepAR) | ⚠️ (via loss choice) | ✅ **quantiles** |
| Built-in interpretability | ✅ (statistical) | ✅ (components) | ❌ | ⚠️ (trend/seasonality blocks) | ✅ **variable + attention** |
| Long-range dependencies | ⚠️ | ⚠️ | ⚠️ | ✅ | ✅ (attention) |
| Data requirement | Low | Low | High | High | High |
| Compute cost | Very low | Low | Medium | Medium | Medium–High |

> The table is a **general guide** — exact capabilities depend on the implementation/variant you use. Always benchmark on your own data.

---

## 11. About this implementation

### Dataset (synthetic, fully reproducible)

The notebook generates **8 daily retail series** (4 stores × 2 categories, 730 days: 2022-01-01 → 2023-12-31). Using synthetic data means no downloads, identical results for everyone, and **known ground-truth drivers** to compare against TFT's interpretation.

| Component | Detail |
|---|---|
| Trend | Slow, series-specific growth |
| Weekly seasonality | Weekend peaks |
| Yearly seasonality | Beverages peak in summer; snacks in winter |
| Promotions | 3–7 day campaigns with 15% price cut + marketing lift |
| Price elasticity | Lower price → higher demand |
| Holidays | +30% demand spike |
| Weather | Temperature affects beverage demand |
| Noise | Log-normal noise + persistent AR(1) demand shocks |

### Variable mapping

| TFT input type | Variables |
|---|---|
| Static categorical | `store`, `category` |
| Known future (categorical) | `day_of_week`, `month`, `is_holiday` |
| Known future (real) | `time_idx`, `price`, `is_promo` |
| Observed past-only (real) | `sales` (target), `temperature` |

### Setup

| Setting | Value |
|---|---|
| Encoder length (look-back) | 90 days |
| Prediction length (horizon) | 28 days |
| Target normalizer | `GroupNormalizer` (per series, `softplus`) |
| Loss | `QuantileLoss` (7 quantiles) |
| Optimizer | Adam, learning rate from LR finder |
| Regularisation | Dropout 0.1, gradient clip 0.1, early stopping (patience 5) |
| Split | Time-based: train / last-56-to-29 days validation / **final 28 days test** |
| Baselines | Naive (last value), Seasonal Naive (last week) |
| Metrics | MAE, RMSE, sMAPE, WAPE, prediction-interval coverage |

### Notebook walkthrough

Python Implementation: [Notebook Link](https://github.com/ashay-thamankar/time_series_models/blob/main/Temporal_Fusion_Transformer/Temporal_Fusion_Transformer_Forecasting.ipynb)

1. **Install & imports** — reproducible seeds
2. **Generate data** — multi-series retail dataset
3. **EDA** — trend, seasonality, promo & holiday effects
4. **Train / validation / test split** — strictly by time
5. **`TimeSeriesDataSet`** — declare static / known / unknown variables
6. **Define TFT** — `TemporalFusionTransformer.from_dataset(...)`
7. **Learning-rate finder** + **training** with early stopping & checkpointing
8. **Evaluation** vs Naive & Seasonal-Naive baselines
9. **Forecast plots** with 2–98%, 10–90% and 25–75% intervals
10. **Interpretation** — variable importance, attention, partial-dependence plots
11. **True future forecast** and a **what-if promotion scenario**
12. *(Optional)* **Optuna hyper-parameter tuning**
13. **Export** forecasts and metrics to CSV

---

## 12. Quick start

### Installation

```bash
# (recommended) create a fresh environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install pytorch-forecasting lightning tensorboard pandas numpy matplotlib scikit-learn jupyter
```

> Optional for tuning: `pip install optuna optuna-integration statsmodels`

### Run

```bash
jupyter notebook Temporal_Fusion_Transformer_Forecasting.ipynb
```

Or open it in **Google Colab / Kaggle** (PyTorch is pre-installed; a GPU runtime speeds up training).

### Minimal code skeleton

```python
import lightning.pytorch as pl
from pytorch_forecasting import TimeSeriesDataSet, TemporalFusionTransformer
from pytorch_forecasting.data import GroupNormalizer
from pytorch_forecasting.metrics import QuantileLoss

training = TimeSeriesDataSet(
    df[df.time_idx <= training_cutoff],
    time_idx="time_idx",
    target="sales",
    group_ids=["series_id"],
    max_encoder_length=90,
    max_prediction_length=28,
    static_categoricals=["store", "category"],
    time_varying_known_categoricals=["day_of_week", "month", "is_holiday"],
    time_varying_known_reals=["time_idx", "price", "is_promo"],
    time_varying_unknown_reals=["sales", "temperature"],
    target_normalizer=GroupNormalizer(groups=["series_id"], transformation="softplus"),
    add_relative_time_idx=True,
    add_target_scales=True,
    add_encoder_length=True,
)
validation = TimeSeriesDataSet.from_dataset(training, df, predict=True, stop_randomization=True)

train_dl = training.to_dataloader(train=True, batch_size=64)
val_dl = validation.to_dataloader(train=False, batch_size=640)

tft = TemporalFusionTransformer.from_dataset(
    training,
    learning_rate=0.03,
    hidden_size=32,
    attention_head_size=4,
    dropout=0.1,
    hidden_continuous_size=16,
    loss=QuantileLoss(),
)

trainer = pl.Trainer(max_epochs=30, accelerator="auto", gradient_clip_val=0.1)
trainer.fit(tft, train_dl, val_dl)

# Forecasts: median, or all quantiles
median = tft.predict(val_dl)                      # shape: (n_series, horizon)
quantiles = tft.predict(val_dl, mode="quantiles") # shape: (n_series, horizon, 7)
```

---

## 13. Results

> 📝 Results depend on hardware, library versions and random seeds. **Run the notebook and paste your numbers below** (the notebook also writes them to `outputs/tft_test_metrics.csv`).

**Test window: final 28 days of every series**

| Model | MAE ↓ | RMSE ↓ | sMAPE % ↓ | WAPE % ↓ |
|---|:---:|:---:|:---:|:---:|
| **TFT (median forecast)** | _fill in_ | _fill in_ | _fill in_ | _fill in_ |
| Seasonal Naive (last week) | _fill in_ | _fill in_ | _fill in_ | _fill in_ |
| Naive (last value) | _fill in_ | _fill in_ | _fill in_ | _fill in_ |

**Prediction-interval calibration (test)**

| Interval | Nominal coverage | Observed coverage |
|---|:---:|:---:|
| 25% – 75% | 50% | _fill in_ |
| 10% – 90% | 80% | _fill in_ |
| 2% – 98% | 96% | _fill in_ |

**What to look for**

- TFT should beat **Seasonal Naive** because it can exploit known-future information (price, promotions, holidays) that a naive repeat of last week cannot.
- Observed interval coverage should be close to nominal; large gaps mean the intervals are over- or under-confident (more data, more epochs or tuning may help).
- Variable-importance plots should highlight the drivers built into the simulator (`price`, `is_promo`, `day_of_week`, `is_holiday`, `month`), and attention should show a ~7-step rhythm.

---

## 14. Practical tips & common pitfalls

| ❌ Pitfall | ✅ Fix |
|---|---|
| Random train/test split | Always split **by time** to avoid leakage |
| Putting future-unknown variables in `known_reals` | Only features truly available at forecast time belong there; otherwise use `unknown_reals` |
| Forgetting the target in `time_varying_unknown_reals` | Include it so the encoder can read past target values |
| Non-contiguous `time_idx` | Fill gaps or set `allow_missing_timesteps=True` |
| Categoricals as integers | Convert to **strings / category** dtype before building the dataset |
| One global scale for very different series | Use `GroupNormalizer` per series |
| Exploding / unstable training | Use `gradient_clip_val=0.1` and the LR finder |
| Overfitting on small data | Reduce `hidden_size`, raise `dropout`, enable early stopping |
| Evaluating on a single window only | Use rolling-origin (several forecast origins) for robust estimates |
| Trusting a complex model blindly | Always benchmark against Naive / Seasonal Naive / Prophet / ARIMA |
| Over-reading attention plots | Treat as hypotheses; verify with experiments / ablations |
| Forecasting beyond the horizon | A model trained for 28 steps forecasts 28 steps — retrain or roll forward for longer |

---

## 15. FAQ

**Q: Does TFT need a GPU?**
No. Small datasets (like this notebook) train on a CPU in minutes. A GPU helps for large datasets or hyper-parameter search.

**Q: How much data do I need?**
There is no hard rule, but TFT shines with many series and/or long histories (thousands to millions of rows). For one short series, start with ETS/ARIMA/Prophet.

**Q: Can TFT forecast a brand-new series (cold start)?**
Partially. Because it is a global model with static covariates, it can generalise from similar series, provided the new series has the same static categories and at least a short history.

**Q: How do I get a point forecast vs a probabilistic forecast?**
`model.predict(dl)` returns the median (P50). `model.predict(dl, mode="quantiles")` returns all quantiles. Use `mode="raw"` to access attention and variable-selection weights.

**Q: What if some future covariates (e.g. price) are not known?**
Move them to `time_varying_unknown_reals` (the model will only use their past values), or supply forecasts/plans for them.

**Q: Why quantile loss instead of MSE?**
It makes the model output a distribution (intervals), is more robust to outliers (the median is MAE-optimal) and supports asymmetric business costs (e.g. stock-outs are worse than over-stock → look at P90).

**Q: How is TFT different from the vanilla Transformer / Informer?**
TFT is designed specifically for *tabular, multi-type* forecasting inputs: it includes variable selection, static covariate encoders, gating and an *interpretable* attention layer. Vanilla Transformers lack these time-series-specific components.

---

## 16. References

1. **Lim, B., Arık, S. Ö., Loeff, N., & Pfister, T. (2021).** *Temporal Fusion Transformers for interpretable multi-horizon time series forecasting.* International Journal of Forecasting, 37(4), 1748–1764. [arXiv:1912.09363](https://arxiv.org/abs/1912.09363)
2. **PyTorch Forecasting** documentation — <https://pytorch-forecasting.readthedocs.io>
3. **PyTorch Forecasting** GitHub — <https://github.com/sktime/pytorch-forecasting>
4. **PyTorch Lightning** documentation — <https://lightning.ai/docs/pytorch/stable/>
5. Vaswani, A. et al. (2017). *Attention Is All You Need.* [arXiv:1706.03762](https://arxiv.org/abs/1706.03762)
6. Koenker, R. & Bassett, G. (1978). *Regression Quantiles.* Econometrica, 46(1), 33–50.
7. Dauphin, Y. et al. (2017). *Language Modeling with Gated Convolutional Networks* (introduces GLU). [arXiv:1612.08083](https://arxiv.org/abs/1612.08083)

*Author: [Ashay Thamankar](https://github.com/ashay-thamankar)*
