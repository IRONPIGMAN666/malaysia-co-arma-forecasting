# Monthly CO Concentration Forecasting in Malaysia (ARMA / Time Series Analysis)

A disciplined, end-to-end time series forecasting project analyzing **Malaysia's official monthly Carbon Monoxide (CO) concentration** (2017–2023). The project demonstrates proper time-series hygiene—strictly preventing data leakage, using ACF/PACF diagnostics and AIC/BIC grid search for model selection, evaluating with same-horizon Walk-Forward Validation, and verifying model residuals via white noise testing.

---

## Project Overview

- **Data Source:** Malaysia Open Data Portal ([`air_pollution.parquet`](https://storage.data.gov.my/environment/air_pollution.parquet))
- **Target Variable:** Monthly average **CO** concentration
- **Effective Time Range:** `2017-01-01` to `2023-12-01` (**84 months**, 0 missing values after cleaning)
- **Train / Test Split (80/20, chronological):**
  - **Training Set:** 67 months (`2017-01` to `2022-07`)
  - **Test Set:** 17 months (`2022-08` to `2023-12`)

---

## Key Methodology

1. **Data Cleaning (`wrangle`)**
   - Filtered target pollutant (`CO`), parsed dates, sorted chronologically, and removed duplicates.
   - Trimmed trailing placeholder `NaN` rows (2024 records not yet populated) using `last_valid_index()`.
   - Resampled to strict month-start (`MS`) frequency and applied forward fill (`ffill`) for internal gaps.
![Monthly CO Concentration in Malaysia](images/co_timeseries.png)
2. **Exploratory Diagnostics (Training Set Only)**
   - Visualized the time series alongside Malaysia's annual **Southwest Monsoon / Haze Season (Jun–Sep)**.
   - Plotted **ACF** and **PACF** strictly on `y_train` to prevent look-ahead bias.
   - Observed **ACF tailing off** and **PACF cutting off sharply after Lag 1**—a textbook signature of an **AR(1) / ARMA(1, 0)** process.
![ACF and PACF Diagnostics](images/acf_pacf.png)
3. **Model Selection (Grid Search over `p ∈ {1,2,3}`, `q ∈ {0,1,2}`)**
   - Evaluated candidate `ARMA(p, q)` models (`d = 0`) using **AIC**, **BIC**, and MLE convergence status.
   - Selected **`ARMA(1, 0)`** as the best model (`AIC = -208.16`, `BIC = -201.55`, converged) and kept **`ARMA(1, 1)`** (`AIC = -208.03`, `BIC = -199.21`) as the runner-up.
4. **Evaluation & Residual Diagnostics**
   - Conducted **1-Step Walk-Forward Validation** on the test set to compare `ARMA(1, 0)` and `ARMA(1, 1)` fairly against a **Persistence Baseline** ($\hat{y}_t = y_{t-1}$).
   - Verified `ARMA(1, 0)` training residuals using the **Ljung-Box test (Lag 12)** and **Residuals ACF**.
![Walk-Forward Forecast and Residual ACF](images/walk_forward_residuals_acf.png)

---

## Results

### 1. Walk-Forward 1-Step Test Set Evaluation

| Model | Test MAE | vs Baseline (%) |
| :--- | :---: | :---: |
| **Persistence Baseline** ($\hat{y}_t = y_{t-1}$) | **0.02788** | **0.00%** |
| `ARMA(1, 1)` [Runner-up] | 0.02891 | +3.70% |
| `ARMA(1, 0)` [Best AIC/BIC] | 0.03009 | +7.92% |

### 2. ARMA(1, 0) Residual Diagnostics

- **Ljung-Box Test (Lag 12):** `lb_stat = 9.855`, **`p-value = 0.629`** (> 0.05)
- **Residuals ACF:** All lags (1–20) lie strictly within the 95% confidence interval (CI).
- **Conclusion:** Linear autocorrelation has been fully extracted; the residuals behave as white noise.

---

## Key Insights & Takeaways

1. **Statistical Fit ≠ Better Out-of-Sample Accuracy:** Although `ARMA(1, 0)` passed all residual diagnostics (`p = 0.629`) and achieved the lowest AIC/BIC, it slightly underperformed the simple Persistence Baseline on test MAE (`0.03009` vs `0.02788`).
2. **Impact of Mean Reversion:** Stationary `ARMA(p, q)` models (`d = 0`) revert toward the training set's historical mean. During the early portion of the test set (`2022-09` to `2023-01`), actual CO levels remained lower than the 2017–2022 average, causing `ARMA(1, 0)` to consistently pull predictions upward and incur larger errors.
3. **Strength of the Persistence Baseline:** A naive persistence model acts as a driftless random walk (`ARIMA(0, 1, 0)`), anchoring directly to the most recent observation. For short-horizon forecasts in strongly persistent series with mild level shifts, a simple baseline is remarkably robust and hard to beat.

---

## Future Work

- Explore differenced models (**`ARIMA(p, 1, q)`**) to anchor forecasts on recent levels and mitigate mean-reversion drag.
- Extend to **GARCH** modeling to capture time-varying volatility and volatility clustering (e.g., extreme haze spikes).
- Incorporate exogenous meteorological features (wind speed, rainfall, hotspot counts) via **ARIMAX / SARIMAX**.

---

## Tech Stack

- **Python 3**
- `pandas`, `numpy`
- `statsmodels` (`ARIMA`, `AutoReg`, `plot_acf`, `plot_pacf`, `acorr_ljungbox`)
- `scikit-learn` (`mean_absolute_error`)
- `matplotlib`
