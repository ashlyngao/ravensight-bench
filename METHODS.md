# RavenSight-Bench: Methods and Methodology

## 1. Introduction

RavenSight-Bench is a reproducible benchmarking framework designed to compare forecasting approaches for short-horizon produce demand prediction. This document describes the methodology, modeling choices, evaluation protocol, and interpretation guidelines.

## 2. Problem Formulation

### 2.1 Task Definition

**Objective**: Forecast daily produce demand for the next 7 days (1-week ahead)

**Input**: Historical daily demand time series with features:
- Date
- Demand (target variable)
- Weekday (0=Monday, 6=Sunday)
- Holiday indicator (binary)

**Output**: 7-day ahead point forecasts

**Evaluation**: Mean Absolute Error (MAE) and Mean Absolute Percentage Error (MAPE)

### 2.2 Problem Characteristics

- **Horizon**: Short-term (7 days)
- **Frequency**: Daily observations
- **Seasonality**: Strong weekly pattern (day-of-week effects)
- **Scale**: Small to medium-sized datasets (100-200 observations)
- **Use Case**: Inventory planning and demand anticipation

## 3. Data

### 3.1 Synthetic Data Generation

The `produce_demo` dataset is synthetically generated with the following characteristics:

**Base Model**:
```
demand_t = (base_demand + trend × t) × weekly_pattern[weekday(t)] + noise
```

**Parameters**:
- Base demand: 100 units
- Trend: 0.02 units/day (slight upward trend)
- Weekly pattern: [0.9, 0.85, 0.9, 0.95, 1.1, 1.3, 1.2] (Mon-Sun)
  - Lower demand on weekdays
  - Higher demand on weekends (Fri-Sun)
- Noise: Gaussian, σ = 15% of base demand
- Holidays: Every 30 days (simplified)

**Rationale**: This synthetic data mimics real produce demand with:
1. Clear weekly seasonality (higher weekend demand)
2. Gradual trend
3. Realistic noise levels
4. Controllable reproducibility (via seed)

### 3.2 Data Requirements

- **Minimum length**: 120 observations (recommended)
- **Missing values**: Must be imputed or removed
- **Non-negativity**: Demand values must be ≥ 0
- **Required columns**: `date`, `demand`, `weekday`

## 4. Models

### 4.1 Heuristic Baseline

**Type**: Naive statistical baseline

**Formulation**:
```
pred_t = MA(last 7 days) × weekday_factor[weekday(t)] × holiday_factor
```

Where:
- `MA(last 7 days)` = moving average of last 7 observations
- `weekday_factor[w]` = (mean demand on weekday w) / (overall mean demand)
- `holiday_factor` = 1.2 if holiday, 1.0 otherwise (configurable)

**Rationale**:
- Simple, interpretable baseline
- Captures weekly seasonality through weekday factors
- No parameter tuning required
- Fast computation

**Limitations**:
- Cannot capture complex patterns
- Fixed window size
- Assumes constant trend

### 4.2 SARIMA (Seasonal ARIMA)

**Type**: Classical time series model

**Default Configuration**:
- Order: (p=1, d=1, q=1)
- Seasonal order: (P=1, D=1, Q=1, s=7)
- Trend: constant

**Parameter Selection**:
- Minimal grid search (not full auto-ARIMA)
- Emphasis on weekly seasonality (s=7)
- Handles short series gracefully (fallback to simpler ARIMA if needed)

**Rationale**:
- Well-established classical approach
- Explicitly models seasonality
- Provides prediction intervals (though not used in v0.1)

**Limitations**:
- Requires sufficient data for seasonal components
- Sensitive to outliers
- Linear assumptions

### 4.3 ETS (Exponential Smoothing)

**Type**: State-space model

**Configuration**:
- Seasonal: additive
- Seasonal periods: 7 (weekly)
- Trend: additive
- Automatic parameter optimization

**Rationale**:
- Robust alternative to SARIMA
- Good for series with clear seasonality
- Often performs well on short horizons

**Limitations**:
- Less interpretable than SARIMA
- Assumes additive or multiplicative patterns

### 4.4 Gradient Boosting Machine (GBM)

**Type**: Machine learning (tree-based ensemble)

**Implementation**: XGBoost (primary) or sklearn GradientBoostingRegressor (fallback)

**Features**:
1. **Lag features**: `lag7` (demand 7 days ago)
2. **Moving averages**: `ma7` (7-day rolling mean)
3. **Weekday indicators**: One-hot encoded (7 binary features)
4. **Holiday flag**: Binary indicator

**Model Parameters**:
- n_estimators: 100 trees
- max_depth: 3 (shallow trees to prevent overfitting)
- learning_rate: 0.1
- random_state: seeded for reproducibility

**Prediction Strategy**: Iterative multi-step forecasting
- Predict t+1
- Use prediction as input for t+2
- Repeat for 7 steps

**Rationale**:
- Flexible, non-linear modeling
- Can capture complex feature interactions
- Strong performance on structured data

**Limitations**:
- Requires feature engineering
- Risk of leakage if not careful
- Less interpretable than classical methods

**Leakage Prevention**:
- Only historical features (lags, moving averages)
- No future information used
- Iterative prediction ensures no look-ahead bias

## 5. Evaluation Protocol

### 5.1 Expanding-Window Backtesting

**Method**: Expanding-window cross-validation (walk-forward)

**Process**:
1. Split time series into K folds (default K=8)
2. For fold k:
   - Train on observations [0, train_end_k]
   - Test on next 7 observations [train_end_k + 1, train_end_k + 7]
   - Expand training window for next fold

**Visual**:
```
Fold 1: [Train 1                    ][Test 1]
Fold 2: [Train 1 + Test 1           ][Test 2]
Fold 3: [Train 1 + Test 1 + Test 2  ][Test 3]
...
```

**Parameters**:
- Minimum training size: 60 observations
- Test size: Fixed at 7 observations (horizon)
- Number of folds: Configurable (≥ 3 required)

**Rationale**:
- Mimics real-world forecasting scenario
- Respects temporal ordering (no look-ahead)
- Expanding window allows models to use all historical data
- Multiple folds provide robust performance estimates

### 5.2 Metrics

#### Mean Absolute Error (MAE)
```
MAE = (1/n) Σ |y_true - y_pred|
```

**Properties**:
- Scale-dependent (in original units)
- Robust to outliers (compared to MSE)
- Easy to interpret

#### Mean Absolute Percentage Error (MAPE)
```
MAPE = (1/n) Σ |y_true - y_pred| / |y_true|
```

**Zero-guard**: Observations where |y_true| < ε (default ε=0.1) are excluded from MAPE calculation.

**Properties**:
- Scale-independent (percentage)
- Interpretable as relative error
- Can be unstable for near-zero values (hence the guard)

**Reported Metrics**:
- Per-fold MAE and MAPE
- Aggregate MAE and MAPE (mean across folds)
- Standard deviation across folds
- Number of valid observations for MAPE (MAPE_n)

### 5.3 Reproducibility

**Determinism**:
- All random operations use fixed seeds
- Same seed → identical splits and results
- Environment pinned (requirements.txt)

**Documentation**:
- All hyperparameters logged
- Data characteristics recorded
- Metrics saved in structured JSON

## 6. Results Interpretation

### 6.1 Model Comparison

**Primary Metric**: MAE (in original demand units)

**Secondary Metric**: MAPE (for scale-independent comparison)

**Comparison Guidelines**:
1. Lower MAE/MAPE = better performance
2. Compare aggregate metrics across models
3. Examine per-fold stability (std)
4. Inspect fold-specific performance for insights

### 6.2 Baseline Expectations

**Heuristic Model**:
- Should provide reasonable performance
- Captures basic seasonality
- Sets minimum bar for more complex models

**Classical Models (SARIMA/ETS)**:
- Often competitive on short horizons
- May outperform ML if data is limited
- Good interpretability

**ML Models (GBM)**:
- May excel with sufficient data and features
- Can capture non-linear patterns
- Trade-off: complexity vs. interpretability

### 6.3 What Good Performance Looks Like

For the `produce_demo` dataset:
- **Good**: MAE < 10 units (< 10% of base demand)
- **Acceptable**: MAE 10-20 units
- **Poor**: MAE > 20 units

(These are approximate benchmarks for the synthetic data scale)

## 7. Limitations and Future Work

### 7.1 Current Limitations

1. **Fixed Horizon**: Only 7-day forecasts supported in v0.1
2. **Point Forecasts Only**: No prediction intervals
3. **Synthetic Data**: Real-world data may have different characteristics
4. **Limited Feature Engineering**: Basic features only for GBM
5. **No Exogenous Variables**: Only historical demand used (except weekday/holiday)

### 7.2 Future Enhancements

1. **Multiple Horizons**: Support 1, 3, 7, 14, 30-day forecasts
2. **Probabilistic Forecasts**: Prediction intervals and quantiles
3. **More Models**: Prophet, LSTM, Transformer models
4. **Richer Features**: Price, promotions, weather, competitor data
5. **Model Selection**: Automated hyperparameter tuning
6. **Ensemble Methods**: Combine multiple models
7. **Real Data**: Benchmark on public datasets (e.g., M5 competition)

## 8. Usage Recommendations

### 8.1 For Practitioners

1. **Start with Heuristic**: Establish baseline performance
2. **Try Classical Models**: SARIMA/ETS for interpretability
3. **Use GBM for Performance**: If data allows and accuracy is critical
4. **Validate on Real Data**: Synthetic results may not transfer
5. **Monitor Stability**: Check per-fold variation

### 8.2 For Researchers

1. **Extend Feature Sets**: Add domain-specific features
2. **Compare New Methods**: Use this framework as baseline
3. **Study Failure Modes**: Analyze when each model struggles
4. **Ablation Studies**: Test impact of features, hyperparameters
5. **Document Changes**: Maintain reproducibility

## 9. Validation Checks

RavenSight-Bench includes automatic validation:

1. **Horizon Validation**: Ensures horizon=7 in v0.1
2. **Fold Validation**: Requires folds ≥ 3
3. **Data Length**: Warns if < 120 observations
4. **Missing Values**: Errors if missing data in demand
5. **Metric Validity**: Guards MAPE against division by zero

## 10. References

### Time Series Forecasting
- Hyndman, R. J., & Athanasopoulos, G. (2021). *Forecasting: Principles and Practice* (3rd ed.)
- Box, G. E. P., Jenkins, G. M., & Reinsel, G. C. (2015). *Time Series Analysis: Forecasting and Control*

### Machine Learning for Time Series
- Makridakis, S., Spiliotis, E., & Assimakopoulos, V. (2018). Statistical and Machine Learning forecasting methods: Concerns and ways forward. *PLOS ONE*

### Evaluation Protocols
- Bergmeir, C., & Benítez, J. M. (2012). On the use of cross-validation for time series predictor evaluation. *Information Sciences*

---

**Document Version**: 1.0
**Last Updated**: 2025-01-27
**Corresponds to**: RavenSight-Bench v0.1.0
