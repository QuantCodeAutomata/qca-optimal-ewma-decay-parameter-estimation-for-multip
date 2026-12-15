# Optimal EWMA Decay Parameter Estimation for Multiple Forecast Horizons

This repository implements a comprehensive study of Exponentially Weighted Moving Average (EWMA) covariance forecasting with optimal decay parameter estimation for multiple forecast horizons.

## Overview

This project reproduces and extends research on optimal EWMA decay parameters for multivariate covariance forecasting. Using 22 DJIA constituent stocks from 1994-2020, we analyze how optimal decay parameters vary with forecast horizons and compare fixed versus time-varying parameter strategies.

## Experiments

### Experiment 1: Optimal EWMA Decay Parameter Estimation
- Determines optimal EWMA decay parameter λ for different forecast horizons (5, 10, 21 days)
- Reproduces MSE-vs-λ curves for each horizon
- Validates that optimal λ increases with horizon: λ*₅ < λ*₁₀ < λ*₂₁
- Expected optimal values: λ*₅≈0.92, λ*₁₀≈0.95, λ*₂₁≈0.98

### Experiment 2: RiskMetrics Monthly Decay Parameter Validation
- Tests whether RiskMetrics recommendation λ=0.97 for monthly horizon is statistically indistinguishable from optimal λ=0.98
- Applies Diebold-Mariano test to assess statistical significance
- Expected result: p-value > 0.9 (no significant difference)

### Experiment 3: Time-Varying vs Fixed EWMA Decay Parameter
- Compares forecasting performance of fixed optimal decay parameters against time-varying parameters
- Time-varying approach adapts based on previous period optimization
- Expected: Time-varying MSE consistently lower than fixed MSE across all horizons

## Data

**Assets:** 22 DJIA constituents (AA, AXP, BA, CAT, DD, DIS, HD, IBM, INTC, JNJ, JPM, KO, MCD, MMM, MRK, MSFT, PFE, PG, RTX, VZ, WMT, XOM)

**Period:** 1994-01-03 to 2020-12-31 (full history)

**Evaluation:** 2000-01-03 to 2020-12-31 (forecast evaluation period)

**Returns:** Log returns computed as r_{i,t} = ln(P_{i,t}/P_{i,t-1})

## Methodology

### EWMA Covariance Forecasting

The EWMA recursion formula:
```
Σ̂_{t+1}(λ) = (1-λ)r_t r_t^T + λΣ̂_t(λ)
```

### Horizon Scaling

For T-day horizon forecast starting at date s:
```
Ĉ_{t_T}(λ) = T × Σ̂_{s+1}(λ)
```

### Error Calculation

Squared error for T-day forecast:
```
SE_{t_T}(λ) = Σ_{i,j≤i}(σ̂_{ij,t_T}(λ) - σ_{ij,t_T})²
```

Mean squared error across all evaluation dates:
```
MSE_T(λ) = (1/N)Σ_t SE_{t_T}(λ)
```

## Installation

```bash
# Clone the repository
git clone https://github.com/QuantCodeAutomata/qca-optimal-ewma-decay-parameter-estimation-for-multip.git
cd qca-optimal-ewma-decay-parameter-estimation-for-multip

# Install dependencies
pip install -r requirements.txt

# Install package in development mode
pip install -e .
```

## Usage

### Download Data

```python
from ewma_decay.data_acquisition import download_djia_data

# Download DJIA constituent data
data = download_djia_data(
    start_date='1994-01-03',
    end_date='2020-12-31',
    save_path='data/djia_prices.csv'
)
```

### Run Experiments

```python
from ewma_decay.experiment_1 import run_experiment_1
from ewma_decay.experiment_2 import run_experiment_2
from ewma_decay.experiment_3 import run_experiment_3

# Experiment 1: Optimal decay parameter estimation
results_1 = run_experiment_1()

# Experiment 2: RiskMetrics validation
results_2 = run_experiment_2()

# Experiment 3: Time-varying vs fixed decay
results_3 = run_experiment_3()
```

### Command-Line Interface

```bash
# Run all experiments
python -m ewma_decay.main --all

# Run individual experiments
python -m ewma_decay.main --experiment 1
python -m ewma_decay.main --experiment 2
python -m ewma_decay.main --experiment 3
```

## Project Structure

```
.
├── ewma_decay/              # Main package
│   ├── __init__.py
│   ├── data_acquisition.py  # Data download and preprocessing
│   ├── ewma_core.py         # EWMA covariance forecasting functions
│   ├── experiment_1.py      # Optimal decay parameter estimation
│   ├── experiment_2.py      # RiskMetrics validation
│   ├── experiment_3.py      # Time-varying vs fixed decay
│   ├── diebold_mariano.py   # Diebold-Mariano test implementation
│   ├── visualization.py     # Plotting and visualization
│   └── main.py              # Main execution script
├── tests/                   # Test suite
│   ├── __init__.py
│   ├── test_data_acquisition.py
│   ├── test_ewma_core.py
│   ├── test_experiment_1.py
│   ├── test_experiment_2.py
│   ├── test_experiment_3.py
│   └── test_diebold_mariano.py
├── data/                    # Data storage
├── results/                 # Experiment results and figures
├── notebooks/               # Jupyter notebooks for analysis
├── requirements.txt         # Python dependencies
├── setup.py                # Package setup
└── README.md               # This file
```

## Testing

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=ewma_decay --cov-report=html

# Run specific test file
pytest tests/test_ewma_core.py
```

## Expected Results

### Experiment 1
- Optimal decay parameters: λ*₅≈0.92, λ*₁₀≈0.95, λ*₂₁≈0.98
- MSE levels: MSE₂₁(0.98)≈0.01486
- Smooth, convex MSE curves with well-defined minima

### Experiment 2
- MSE₂₁(0.98)≈0.01486, MSE₂₁(0.97)≈0.01489
- DM test statistic close to zero with p-value > 0.9
- Confirms RiskMetrics λ=0.97 is statistically equivalent to optimal λ=0.98

### Experiment 3
- Time-varying MSE consistently lower than fixed MSE
- Expected improvements: T=5 (0.001160 vs 0.001355), T=10 (0.003056 vs 0.004159), T=21 (0.01136 vs 0.01486)
- Significant DM statistics: DM₅≈3.214 (p<0.005), DM₁₀≈5.895 (p<0.001), DM₂₁≈5.174 (p<0.001)

## References

This implementation is based on methodologies from quantitative finance research on optimal EWMA decay parameters for covariance forecasting.

## License

MIT License

## Author

QuantCodeAutomata

---

Generated by [QuantCode Automata](https://qca.limex.pro).
