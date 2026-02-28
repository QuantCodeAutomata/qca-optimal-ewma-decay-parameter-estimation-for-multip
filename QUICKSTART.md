# Quick Start Guide

## Installation

```bash
git clone https://github.com/QuantCodeAutomata/qca-optimal-ewma-decay-parameter-estimation-for-multip.git
cd qca-optimal-ewma-decay-parameter-estimation-for-multip
pip install -r requirements.txt
pip install -e .
```

## Running Tests

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=ewma_decay --cov-report=html
```

## Quick Demo

Run the demo script with synthetic data (fast):

```bash
python run_demo.py
```

This demonstrates all core functionality without downloading real data.

## Running Full Experiments

### Option 1: Run All Experiments

```bash
python -m ewma_decay.main --all
```

This will:
1. Download DJIA data (if not already cached)
2. Run Experiment 1: Find optimal λ for horizons T={5,10,21}
3. Run Experiment 2: Validate RiskMetrics λ=0.97
4. Run Experiment 3: Compare time-varying vs fixed strategies
5. Generate all visualizations

**Note:** Full experiments take significant time (several hours depending on hardware).

### Option 2: Run Individual Experiments

```bash
# Run only Experiment 1
python -m ewma_decay.main --experiment 1

# Run only Experiment 2
python -m ewma_decay.main --experiment 2

# Run only Experiment 3
python -m ewma_decay.main --experiment 3
```

### Option 3: Generate Visualizations Only

If you already have results saved:

```bash
python -m ewma_decay.main --visualize
```

## Using the Package Programmatically

### Download Data

```python
from ewma_decay.data_acquisition import load_and_prepare_data

prices, returns, eval_returns = load_and_prepare_data(
    price_file='data/djia_prices.csv',
    eval_start_date='2000-01-03'
)
```

### Compute EWMA Covariance

```python
from ewma_decay.ewma_core import compute_ewma_covariance

cov_matrix = compute_ewma_covariance(
    returns, 
    lambda_decay=0.94
)
```

### Run Experiments

```python
from ewma_decay.experiment_1 import run_experiment_1
from ewma_decay.experiment_2 import run_experiment_2
from ewma_decay.experiment_3 import run_experiment_3

# Run experiments
results_1 = run_experiment_1()
results_2 = run_experiment_2()
results_3 = run_experiment_3()
```

### Create Visualizations

```python
from ewma_decay.visualization import (
    plot_mse_curves,
    plot_time_varying_lambdas,
    plot_comparison_bars
)

plot_mse_curves(results_1)
plot_time_varying_lambdas(results_3)
plot_comparison_bars(results_3)
```

## Expected Results

### Experiment 1
- Optimal λ*₅ ≈ 0.92 for T=5 days
- Optimal λ*₁₀ ≈ 0.95 for T=10 days
- Optimal λ*₂₁ ≈ 0.98 for T=21 days
- Monotonic relationship: λ*₅ < λ*₁₀ < λ*₂₁

### Experiment 2
- MSE₂₁(0.97) ≈ MSE₂₁(0.98)
- DM test p-value > 0.9
- Conclusion: RiskMetrics λ=0.97 is statistically equivalent to optimal λ=0.98

### Experiment 3
- Time-varying MSE < Fixed MSE for all horizons
- Significant improvements (DM test p < 0.05)
- Time-varying λ shows substantial variation over time

## Output Files

All results are saved to the `results/` directory:

- `experiment_1_results.pkl` - Experiment 1 results
- `experiment_2_results.pkl` - Experiment 2 results
- `experiment_3_results.pkl` - Experiment 3 results
- `experiment_1_mse_curves.png` - MSE curves visualization
- `experiment_3_tv_lambdas.png` - Time-varying λ plot
- `experiment_3_comparison.png` - Fixed vs time-varying comparison
- `summary_table.txt` - Text summary of all results

## Troubleshooting

### Data Download Issues

If data download fails, you can manually download prices and place them in `data/djia_prices.csv`.

### Memory Issues

For large-scale experiments, ensure you have sufficient RAM (recommended: 8GB+).

### Performance

- Experiment 1: ~1-2 hours (depends on number of λ values)
- Experiment 2: ~5-10 minutes
- Experiment 3: ~3-5 hours (computes full λ grid for each date)

To speed up:
- Reduce λ grid resolution (increase `lambda_step`)
- Reduce evaluation period
- Use fewer horizons

## Support

For issues or questions, please open an issue on GitHub.
