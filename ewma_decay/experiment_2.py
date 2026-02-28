"""
Experiment 2: RiskMetrics Monthly Decay Parameter Validation

Tests whether RiskMetrics λ=0.97 is statistically indistinguishable from optimal λ=0.98.
"""

import numpy as np
import pandas as pd
from pathlib import Path
import pickle

from .ewma_core import compute_evaluation_metrics, compute_mse
from .diebold_mariano import diebold_mariano_test_horizon
from .data_acquisition import load_and_prepare_data


def run_experiment_2(
    price_file: str = 'data/djia_prices.csv',
    eval_start_date: str = '2000-01-03',
    eval_end_date: str = '2020-12-31',
    lambda_riskmetrics: float = 0.97,
    lambda_optimal: float = 0.98,
    horizon: int = 21,
    results_dir: str = 'results'
) -> dict:
    """
    Run Experiment 2: RiskMetrics validation.
    
    Parameters
    ----------
    price_file : str
        Path to price data file
    eval_start_date : str
        Start date of evaluation period
    eval_end_date : str
        End date of evaluation period
    lambda_riskmetrics : float
        RiskMetrics recommended λ value
    lambda_optimal : float
        Empirically optimal λ value
    horizon : int
        Forecast horizon (monthly = 21 days)
    results_dir : str
        Directory to save results
        
    Returns
    -------
    dict
        Dictionary with comparison results
    """
    print("="*80)
    print("EXPERIMENT 2: RiskMetrics Monthly Decay Parameter Validation")
    print("="*80)
    
    # Load data
    print("\nLoading data...")
    _, returns, _ = load_and_prepare_data(
        price_file=price_file,
        eval_start_date=eval_start_date
    )
    
    eval_start = pd.Timestamp(eval_start_date)
    eval_end = pd.Timestamp(eval_end_date)
    
    # Compute squared errors for RiskMetrics λ=0.97
    print(f"\nComputing errors for RiskMetrics λ={lambda_riskmetrics}...")
    errors_riskmetrics, eval_dates = compute_evaluation_metrics(
        returns, eval_start, eval_end, horizon, lambda_riskmetrics
    )
    mse_riskmetrics = compute_mse(errors_riskmetrics)
    
    # Compute squared errors for optimal λ=0.98
    print(f"Computing errors for optimal λ={lambda_optimal}...")
    errors_optimal, _ = compute_evaluation_metrics(
        returns, eval_start, eval_end, horizon, lambda_optimal
    )
    mse_optimal = compute_mse(errors_optimal)
    
    # Perform Diebold-Mariano test
    print("\nPerforming Diebold-Mariano test...")
    dm_result = diebold_mariano_test_horizon(
        errors_optimal, errors_riskmetrics, horizon=horizon, alternative='two-sided'
    )
    
    # Compile results
    results = {
        'horizon': horizon,
        'lambda_riskmetrics': lambda_riskmetrics,
        'lambda_optimal': lambda_optimal,
        'mse_riskmetrics': mse_riskmetrics,
        'mse_optimal': mse_optimal,
        'mse_difference': mse_riskmetrics - mse_optimal,
        'errors_riskmetrics': errors_riskmetrics,
        'errors_optimal': errors_optimal,
        'eval_dates': eval_dates,
        'dm_test': dm_result
    }
    
    # Print results
    print("\n" + "="*80)
    print("RESULTS")
    print("="*80)
    print(f"Forecast Horizon: T = {horizon} days (monthly)")
    print(f"\nMean Squared Errors:")
    print(f"  RiskMetrics (λ={lambda_riskmetrics}): MSE = {mse_riskmetrics:.6f}")
    print(f"  Optimal (λ={lambda_optimal}):         MSE = {mse_optimal:.6f}")
    print(f"  Difference:                          Δ MSE = {mse_riskmetrics - mse_optimal:.6f}")
    
    print(f"\nDiebold-Mariano Test Results:")
    print(f"  H₀: Equal forecast accuracy")
    print(f"  Test Statistic: {dm_result['statistic']:.4f}")
    print(f"  P-value:        {dm_result['pvalue']:.4f}")
    print(f"  Mean Diff:      {dm_result['mean_diff']:.6e}")
    print(f"  Max Lag:        {dm_result['max_lag']}")
    print(f"  Observations:   {dm_result['n_obs']}")
    
    # Interpretation
    print("\n" + "="*80)
    print("INTERPRETATION")
    print("="*80)
    alpha = 0.05
    if dm_result['pvalue'] > alpha:
        print(f"✓ Cannot reject H₀ at α={alpha} level (p={dm_result['pvalue']:.4f})")
        print(f"  RiskMetrics λ={lambda_riskmetrics} is statistically indistinguishable")
        print(f"  from optimal λ={lambda_optimal}")
        print("\n  CONCLUSION: RiskMetrics recommendation is validated for monthly horizon")
    else:
        print(f"✗ Reject H₀ at α={alpha} level (p={dm_result['pvalue']:.4f})")
        print(f"  Significant difference in forecast accuracy detected")
    
    # Save results
    Path(results_dir).mkdir(parents=True, exist_ok=True)
    results_file = Path(results_dir) / 'experiment_2_results.pkl'
    with open(results_file, 'wb') as f:
        pickle.dump(results, f)
    print(f"\nResults saved to {results_file}")
    
    return results


if __name__ == "__main__":
    results = run_experiment_2()
