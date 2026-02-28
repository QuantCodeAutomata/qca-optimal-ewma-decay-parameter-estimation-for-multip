"""
Experiment 1: Optimal EWMA Decay Parameter Estimation for Multiple Forecast Horizons

Determines optimal λ for horizons T ∈ {5, 10, 21} days.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List
import pickle

from .ewma_core import compute_evaluation_metrics, compute_mse
from .data_acquisition import load_and_prepare_data


def compute_mse_curve(
    returns: pd.DataFrame,
    eval_start_date: str,
    eval_end_date: str,
    horizon: int,
    lambda_values: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute MSE curve for a given horizon across multiple λ values.
    
    Parameters
    ----------
    returns : pd.DataFrame
        Full returns history
    eval_start_date : str
        Start date of evaluation period
    eval_end_date : str
        End date of evaluation period
    horizon : int
        Forecast horizon in days
    lambda_values : np.ndarray
        Array of λ values to evaluate
        
    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        (lambda_values, mse_values)
    """
    print(f"\nComputing MSE curve for horizon T={horizon}")
    
    mse_values = np.zeros(len(lambda_values))
    
    eval_start = pd.Timestamp(eval_start_date)
    eval_end = pd.Timestamp(eval_end_date)
    
    for i, lambda_val in enumerate(lambda_values):
        if i % 10 == 0:
            print(f"  Progress: {i+1}/{len(lambda_values)} (λ={lambda_val:.2f})")
        
        # Compute squared errors for this λ
        squared_errors, _ = compute_evaluation_metrics(
            returns, eval_start, eval_end, horizon, lambda_val
        )
        
        # Compute MSE
        mse_values[i] = compute_mse(squared_errors)
    
    return lambda_values, mse_values


def find_optimal_lambda(
    lambda_values: np.ndarray,
    mse_values: np.ndarray
) -> tuple[float, float, int]:
    """
    Find optimal λ that minimizes MSE.
    
    Parameters
    ----------
    lambda_values : np.ndarray
        Array of λ values
    mse_values : np.ndarray
        Array of corresponding MSE values
        
    Returns
    -------
    tuple[float, float, int]
        (optimal_lambda, min_mse, optimal_index)
    """
    optimal_idx = np.argmin(mse_values)
    optimal_lambda = lambda_values[optimal_idx]
    min_mse = mse_values[optimal_idx]
    
    return optimal_lambda, min_mse, optimal_idx


def run_experiment_1(
    price_file: str = 'data/djia_prices.csv',
    eval_start_date: str = '2000-01-03',
    eval_end_date: str = '2020-12-31',
    horizons: List[int] = None,
    lambda_min: float = 0.01,
    lambda_max: float = 0.99,
    lambda_step: float = 0.01,
    results_dir: str = 'results'
) -> Dict:
    """
    Run Experiment 1: Optimal decay parameter estimation.
    
    Parameters
    ----------
    price_file : str
        Path to price data file
    eval_start_date : str
        Start date of evaluation period
    eval_end_date : str
        End date of evaluation period
    horizons : List[int]
        List of forecast horizons. Default: [5, 10, 21]
    lambda_min : float
        Minimum λ value
    lambda_max : float
        Maximum λ value
    lambda_step : float
        Step size for λ grid
    results_dir : str
        Directory to save results
        
    Returns
    -------
    Dict
        Dictionary with results for each horizon
    """
    if horizons is None:
        horizons = [5, 10, 21]
    
    print("="*80)
    print("EXPERIMENT 1: Optimal EWMA Decay Parameter Estimation")
    print("="*80)
    
    # Load data
    print("\nLoading data...")
    _, returns, _ = load_and_prepare_data(
        price_file=price_file,
        eval_start_date=eval_start_date
    )
    
    # Create lambda grid
    lambda_values = np.arange(lambda_min, lambda_max + lambda_step/2, lambda_step)
    print(f"\nEvaluating {len(lambda_values)} λ values from {lambda_min} to {lambda_max}")
    
    # Results dictionary
    results = {
        'lambda_values': lambda_values,
        'horizons': {}
    }
    
    # Compute MSE curves for each horizon
    for horizon in horizons:
        print(f"\n{'='*60}")
        print(f"HORIZON T = {horizon} days")
        print(f"{'='*60}")
        
        lambda_vals, mse_vals = compute_mse_curve(
            returns, eval_start_date, eval_end_date, horizon, lambda_values
        )
        
        optimal_lambda, min_mse, opt_idx = find_optimal_lambda(lambda_vals, mse_vals)
        
        results['horizons'][horizon] = {
            'mse_values': mse_vals,
            'optimal_lambda': optimal_lambda,
            'min_mse': min_mse,
            'optimal_index': opt_idx
        }
        
        print(f"\nResults for T={horizon}:")
        print(f"  Optimal λ*: {optimal_lambda:.2f}")
        print(f"  Minimum MSE: {min_mse:.6f}")
    
    # Print summary
    print("\n" + "="*80)
    print("SUMMARY OF OPTIMAL DECAY PARAMETERS")
    print("="*80)
    print(f"{'Horizon':>10} {'Optimal λ*':>15} {'Min MSE':>15}")
    print("-"*80)
    for horizon in horizons:
        opt_lambda = results['horizons'][horizon]['optimal_lambda']
        min_mse = results['horizons'][horizon]['min_mse']
        print(f"{horizon:>10} {opt_lambda:>15.2f} {min_mse:>15.6f}")
    
    # Check monotonicity
    print("\n" + "="*80)
    print("VALIDATION: Optimal λ increases with horizon")
    print("="*80)
    lambda_values_opt = [results['horizons'][h]['optimal_lambda'] for h in sorted(horizons)]
    is_monotonic = all(lambda_values_opt[i] <= lambda_values_opt[i+1] 
                       for i in range(len(lambda_values_opt)-1))
    print(f"Monotonic increase: {is_monotonic}")
    if is_monotonic:
        print("✓ Validation passed: λ*_5 ≤ λ*_10 ≤ λ*_21")
    else:
        print("✗ Validation failed: Non-monotonic relationship")
    
    # Save results
    Path(results_dir).mkdir(parents=True, exist_ok=True)
    results_file = Path(results_dir) / 'experiment_1_results.pkl'
    with open(results_file, 'wb') as f:
        pickle.dump(results, f)
    print(f"\nResults saved to {results_file}")
    
    return results


if __name__ == "__main__":
    results = run_experiment_1()
