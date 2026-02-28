"""
Experiment 3: Time-Varying vs Fixed EWMA Decay Parameter Comparison

Compares fixed optimal λ* against time-varying λ*_{(t-1)T}.
"""

import numpy as np
import pandas as pd
from pathlib import Path
import pickle
from typing import Dict, List

from .ewma_core import (
    compute_evaluation_metrics, 
    compute_mse,
    forecast_horizon_covariance,
    compute_realized_covariance,
    compute_squared_error
)
from .diebold_mariano import diebold_mariano_test_horizon
from .data_acquisition import load_and_prepare_data


def compute_time_varying_errors(
    returns: pd.DataFrame,
    eval_start_date: str,
    eval_end_date: str,
    horizon: int,
    lambda_values: np.ndarray
) -> tuple[np.ndarray, np.ndarray, List[pd.Timestamp]]:
    """
    Compute time-varying errors using previous period's optimal λ.
    
    For each date t, uses λ*_{(t-1)T} that was optimal for the previous period.
    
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
        Grid of λ values to search over
        
    Returns
    -------
    tuple[np.ndarray, np.ndarray, List[pd.Timestamp]]
        (time_varying_errors, optimal_lambdas_used, eval_dates)
    """
    print(f"\nComputing time-varying strategy for horizon T={horizon}")
    
    eval_start = pd.Timestamp(eval_start_date)
    eval_end = pd.Timestamp(eval_end_date)
    
    # Get all possible evaluation end dates
    eval_dates = returns[
        (returns.index >= eval_start) & 
        (returns.index <= eval_end)
    ].index.tolist()
    
    time_varying_errors = []
    optimal_lambdas_used = []
    valid_dates = []
    
    # Store all errors for each date and lambda for finding date-specific optima
    all_errors_dict = {lam: [] for lam in lambda_values}
    all_dates_for_lambda = []
    
    print(f"  Phase 1: Computing errors for all λ values across all dates...")
    
    # First pass: compute errors for all lambda values at all dates
    for idx, eval_date in enumerate(eval_dates):
        if idx % 500 == 0:
            print(f"    Processing date {idx+1}/{len(eval_dates)}")
        
        # Forecast origin is T days before eval_date
        forecast_origin_idx = returns.index.get_loc(eval_date) - horizon
        
        if forecast_origin_idx < 0:
            continue
        
        forecast_origin = returns.index[forecast_origin_idx]
        returns_history = returns[returns.index <= forecast_origin]
        
        if len(returns_history) < 10:
            continue
        
        # Get realized returns for horizon period
        start_idx = forecast_origin_idx + 1
        end_idx = forecast_origin_idx + horizon + 1
        
        if end_idx > len(returns):
            continue
        
        realized_returns = returns.iloc[start_idx:end_idx]
        
        if len(realized_returns) != horizon:
            continue
        
        # Compute realized covariance once
        try:
            realized_cov = compute_realized_covariance(realized_returns, horizon)
        except:
            continue
        
        # Compute errors for all lambda values
        date_errors = {}
        valid = True
        
        for lambda_val in lambda_values:
            try:
                forecast_cov = forecast_horizon_covariance(
                    returns_history, forecast_origin, horizon, lambda_val
                )
                se = compute_squared_error(forecast_cov, realized_cov)
                date_errors[lambda_val] = se
            except:
                valid = False
                break
        
        if valid:
            for lambda_val in lambda_values:
                all_errors_dict[lambda_val].append(date_errors[lambda_val])
            all_dates_for_lambda.append(eval_date)
    
    print(f"  Phase 2: Implementing time-varying strategy...")
    print(f"    Valid evaluation dates: {len(all_dates_for_lambda)}")
    
    # Second pass: implement time-varying strategy
    for idx, eval_date in enumerate(all_dates_for_lambda):
        # For first period, use a default (e.g., middle of range)
        if idx == 0:
            # Use median lambda as starting point
            lambda_to_use = lambda_values[len(lambda_values) // 2]
        else:
            # Find optimal lambda from previous period
            prev_idx = idx - 1
            min_error = float('inf')
            best_lambda = lambda_values[0]
            
            for lambda_val in lambda_values:
                error = all_errors_dict[lambda_val][prev_idx]
                if error < min_error:
                    min_error = error
                    best_lambda = lambda_val
            
            lambda_to_use = best_lambda
        
        # Get error for current period using this lambda
        current_error = all_errors_dict[lambda_to_use][idx]
        
        time_varying_errors.append(current_error)
        optimal_lambdas_used.append(lambda_to_use)
        valid_dates.append(eval_date)
    
    return (
        np.array(time_varying_errors), 
        np.array(optimal_lambdas_used),
        valid_dates
    )


def run_experiment_3(
    price_file: str = 'data/djia_prices.csv',
    eval_start_date: str = '2000-01-03',
    eval_end_date: str = '2020-12-31',
    horizons: List[int] = None,
    lambda_min: float = 0.01,
    lambda_max: float = 0.99,
    lambda_step: float = 0.01,
    fixed_lambdas: Dict[int, float] = None,
    results_dir: str = 'results'
) -> Dict:
    """
    Run Experiment 3: Time-varying vs fixed decay parameter comparison.
    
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
    fixed_lambdas : Dict[int, float]
        Fixed optimal λ for each horizon. If None, uses defaults
    results_dir : str
        Directory to save results
        
    Returns
    -------
    Dict
        Dictionary with comparison results
    """
    if horizons is None:
        horizons = [5, 10, 21]
    
    if fixed_lambdas is None:
        # Use expected optimal values from Experiment 1
        fixed_lambdas = {5: 0.92, 10: 0.95, 21: 0.98}
    
    print("="*80)
    print("EXPERIMENT 3: Time-Varying vs Fixed EWMA Decay Parameter")
    print("="*80)
    
    # Load data
    print("\nLoading data...")
    _, returns, _ = load_and_prepare_data(
        price_file=price_file,
        eval_start_date=eval_start_date
    )
    
    # Create lambda grid
    lambda_values = np.arange(lambda_min, lambda_max + lambda_step/2, lambda_step)
    print(f"\nSearching over {len(lambda_values)} λ values from {lambda_min} to {lambda_max}")
    
    eval_start = pd.Timestamp(eval_start_date)
    eval_end = pd.Timestamp(eval_end_date)
    
    # Results dictionary
    results = {
        'lambda_values': lambda_values,
        'horizons': {}
    }
    
    # Process each horizon
    for horizon in horizons:
        print(f"\n{'='*60}")
        print(f"HORIZON T = {horizon} days")
        print(f"{'='*60}")
        
        fixed_lambda = fixed_lambdas.get(horizon, 0.94)
        print(f"Fixed optimal λ*: {fixed_lambda}")
        
        # Compute fixed strategy errors
        print(f"\nComputing fixed strategy (λ={fixed_lambda})...")
        fixed_errors, fixed_dates = compute_evaluation_metrics(
            returns, eval_start, eval_end, horizon, fixed_lambda
        )
        fixed_mse = compute_mse(fixed_errors)
        
        # Compute time-varying strategy errors
        tv_errors, tv_lambdas, tv_dates = compute_time_varying_errors(
            returns, eval_start_date, eval_end_date, horizon, lambda_values
        )
        tv_mse = compute_mse(tv_errors)
        
        # Align dates (time-varying may have fewer dates)
        # Use time-varying dates as reference
        tv_dates_set = set(tv_dates)
        aligned_fixed_errors = []
        aligned_tv_errors = []
        
        for i, date in enumerate(fixed_dates):
            if date in tv_dates_set:
                tv_idx = tv_dates.index(date)
                aligned_fixed_errors.append(fixed_errors[i])
                aligned_tv_errors.append(tv_errors[tv_idx])
        
        aligned_fixed_errors = np.array(aligned_fixed_errors)
        aligned_tv_errors = np.array(aligned_tv_errors)
        
        # Perform Diebold-Mariano test
        print("\nPerforming Diebold-Mariano test...")
        dm_result = diebold_mariano_test_horizon(
            aligned_fixed_errors, aligned_tv_errors, 
            horizon=horizon, 
            alternative='two-sided'
        )
        
        # Store results
        results['horizons'][horizon] = {
            'fixed_lambda': fixed_lambda,
            'fixed_mse': fixed_mse,
            'tv_mse': tv_mse,
            'mse_improvement': fixed_mse - tv_mse,
            'improvement_pct': 100 * (fixed_mse - tv_mse) / fixed_mse,
            'fixed_errors': fixed_errors,
            'tv_errors': tv_errors,
            'tv_lambdas': tv_lambdas,
            'fixed_dates': fixed_dates,
            'tv_dates': tv_dates,
            'dm_test': dm_result
        }
        
        # Print results
        print(f"\nResults for T={horizon}:")
        print(f"  Fixed MSE (λ={fixed_lambda}):  {fixed_mse:.6f}")
        print(f"  Time-Varying MSE:             {tv_mse:.6f}")
        print(f"  Improvement:                  {fixed_mse - tv_mse:.6f}")
        print(f"  Improvement %:                {100*(fixed_mse - tv_mse)/fixed_mse:.2f}%")
        print(f"\n  DM Statistic:                 {dm_result['statistic']:.4f}")
        print(f"  P-value:                      {dm_result['pvalue']:.4f}")
        
        # Lambda statistics
        print(f"\n  Time-varying λ statistics:")
        print(f"    Mean:   {np.mean(tv_lambdas):.4f}")
        print(f"    Std:    {np.std(tv_lambdas):.4f}")
        print(f"    Min:    {np.min(tv_lambdas):.4f}")
        print(f"    Max:    {np.max(tv_lambdas):.4f}")
    
    # Print summary
    print("\n" + "="*80)
    print("SUMMARY: TIME-VARYING VS FIXED STRATEGIES")
    print("="*80)
    print(f"{'Horizon':>8} {'Fixed λ':>10} {'Fixed MSE':>12} {'TV MSE':>12} {'Improvement':>12} {'DM Stat':>10} {'P-value':>10}")
    print("-"*80)
    for horizon in sorted(horizons):
        h_results = results['horizons'][horizon]
        print(f"{horizon:>8} {h_results['fixed_lambda']:>10.2f} "
              f"{h_results['fixed_mse']:>12.6f} {h_results['tv_mse']:>12.6f} "
              f"{h_results['mse_improvement']:>12.6f} "
              f"{h_results['dm_test']['statistic']:>10.4f} "
              f"{h_results['dm_test']['pvalue']:>10.4f}")
    
    print("\n" + "="*80)
    print("CONCLUSIONS")
    print("="*80)
    all_improvements = [results['horizons'][h]['mse_improvement'] > 0 for h in horizons]
    all_significant = [results['horizons'][h]['dm_test']['pvalue'] < 0.05 for h in horizons]
    
    if all(all_improvements):
        print("✓ Time-varying strategy outperforms fixed strategy for ALL horizons")
    else:
        print("✗ Mixed results across horizons")
    
    if all(all_significant):
        print("✓ Improvements are statistically significant (p<0.05) for ALL horizons")
    else:
        sig_count = sum(all_significant)
        print(f"○ Improvements significant for {sig_count}/{len(horizons)} horizons")
    
    # Save results
    Path(results_dir).mkdir(parents=True, exist_ok=True)
    results_file = Path(results_dir) / 'experiment_3_results.pkl'
    with open(results_file, 'wb') as f:
        pickle.dump(results, f)
    print(f"\nResults saved to {results_file}")
    
    return results


if __name__ == "__main__":
    results = run_experiment_3()
