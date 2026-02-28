"""
Demo script to verify functionality with synthetic data.
This is much faster than running full experiments with real data.
"""

import numpy as np
import pandas as pd
from pathlib import Path

from ewma_decay.ewma_core import (
    compute_ewma_covariance,
    compute_realized_covariance,
    compute_squared_error,
    compute_evaluation_metrics,
    compute_mse
)
from ewma_decay.diebold_mariano import diebold_mariano_test_horizon


def create_synthetic_data(n_days=1000, n_assets=22):
    """Create synthetic returns data."""
    np.random.seed(42)
    
    # Create correlation structure
    base_corr = 0.3
    corr_matrix = np.eye(n_assets) * (1 - base_corr) + base_corr
    
    # Generate returns with correlation
    returns_data = np.random.multivariate_normal(
        mean=np.zeros(n_assets),
        cov=corr_matrix * 0.0001,
        size=n_days
    )
    
    dates = pd.date_range('2015-01-01', periods=n_days, freq='D')
    tickers = [f'STOCK{i:02d}' for i in range(n_assets)]
    
    returns = pd.DataFrame(returns_data, index=dates, columns=tickers)
    return returns


def demo_experiment_1():
    """Demo of Experiment 1 with reduced grid."""
    print("="*80)
    print("DEMO EXPERIMENT 1: Optimal Decay Parameter (Small Scale)")
    print("="*80)
    
    # Create synthetic data
    returns = create_synthetic_data(n_days=500, n_assets=22)
    
    # Small lambda grid for demo
    lambda_values = np.arange(0.85, 0.99, 0.02)
    horizons = [5, 21]
    
    eval_start = returns.index[250]
    eval_end = returns.index[-1]
    
    print(f"\nTesting {len(lambda_values)} λ values: {lambda_values}")
    print(f"Horizons: {horizons}")
    print(f"Evaluation period: {eval_start} to {eval_end}")
    
    results = {}
    
    for horizon in horizons:
        print(f"\n--- Horizon T={horizon} ---")
        mse_values = []
        
        for lambda_val in lambda_values:
            squared_errors, _ = compute_evaluation_metrics(
                returns, eval_start, eval_end, horizon, lambda_val
            )
            mse = compute_mse(squared_errors)
            mse_values.append(mse)
            print(f"  λ={lambda_val:.2f}: MSE={mse:.6f}")
        
        mse_values = np.array(mse_values)
        optimal_idx = np.argmin(mse_values)
        optimal_lambda = lambda_values[optimal_idx]
        
        results[horizon] = {
            'optimal_lambda': optimal_lambda,
            'min_mse': mse_values[optimal_idx]
        }
        
        print(f"  → Optimal λ*={optimal_lambda:.2f}, MSE={mse_values[optimal_idx]:.6f}")
    
    print("\n✓ Demo Experiment 1 completed successfully")
    return results


def demo_experiment_2():
    """Demo of Experiment 2 with two lambda values."""
    print("\n" + "="*80)
    print("DEMO EXPERIMENT 2: DM Test Comparison (Small Scale)")
    print("="*80)
    
    returns = create_synthetic_data(n_days=500, n_assets=22)
    
    horizon = 21
    lambda_1 = 0.94
    lambda_2 = 0.96
    
    eval_start = returns.index[250]
    eval_end = returns.index[-1]
    
    print(f"\nComparing λ={lambda_1} vs λ={lambda_2} for horizon T={horizon}")
    
    # Compute errors for both lambda values
    errors_1, _ = compute_evaluation_metrics(
        returns, eval_start, eval_end, horizon, lambda_1
    )
    errors_2, _ = compute_evaluation_metrics(
        returns, eval_start, eval_end, horizon, lambda_2
    )
    
    mse_1 = compute_mse(errors_1)
    mse_2 = compute_mse(errors_2)
    
    print(f"MSE(λ={lambda_1}): {mse_1:.6f}")
    print(f"MSE(λ={lambda_2}): {mse_2:.6f}")
    
    # Diebold-Mariano test
    dm_result = diebold_mariano_test_horizon(errors_1, errors_2, horizon=horizon)
    
    print(f"\nDiebold-Mariano Test:")
    print(f"  Statistic: {dm_result['statistic']:.4f}")
    print(f"  P-value: {dm_result['pvalue']:.4f}")
    
    if dm_result['pvalue'] > 0.05:
        print(f"  → Cannot reject H₀: No significant difference (p={dm_result['pvalue']:.4f})")
    else:
        print(f"  → Reject H₀: Significant difference detected (p={dm_result['pvalue']:.4f})")
    
    print("\n✓ Demo Experiment 2 completed successfully")


def demo_core_functions():
    """Demo core EWMA functions."""
    print("="*80)
    print("DEMO: Core EWMA Functions")
    print("="*80)
    
    returns = create_synthetic_data(n_days=100, n_assets=5)
    
    print(f"\nSynthetic data shape: {returns.shape}")
    print(f"Assets: {list(returns.columns)}")
    
    # Test EWMA covariance
    print("\n--- EWMA Covariance ---")
    cov = compute_ewma_covariance(returns, lambda_decay=0.94)
    print(f"Covariance matrix shape: {cov.shape}")
    print(f"Sample values (first 3x3):\n{cov[:3, :3]}")
    
    # Test realized covariance
    print("\n--- Realized Covariance (5-day) ---")
    realized = compute_realized_covariance(returns.head(5), horizon=5)
    print(f"Realized covariance shape: {realized.shape}")
    
    # Test squared error
    print("\n--- Squared Error ---")
    se = compute_squared_error(cov, realized)
    print(f"Squared error: {se:.6f}")
    
    print("\n✓ Core functions demo completed successfully")


if __name__ == "__main__":
    print("\nRunning EWMA Decay Parameter Estimation Demo\n")
    
    # Demo core functions
    demo_core_functions()
    
    # Demo experiments with small-scale data
    demo_experiment_1()
    demo_experiment_2()
    
    print("\n" + "="*80)
    print("ALL DEMOS COMPLETED SUCCESSFULLY")
    print("="*80)
    print("\nNote: These are small-scale demos with synthetic data.")
    print("To run full experiments with real DJIA data, use:")
    print("  python -m ewma_decay.main --all")
    print("\n")
