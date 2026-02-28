"""
Diebold-Mariano test for comparing forecast accuracy.
"""

import numpy as np
from scipy import stats
from typing import Optional


def compute_hac_variance(
    loss_diff: np.ndarray,
    max_lag: Optional[int] = None
) -> float:
    """
    Compute HAC (Heteroskedasticity and Autocorrelation Consistent) variance estimator.
    
    Uses Bartlett kernel with lag truncation.
    D = γ_0 + 2Σ_{k=1}^{max_lag} γ_k
    
    Parameters
    ----------
    loss_diff : np.ndarray
        Time series of loss differentials
    max_lag : Optional[int]
        Maximum lag for autocovariance. If None, uses len(loss_diff)//4
        
    Returns
    -------
    float
        HAC variance estimate
    """
    n = len(loss_diff)
    
    if max_lag is None:
        max_lag = n // 4
    
    # Demean
    d_mean = np.mean(loss_diff)
    d_centered = loss_diff - d_mean
    
    # Compute variance (lag 0)
    gamma_0 = np.sum(d_centered ** 2) / n
    
    # Compute autocovariances and sum with Bartlett weights
    variance = gamma_0
    
    for k in range(1, max_lag + 1):
        # Autocovariance at lag k
        gamma_k = np.sum(d_centered[k:] * d_centered[:-k]) / n
        
        # Bartlett weight: (1 - k/(max_lag+1))
        weight = 1 - k / (max_lag + 1)
        
        variance += 2 * weight * gamma_k
    
    return variance


def diebold_mariano_test(
    errors_1: np.ndarray,
    errors_2: np.ndarray,
    max_lag: Optional[int] = None,
    alternative: str = 'two-sided'
) -> dict:
    """
    Perform Diebold-Mariano test for equal forecast accuracy.
    
    H_0: E[d_t] = 0 (equal forecast accuracy)
    H_1: E[d_t] ≠ 0 (different forecast accuracy) for two-sided
    
    where d_t = error_1(t) - error_2(t)
    
    Parameters
    ----------
    errors_1 : np.ndarray
        Squared errors from first forecast method
    errors_2 : np.ndarray
        Squared errors from second forecast method
    max_lag : Optional[int]
        Maximum lag for HAC variance. If None, auto-selected
    alternative : str
        'two-sided', 'less', or 'greater'
        
    Returns
    -------
    dict
        Dictionary with keys:
        - 'statistic': DM test statistic
        - 'pvalue': p-value
        - 'mean_diff': Mean loss differential
        - 'variance': HAC variance estimate
        - 'n_obs': Number of observations
    """
    if len(errors_1) != len(errors_2):
        raise ValueError("Error arrays must have same length")
    
    # Compute loss differential
    loss_diff = errors_1 - errors_2
    n = len(loss_diff)
    
    # Mean differential
    mean_diff = np.mean(loss_diff)
    
    # HAC variance
    hac_var = compute_hac_variance(loss_diff, max_lag=max_lag)
    
    # DM statistic
    if hac_var == 0.0:
        # When variance is zero, errors are identical
        dm_stat = 0.0
    else:
        dm_stat = mean_diff / np.sqrt(hac_var / n)
    
    # Compute p-value
    if alternative == 'two-sided':
        pvalue = 2 * (1 - stats.norm.cdf(np.abs(dm_stat)))
    elif alternative == 'less':
        pvalue = stats.norm.cdf(dm_stat)
    elif alternative == 'greater':
        pvalue = 1 - stats.norm.cdf(dm_stat)
    else:
        raise ValueError(f"Unknown alternative: {alternative}")
    
    return {
        'statistic': dm_stat,
        'pvalue': pvalue,
        'mean_diff': mean_diff,
        'variance': hac_var,
        'n_obs': n,
        'max_lag': max_lag if max_lag is not None else n // 4
    }


def diebold_mariano_test_horizon(
    errors_1: np.ndarray,
    errors_2: np.ndarray,
    horizon: int,
    alternative: str = 'two-sided'
) -> dict:
    """
    Perform Diebold-Mariano test with horizon-specific lag selection.
    
    Sets max_lag = horizon - 1 to account for overlapping forecasts.
    
    Parameters
    ----------
    errors_1 : np.ndarray
        Squared errors from first forecast method
    errors_2 : np.ndarray
        Squared errors from second forecast method
    horizon : int
        Forecast horizon (used for lag selection)
    alternative : str
        'two-sided', 'less', or 'greater'
        
    Returns
    -------
    dict
        Dictionary with DM test results
    """
    # Use horizon-1 as max_lag for overlapping forecasts
    max_lag = horizon - 1
    
    return diebold_mariano_test(
        errors_1, errors_2, 
        max_lag=max_lag, 
        alternative=alternative
    )


if __name__ == "__main__":
    # Test with synthetic data
    np.random.seed(42)
    n = 1000
    
    # Generate two error series with similar accuracy
    errors_1 = np.random.gamma(2, 0.01, n)
    errors_2 = errors_1 + np.random.randn(n) * 0.001
    
    # Perform DM test
    result = diebold_mariano_test(errors_1, errors_2)
    
    print("Diebold-Mariano Test Results:")
    print(f"  Test Statistic: {result['statistic']:.4f}")
    print(f"  P-value: {result['pvalue']:.4f}")
    print(f"  Mean Difference: {result['mean_diff']:.6f}")
    print(f"  HAC Variance: {result['variance']:.8f}")
    print(f"  Observations: {result['n_obs']}")
    
    # Test with horizon-specific
    result_h = diebold_mariano_test_horizon(errors_1, errors_2, horizon=21)
    print(f"\nWith horizon=21 (max_lag=20):")
    print(f"  Test Statistic: {result_h['statistic']:.4f}")
    print(f"  P-value: {result_h['pvalue']:.4f}")
