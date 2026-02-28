"""
Tests for Diebold-Mariano test implementation.
"""

import numpy as np
import pytest

from ewma_decay.diebold_mariano import (
    compute_hac_variance,
    diebold_mariano_test,
    diebold_mariano_test_horizon
)


def test_compute_hac_variance_positive():
    """Test that HAC variance is positive."""
    np.random.seed(42)
    loss_diff = np.random.randn(100)
    hac_var = compute_hac_variance(loss_diff)
    assert hac_var > 0


def test_compute_hac_variance_constant_series():
    """Test HAC variance for constant series."""
    loss_diff = np.zeros(100)
    hac_var = compute_hac_variance(loss_diff)
    assert hac_var == 0.0


def test_diebold_mariano_test_equal_errors():
    """Test DM test with equal errors."""
    np.random.seed(42)
    errors = np.random.gamma(2, 0.01, 100)
    
    result = diebold_mariano_test(errors, errors)
    
    assert result['statistic'] == 0.0
    assert result['pvalue'] == 1.0
    assert result['mean_diff'] == 0.0


def test_diebold_mariano_test_different_errors():
    """Test DM test with clearly different errors."""
    np.random.seed(42)
    errors_1 = np.random.gamma(2, 0.01, 1000)
    errors_2 = errors_1 + 0.1  # Constant shift
    
    result = diebold_mariano_test(errors_1, errors_2, alternative='two-sided')
    
    # Should detect significant difference
    assert result['pvalue'] < 0.05
    assert result['mean_diff'] != 0


def test_diebold_mariano_test_alternative_hypotheses():
    """Test different alternative hypotheses."""
    np.random.seed(42)
    errors_1 = np.random.gamma(2, 0.01, 100)
    errors_2 = errors_1 + 0.001
    
    result_two = diebold_mariano_test(errors_1, errors_2, alternative='two-sided')
    result_less = diebold_mariano_test(errors_1, errors_2, alternative='less')
    result_greater = diebold_mariano_test(errors_1, errors_2, alternative='greater')
    
    assert 'statistic' in result_two
    assert 'statistic' in result_less
    assert 'statistic' in result_greater


def test_diebold_mariano_test_unequal_length():
    """Test that DM test raises error with unequal length arrays."""
    errors_1 = np.random.randn(100)
    errors_2 = np.random.randn(50)
    
    with pytest.raises(ValueError):
        diebold_mariano_test(errors_1, errors_2)


def test_diebold_mariano_test_horizon_uses_correct_lag():
    """Test that horizon-specific DM test uses correct lag."""
    np.random.seed(42)
    errors_1 = np.random.gamma(2, 0.01, 100)
    errors_2 = errors_1 + np.random.randn(100) * 0.001
    horizon = 21
    
    result = diebold_mariano_test_horizon(errors_1, errors_2, horizon=horizon)
    
    assert result['max_lag'] == horizon - 1
    assert 'statistic' in result
    assert 'pvalue' in result


def test_hac_variance_with_autocorrelation():
    """Test HAC variance with autocorrelated series."""
    np.random.seed(42)
    n = 500
    # Create autocorrelated series
    innovations = np.random.randn(n)
    loss_diff = np.zeros(n)
    loss_diff[0] = innovations[0]
    for t in range(1, n):
        loss_diff[t] = 0.5 * loss_diff[t-1] + innovations[t]
    
    hac_var = compute_hac_variance(loss_diff, max_lag=20)
    simple_var = np.var(loss_diff)
    
    # HAC variance should be different from simple variance for autocorrelated data
    # (though not necessarily larger due to Bartlett weighting)
    assert hac_var > 0
    assert not np.isclose(hac_var, simple_var)


def test_dm_test_returns_all_expected_fields():
    """Test that DM test returns all expected fields."""
    np.random.seed(42)
    errors_1 = np.random.gamma(2, 0.01, 100)
    errors_2 = np.random.gamma(2, 0.01, 100)
    
    result = diebold_mariano_test(errors_1, errors_2)
    
    expected_fields = ['statistic', 'pvalue', 'mean_diff', 'variance', 'n_obs', 'max_lag']
    for field in expected_fields:
        assert field in result
