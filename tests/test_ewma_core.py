"""
Tests for EWMA core functions.
"""

import numpy as np
import pandas as pd
import pytest

from ewma_decay.ewma_core import (
    compute_ewma_covariance,
    compute_realized_covariance,
    compute_squared_error,
    compute_mse,
    forecast_horizon_covariance
)


@pytest.fixture
def synthetic_returns():
    """Create synthetic returns data for testing."""
    np.random.seed(42)
    n_days = 100
    n_assets = 3
    returns_data = np.random.randn(n_days, n_assets) * 0.01
    dates = pd.date_range('2020-01-01', periods=n_days, freq='D')
    return pd.DataFrame(returns_data, index=dates, columns=['A', 'B', 'C'])


def test_compute_ewma_covariance_shape(synthetic_returns):
    """Test that EWMA covariance has correct shape."""
    cov = compute_ewma_covariance(synthetic_returns, lambda_decay=0.94)
    n_assets = synthetic_returns.shape[1]
    assert cov.shape == (n_assets, n_assets)


def test_compute_ewma_covariance_symmetry(synthetic_returns):
    """Test that EWMA covariance is symmetric."""
    cov = compute_ewma_covariance(synthetic_returns, lambda_decay=0.94)
    np.testing.assert_array_almost_equal(cov, cov.T)


def test_compute_ewma_covariance_positive_definite(synthetic_returns):
    """Test that EWMA covariance is positive semi-definite."""
    cov = compute_ewma_covariance(synthetic_returns, lambda_decay=0.94)
    eigenvalues = np.linalg.eigvals(cov)
    assert np.all(eigenvalues >= -1e-10)  # Allow small numerical errors


def test_compute_ewma_covariance_lambda_effect(synthetic_returns):
    """Test that higher lambda gives more weight to history."""
    cov_low = compute_ewma_covariance(synthetic_returns, lambda_decay=0.5)
    cov_high = compute_ewma_covariance(synthetic_returns, lambda_decay=0.99)
    # Both should be valid covariance matrices but different
    assert not np.allclose(cov_low, cov_high)


def test_compute_realized_covariance_shape(synthetic_returns):
    """Test realized covariance shape."""
    horizon = 5
    realized = compute_realized_covariance(synthetic_returns.head(horizon), horizon)
    n_assets = synthetic_returns.shape[1]
    assert realized.shape == (n_assets, n_assets)


def test_compute_realized_covariance_symmetry(synthetic_returns):
    """Test realized covariance symmetry."""
    horizon = 5
    realized = compute_realized_covariance(synthetic_returns.head(horizon), horizon)
    np.testing.assert_array_almost_equal(realized, realized.T)


def test_compute_realized_covariance_wrong_length(synthetic_returns):
    """Test that realized covariance raises error with wrong horizon."""
    horizon = 5
    with pytest.raises(ValueError):
        compute_realized_covariance(synthetic_returns.head(10), horizon)


def test_compute_squared_error_positive(synthetic_returns):
    """Test that squared error is non-negative."""
    cov1 = compute_ewma_covariance(synthetic_returns, lambda_decay=0.94)
    cov2 = compute_ewma_covariance(synthetic_returns, lambda_decay=0.95)
    se = compute_squared_error(cov1, cov2)
    assert se >= 0


def test_compute_squared_error_zero_for_identical():
    """Test that SE is zero for identical matrices."""
    cov = np.array([[1.0, 0.5], [0.5, 1.0]])
    se = compute_squared_error(cov, cov)
    assert se == 0.0


def test_compute_mse():
    """Test MSE computation."""
    errors = np.array([1.0, 2.0, 3.0, 4.0])
    mse = compute_mse(errors)
    assert mse == 2.5


def test_forecast_horizon_covariance_shape(synthetic_returns):
    """Test horizon forecast shape."""
    forecast_origin = synthetic_returns.index[50]
    horizon = 5
    forecast_cov = forecast_horizon_covariance(
        synthetic_returns, forecast_origin, horizon, lambda_decay=0.94
    )
    n_assets = synthetic_returns.shape[1]
    assert forecast_cov.shape == (n_assets, n_assets)


def test_forecast_horizon_covariance_scaling(synthetic_returns):
    """Test that horizon forecast scales with horizon."""
    forecast_origin = synthetic_returns.index[50]
    returns_history = synthetic_returns[synthetic_returns.index <= forecast_origin]
    
    # One-day forecast
    one_day = compute_ewma_covariance(returns_history, lambda_decay=0.94)
    
    # Five-day forecast
    five_day = forecast_horizon_covariance(
        synthetic_returns, forecast_origin, 5, lambda_decay=0.94
    )
    
    # Five-day should be 5x one-day
    expected = 5 * one_day
    np.testing.assert_array_almost_equal(five_day, expected)


def test_ewma_with_initial_cov(synthetic_returns):
    """Test EWMA with custom initial covariance."""
    n_assets = synthetic_returns.shape[1]
    initial_cov = np.eye(n_assets) * 0.01
    
    cov = compute_ewma_covariance(
        synthetic_returns, lambda_decay=0.94, initial_cov=initial_cov
    )
    
    assert cov.shape == (n_assets, n_assets)
    assert not np.allclose(cov, np.zeros((n_assets, n_assets)))
