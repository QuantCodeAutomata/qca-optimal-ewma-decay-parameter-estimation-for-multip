"""
Tests for data acquisition module.
"""

import numpy as np
import pandas as pd
import pytest
from pathlib import Path

from ewma_decay.data_acquisition import (
    compute_log_returns,
    DJIA_CONSTITUENTS
)


def test_djia_constituents_count():
    """Test that we have exactly 22 DJIA constituents."""
    assert len(DJIA_CONSTITUENTS) == 22


def test_djia_constituents_unique():
    """Test that all tickers are unique."""
    assert len(DJIA_CONSTITUENTS) == len(set(DJIA_CONSTITUENTS))


def test_compute_log_returns_shape():
    """Test log returns have correct shape."""
    n_days = 100
    n_assets = 3
    prices = pd.DataFrame(
        np.random.rand(n_days, n_assets) * 100,
        columns=['A', 'B', 'C']
    )
    
    returns = compute_log_returns(prices)
    
    assert returns.shape == (n_days - 1, n_assets)
    assert list(returns.columns) == list(prices.columns)


def test_compute_log_returns_calculation():
    """Test log returns calculation is correct."""
    prices = pd.DataFrame({
        'A': [100, 110, 105],
        'B': [50, 52, 51]
    })
    
    returns = compute_log_returns(prices)
    
    # Check first return for asset A
    expected_a_0 = np.log(110 / 100)
    assert np.isclose(returns.iloc[0, 0], expected_a_0)
    
    # Check second return for asset A
    expected_a_1 = np.log(105 / 110)
    assert np.isclose(returns.iloc[1, 0], expected_a_1)


def test_compute_log_returns_no_nan_in_output():
    """Test that log returns don't have NaN in output (first row removed)."""
    prices = pd.DataFrame(
        np.random.rand(50, 3) * 100,
        columns=['A', 'B', 'C']
    )
    
    returns = compute_log_returns(prices)
    
    assert not returns.isna().any().any()


def test_compute_log_returns_preserves_index_type():
    """Test that log returns preserve datetime index."""
    dates = pd.date_range('2020-01-01', periods=50, freq='D')
    prices = pd.DataFrame(
        np.random.rand(50, 2) * 100,
        index=dates,
        columns=['A', 'B']
    )
    
    returns = compute_log_returns(prices)
    
    assert isinstance(returns.index, pd.DatetimeIndex)
    assert len(returns) == len(prices) - 1


def test_compute_log_returns_with_constant_price():
    """Test log returns with constant price (should be zero)."""
    prices = pd.DataFrame({
        'A': [100, 100, 100, 100]
    })
    
    returns = compute_log_returns(prices)
    
    np.testing.assert_array_almost_equal(returns['A'].values, [0, 0, 0])
