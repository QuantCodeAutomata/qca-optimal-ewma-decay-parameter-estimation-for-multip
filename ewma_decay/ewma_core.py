"""
Core EWMA covariance forecasting functions.
"""

import numpy as np
import pandas as pd
from typing import Optional


def compute_ewma_covariance(
    returns: pd.DataFrame,
    lambda_decay: float,
    initial_cov: Optional[np.ndarray] = None
) -> np.ndarray:
    """
    Compute EWMA covariance matrix using recursive formula.
    
    Uses: Σ̂_{t+1}(λ) = (1-λ)r_t r_t^T + λΣ̂_t(λ)
    
    Parameters
    ----------
    returns : pd.DataFrame
        Returns data with dates as index and assets as columns
    lambda_decay : float
        EWMA decay parameter (0 < λ < 1)
    initial_cov : Optional[np.ndarray]
        Initial covariance matrix. If None, initializes with zeros
        
    Returns
    -------
    np.ndarray
        EWMA covariance matrix forecast for next period
    """
    n_assets = returns.shape[1]
    
    # Initialize covariance matrix
    if initial_cov is None:
        cov = np.zeros((n_assets, n_assets))
    else:
        cov = initial_cov.copy()
    
    # Convert returns to numpy array
    ret_values = returns.values
    
    # Apply EWMA recursion
    for t in range(len(returns)):
        r_t = ret_values[t:t+1, :].T  # Column vector (n_assets, 1)
        outer_product = r_t @ r_t.T   # (n_assets, n_assets)
        cov = (1 - lambda_decay) * outer_product + lambda_decay * cov
    
    # Ensure symmetry (due to floating point arithmetic)
    cov = (cov + cov.T) / 2
    
    return cov


def compute_realized_covariance(
    returns: pd.DataFrame,
    horizon: int
) -> np.ndarray:
    """
    Compute realized covariance over a horizon period.
    
    C_{t_T} = Σ_{k=0}^{T-1} r_{t-k}r_{t-k}^T
    
    Parameters
    ----------
    returns : pd.DataFrame
        Returns data for the horizon period (should have exactly 'horizon' rows)
    horizon : int
        Number of days in the forecast horizon
        
    Returns
    -------
    np.ndarray
        Realized covariance matrix over the horizon
    """
    if len(returns) != horizon:
        raise ValueError(f"Returns must have exactly {horizon} rows, got {len(returns)}")
    
    ret_values = returns.values
    n_assets = ret_values.shape[1]
    
    # Sum of outer products
    realized_cov = np.zeros((n_assets, n_assets))
    for t in range(horizon):
        r_t = ret_values[t:t+1, :].T  # Column vector
        realized_cov += r_t @ r_t.T
    
    # Ensure symmetry
    realized_cov = (realized_cov + realized_cov.T) / 2
    
    return realized_cov


def compute_squared_error(
    forecast_cov: np.ndarray,
    realized_cov: np.ndarray
) -> float:
    """
    Compute squared error between forecast and realized covariance.
    
    SE = Σ_{i,j≤i}(σ̂_{ij} - σ_{ij})²
    
    Uses lower triangle including diagonal (253 unique entries for 22x22 matrix).
    
    Parameters
    ----------
    forecast_cov : np.ndarray
        Forecasted covariance matrix
    realized_cov : np.ndarray
        Realized covariance matrix
        
    Returns
    -------
    float
        Squared error (sum of squared differences in lower triangle)
    """
    # Extract lower triangle including diagonal
    n = forecast_cov.shape[0]
    se = 0.0
    
    for i in range(n):
        for j in range(i + 1):  # j <= i
            diff = forecast_cov[i, j] - realized_cov[i, j]
            se += diff ** 2
    
    return se


def compute_mse(squared_errors: np.ndarray) -> float:
    """
    Compute mean squared error from array of squared errors.
    
    Parameters
    ----------
    squared_errors : np.ndarray
        Array of squared errors
        
    Returns
    -------
    float
        Mean squared error
    """
    return np.mean(squared_errors)


def forecast_horizon_covariance(
    returns_history: pd.DataFrame,
    forecast_origin: pd.Timestamp,
    horizon: int,
    lambda_decay: float
) -> np.ndarray:
    """
    Compute T-day horizon forecast using EWMA.
    
    The forecast at origin s for horizon T is:
    Ĉ_{t_T}(λ) = T × Σ̂_{s+1}(λ)
    
    where Σ̂_{s+1}(λ) is the one-day-ahead EWMA forecast computed
    using all data up to and including date s.
    
    Parameters
    ----------
    returns_history : pd.DataFrame
        Historical returns up to and including forecast_origin
    forecast_origin : pd.Timestamp
        Date at which forecast is made (s in notation)
    horizon : int
        Forecast horizon T in days
    lambda_decay : float
        EWMA decay parameter
        
    Returns
    -------
    np.ndarray
        T-day horizon covariance forecast
    """
    # Get returns up to and including forecast origin
    returns_up_to_origin = returns_history[returns_history.index <= forecast_origin]
    
    if len(returns_up_to_origin) == 0:
        raise ValueError(f"No returns data available up to {forecast_origin}")
    
    # Compute one-day-ahead EWMA forecast
    one_day_cov = compute_ewma_covariance(returns_up_to_origin, lambda_decay)
    
    # Scale to horizon
    horizon_cov = horizon * one_day_cov
    
    return horizon_cov


def compute_evaluation_metrics(
    returns: pd.DataFrame,
    eval_start_date: pd.Timestamp,
    eval_end_date: pd.Timestamp,
    horizon: int,
    lambda_decay: float
) -> tuple[np.ndarray, list[pd.Timestamp]]:
    """
    Compute squared errors for all evaluation dates.
    
    Parameters
    ----------
    returns : pd.DataFrame
        Full returns history
    eval_start_date : pd.Timestamp
        Start date of evaluation period
    eval_end_date : pd.Timestamp
        End date of evaluation period
    horizon : int
        Forecast horizon in days
    lambda_decay : float
        EWMA decay parameter
        
    Returns
    -------
    tuple[np.ndarray, list[pd.Timestamp]]
        (squared_errors, eval_dates)
        - squared_errors: Array of squared errors for each evaluation date
        - eval_dates: List of evaluation end dates
    """
    # Get all possible evaluation end dates
    eval_dates = returns[
        (returns.index >= eval_start_date) & 
        (returns.index <= eval_end_date)
    ].index.tolist()
    
    squared_errors = []
    valid_dates = []
    
    for eval_date in eval_dates:
        # Forecast origin is T days before eval_date
        forecast_origin_idx = returns.index.get_loc(eval_date) - horizon
        
        if forecast_origin_idx < 0:
            continue  # Not enough history
        
        forecast_origin = returns.index[forecast_origin_idx]
        
        # Get returns history up to forecast origin
        returns_history = returns[returns.index <= forecast_origin]
        
        # Skip if not enough history for EWMA
        if len(returns_history) < 10:
            continue
        
        # Compute forecast
        try:
            forecast_cov = forecast_horizon_covariance(
                returns_history, forecast_origin, horizon, lambda_decay
            )
            
            # Get realized returns for horizon period
            start_idx = forecast_origin_idx + 1
            end_idx = forecast_origin_idx + horizon + 1
            realized_returns = returns.iloc[start_idx:end_idx]
            
            if len(realized_returns) != horizon:
                continue  # Not enough data for realized covariance
            
            # Compute realized covariance
            realized_cov = compute_realized_covariance(realized_returns, horizon)
            
            # Compute squared error
            se = compute_squared_error(forecast_cov, realized_cov)
            
            squared_errors.append(se)
            valid_dates.append(eval_date)
            
        except Exception as e:
            print(f"Error at {eval_date}: {e}")
            continue
    
    return np.array(squared_errors), valid_dates


if __name__ == "__main__":
    # Test with synthetic data
    np.random.seed(42)
    n_days = 1000
    n_assets = 3
    
    # Generate synthetic returns
    returns_data = np.random.randn(n_days, n_assets) * 0.01
    dates = pd.date_range('2000-01-01', periods=n_days, freq='D')
    returns = pd.DataFrame(returns_data, index=dates, columns=['A', 'B', 'C'])
    
    # Test EWMA covariance
    cov = compute_ewma_covariance(returns, lambda_decay=0.94)
    print("EWMA Covariance shape:", cov.shape)
    print("EWMA Covariance:\n", cov)
    
    # Test realized covariance
    realized = compute_realized_covariance(returns.head(5), horizon=5)
    print("\nRealized Covariance (5-day):\n", realized)
    
    # Test squared error
    se = compute_squared_error(cov, realized)
    print(f"\nSquared Error: {se:.6f}")
