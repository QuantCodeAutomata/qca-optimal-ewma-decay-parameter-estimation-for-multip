"""
EWMA Decay Parameter Estimation Package

This package implements optimal EWMA decay parameter estimation for 
multiple forecast horizons in multivariate covariance forecasting.
"""

__version__ = "0.1.0"
__author__ = "QuantCodeAutomata"

from .ewma_core import (
    compute_ewma_covariance,
    compute_realized_covariance,
    compute_squared_error,
    compute_mse,
)

__all__ = [
    "compute_ewma_covariance",
    "compute_realized_covariance",
    "compute_squared_error",
    "compute_mse",
]
