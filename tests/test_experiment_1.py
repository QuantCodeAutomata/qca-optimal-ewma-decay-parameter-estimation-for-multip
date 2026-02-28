"""
Tests for Experiment 1.
"""

import numpy as np
import pandas as pd
import pytest

from ewma_decay.experiment_1 import find_optimal_lambda


def test_find_optimal_lambda():
    """Test finding optimal lambda."""
    lambda_values = np.array([0.9, 0.91, 0.92, 0.93, 0.94, 0.95])
    mse_values = np.array([0.015, 0.014, 0.012, 0.013, 0.014, 0.015])
    
    optimal_lambda, min_mse, optimal_idx = find_optimal_lambda(lambda_values, mse_values)
    
    assert optimal_lambda == 0.92
    assert min_mse == 0.012
    assert optimal_idx == 2


def test_find_optimal_lambda_first_element():
    """Test when first element is optimal."""
    lambda_values = np.array([0.9, 0.91, 0.92])
    mse_values = np.array([0.010, 0.015, 0.020])
    
    optimal_lambda, min_mse, optimal_idx = find_optimal_lambda(lambda_values, mse_values)
    
    assert optimal_lambda == 0.9
    assert min_mse == 0.010
    assert optimal_idx == 0


def test_find_optimal_lambda_last_element():
    """Test when last element is optimal."""
    lambda_values = np.array([0.9, 0.91, 0.92])
    mse_values = np.array([0.020, 0.015, 0.010])
    
    optimal_lambda, min_mse, optimal_idx = find_optimal_lambda(lambda_values, mse_values)
    
    assert optimal_lambda == 0.92
    assert min_mse == 0.010
    assert optimal_idx == 2
