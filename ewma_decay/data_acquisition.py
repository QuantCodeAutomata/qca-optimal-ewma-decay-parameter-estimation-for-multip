"""
Data acquisition module for downloading DJIA constituent stock prices.
"""

import pandas as pd
import numpy as np
import yfinance as yf
from typing import List, Optional
from pathlib import Path


# 22 DJIA constituents as specified in the requirements
DJIA_CONSTITUENTS = [
    'AA', 'AXP', 'BA', 'CAT', 'DD', 'DIS', 'HD', 'IBM', 'INTC', 'JNJ', 
    'JPM', 'KO', 'MCD', 'MMM', 'MRK', 'MSFT', 'PFE', 'PG', 'RTX', 'VZ', 
    'WMT', 'XOM'
]


def download_djia_data(
    start_date: str = '1994-01-03',
    end_date: str = '2020-12-31',
    tickers: Optional[List[str]] = None,
    save_path: Optional[str] = None
) -> pd.DataFrame:
    """
    Download adjusted closing prices for DJIA constituents.
    
    Parameters
    ----------
    start_date : str
        Start date in 'YYYY-MM-DD' format
    end_date : str
        End date in 'YYYY-MM-DD' format
    tickers : Optional[List[str]]
        List of ticker symbols. If None, uses default DJIA_CONSTITUENTS
    save_path : Optional[str]
        Path to save the CSV file. If None, does not save
        
    Returns
    -------
    pd.DataFrame
        DataFrame with dates as index and ticker symbols as columns
    """
    if tickers is None:
        tickers = DJIA_CONSTITUENTS
    
    print(f"Downloading data for {len(tickers)} tickers from {start_date} to {end_date}...")
    
    # Download data
    data = yf.download(
        tickers,
        start=start_date,
        end=end_date,
        progress=False,
        auto_adjust=True  # Use adjusted close prices
    )
    
    # Extract closing prices
    if isinstance(data.columns, pd.MultiIndex):
        prices = data['Close']
    else:
        # Single ticker case
        prices = data[['Close']].copy()
        prices.columns = tickers
    
    # Ensure we have all tickers
    missing_tickers = set(tickers) - set(prices.columns)
    if missing_tickers:
        print(f"Warning: Missing data for tickers: {missing_tickers}")
    
    # Sort columns alphabetically for consistency
    prices = prices[sorted(prices.columns)]
    
    # Remove any rows with NaN values to ensure complete rectangular panel
    initial_rows = len(prices)
    prices = prices.dropna()
    final_rows = len(prices)
    
    if initial_rows != final_rows:
        print(f"Removed {initial_rows - final_rows} rows with missing data")
    
    print(f"Downloaded {len(prices)} days of data for {len(prices.columns)} tickers")
    
    # Save if path provided
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        prices.to_csv(save_path)
        print(f"Saved data to {save_path}")
    
    return prices


def compute_log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """
    Compute log returns from price data.
    
    Parameters
    ----------
    prices : pd.DataFrame
        DataFrame of prices with dates as index and tickers as columns
        
    Returns
    -------
    pd.DataFrame
        Log returns: r_{i,t} = ln(P_{i,t}/P_{i,t-1})
    """
    returns = np.log(prices / prices.shift(1))
    return returns.dropna()


def load_and_prepare_data(
    price_file: Optional[str] = None,
    start_date: str = '1994-01-03',
    end_date: str = '2020-12-31',
    eval_start_date: str = '2000-01-03'
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load or download price data and prepare returns for analysis.
    
    Parameters
    ----------
    price_file : Optional[str]
        Path to existing price CSV file. If None, downloads data
    start_date : str
        Start date for full history
    end_date : str
        End date for full history
    eval_start_date : str
        Start date for evaluation period
        
    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]
        (prices, all_returns, eval_returns)
        - prices: Full price history
        - all_returns: All log returns
        - eval_returns: Returns for evaluation period only
    """
    # Load or download prices
    if price_file and Path(price_file).exists():
        print(f"Loading prices from {price_file}...")
        prices = pd.read_csv(price_file, index_col=0, parse_dates=True)
    else:
        prices = download_djia_data(start_date, end_date, save_path=price_file)
    
    # Compute returns
    all_returns = compute_log_returns(prices)
    
    # Split into evaluation period
    eval_returns = all_returns[all_returns.index >= eval_start_date]
    
    print(f"\nData summary:")
    print(f"  Price period: {prices.index[0]} to {prices.index[-1]}")
    print(f"  Total returns: {len(all_returns)} days")
    print(f"  Evaluation returns: {len(eval_returns)} days")
    print(f"  Number of assets: {len(prices.columns)}")
    
    return prices, all_returns, eval_returns


if __name__ == "__main__":
    # Test data download
    prices, returns, eval_returns = load_and_prepare_data(
        price_file='data/djia_prices.csv'
    )
    print(f"\nFirst few rows of returns:")
    print(returns.head())
