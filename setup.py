from setuptools import setup, find_packages

setup(
    name="ewma_decay",
    version="0.1.0",
    description="Optimal EWMA Decay Parameter Estimation for Multiple Forecast Horizons",
    author="QuantCodeAutomata",
    packages=find_packages(),
    install_requires=[
        "numpy>=1.21.0",
        "pandas>=1.3.0",
        "scipy>=1.7.0",
        "matplotlib>=3.4.0",
        "seaborn>=0.11.0",
        "yfinance>=0.2.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.0.0",
            "pytest-cov>=3.0.0",
        ]
    },
    python_requires=">=3.8",
)
