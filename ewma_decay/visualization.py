"""
Visualization functions for experiment results.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, List
import pickle


def plot_mse_curves(
    results: Dict,
    save_path: str = 'results/experiment_1_mse_curves.png'
) -> None:
    """
    Plot MSE curves for all horizons from Experiment 1.
    
    Parameters
    ----------
    results : Dict
        Results dictionary from Experiment 1
    save_path : str
        Path to save the figure
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    lambda_values = results['lambda_values']
    colors = ['blue', 'green', 'red']
    
    for i, (horizon, color) in enumerate(zip(sorted(results['horizons'].keys()), colors)):
        h_results = results['horizons'][horizon]
        mse_values = h_results['mse_values']
        optimal_lambda = h_results['optimal_lambda']
        min_mse = h_results['min_mse']
        
        # Plot MSE curve
        ax.plot(lambda_values, mse_values, color=color, linewidth=2, 
                label=f'T={horizon} days')
        
        # Mark optimal point
        ax.plot(optimal_lambda, min_mse, 'o', color=color, markersize=10,
                markeredgecolor='black', markeredgewidth=1.5)
        ax.text(optimal_lambda, min_mse, f'  λ*={optimal_lambda:.2f}',
                verticalalignment='bottom', fontsize=9)
    
    ax.set_xlabel('Decay Parameter λ', fontsize=12)
    ax.set_ylabel('Mean Squared Error (MSE)', fontsize=12)
    ax.set_title('MSE vs EWMA Decay Parameter for Multiple Horizons', fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved MSE curves to {save_path}")
    plt.close()


def plot_time_varying_lambdas(
    results: Dict,
    save_path: str = 'results/experiment_3_tv_lambdas.png'
) -> None:
    """
    Plot time-varying lambda values from Experiment 3.
    
    Parameters
    ----------
    results : Dict
        Results dictionary from Experiment 3
    save_path : str
        Path to save the figure
    """
    n_horizons = len(results['horizons'])
    fig, axes = plt.subplots(n_horizons, 1, figsize=(12, 4*n_horizons))
    
    if n_horizons == 1:
        axes = [axes]
    
    for idx, horizon in enumerate(sorted(results['horizons'].keys())):
        h_results = results['horizons'][horizon]
        tv_dates = h_results['tv_dates']
        tv_lambdas = h_results['tv_lambdas']
        fixed_lambda = h_results['fixed_lambda']
        
        ax = axes[idx]
        
        # Plot time-varying lambdas
        ax.plot(tv_dates, tv_lambdas, linewidth=1, alpha=0.7, label='Time-varying λ')
        
        # Plot fixed lambda as horizontal line
        ax.axhline(fixed_lambda, color='red', linestyle='--', linewidth=2,
                   label=f'Fixed optimal λ*={fixed_lambda:.2f}')
        
        # Add mean line
        mean_lambda = np.mean(tv_lambdas)
        ax.axhline(mean_lambda, color='green', linestyle=':', linewidth=1.5,
                   label=f'Mean λ={mean_lambda:.2f}')
        
        ax.set_ylabel('λ', fontsize=11)
        ax.set_title(f'Time-Varying λ for Horizon T={horizon} days', fontsize=12)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
    
    axes[-1].set_xlabel('Date', fontsize=11)
    
    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved time-varying lambda plot to {save_path}")
    plt.close()


def plot_comparison_bars(
    results: Dict,
    save_path: str = 'results/experiment_3_comparison.png'
) -> None:
    """
    Plot bar chart comparing fixed vs time-varying MSE.
    
    Parameters
    ----------
    results : Dict
        Results dictionary from Experiment 3
    save_path : str
        Path to save the figure
    """
    horizons = sorted(results['horizons'].keys())
    fixed_mse = [results['horizons'][h]['fixed_mse'] for h in horizons]
    tv_mse = [results['horizons'][h]['tv_mse'] for h in horizons]
    
    x = np.arange(len(horizons))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    bars1 = ax.bar(x - width/2, fixed_mse, width, label='Fixed Optimal λ*',
                   color='steelblue', edgecolor='black')
    bars2 = ax.bar(x + width/2, tv_mse, width, label='Time-Varying λ',
                   color='lightcoral', edgecolor='black')
    
    ax.set_xlabel('Forecast Horizon (days)', fontsize=12)
    ax.set_ylabel('Mean Squared Error (MSE)', fontsize=12)
    ax.set_title('Fixed vs Time-Varying EWMA Decay Parameters', fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels([f'T={h}' for h in horizons])
    ax.legend(fontsize=10)
    ax.grid(True, axis='y', alpha=0.3)
    
    # Add value labels on bars
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.5f}', ha='center', va='bottom', fontsize=8)
    
    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved comparison bars to {save_path}")
    plt.close()


def create_summary_table(
    results_exp1: Dict,
    results_exp2: Dict,
    results_exp3: Dict,
    save_path: str = 'results/summary_table.txt'
) -> None:
    """
    Create a text summary table of all experiments.
    
    Parameters
    ----------
    results_exp1 : Dict
        Results from Experiment 1
    results_exp2 : Dict
        Results from Experiment 2
    results_exp3 : Dict
        Results from Experiment 3
    save_path : str
        Path to save the summary
    """
    with open(save_path, 'w') as f:
        f.write("="*80 + "\n")
        f.write("SUMMARY OF ALL EXPERIMENTS\n")
        f.write("="*80 + "\n\n")
        
        # Experiment 1
        f.write("EXPERIMENT 1: Optimal EWMA Decay Parameters\n")
        f.write("-"*80 + "\n")
        f.write(f"{'Horizon':>10} {'Optimal λ*':>15} {'Min MSE':>15}\n")
        f.write("-"*80 + "\n")
        for horizon in sorted(results_exp1['horizons'].keys()):
            h_res = results_exp1['horizons'][horizon]
            f.write(f"{horizon:>10} {h_res['optimal_lambda']:>15.2f} "
                   f"{h_res['min_mse']:>15.6f}\n")
        f.write("\n")
        
        # Experiment 2
        f.write("EXPERIMENT 2: RiskMetrics Validation (T=21)\n")
        f.write("-"*80 + "\n")
        f.write(f"RiskMetrics (λ=0.97):  MSE = {results_exp2['mse_riskmetrics']:.6f}\n")
        f.write(f"Optimal (λ=0.98):      MSE = {results_exp2['mse_optimal']:.6f}\n")
        f.write(f"DM Test Statistic:     {results_exp2['dm_test']['statistic']:.4f}\n")
        f.write(f"P-value:               {results_exp2['dm_test']['pvalue']:.4f}\n")
        f.write("\n")
        
        # Experiment 3
        f.write("EXPERIMENT 3: Time-Varying vs Fixed\n")
        f.write("-"*80 + "\n")
        f.write(f"{'Horizon':>8} {'Fixed MSE':>12} {'TV MSE':>12} {'Improvement':>12} "
               f"{'DM Stat':>10} {'P-value':>10}\n")
        f.write("-"*80 + "\n")
        for horizon in sorted(results_exp3['horizons'].keys()):
            h_res = results_exp3['horizons'][horizon]
            f.write(f"{horizon:>8} {h_res['fixed_mse']:>12.6f} "
                   f"{h_res['tv_mse']:>12.6f} {h_res['mse_improvement']:>12.6f} "
                   f"{h_res['dm_test']['statistic']:>10.4f} "
                   f"{h_res['dm_test']['pvalue']:>10.4f}\n")
        
        f.write("\n" + "="*80 + "\n")
    
    print(f"Saved summary table to {save_path}")


if __name__ == "__main__":
    # Load and visualize results
    results_dir = Path('results')
    
    if (results_dir / 'experiment_1_results.pkl').exists():
        with open(results_dir / 'experiment_1_results.pkl', 'rb') as f:
            results_exp1 = pickle.load(f)
        plot_mse_curves(results_exp1)
    
    if (results_dir / 'experiment_3_results.pkl').exists():
        with open(results_dir / 'experiment_3_results.pkl', 'rb') as f:
            results_exp3 = pickle.load(f)
        plot_time_varying_lambdas(results_exp3)
        plot_comparison_bars(results_exp3)
