"""
Main execution script for running all experiments.
"""

import argparse
import pickle
from pathlib import Path

from .experiment_1 import run_experiment_1
from .experiment_2 import run_experiment_2
from .experiment_3 import run_experiment_3
from .visualization import (
    plot_mse_curves,
    plot_time_varying_lambdas,
    plot_comparison_bars,
    create_summary_table
)


def main():
    """Main entry point for running experiments."""
    parser = argparse.ArgumentParser(
        description='Run EWMA Decay Parameter Estimation Experiments'
    )
    parser.add_argument(
        '--experiment',
        type=int,
        choices=[1, 2, 3],
        help='Run specific experiment (1, 2, or 3). If not specified, runs all.'
    )
    parser.add_argument(
        '--all',
        action='store_true',
        help='Run all experiments'
    )
    parser.add_argument(
        '--visualize',
        action='store_true',
        help='Generate visualizations from saved results'
    )
    parser.add_argument(
        '--price-file',
        type=str,
        default='data/djia_prices.csv',
        help='Path to price data file'
    )
    parser.add_argument(
        '--results-dir',
        type=str,
        default='results',
        help='Directory to save results'
    )
    
    args = parser.parse_args()
    
    # Determine which experiments to run
    run_all = args.all or args.experiment is None
    
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    
    results = {}
    
    # Run experiments
    if run_all or args.experiment == 1:
        print("\n" + "="*80)
        print("Running Experiment 1...")
        print("="*80)
        results['exp1'] = run_experiment_1(
            price_file=args.price_file,
            results_dir=args.results_dir
        )
    
    if run_all or args.experiment == 2:
        print("\n" + "="*80)
        print("Running Experiment 2...")
        print("="*80)
        results['exp2'] = run_experiment_2(
            price_file=args.price_file,
            results_dir=args.results_dir
        )
    
    if run_all or args.experiment == 3:
        print("\n" + "="*80)
        print("Running Experiment 3...")
        print("="*80)
        
        # Load optimal lambdas from Experiment 1 if available
        exp1_file = results_dir / 'experiment_1_results.pkl'
        if exp1_file.exists() and 'exp1' not in results:
            with open(exp1_file, 'rb') as f:
                results['exp1'] = pickle.load(f)
        
        fixed_lambdas = None
        if 'exp1' in results:
            fixed_lambdas = {
                h: results['exp1']['horizons'][h]['optimal_lambda']
                for h in results['exp1']['horizons'].keys()
            }
            print(f"Using optimal λ values from Experiment 1: {fixed_lambdas}")
        
        results['exp3'] = run_experiment_3(
            price_file=args.price_file,
            fixed_lambdas=fixed_lambdas,
            results_dir=args.results_dir
        )
    
    # Generate visualizations
    if args.visualize or run_all:
        print("\n" + "="*80)
        print("Generating Visualizations...")
        print("="*80)
        
        # Load results if not already in memory
        exp1_file = results_dir / 'experiment_1_results.pkl'
        exp2_file = results_dir / 'experiment_2_results.pkl'
        exp3_file = results_dir / 'experiment_3_results.pkl'
        
        if 'exp1' not in results and exp1_file.exists():
            with open(exp1_file, 'rb') as f:
                results['exp1'] = pickle.load(f)
        
        if 'exp2' not in results and exp2_file.exists():
            with open(exp2_file, 'rb') as f:
                results['exp2'] = pickle.load(f)
        
        if 'exp3' not in results and exp3_file.exists():
            with open(exp3_file, 'rb') as f:
                results['exp3'] = pickle.load(f)
        
        # Generate plots
        if 'exp1' in results:
            plot_mse_curves(results['exp1'], 
                          save_path=str(results_dir / 'experiment_1_mse_curves.png'))
        
        if 'exp3' in results:
            plot_time_varying_lambdas(results['exp3'],
                                    save_path=str(results_dir / 'experiment_3_tv_lambdas.png'))
            plot_comparison_bars(results['exp3'],
                               save_path=str(results_dir / 'experiment_3_comparison.png'))
        
        # Create summary table
        if all(key in results for key in ['exp1', 'exp2', 'exp3']):
            create_summary_table(
                results['exp1'], results['exp2'], results['exp3'],
                save_path=str(results_dir / 'summary_table.txt')
            )
    
    print("\n" + "="*80)
    print("ALL EXPERIMENTS COMPLETED")
    print("="*80)
    print(f"Results saved to: {args.results_dir}/")


if __name__ == "__main__":
    main()
