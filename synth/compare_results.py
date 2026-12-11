"""Check that a new run reproduces our reported results.

Compares synth_out/results_main.csv and synth_out/results_sampling.csv from a new run with the
copies in results/synthetic/ of this repository, and prints PASS or FAIL.

Usage (from the artifact folder, after run_sweep.py):
  python synth/compare_results.py <path to results/synthetic of this repository>
"""
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOL = 1e-6


def main():
    ref = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, '..', 'results', 'synthetic')
    new = os.path.join(ROOT, 'synth_out')
    cols = ['true_S', 'est_S_mean', 'est_S_median']
    a = pd.read_csv(f'{new}/results_main.csv').groupby('config')[cols].mean()
    b = pd.read_csv(f'{ref}/results_main.csv').groupby('config')[cols].mean()
    d_main = (a - b).abs().max().max()
    s = ['true_S_full_run', 'est_S']
    c = pd.read_csv(f'{new}/results_sampling.csv')[s]
    d = pd.read_csv(f'{ref}/results_sampling.csv')[s]
    d_samp = (c - d).abs().max().max()
    print(f'largest difference, main experiments:     {d_main:.2e}')
    print(f'largest difference, sampling experiments: {d_samp:.2e}')
    ok = d_main < TOL and d_samp < TOL
    print('PASS: every number in the report was reproduced' if ok else 'FAIL: results differ from the report')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
