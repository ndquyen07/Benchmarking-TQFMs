"""
Check the noisy ML runs against the noisy LLL runs they pair with, and compare their test accuracies.

For every run with both results: same initial theta, same training data, same target basis states (chosen from
measured probabilities, so shot noise can in principle change them). Then mean test accuracy of ML and LLL and an
exact Wilcoxon signed-rank test over the paired runs.

Usage: python check_ml_noisy.py [--qfm_dir /data/ndquyen/qfm]   (locally: --qfm_dir .. from hpc/)
"""
import argparse
import glob
import json
import os
import pickle
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

DATASETS = ['moon', 'circle', 'gauss_3class']
LOSSES = {'ML': ('ml', 'pre_determine_inner'), 'LLL': ('loglik', 'log_likelihood_macro')}
TAG = 'depth4_ansatzEfficientSU2'


def load(qfm_dir, dataset, label, run):
    folder, key = LOSSES[label]
    folder = f'{qfm_dir}/results_losses_{dataset}_{folder}_from_Eff_noisy'
    done = f'{folder}/training_times_{TAG}_run{run}.json'
    if not os.path.exists(done):
        return None
    with open(done) as f:
        acc = json.load(f)['test_accuracies'][key]
    with open(glob.glob(f'{folder}/tqfm_{key}_{TAG}_*_run{run}.pkl')[0], 'rb') as f:
        return acc, pickle.load(f)


def main(qfm_dir):
    for dataset in DATASETS:
        rows, problems = [], []
        for run in range(1, 21):
            ml, lll = load(qfm_dir, dataset, 'ML', run), load(qfm_dir, dataset, 'LLL', run)
            if ml is None or lll is None:
                continue
            (acc_ml, t_ml), (acc_lll, t_lll) = ml, lll
            if not np.array_equal(t_ml.init_theta, t_lll.init_theta):
                problems.append(f'run {run}: initial theta differs')
            if not (np.allclose(t_ml.X_train, t_lll.X_train, atol=1e-12) and np.array_equal(t_ml.y_train, t_lll.y_train)):
                problems.append(f'run {run}: training data differ')
            if dict(t_ml.class_patterns) != dict(t_lll.class_patterns):
                problems.append(f'run {run}: targets differ (ML {dict(t_ml.class_patterns)}, LLL {dict(t_lll.class_patterns)})')
            rows.append((run, acc_ml, acc_lll))
        print(f'== {dataset}: {len(rows)}/20 paired runs')
        for p in problems:
            print('   ', p)
        if not rows:
            continue
        _, ml, lll = map(np.array, zip(*rows))
        d = np.round(lll - ml, 12)
        p = stats.wilcoxon(lll, ml).pvalue if np.any(d != 0) else np.nan
        print(f'    test accuracy ML {ml.mean():.3f} +- {ml.std(ddof=1) if len(ml) > 1 else 0:.3f} | '
              f'LLL {lll.mean():.3f} +- {lll.std(ddof=1) if len(lll) > 1 else 0:.3f} | LLL - ML {d.mean():+.3f} | '
              f'LLL > / = / < ML: {(d > 0).sum()}/{(d == 0).sum()}/{(d < 0).sum()} | Wilcoxon p = {p:.4f}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Check and compare the noisy ML and LLL runs')
    parser.add_argument('--qfm_dir', default='/data/ndquyen/qfm')
    main(parser.parse_args().qfm_dir)
