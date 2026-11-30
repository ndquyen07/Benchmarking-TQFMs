"""
Check and compare the noisy runs of the four losses (DL, KTA, ML, LLL): 1024 shots + hardware noise, #Layers 4,
runs 1-20 on moons, circles and gaussian (results_losses_<dataset>_<dl|kta|ml|loglik>_from_Eff_noisy).

For every run: same initial theta and same training data in all losses (checked against DL). Then mean test accuracy
and COBYLA evaluation counts per loss, and exact two-sided Wilcoxon signed-rank tests (zeros dropped, midranks for
ties) for every pair of losses, Holm-corrected over all pairs and datasets. Writes one row per (dataset, run, loss).

Usage (repo root): python hpc/check_noisy_losses.py [--qfm_dir .] [--out data/noisy_losses_runs.csv]
"""
import argparse
import csv
import glob
import itertools
import json
import os
import pickle
import sys

import numpy as np
from scipy.stats import rankdata

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

DATASETS = ['moon', 'circle', 'gauss_3class']
LOSSES = {'DL': ('dl', 'hilbert_schmidt'), 'KTA': ('kta', 'kernel_target_alignment'),
          'ML': ('ml', 'pre_determine_inner'), 'LLL': ('loglik', 'log_likelihood_macro')}
TAG = 'depth4_ansatzEfficientSU2'


def load(qfm_dir, dataset, label, run):
    folder, key = LOSSES[label]
    folder = f'{qfm_dir}/results_losses_{dataset}_{folder}_from_Eff_noisy'
    done = f'{folder}/training_times_{TAG}_run{run}.json'
    if not os.path.exists(done):
        return None
    with open(done) as f:
        js = json.load(f)
    with open(glob.glob(f'{folder}/tqfm_{key}_{TAG}_*_run{run}.pkl')[0], 'rb') as f:
        t = pickle.load(f)
    nfev = getattr(t, 'optimizer_nfev', None) or len(getattr(t, 'loss_history', []))
    return dict(test=js['test_accuracies'][key], train=js['train_accuracies'][key],
                best_C=(js.get('best_C') or {}).get(key), time_s=js['individual_training_times'][key], nfev=nfev), t


def wilcoxon_exact(d):
    """Exact two-sided Wilcoxon signed-rank p-value: zeros dropped, midranks, all 2^n sign patterns."""
    d = np.round(np.asarray(d, float), 12)
    d = d[d != 0]
    n = len(d)
    if n == 0:
        return np.nan
    r = rankdata(np.abs(d))
    w_obs, mean = r[d > 0].sum(), r.sum() / 2
    k = min(n, 10)
    head = np.array(list(itertools.product([0, 1], repeat=k)), float) @ r[:k]
    tail = np.array(list(itertools.product([0, 1], repeat=n - k)), float) @ r[k:] if n > k else np.zeros(1)
    w = (head[:, None] + tail[None, :]).ravel()
    return float(np.mean(np.abs(w - mean) >= abs(w_obs - mean) - 1e-9))


def holm(p):
    p = np.asarray(p, float)
    adj, running = np.empty_like(p), 0.0
    for k, i in enumerate(np.argsort(p)):
        running = max(running, min(1.0, (len(p) - k) * p[i]))
        adj[i] = running
    return adj


def main(qfm_dir, out):
    rows, tests = [], []
    for dataset in DATASETS:
        acc = {k: [] for k in LOSSES}
        problems = []
        for run in range(1, 21):
            res = {k: load(qfm_dir, dataset, k, run) for k in LOSSES}
            if any(v is None for v in res.values()):
                problems.append(f'run {run}: missing {[k for k, v in res.items() if v is None]}')
                continue
            t_ref = res['DL'][1]
            for k in LOSSES:
                t = res[k][1]
                if not np.array_equal(np.asarray(t_ref.init_theta, float), np.asarray(t.init_theta, float)):
                    problems.append(f'run {run}: initial theta differs (DL vs {k})')
                if not (np.allclose(t_ref.X_train, t.X_train, atol=1e-12) and np.array_equal(t_ref.y_train, t.y_train)):
                    problems.append(f'run {run}: training data differ (DL vs {k})')
            for k, (m, _) in res.items():
                acc[k].append(m['test'])
                rows.append(dict(dataset=dataset, run=run, loss=k, **m))
        print(f'== {dataset}: {len(acc["DL"])}/20 runs with all losses')
        for p in problems:
            print('   ', p)
        a = {k: np.array(v) for k, v in acc.items()}
        for k in LOSSES:
            nf = np.array([r['nfev'] for r in rows if r['dataset'] == dataset and r['loss'] == k])
            print(f'    {k:3} test acc {a[k].mean():.4f} +- {a[k].std(ddof=1):.4f} | COBYLA evaluations median '
                  f'{np.median(nf):.0f} [{nf.min()}-{nf.max()}]')
        for x, y in itertools.combinations(LOSSES, 2):
            d = np.round(a[x] - a[y], 12)
            tests.append((dataset, x, y, d.mean(), (d > 0).sum(), (d == 0).sum(), (d < 0).sum(), wilcoxon_exact(d)))
    adj = holm([t[-1] for t in tests])
    print(f'\nPaired by run; exact Wilcoxon, Holm over all {len(tests)} tests')
    for (dataset, x, y, mean, gt, eq, lt, p), pa in zip(tests, adj):
        print(f'    {dataset:12} {x:3} - {y:3} {mean:+.4f} | {x} > / = / < {y}: {gt:2}/{eq:2}/{lt:2} | '
              f'p = {p:.2g}, Holm {pa:.2g}')
    if out:
        with open(out, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f'\n{len(rows)} rows written to {out}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Check and compare the noisy DL, KTA, ML and LLL runs')
    parser.add_argument('--qfm_dir', default='.')
    parser.add_argument('--out', default='data/noisy_losses_runs.csv')
    args = parser.parse_args()
    main(args.qfm_dir, args.out)
