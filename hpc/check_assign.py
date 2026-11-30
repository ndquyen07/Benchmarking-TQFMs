"""
Summarise the target-assignment experiment (parallel_assign.py): ML and LLL trained with every assignment of basis
states to the classes, noise-free, runs 1-20 at one #Layers, on moons, circles and gaussian.

For every (dataset, loss):
  - reproduction: the default assignment (nearest basis state at the initial theta, as in Table 2) against the stored
    run (same loss trajectory; same test accuracy);
  - test accuracy of the default assignment, of the assignment chosen by validation accuracy (best_val_acc of the
    training; ties averaged, i.e. the expected value of a random tie break), of an average assignment (mean over all),
    and the worst and best (oracle, chosen on the test set) assignment of each run;
  - test accuracy of each assignment and of groups of assignments (two classes: Hamming distance between the two
    targets; three classes: the basis state left unused), averaged over runs;
  - exact two-sided Wilcoxon signed-rank tests, paired by run, Holm-corrected over all datasets and losses:
    validation-chosen vs default, average vs default, DL (stored run) vs validation-chosen.
Writes one row per (dataset, run, loss, assignment).

Usage (repo root): python hpc/check_assign.py [--qfm_dir .] [--depth 1] [--out data/assign_depth1_runs.csv]
"""
import argparse
import csv
import glob
import json
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from check_noisy_losses import holm, wilcoxon_exact  # noqa: E402  (also puts the repo root on sys.path for src)

DATASETS = ['moons', 'circles', 'gaussian']
LOSSES = {'ML': 'pre_determine_inner', 'LLL': 'log_likelihood_macro'}
DL = 'hilbert_schmidt'


def label(patterns):
    """{'0': '00', '1': '11'} -> '00|11' (targets of classes 0, 1, ...)."""
    return '|'.join(patterns[k] for k in sorted(patterns, key=int))


def group(patterns):
    states = list(patterns.values())
    if len(states) == 2:
        return f'Hamming {sum(a != b for a, b in zip(*states))}'
    unused = sorted({format(i, '02b') for i in range(4)} - set(states))
    return f'unused {",".join(unused)}'


def load_task(qfm_dir, dataset, depth, run):
    tag = f'depth{depth}_ansatzEfficientSU2'
    folder = f'{qfm_dir}/results_assign_{dataset}'
    done = f'{folder}/assign_{tag}_run{run}.json'
    if not os.path.exists(done):
        return None
    with open(done) as f:
        js = json.load(f)
    rows = []
    for r in js['rows']:
        pkl = f'{folder}/tqfm_{r["loss"]}_{tag}_iter{js["maxiter"]}_run{run}_assign{r["assign"]}.pkl'
        with open(pkl, 'rb') as f:
            best_val = float(pickle.load(f).best_val_acc)
        rows.append(dict(dataset=dataset, run=run, loss=[k for k, v in LOSSES.items() if v == r['loss']][0],
                         assign=r['assign'], targets=label(r['patterns']), group=group(r['patterns']),
                         is_default=r['is_default'], same_as_stored=r.get('same_as_stored'),
                         test=r['test_accuracy'], train=r['train_accuracy'], best_val=best_val,
                         final_loss=r['final_loss'], n_evals=r['n_evals'], time_s=r['training_time']))
    with open(f'{qfm_dir}/results_losses_{dataset}/training_times_{tag}_run{run}.json') as f:
        stored = json.load(f)['test_accuracies']
    return rows, stored


def summary(rows):
    """Per run: default, validation-chosen, average, worst, best test accuracy."""
    test = np.array([r['test'] for r in rows])
    val = np.array([r['best_val'] for r in rows])
    default = [r['test'] for r in rows if r['is_default']]
    assert len(default) == 1, 'exactly one default assignment expected'
    return dict(default=default[0], val_chosen=test[val == val.max()].mean(), average=test.mean(),
                worst=test.min(), best=test.max(), n_val_ties=int((val == val.max()).sum()),
                default_val_chosen=bool(val[[r['is_default'] for r in rows]][0] == val.max()))


def main(qfm_dir, depth, out):
    all_rows, tests = [], []
    for dataset in DATASETS:
        per_loss = {k: [] for k in LOSSES}  # (run, summary)
        dl, stored_ok, missing = {}, {k: [0, 0] for k in LOSSES}, []
        for run in range(1, 21):
            task = load_task(qfm_dir, dataset, depth, run)
            if task is None:
                missing.append(run)
                continue
            rows, stored = task
            all_rows += rows
            dl[run] = stored[DL]
            for k, key in LOSSES.items():
                rk = [r for r in rows if r['loss'] == k]
                d = [r for r in rk if r['is_default']][0]
                stored_ok[k][0] += bool(d['same_as_stored'])
                stored_ok[k][1] += abs(d['test'] - stored[key]) < 1e-12
                per_loss[k].append((run, summary(rk)))
        n = len(per_loss['ML'])
        print(f'\n===== {dataset}, #Layers {depth}: {n}/20 runs' + (f' (missing {missing})' if missing else ''))
        if n == 0:
            continue
        for k in LOSSES:
            runs = [run for run, _ in per_loss[k]]
            s = {f: np.array([x[f] for _, x in per_loss[k]]) for f in per_loss[k][0][1]}
            dl_runs = np.array([dl[run] for run in runs])
            n_assign = len([r for r in all_rows if r['dataset'] == dataset and r['run'] == runs[0] and r['loss'] == k])
            print(f'--- {k}: {n_assign} assignments; default reproduces the stored run: trajectory {stored_ok[k][0]}/{n}, '
                  f'test accuracy {stored_ok[k][1]}/{n}')
            for f, name in [('default', 'default (nearest basis state)'), ('val_chosen', 'chosen by validation'),
                            ('average', 'average assignment'), ('worst', 'worst (per run)'),
                            ('best', 'best (per run, oracle)')]:
                print(f'    {name:30} {s[f].mean():.4f} +- {s[f].std(ddof=1):.4f}')
            print(f'    {"DL (stored)":30} {dl_runs.mean():.4f} +- {dl_runs.std(ddof=1):.4f}')
            print(f'    default is among the validation-best: {s["default_val_chosen"].sum()}/{n} runs; '
                  f'validation ties: median {np.median(s["n_val_ties"]):.0f} of {n_assign}')
            print(f'    runs with best - worst >= 0.05: {(s["best"] - s["worst"] >= 0.05 - 1e-12).sum()}/{n}, '
                  f'max spread {np.max(s["best"] - s["worst"]):.3f}')
            rk = [r for r in all_rows if r['dataset'] == dataset and r['loss'] == k]
            for key in ['group', 'targets']:
                means = {}
                for r in rk:
                    means.setdefault(r[key], []).append(r['test'])
                items = sorted(means.items(), key=lambda kv: -np.mean(kv[1]))
                print(f'    by {key}: ' + ', '.join(f'{g} {np.mean(v):.3f}' for g, v in items))
            for x, y, a, b in [('val_chosen', 'default', s['val_chosen'], s['default']),
                               ('average', 'default', s['average'], s['default']),
                               ('DL', 'val_chosen', dl_runs, s['val_chosen'])]:
                d = np.round(a - b, 12)
                tests.append((dataset, k, x, y, d.mean(), (d > 0).sum(), (d == 0).sum(), (d < 0).sum(),
                              wilcoxon_exact(d)))
    if tests:
        adj = holm([t[-1] for t in tests])
        print(f'\nPaired by run; exact Wilcoxon, Holm over all {len(tests)} tests')
        for (dataset, k, x, y, mean, gt, eq, lt, p), pa in zip(tests, adj):
            print(f'    {dataset:9} {k:3} {x:10} - {y:10} {mean:+.4f} | > / = / <: {gt:2}/{eq:2}/{lt:2} | '
                  f'p = {p:.2g}, Holm {pa:.2g}')
    if out and all_rows:
        with open(out, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(all_rows[0]))
            w.writeheader()
            w.writerows(all_rows)
        print(f'\n{len(all_rows)} rows written to {out}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Summarise the target-assignment experiment')
    parser.add_argument('--qfm_dir', default='.')
    parser.add_argument('--depth', type=int, default=1)
    parser.add_argument('--out', default='data/assign_depth1_runs.csv')
    args = parser.parse_args()
    main(args.qfm_dir, args.depth, args.out)
