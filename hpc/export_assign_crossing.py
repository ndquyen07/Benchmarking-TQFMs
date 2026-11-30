"""
One row per training of the target-assignment experiment (parallel_assign.py: ML and LLL with every assignment of
basis states to the classes, noise-free, runs 1-20) -> data/assign_depth<d>_crossing.csv with the columns

  dataset, loss, run
  assignment  targets of classes 0, 1(, 2), e.g. 00-01 or 00-01-10
  nearest     1 if the assignment is the run's default one: the nearest basis states at the initial parameters, chosen
              greedily (TrainableQuantumFeatureMap.choose_class_patterns), as in Table 2
  init_fid    at the initial parameters: the mean of |<y_j|psi(x)>|^2 over the training samples x of class j, averaged
              over the classes j (y_j = target of class j)
  crossing    1 if the inter-class overlap F(t) = max_{a<b} F(rho_a, rho_b) rises more than tau = 0.02 above F(0) along
              the optimizer path (loss evaluations that improve on the best loss so far)
  trapped     1 if F at the end of the path is more than tau above F(0)
  test_acc    test accuracy of the SVM on the trained (exact) kernel
crossing and trapped are defined as in the crossing table of the paper (experiment/trajectory_crossing.ipynb).

Checks: the greedy choice on the init_fid matrix gives the default assignment; F(0) is the same for all assignments
of a run; for the default assignment, crossing/trapped against the stored runs (data/trajectory_crossing_runs1-20.csv).

Usage (repo root): python hpc/export_assign_crossing.py [--qfm_dir .] [--depth 1] [--out data/assign_depth1_crossing.csv]
"""
import argparse
import csv
import json
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

DATASETS = ['moons', 'circles', 'gaussian']
LOSSES = {'ML': 'pre_determine_inner', 'LLL': 'log_likelihood_macro'}
TAU = 0.02


def class_basis_probabilities(t):
    """P[j, b] = mean over the training samples of class j of |<b|psi(x)>|^2 at the initial parameters."""
    from qiskit.quantum_info import Statevector
    n_features = t.X_train.shape[1]
    data_params, theta_params = t.circuit.parameters[:n_features], t.circuit.parameters[n_features:]
    circuit = t.circuit.assign_parameters(dict(zip(theta_params, t.init_theta)))
    labels = np.unique(t.y_train)
    P = np.zeros((len(labels), 2 ** t.circuit.num_qubits))
    for j, label in enumerate(labels):
        X = t.X_train[t.y_train == label]
        P[j] = np.mean([Statevector.from_instruction(circuit.assign_parameters(dict(zip(data_params, x)))).probabilities()
                        for x in X], axis=0)
    return labels, P


def greedy(labels, P):
    """As choose_class_patterns: repeatedly take the largest remaining (class, basis state) entry."""
    P, out = P.copy(), {}
    for _ in labels:
        j, b = np.unravel_index(np.argmax(P), P.shape)
        out[str(int(labels[j]))] = format(b, f'0{int(np.log2(P.shape[1]))}b')
        P[j, :], P[:, b] = -np.inf, -np.inf
    return out


def overlap_path(t):
    """F(t) along the optimizer path, as in experiment/trajectory_crossing.ipynb."""
    best = np.minimum.accumulate(np.asarray(t.loss_history))
    idx = np.r_[0, np.flatnonzero(np.diff(best) < 0) + 1]
    return np.array([max(t.pairwise_overlaps[k].values()) for k in idx])


def main(qfm_dir, depth, out):
    tag = f'depth{depth}_ansatzEfficientSU2'
    stored_states = {}
    stored_csv = f'{qfm_dir}/data/trajectory_crossing_runs1-20.csv'
    if os.path.exists(stored_csv):
        with open(stored_csv) as f:
            for r in csv.DictReader(f):
                if int(r['depth']) == depth:
                    stored_states[(r['dataset'], r['loss'], int(r['run']))] = r['state']

    rows, problems, check = [], [], {'same': 0, 'differ': []}
    for dataset in DATASETS:
        folder = f'{qfm_dir}/results_assign_{dataset}'
        for run in range(1, 21):
            done = f'{folder}/assign_{tag}_run{run}.json'
            if not os.path.exists(done):
                problems.append(f'{dataset} run {run}: missing')
                continue
            with open(done) as f:
                js = json.load(f)
            labels = P = None
            F0_run = None
            for label, key in LOSSES.items():
                for r in sorted((r for r in js['rows'] if r['loss'] == key), key=lambda r: r['assign']):
                    with open(f'{folder}/tqfm_{key}_{tag}_iter{js["maxiter"]}_run{run}_assign{r["assign"]}.pkl', 'rb') as f:
                        t = pickle.load(f)
                    if P is None:  # same data and initial parameters for every training of the run
                        labels, P = class_basis_probabilities(t)
                        nearest = greedy(labels, P)
                    patterns = r['patterns']
                    if r['is_default'] != (patterns == nearest):
                        problems.append(f'{dataset} run {run} {label}: greedy choice {nearest} vs default flag of {patterns}')
                    F = overlap_path(t)
                    if F0_run is None:
                        F0_run = F[0]
                    elif abs(F[0] - F0_run) > 1e-9:
                        problems.append(f'{dataset} run {run} {label} assign {r["assign"]}: F(0) {F[0]} vs {F0_run}')
                    crossing, trapped = int(F.max() > F[0] + TAU), int(F[-1] > F[0] + TAU)
                    init_fid = float(np.mean([P[j, int(patterns[str(int(c))], 2)] for j, c in enumerate(labels)]))
                    rows.append({'dataset': dataset, 'loss': label, 'run': run,
                                 'assignment': '-'.join(patterns[str(int(c))] for c in labels),
                                 'nearest': int(r['is_default']), 'init_fid': round(init_fid, 6),
                                 'crossing': crossing, 'trapped': trapped, 'test_acc': r['test_accuracy']})
                    stored = stored_states.get((dataset, label, run))
                    if r['is_default'] and stored is not None:
                        state = 'no crossing' if not crossing else ('trapped' if trapped else 'escaped')
                        if state == stored:
                            check['same'] += 1
                        else:
                            check['differ'].append(f'{dataset} {label} run {run}: rerun {state}, stored {stored}')

    with open(out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f'{len(rows)} rows written to {out}')
    print('problems:', problems or 'none')
    print(f'default assignment vs stored run (crossing state): same {check["same"]}, differ {len(check["differ"])}')
    for d in check['differ']:
        print('   ', d)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Per-training table of the target-assignment experiment')
    parser.add_argument('--qfm_dir', default='.')
    parser.add_argument('--depth', type=int, default=1)
    parser.add_argument('--out', default=None, help='default: data/assign_depth<d>_crossing.csv')
    args = parser.parse_args()
    main(args.qfm_dir, args.depth, args.out or f'{args.qfm_dir}/data/assign_depth{args.depth}_crossing.csv')
