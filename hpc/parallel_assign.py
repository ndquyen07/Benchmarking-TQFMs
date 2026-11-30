"""
Train ML and LLL with every assignment of target basis states to the classes, for one (dataset, run, #Layers).

With 2 qubits there are 4 basis states: 4 x 3 = 12 ordered assignments for two classes (moons, circles) and
4 x 3 x 2 = 24 for three classes (gaussian). Each training uses the data and the shared_init_theta of the stored run
(as parallel_losses_kta.py) and replaces the default nearest-basis-state assignment by the given one. The default
assignment is among them; for it the script records whether the loss trajectory equals the stored run's.

Output in <QFM_DIR>/results_assign_<dataset>:
  tqfm_<loss>_depth<d>_ansatzEfficientSU2_iter<maxiter>_run<r>_assign<k>.pkl  (class density matrices dropped,
      except the last one, to keep the files small)
  assign_depth<d>_run<r>.json  one row per (assignment, loss); written last, so a task with this file is complete
"""
import argparse
import glob
import itertools
import json
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from parallel_losses_kta import DATASETS, QFM_DIR, load_data, software_versions

LOSSES = ['pre_determine_inner', 'log_likelihood_macro']
NUM_QUBITS = 2


def assignments(labels):
    """All ordered assignments of distinct basis states to the classes, as {label: bit string}."""
    states = [format(i, f'0{NUM_QUBITS}b') for i in range(2 ** NUM_QUBITS)]
    return [dict(zip(labels, p)) for p in itertools.permutations(states, len(labels))]


def train_one(job):
    from qiskit_algorithms.optimizers import COBYLA
    from src.classifier import ClassicalClassifier
    from src.feature_map import TrainableQuantumFeatureMap
    from src.kernel_estimate import KernelMatrix

    path = job['path']
    if os.path.exists(path):  # finished in an earlier, interrupted attempt
        with open(path, 'rb') as f:
            tqfm = pickle.load(f)
        training_time = None
    else:
        tqfm = TrainableQuantumFeatureMap(depth=job['depth'], type_ansatz='EfficientSU2', type_loss=job['loss'],
                                          warmup_iterations=job['warmup'])
        patterns = job['patterns']
        tqfm.choose_class_patterns = lambda X, y: dict(patterns)  # fit() takes the assignment from here
        start = time.time()
        tqfm.fit(job['X_train'], job['y_train'], job['X_val'], job['y_val'],
                 optimizer=COBYLA(maxiter=job['maxiter']), init_theta=job['init_theta'].copy())
        training_time = time.time() - start
        del tqfm.choose_class_patterns  # the lambda cannot be pickled
        tqfm.rhos = tqfm.rhos[-1:]
        tqfm.rho_indices = np.array([len(tqfm.loss_history) - 1])
        tqfm.optimizer = None
        with open(path + '.tmp', 'wb') as f:
            pickle.dump(tqfm, f)
        os.replace(path + '.tmp', path)

    test_acc = None
    if tqfm.best_params is not None:
        X_tv = np.concatenate([job['X_train'], job['X_val']])
        y_tv = np.concatenate([job['y_train'], job['y_val']])
        K_tv = KernelMatrix.compute_kernel_matrix_with_inner_products(X_tv, X_tv, tqfm.best_params, tqfm.circuit)
        K_test = KernelMatrix.compute_kernel_matrix_with_inner_products(job['X_test'], X_tv, tqfm.best_params, tqfm.circuit)
        _, test_acc, _, _ = ClassicalClassifier.evaluate_model(K_tv, K_test, y_tv, job['y_test'])

    row = {'assign': job['assign'], 'loss': job['loss'],
           'patterns': {str(k): v for k, v in tqfm.class_patterns.items()}, 'is_default': job['is_default'],
           'test_accuracy': test_acc,
           'train_accuracy': tqfm.train_accuracy_history[-1] if tqfm.train_accuracy_history else None,
           'final_loss': float(np.min(tqfm.loss_history)), 'n_evals': len(tqfm.loss_history),
           'training_time': training_time}
    if job['stored_losses'] is not None:  # default assignment: same trajectory as the stored run?
        new, old = np.asarray(tqfm.loss_history), job['stored_losses']
        row['same_as_stored'] = bool(len(new) == len(old) and np.allclose(new, old, rtol=0, atol=1e-12))
    return row


def main(args):
    tag = f'depth{args.depth}_ansatzEfficientSU2'
    done_file = f'{args.results_dir}/assign_{tag}_run{args.run_id}.json'
    if os.path.exists(done_file) and not args.overwrite:
        print(f'Skipping: {done_file} already exists (use --overwrite to rerun)')
        return
    os.makedirs(args.results_dir, exist_ok=True)

    stored_dir = f'{args.qfm_dir}/results_losses_{args.dataset}'
    init_theta = np.load(f'{stored_dir}/shared_init_theta_{tag}_run{args.run_id}.npy')
    X_train, X_val, X_test, y_train, y_val, y_test = load_data(args.dataset, args.run_id)
    stored = {}
    for loss in LOSSES:
        with open(glob.glob(f'{stored_dir}/tqfm_{loss}_{tag}_*_run{args.run_id}.pkl')[0], 'rb') as f:
            t = pickle.load(f)
        assert (np.allclose(t.X_train, X_train, rtol=0, atol=1e-12) and np.array_equal(t.y_train, y_train)
                and np.array_equal(t.init_theta, init_theta)), 'data differ from the stored run'
        stored[loss] = (dict(t.class_patterns), np.asarray(t.loss_history))
    # Train on the stored arrays: regenerated data can differ from them in the last bit (other library versions),
    # enough to change COBYLA's path. The test set is not stored; its regeneration only affects the evaluation.
    X_train, y_train, X_val, y_val = t.X_train, t.y_train, t.X_val, t.y_val
    labels = np.unique(y_train)
    options = assignments(labels)
    print(f'dataset={args.dataset} run_id={args.run_id} depth={args.depth}: {len(options)} assignments x {len(LOSSES)} losses, '
          f'default {stored[LOSSES[0]][0]}')

    jobs = []
    for k, patterns in enumerate(options):
        for loss in LOSSES:
            default = patterns == stored[loss][0]
            jobs.append({'assign': k, 'loss': loss, 'patterns': patterns, 'is_default': default,
                         'stored_losses': stored[loss][1] if default else None, 'depth': args.depth,
                         'warmup': args.warmup, 'maxiter': args.maxiter, 'init_theta': init_theta,
                         'X_train': X_train, 'y_train': y_train, 'X_val': X_val, 'y_val': y_val,
                         'X_test': X_test, 'y_test': y_test,
                         'path': f'{args.results_dir}/tqfm_{loss}_{tag}_iter{args.maxiter}_run{args.run_id}_assign{k}.pkl'})

    rows, start = [], time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for future in as_completed([executor.submit(train_one, job) for job in jobs]):
            row = future.result()
            rows.append(row)
            print(f"assign {row['assign']:2} {row['loss']:22} {row['patterns']} | test {row['test_accuracy']} | "
                  f"{row['n_evals']} evals" + (f" | default, same as stored: {row['same_as_stored']}" if row['is_default'] else ''))
    rows.sort(key=lambda r: (r['assign'], r['loss']))
    summary = {'dataset': args.dataset, 'run_id': args.run_id, 'depth': args.depth, 'maxiter': args.maxiter,
               'warmup_iterations': args.warmup, 'rows': rows, 'total_time': time.time() - start,
               'software': software_versions(), 'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')}
    with open(done_file, 'w') as f:  # written last
        json.dump(summary, f, indent=1)
    print(f'saved {done_file} ({summary["total_time"]:.0f}s)')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='ML and LLL with every target assignment')
    parser.add_argument('--dataset', required=True, choices=list(DATASETS))
    parser.add_argument('--run_id', type=int, required=True)
    parser.add_argument('--depth', type=int, required=True)
    parser.add_argument('--maxiter', type=int, default=2000)
    parser.add_argument('--warmup', type=int, default=200)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--qfm_dir', default=QFM_DIR, help='folder with the stored results_losses_<dataset>')
    parser.add_argument('--results_dir', default=None, help='default: <qfm_dir>/results_assign_<dataset>')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    args.results_dir = args.results_dir or f'{args.qfm_dir}/results_assign_{args.dataset}'
    main(args)
