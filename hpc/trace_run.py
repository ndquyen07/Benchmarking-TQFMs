"""
Rerun one stored run and record, at every loss evaluation, the loss, the inter-class cross-overlap and the training
accuracy (SVC with C = 1 on the training kernel, as in the stored checkpoints every 100 evaluations).

The rerun takes the training data, validation data, initial theta and warm-up from the stored .pkl and trains with the
same COBYLA(maxiter), recording theta at every evaluation; the training accuracies are computed afterwards, in
parallel. It prints whether the rerun follows the stored loss trajectory (same software gives the same run).
Output: <out_dir>/trace_<dataset>_depth<depth>_run<run>_<loss>.csv with columns
iteration, loss, cross_overlap, train_accuracy.

Usage (from the hpc folder on the cluster):
    python3.13 trace_run.py --dataset circles --depth 1 --run_id 19 --loss pre_determine_inner --workers 4
"""
import argparse
import csv
import glob
import os
import pickle
import time
from multiprocessing import Pool

import numpy as np

QFM_DIR = '/data/ndquyen/qfm'
_job = {}


def _init_worker(circuit, X, y):
    _job.update(circuit=circuit, X=X, y=y)


def _train_accuracy(theta):
    from sklearn.svm import SVC
    from src.kernel_estimate import KernelMatrix
    K = KernelMatrix.compute_kernel_matrix_with_inner_products(_job['X'], _job['X'], theta, _job['circuit'])
    return SVC(kernel='precomputed', C=1.0).fit(K, _job['y']).score(K, _job['y'])


def main(args):
    from qiskit_algorithms.optimizers import COBYLA
    from src.feature_map import TrainableQuantumFeatureMap

    pattern = f'{args.qfm_dir}/results_losses_{args.dataset}/tqfm_{args.loss}_depth{args.depth}_*_run{args.run_id}.pkl'
    with open(glob.glob(pattern)[0], 'rb') as f:
        stored = pickle.load(f)

    tqfm = TrainableQuantumFeatureMap(depth=args.depth, type_ansatz=stored.ansatz_type, type_loss=args.loss,
                                      warmup_iterations=stored.warmup_iterations)
    thetas = []

    def recording_loss(theta, store_history=True):
        if store_history:
            thetas.append(np.array(theta, dtype=float))
        return TrainableQuantumFeatureMap._loss(tqfm, theta, store_history)

    tqfm._loss = recording_loss  # fit() passes self._loss to the optimizer
    start = time.time()
    tqfm.fit(stored.X_train, stored.y_train, stored.X_val, stored.y_val,
             optimizer=COBYLA(maxiter=args.maxiter), init_theta=stored.init_theta.copy())
    print(f'training: {len(thetas)} loss evaluations in {time.time() - start:.0f}s')

    new, old = np.asarray(tqfm.loss_history), np.asarray(stored.loss_history)
    n = min(len(new), len(old))
    diff = np.flatnonzero(np.abs(new[:n] - old[:n]) > 1e-12)
    if not len(diff) and len(new) == len(old):
        print(f'same trajectory as the stored run ({len(old)} evaluations)')
    else:
        print(f'DIFFERENT trajectory from the stored run: first difference at evaluation '
              f'{diff[0] if len(diff) else n} ({len(new)} vs {len(old)} evaluations)')

    start = time.time()
    with Pool(args.workers, initializer=_init_worker, initargs=(tqfm.circuit, stored.X_train, stored.y_train)) as pool:
        train_acc = pool.map(_train_accuracy, thetas, chunksize=20)
    print(f'training accuracies: {time.time() - start:.0f}s')
    check = [abs(train_acc[i] - a) for i, a in zip(tqfm.accuracy_iteration_indices, tqfm.train_accuracy_history)]
    print(f'max difference to the accuracies recorded every 100 evaluations: {max(check):.2e}')

    os.makedirs(args.out_dir, exist_ok=True)
    out = f'{args.out_dir}/trace_{args.dataset}_depth{args.depth}_run{args.run_id}_{args.loss}.csv'
    with open(out, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['iteration', 'loss', 'cross_overlap', 'train_accuracy'])
        for i, (loss, overlaps, acc) in enumerate(zip(tqfm.loss_history, tqfm.pairwise_overlaps, train_acc)):
            writer.writerow([i, repr(float(loss)), repr(max(overlaps.values())), acc])
    print(f'saved {out}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Rerun a stored run and record the training accuracy at every evaluation')
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--depth', type=int, required=True)
    parser.add_argument('--run_id', type=int, required=True)
    parser.add_argument('--loss', required=True)
    parser.add_argument('--maxiter', type=int, default=2000)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--qfm_dir', default=QFM_DIR)
    parser.add_argument('--out_dir', default=f'{QFM_DIR}/traces')
    main(parser.parse_args())
