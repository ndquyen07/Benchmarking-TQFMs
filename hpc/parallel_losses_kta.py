"""
Train a TQFM with the kernel-target alignment loss (Hubregtsen et al., arXiv:2105.02276) for one
(dataset, run, depth). It starts from the shared_init_theta saved by the main runs and uses the same data
generation, splits and test evaluation as parallel_losses_*_from_Eff.py, so its results pair run by run
with the DL, ML and LLL results. Output goes to results_losses_<dataset>_kta with the same file layout.
"""
import argparse
import json
import os
import pickle
import time
from typing import Dict

import numpy as np
from qiskit_algorithms.optimizers import COBYLA
from sklearn.datasets import make_circles, make_gaussian_quantiles, make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

LOSS = 'kernel_target_alignment'
QFM_DIR = '/data/ndquyen/qfm'

# generator, (n_train, n_val, n_test), scale to [-1, 1]: as in the per-dataset scripts
DATASETS = {
    'moons': (lambda n, seed: make_moons(n_samples=n, noise=0.15, random_state=seed), (100, 50, 100), False),
    'circles': (lambda n, seed: make_circles(n_samples=n, noise=0.1, factor=0.5, random_state=seed),
                (100, 50, 100), False),
    'gaussian': (lambda n, seed: make_gaussian_quantiles(mean=None, cov=1.0, n_samples=n, n_features=2,
                                                         n_classes=3, random_state=seed), (200, 100, 200), True),
}


def software_versions() -> Dict[str, str]:
    """Versions that affect the optimization trajectory (COBYLA comes from scipy)."""
    import platform
    import scipy
    import qiskit
    import qiskit_algorithms
    return {'python': platform.python_version(), 'numpy': np.__version__, 'scipy': scipy.__version__,
            'qiskit': qiskit.__version__, 'qiskit_algorithms': qiskit_algorithms.__version__}


def load_data(dataset: str, run_id: int):
    generate, (n_train, n_val, n_test), scale = DATASETS[dataset]
    X, y = generate(n_train + n_val + n_test, run_id)
    X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=n_test, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=n_val, random_state=42)
    if scale:
        scaler = MinMaxScaler(feature_range=(-1, 1))
        X_train = scaler.fit_transform(X_train)
        X_val = scaler.transform(X_val)
        X_test = scaler.transform(X_test)
    return X_train, X_val, X_test, y_train, y_val, y_test


def main(args):
    from src.classifier import ClassicalClassifier
    from src.feature_map import TrainableQuantumFeatureMap
    from src.kernel_estimate import KernelMatrix

    tag = f"depth{args.depth}_ansatz{args.ansatz}"
    done_file = f"{args.results_dir}/training_times_{tag}_run{args.run_id}.json"
    if os.path.exists(done_file) and not args.overwrite:
        print(f"Skipping: {done_file} already exists (use --overwrite to rerun)")
        return
    os.makedirs(args.results_dir, exist_ok=True)

    init_file = f"{args.init_theta_source_dir}/shared_init_theta_{tag}_run{args.run_id}.npy"
    init_theta = np.load(init_file)
    X_train, X_val, X_test, y_train, y_val, y_test = load_data(args.dataset, args.run_id)
    print(f"{LOSS}: dataset={args.dataset} run_id={args.run_id} depth={args.depth} ansatz={args.ansatz} "
          f"maxiter={args.maxiter} warmup={args.warmup} | train/val/test = {len(X_train)}/{len(X_val)}/{len(X_test)}")
    print(f"Loaded shared_init_theta from: {init_file}  (shape={init_theta.shape})")

    tqfm = TrainableQuantumFeatureMap(depth=args.depth, type_ansatz=args.ansatz, type_loss=LOSS,
                                      warmup_iterations=args.warmup)
    start = time.time()
    tqfm.fit(X_train, y_train, X_val, y_val, optimizer=COBYLA(maxiter=args.maxiter), init_theta=init_theta.copy())
    training_time = time.time() - start

    with open(f"{args.results_dir}/tqfm_{LOSS}_{tag}_iter{args.maxiter}_run{args.run_id}.pkl", 'wb') as f:
        pickle.dump(tqfm, f)
    np.save(f"{args.results_dir}/shared_init_theta_{tag}_run{args.run_id}.npy", init_theta)

    # Same evaluation as the other scripts: SVC on the train+val kernel at best_params, C by GridSearchCV
    test_acc = train_acc = None
    if tqfm.best_params is not None:
        train_acc = tqfm.train_accuracy_history[-1] if tqfm.train_accuracy_history else None
        X_train_val = np.concatenate([X_train, X_val], axis=0)
        y_train_val = np.concatenate([y_train, y_val], axis=0)
        kernel_train_val = KernelMatrix.compute_kernel_matrix_with_inner_products(
            X_train_val, X_train_val, tqfm.best_params, tqfm.circuit)
        kernel_test = KernelMatrix.compute_kernel_matrix_with_inner_products(
            X_test, X_train_val, tqfm.best_params, tqfm.circuit)
        _, test_acc, _, best_c = ClassicalClassifier.evaluate_model(kernel_train_val, kernel_test, y_train_val, y_test)
        print(f"{LOSS} | time {training_time:.1f}s | test acc {test_acc:.4f} | best C {best_c}")
    else:
        print(f"{LOSS} | best_params is None (maxiter too small for the warmup?)")

    timing_data = {
        'total_parallel_time': training_time,
        'individual_training_times': {LOSS: training_time},
        'test_accuracies': {LOSS: test_acc},
        'train_accuracies': {LOSS: train_acc},
        'configuration': {
            'dataset': args.dataset,
            'run_id': args.run_id,
            'depth': args.depth,
            'type_ansatz': args.ansatz,
            'optimizer_name': 'COBYLA',
            'maxiter': args.maxiter,
            'warmup_iterations': args.warmup,
            'n_train': len(X_train),
            'n_val': len(X_val),
            'n_test': len(X_test),
            'init_theta_source': init_file,
        },
        'software': software_versions(),
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
    }
    with open(done_file, 'w') as f:  # written last: an interrupted run is redone on resubmission
        json.dump(timing_data, f, indent=2)
    print(f"Results saved in: {args.results_dir}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='TQFM training with the kernel-target alignment loss')
    parser.add_argument("--dataset", required=True, choices=list(DATASETS))
    parser.add_argument("--run_id", type=int, required=True)
    parser.add_argument("--depth", type=int, required=True)
    parser.add_argument("--ansatz", type=str, default="EfficientSU2")
    parser.add_argument("--maxiter", type=int, default=2000)
    parser.add_argument("--warmup", type=int, default=200)
    parser.add_argument("--results_dir", type=str, default=None,
                        help="default: <QFM_DIR>/results_losses_<dataset>_kta")
    parser.add_argument("--init_theta_source_dir", type=str, default=None,
                        help="default: <QFM_DIR>/results_losses_<dataset> (saved by the main runs)")
    parser.add_argument("--overwrite", action="store_true",
                        help="rerun even if results for this run and depth already exist")
    args = parser.parse_args()
    args.results_dir = args.results_dir or f"{QFM_DIR}/results_losses_{args.dataset}_kta"
    args.init_theta_source_dir = args.init_theta_source_dir or f"{QFM_DIR}/results_losses_{args.dataset}"
    main(args)
