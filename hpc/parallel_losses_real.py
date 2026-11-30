"""
Train the TQFM with the four losses (ML, DL, LLL, KTA) in parallel for one (dataset, run, #Layers) on real data:
breast cancer (4 qubits) and Fashion-MNIST T-shirt/top vs Trouser (6 qubits).

Data per run: a stratified random sample of n_train / n_val / n_test points drawn with random_state = run_id
(breast cancer: from the 569 samples; Fashion-MNIST: train and val from the official training set, test from the
official test set, see prepare_fashion_mnist.py). Features: StandardScaler -> PCA to one component per qubit ->
MinMaxScaler(-1, 1), all fitted on the training points of the run. The four losses share one initial theta seeded by
(run_id, depth), as in the main runs, and the test evaluation is the same (SVC on the train+val kernel at best_params).

The class density matrices of every loss evaluation (tqfm.rhos) take 2 x 4^n complex numbers each, 256 MB per run at
6 qubits, so only every --rho_stride-th evaluation (default 50) and the last one are kept; tqfm.rho_indices lists
which. The overlaps, distances and purities (pairwise_overlaps, ...) are kept for every evaluation.
"""
import argparse
import json
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any, Dict

import numpy as np

QFM_DIR = '/data/ndquyen/qfm'
LOSS_FUNCTIONS = ['pre_determine_inner', 'hilbert_schmidt', 'log_likelihood_macro', 'kernel_target_alignment']
DATASETS = {'breast_cancer': 4, 'fashion_mnist': 6}  # number of qubits = PCA components
FASHION_MNIST_FILE = f'{QFM_DIR}/data/fashion_mnist_0vs1.npz'


def software_versions() -> Dict[str, str]:
    """Versions that affect the optimization trajectory (COBYLA comes from scipy)."""
    import platform
    import qiskit
    import qiskit_algorithms
    import scipy
    import sklearn
    return {'python': platform.python_version(), 'numpy': np.__version__, 'scipy': scipy.__version__,
            'scikit-learn': sklearn.__version__, 'qiskit': qiskit.__version__,
            'qiskit_algorithms': qiskit_algorithms.__version__}


def load_data(dataset: str, run_id: int, n_train: int, n_val: int, n_test: int, fashion_mnist_file: str):
    from sklearn.decomposition import PCA
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import MinMaxScaler, StandardScaler

    if dataset == 'breast_cancer':
        from sklearn.datasets import load_breast_cancer
        X, y = load_breast_cancer(return_X_y=True)
        X_pool, X_test, y_pool, y_test = train_test_split(X, y, test_size=n_test, stratify=y, random_state=run_id)
    else:
        data = np.load(fashion_mnist_file)
        X_pool, y_pool = data['X_train'].astype(float), data['y_train']
        X_test, _, y_test, _ = train_test_split(data['X_test'].astype(float), data['y_test'], train_size=n_test,
                                                stratify=data['y_test'], random_state=run_id)
    X_train, X_val, y_train, y_val = train_test_split(X_pool, y_pool, train_size=n_train, test_size=n_val,
                                                      stratify=y_pool, random_state=run_id)
    features = make_pipeline(StandardScaler(), PCA(n_components=DATASETS[dataset], svd_solver='full'),
                             MinMaxScaler(feature_range=(-1, 1)))
    X_train = features.fit_transform(X_train)
    return X_train, features.transform(X_val), features.transform(X_test), y_train, y_val, y_test


def train_single_loss(args: Dict[str, Any]) -> Dict[str, Any]:
    from qiskit_algorithms.optimizers import COBYLA
    from src.feature_map import TrainableQuantumFeatureMap

    loss_type = args['loss_type']
    try:
        tqfm = TrainableQuantumFeatureMap(depth=args['depth'], type_ansatz=args['ansatz'], type_loss=loss_type,
                                          warmup_iterations=args['warmup'])
        start = time.time()
        tqfm.fit(args['X_train'], args['y_train'], args['X_val'], args['y_val'],
                 optimizer=COBYLA(maxiter=args['maxiter']), init_theta=args['init_theta'].copy())
        training_time = time.time() - start

        kept = sorted(set(range(0, len(tqfm.rhos), args['rho_stride'])) | {len(tqfm.rhos) - 1})
        tqfm.rhos = [tqfm.rhos[k] for k in kept]
        tqfm.rho_indices = np.array(kept)  # loss evaluations whose density matrices are kept
        tqfm.optimizer = None
        with open(f"{args['results_dir']}/tqfm_{loss_type}_{args['tag']}_iter{args['maxiter']}_run{args['run_id']}.pkl",
                  'wb') as f:
            pickle.dump(tqfm, f)
        print(f"{loss_type}: {len(tqfm.loss_history)} loss evaluations in {training_time:.1f}s")
        return {'loss_type': loss_type, 'tqfm': tqfm, 'training_time': training_time}
    except Exception as exc:
        import traceback
        traceback.print_exc()
        return {'loss_type': loss_type, 'error': repr(exc)}


def main(args):
    from src.classifier import ClassicalClassifier
    from src.kernel_estimate import KernelMatrix
    from src.paramertrized_circuit import ParametrizedCircuit

    tag = f"depth{args.depth}_ansatz{args.ansatz}"
    os.makedirs(args.results_dir, exist_ok=True)
    X_train, X_val, X_test, y_train, y_val, y_test = load_data(
        args.dataset, args.run_id, args.n_train, args.n_val, args.n_test, args.fashion_mnist_file)
    num_qubits = X_train.shape[1]
    circuit = getattr(ParametrizedCircuit, f'{args.ansatz}_circuit')(num_qubits, args.depth)
    rng = np.random.default_rng([args.run_id, args.depth])  # same seeding as the main runs
    init_theta = rng.uniform(-np.pi, np.pi, len(circuit.parameters) - num_qubits)
    np.save(f"{args.results_dir}/shared_init_theta_{tag}_run{args.run_id}.npy", init_theta)
    print(f"dataset={args.dataset} run_id={args.run_id} depth={args.depth} qubits={num_qubits} "
          f"params={len(init_theta)} | train/val/test = {len(X_train)}/{len(X_val)}/{len(X_test)} "
          f"| class counts train {np.bincount(y_train)}")

    base = {'X_train': X_train, 'y_train': y_train, 'X_val': X_val, 'y_val': y_val, 'init_theta': init_theta,
            'depth': args.depth, 'ansatz': args.ansatz, 'maxiter': args.maxiter, 'warmup': args.warmup,
            'results_dir': args.results_dir, 'run_id': args.run_id, 'tag': tag, 'rho_stride': args.rho_stride}
    trained, times = {}, {}
    start = time.time()
    with ProcessPoolExecutor(max_workers=len(LOSS_FUNCTIONS)) as executor:
        futures = [executor.submit(train_single_loss, {**base, 'loss_type': loss}) for loss in LOSS_FUNCTIONS]
        for future in as_completed(futures):
            result = future.result()
            if 'tqfm' in result:
                trained[result['loss_type']] = result['tqfm']
                times[result['loss_type']] = result['training_time']
            else:
                print(f"{result['loss_type']}: FAILED {result['error']}")
    total_time = time.time() - start

    X_train_val = np.concatenate([X_train, X_val], axis=0)
    y_train_val = np.concatenate([y_train, y_val], axis=0)
    test_accuracies, train_accuracies = {}, {}
    for loss_type in LOSS_FUNCTIONS:
        tqfm = trained.get(loss_type)
        if tqfm is None or tqfm.best_params is None:
            test_accuracies[loss_type] = train_accuracies[loss_type] = None
            continue
        kernel_train_val = KernelMatrix.compute_kernel_matrix_with_inner_products(
            X_train_val, X_train_val, tqfm.best_params, tqfm.circuit)
        kernel_test = KernelMatrix.compute_kernel_matrix_with_inner_products(
            X_test, X_train_val, tqfm.best_params, tqfm.circuit)
        _, test_acc, _, best_c = ClassicalClassifier.evaluate_model(kernel_train_val, kernel_test, y_train_val, y_test)
        test_accuracies[loss_type] = test_acc
        train_accuracies[loss_type] = tqfm.train_accuracy_history[-1] if tqfm.train_accuracy_history else None
        print(f"{loss_type:25} | test acc {test_acc:.4f} | best C {best_c} | time {times[loss_type]:.0f}s")

    if len(trained) < len(LOSS_FUNCTIONS):
        raise SystemExit('not all losses finished; no training_times file written, so the task is redone on resubmission')
    timing_data = {
        'total_parallel_time': total_time,
        'individual_training_times': times,
        'test_accuracies': test_accuracies,
        'train_accuracies': train_accuracies,
        'configuration': {
            'dataset': args.dataset, 'run_id': args.run_id, 'depth': args.depth, 'type_ansatz': args.ansatz,
            'num_qubits': num_qubits, 'optimizer_name': 'COBYLA', 'maxiter': args.maxiter,
            'warmup_iterations': args.warmup, 'n_train': len(X_train), 'n_val': len(X_val), 'n_test': len(X_test),
            'features': 'StandardScaler -> PCA -> MinMaxScaler(-1, 1), fitted on the training points',
            'rho_stride': args.rho_stride,
        },
        'software': software_versions(),
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
    }
    with open(f"{args.results_dir}/training_times_{tag}_run{args.run_id}.json", 'w') as f:  # written last
        json.dump(timing_data, f, indent=2)
    print(f"Results saved in: {args.results_dir}/ (total {total_time:.0f}s)")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='TQFM with four losses on breast cancer / Fashion-MNIST')
    parser.add_argument('--dataset', required=True, choices=list(DATASETS))
    parser.add_argument('--run_id', type=int, required=True)
    parser.add_argument('--depth', type=int, required=True)
    parser.add_argument('--ansatz', default='EfficientSU2')
    parser.add_argument('--maxiter', type=int, default=2000)
    parser.add_argument('--warmup', type=int, default=200)
    parser.add_argument('--n_train', type=int, default=200)
    parser.add_argument('--n_val', type=int, default=100)
    parser.add_argument('--n_test', type=int, default=200)
    parser.add_argument('--rho_stride', type=int, default=50)
    parser.add_argument('--fashion_mnist_file', default=FASHION_MNIST_FILE)
    parser.add_argument('--results_dir', default=None, help='default: <QFM_DIR>/results_losses_<dataset>')
    parser.add_argument('--overwrite', action='store_true',
                        help='rerun even if results for this run and depth already exist')
    args = parser.parse_args()
    args.results_dir = args.results_dir or f'{QFM_DIR}/results_losses_{args.dataset}'
    done_file = f"{args.results_dir}/training_times_depth{args.depth}_ansatz{args.ansatz}_run{args.run_id}.json"
    if os.path.exists(done_file) and not args.overwrite:
        print(f'Skipping: {done_file} already exists (use --overwrite to rerun)')
    else:
        main(args)
