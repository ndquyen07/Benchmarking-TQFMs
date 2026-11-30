"""
Optimizer ablation: train the TQFM losses with SPSA instead of COBYLA for one (dataset, run, depth).

Same data, splits, saved shared_init_theta and test evaluation as the main runs, so the results pair
run by run with the COBYLA results. All losses of a run share one SPSA seed, i.e. the same sequence of
random perturbation directions. The budget counts loss evaluations as for COBYLA (maxiter = 2000):
calibrated SPSA calls the loss 50 times to calibrate, twice per iteration and once at the end.

By default SPSA calibrates its learning rate and perturbation (qiskit's default), which makes it invariant
to rescaling the loss. Passing --learning_rate and --perturbation gives fixed, uncalibrated steps instead.
Output: results_losses_<dataset>_spsa (or _spsa_fixed) with the same file layout as the main runs.
"""
import argparse
import json
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict

import numpy as np

from parallel_losses_kta import DATASETS, QFM_DIR, load_data, software_versions

LOSS_FUNCTIONS = ["pre_determine_inner", "hilbert_schmidt", "log_likelihood_macro"]
CALIBRATION_EVALS = 50  # qiskit_algorithms SPSA.calibrate: 25 steps x 2 evaluations


def spsa_maxiter(budget: int, calibrated: bool) -> int:
    """Iterations so that the loss is evaluated (about) `budget` times."""
    return (budget - 1 - (CALIBRATION_EVALS if calibrated else 0)) // 2


def train_single_loss(args: Dict[str, Any]) -> Dict[str, Any]:
    from qiskit_algorithms.optimizers import SPSA
    from qiskit_algorithms.utils import algorithm_globals
    from src.feature_map import TrainableQuantumFeatureMap

    loss_type = args['loss_type']
    algorithm_globals.random_seed = args['seed']  # same perturbation sequence for every loss of this run
    optimizer = SPSA(maxiter=args['maxiter'], learning_rate=args['learning_rate'], perturbation=args['perturbation'])
    tqfm = TrainableQuantumFeatureMap(depth=args['depth'], type_ansatz=args['ansatz'], type_loss=loss_type,
                                      warmup_iterations=args['warmup'])
    start = time.time()
    tqfm.fit(args['X_train'], args['y_train'], args['X_val'], args['y_val'],
             optimizer=optimizer, init_theta=args['init_theta'].copy())
    training_time = time.time() - start

    tqfm.optimizer = None  # the optimizer object is not needed with the results
    with open(f"{args['results_dir']}/tqfm_{loss_type}_{args['tag']}_iter{args['budget']}_run{args['run_id']}.pkl",
              'wb') as f:
        pickle.dump(tqfm, f)
    print(f"{loss_type}: {len(tqfm.loss_history)} loss evaluations in {training_time:.1f}s")
    return {'loss_type': loss_type, 'tqfm': tqfm, 'training_time': training_time}


def main(args):
    from src.classifier import ClassicalClassifier
    from src.kernel_estimate import KernelMatrix

    tag = f"depth{args.depth}_ansatz{args.ansatz}"
    done_file = f"{args.results_dir}/training_times_{tag}_run{args.run_id}.json"
    if os.path.exists(done_file) and not args.overwrite:
        print(f"Skipping: {done_file} already exists (use --overwrite to rerun)")
        return
    os.makedirs(args.results_dir, exist_ok=True)

    calibrated = args.learning_rate is None
    maxiter = spsa_maxiter(args.budget, calibrated)
    seed = args.seed if args.seed is not None else 1000 * args.run_id + args.depth
    init_file = f"{args.init_theta_source_dir}/shared_init_theta_{tag}_run{args.run_id}.npy"
    init_theta = np.load(init_file)
    X_train, X_val, X_test, y_train, y_val, y_test = load_data(args.dataset, args.run_id)
    print(f"SPSA ({'calibrated' if calibrated else f'lr={args.learning_rate}, perturbation={args.perturbation}'}): "
          f"dataset={args.dataset} run_id={args.run_id} depth={args.depth} maxiter={maxiter} seed={seed} "
          f"| train/val/test = {len(X_train)}/{len(X_val)}/{len(X_test)}")
    print(f"Loaded shared_init_theta from: {init_file}  (shape={init_theta.shape})")

    base = {'depth': args.depth, 'ansatz': args.ansatz, 'warmup': args.warmup, 'maxiter': maxiter,
            'budget': args.budget, 'seed': seed, 'learning_rate': args.learning_rate,
            'perturbation': args.perturbation, 'results_dir': args.results_dir, 'tag': tag, 'run_id': args.run_id,
            'X_train': X_train, 'y_train': y_train, 'X_val': X_val, 'y_val': y_val, 'init_theta': init_theta}
    start = time.time()
    with ProcessPoolExecutor(max_workers=len(args.losses)) as executor:
        results = list(executor.map(train_single_loss, [{**base, 'loss_type': l} for l in args.losses]))
    total_time = time.time() - start
    np.save(f"{args.results_dir}/shared_init_theta_{tag}_run{args.run_id}.npy", init_theta)

    # Same evaluation as the main runs: SVC on the train+val kernel at best_params, C by GridSearchCV
    X_train_val = np.concatenate([X_train, X_val], axis=0)
    y_train_val = np.concatenate([y_train, y_val], axis=0)
    test_accuracies, train_accuracies, n_evals = {}, {}, {}
    for r in results:
        loss_type, tqfm = r['loss_type'], r['tqfm']
        n_evals[loss_type] = len(tqfm.loss_history)
        if tqfm.best_params is None:
            test_accuracies[loss_type] = train_accuracies[loss_type] = None
            continue
        train_accuracies[loss_type] = tqfm.train_accuracy_history[-1] if tqfm.train_accuracy_history else None
        kernel_train_val = KernelMatrix.compute_kernel_matrix_with_inner_products(
            X_train_val, X_train_val, tqfm.best_params, tqfm.circuit)
        kernel_test = KernelMatrix.compute_kernel_matrix_with_inner_products(
            X_test, X_train_val, tqfm.best_params, tqfm.circuit)
        _, test_acc, _, best_c = ClassicalClassifier.evaluate_model(kernel_train_val, kernel_test, y_train_val, y_test)
        test_accuracies[loss_type] = test_acc
        print(f"{loss_type:25} | test acc {test_acc:.4f} | best C {best_c}")

    timing_data = {
        'total_parallel_time': total_time,
        'individual_training_times': {r['loss_type']: r['training_time'] for r in results},
        'test_accuracies': test_accuracies,
        'train_accuracies': train_accuracies,
        'configuration': {
            'dataset': args.dataset,
            'run_id': args.run_id,
            'depth': args.depth,
            'type_ansatz': args.ansatz,
            'optimizer_name': 'SPSA',
            'spsa_calibrated': calibrated,
            'spsa_learning_rate': args.learning_rate,
            'spsa_perturbation': args.perturbation,
            'spsa_maxiter': maxiter,
            'spsa_seed': seed,
            'loss_evaluation_budget': args.budget,
            'loss_evaluations': n_evals,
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
    parser = argparse.ArgumentParser(description='TQFM training with SPSA (optimizer ablation)')
    parser.add_argument("--dataset", required=True, choices=list(DATASETS))
    parser.add_argument("--run_id", type=int, required=True)
    parser.add_argument("--depth", type=int, required=True)
    parser.add_argument("--ansatz", type=str, default="EfficientSU2")
    parser.add_argument("--budget", type=int, default=2000, help="loss evaluations, as COBYLA's maxiter")
    parser.add_argument("--warmup", type=int, default=200)
    parser.add_argument("--losses", type=str, default=",".join(LOSS_FUNCTIONS),
                        help="comma-separated loss keys (kernel_target_alignment needs the updated src/)")
    parser.add_argument("--learning_rate", type=float, default=None, help="fixed SPSA learning rate (default: calibrated)")
    parser.add_argument("--perturbation", type=float, default=None, help="fixed SPSA perturbation (with --learning_rate)")
    parser.add_argument("--seed", type=int, default=None, help="SPSA seed (default: 1000 * run_id + depth)")
    parser.add_argument("--results_dir", type=str, default=None,
                        help="default: <QFM_DIR>/results_losses_<dataset>_spsa (or _spsa_fixed)")
    parser.add_argument("--init_theta_source_dir", type=str, default=None,
                        help="default: <QFM_DIR>/results_losses_<dataset> (saved by the main runs)")
    parser.add_argument("--overwrite", action="store_true",
                        help="rerun even if results for this run and depth already exist")
    args = parser.parse_args()
    if (args.learning_rate is None) != (args.perturbation is None):
        parser.error("--learning_rate and --perturbation must be given together")
    args.losses = [l.strip() for l in args.losses.split(',') if l.strip()]
    suffix = '_spsa' if args.learning_rate is None else '_spsa_fixed'
    args.results_dir = args.results_dir or f"{QFM_DIR}/results_losses_{args.dataset}{suffix}"
    args.init_theta_source_dir = args.init_theta_source_dir or f"{QFM_DIR}/results_losses_{args.dataset}"
    main(args)
