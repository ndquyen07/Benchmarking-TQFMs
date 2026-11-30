"""
Shared training driver of the *_from_Eff wrapper scripts (the wrappers load the data and pick the losses).

RECONSTRUCTED: the original module exists only on the quantumlab.vn cluster, which is unreachable during its
maintenance. This version follows parallel_losses_moon_from_Eff.py (same training and evaluation code) behind the
interface the wrappers use: add_common_cli_args, config_from_args, run_parallel_training.

  - Exact statevector simulation, or with --shots the shot-based ShotTrainableQuantumFeatureMap on a Qiskit Aer
    sampler with the noise model of src.shot_simulation.create_noise_model (--depol_1q, --depol_2q, --readout_error,
    optionally --t1/--t2).
  - Training starts from shared_init_theta_depth<d>_ansatz<a>_run<r>.npy in --init_theta_source_dir; one process
    per loss.
  - Test accuracy: SVC on the train+val kernel at best_params (shot-estimated with the model's sampler for shot
    runs), C by 5-fold GridSearchCV (src.classifier.ClassicalClassifier.evaluate_model).
  - Output in --results_dir: tqfm_<loss>_depth<d>_ansatz<a>_iter<maxiter>_run<r>.pkl, a copy of the initial theta,
    training_times_depth<d>_ansatz<a>_run<r>.json (written last; the keys of the original plus a few more).
"""
import json
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence

import numpy as np

LOSS_FUNCTIONS = ["pre_determine_inner", "hilbert_schmidt", "log_likelihood_macro"]  # default set
VALID_LOSSES = LOSS_FUNCTIONS + ["kernel_target_alignment"]  # KTA only when asked for (e.g. *_kta_from_Eff.py)
VALID_ANSATZ = ["Universal", "RealAmplitudes", "EfficientSU2"]
VALID_OPTIMIZERS = ["COBYLA", "SPSA", "ADAM"]


@dataclass
class TrainingConfig:
    """Configuration for TQFM training."""
    run_id: int = 0
    depth: int = 1
    type_ansatz: str = "RealAmplitudes"
    optimizer_name: str = "COBYLA"
    maxiter: int = 1000
    warmup_iterations: int = 200
    n_train: int = 100
    n_val: int = 50
    n_test: int = 100
    results_dir: str = ""
    init_theta_source_dir: str = ""
    losses: tuple = tuple(LOSS_FUNCTIONS)
    shots: Optional[int] = None  # None: exact statevector simulation; N: shot-based (Qiskit Aer), N shots
    depol_1q: float = 0.0
    depol_2q: float = 0.0
    readout_error: float = 0.0
    t1: Optional[float] = None
    t2: Optional[float] = None
    hs_estimator: str = "all_pairs"  # shot-based DL loss: every ordered pair, or 'upper' (no repeated circuits)

    @property
    def noise(self) -> Dict[str, Any]:
        return {'depol_1q': self.depol_1q, 'depol_2q': self.depol_2q, 'readout_error': self.readout_error,
                't1': self.t1, 't2': self.t2}

    def validate(self):
        checks = [
            (self.depth >= 1, "depth must be >= 1"),
            (self.maxiter >= 1, "maxiter must be >= 1"),
            (0 <= self.warmup_iterations < self.maxiter, "warmup_iterations must be in [0, maxiter)"),
            (self.type_ansatz in VALID_ANSATZ, f"ansatz must be one of {VALID_ANSATZ}"),
            (self.optimizer_name in VALID_OPTIMIZERS, f"optimizer must be one of {VALID_OPTIMIZERS}"),
            (min(self.n_train, self.n_val, self.n_test) >= 10, "n_train, n_val and n_test must be >= 10"),
            (len(self.losses) > 0 and all(loss in VALID_LOSSES for loss in self.losses),
             f"losses must be in {VALID_LOSSES}"),
            (self.shots is None or self.shots >= 1, "shots must be >= 1"),
            (self.shots is not None or not any(v for v in self.noise.values()), "noise parameters need shots"),
            (self.hs_estimator in ("all_pairs", "upper"), "hs_estimator must be all_pairs or upper"),
            (bool(self.results_dir) and bool(self.init_theta_source_dir), "results_dir and init_theta_source_dir needed"),
        ]
        for condition, message in checks:
            if not condition:
                raise ValueError(message)


def add_common_cli_args(parser, n_train: int = 100, n_val: int = 50, n_test: int = 100,
                        results_dir: Optional[str] = None, init_theta_source_dir: Optional[str] = None) -> None:
    parser.add_argument("--run_id", type=int, default=0)
    parser.add_argument("--depth", type=int, default=1)
    parser.add_argument("--ansatz", type=str, default="RealAmplitudes")
    parser.add_argument("--optimizer", type=str, default="COBYLA")
    parser.add_argument("--maxiter", type=int, default=1000)
    parser.add_argument("--warmup", type=int, default=200)
    parser.add_argument("--n_train", type=int, default=n_train)
    parser.add_argument("--n_val", type=int, default=n_val)
    parser.add_argument("--n_test", type=int, default=n_test)
    parser.add_argument("--results_dir", type=str, default=results_dir)
    parser.add_argument("--init_theta_source_dir", type=str, default=init_theta_source_dir)
    parser.add_argument("--shots", type=int, default=None,
                        help="shot-based simulation with this many shots (default: exact statevector)")
    parser.add_argument("--depol_1q", type=float, default=0.0, help="1-qubit depolarizing error (needs --shots)")
    parser.add_argument("--depol_2q", type=float, default=0.0, help="2-qubit depolarizing error (needs --shots)")
    parser.add_argument("--readout_error", type=float, default=0.0, help="readout bit-flip probability (needs --shots)")
    parser.add_argument("--t1", type=float, default=None, help="thermal relaxation T1 in seconds (needs --shots)")
    parser.add_argument("--t2", type=float, default=None, help="thermal relaxation T2 in seconds (default: T1)")
    parser.add_argument("--hs_estimator", choices=["all_pairs", "upper"], default="all_pairs",
                        help="shot-based DL loss: every ordered pair, or the pairs a < b plus the diagonal (needs --shots)")


def config_from_args(args, default_results_dir: Optional[str] = None,
                     default_init_dir: Optional[str] = None) -> TrainingConfig:
    return TrainingConfig(
        run_id=args.run_id, depth=args.depth, type_ansatz=args.ansatz, optimizer_name=args.optimizer,
        maxiter=args.maxiter, warmup_iterations=args.warmup,
        n_train=args.n_train, n_val=args.n_val, n_test=args.n_test,
        results_dir=args.results_dir or default_results_dir,
        init_theta_source_dir=args.init_theta_source_dir or default_init_dir,
        shots=args.shots, depol_1q=args.depol_1q, depol_2q=args.depol_2q, readout_error=args.readout_error,
        t1=args.t1, t2=args.t2, hs_estimator=args.hs_estimator,
    )


def create_optimizer(name: str, maxiter: int):
    from qiskit_algorithms.optimizers import ADAM, COBYLA, SPSA
    optimizers = {
        "COBYLA": lambda: COBYLA(maxiter=maxiter),
        "SPSA": lambda: SPSA(maxiter=maxiter, learning_rate=0.05, perturbation=0.01),
        "ADAM": lambda: ADAM(maxiter=maxiter, lr=0.05),
    }
    return optimizers[name]()


def train_single_loss(args: Dict[str, Any]) -> Dict[str, Any]:
    """Train one TQFM with one loss (run in a worker process)."""
    import multiprocessing as mp
    import traceback

    loss_type = args['loss_type']
    name = mp.current_process().name
    print(f"[{name}] Starting {loss_type} training", flush=True)
    try:
        if args['shots'] is None:
            from src.feature_map import TrainableQuantumFeatureMap
            tqfm = TrainableQuantumFeatureMap(depth=args['depth'], type_ansatz=args['type_ansatz'],
                                              type_loss=loss_type, warmup_iterations=args['warmup_iterations'])
        else:
            from src.feature_map_shots import ShotTrainableQuantumFeatureMap
            from src.shot_simulation import create_noise_model
            noise = {k: v for k, v in args['noise'].items() if v is not None}
            tqfm = ShotTrainableQuantumFeatureMap(depth=args['depth'], type_ansatz=args['type_ansatz'],
                                                  type_loss=loss_type, warmup_iterations=args['warmup_iterations'],
                                                  shots=args['shots'], noise_model=create_noise_model(**noise),
                                                  hs_estimator=args['hs_estimator'])

        start = time.time()
        tqfm.fit(args['X_train'], args['y_train'], args['X_val'], args['y_val'],
                 optimizer=create_optimizer(args['optimizer_name'], args['maxiter']),
                 init_theta=args['init_theta'].copy())
        training_time = time.time() - start
        print(f"[{name}] {loss_type} completed in {training_time:.2f}s", flush=True)

        model_filename = (f"{args['results_dir']}/tqfm_{loss_type}_depth{args['depth']}_ansatz{args['type_ansatz']}_"
                          f"iter{args['maxiter']}_run{args['run_id']}.pkl")
        with open(model_filename, 'wb') as f:
            pickle.dump(tqfm, f)
        print(f"[{name}] Saved to {model_filename}", flush=True)
        return {'loss_type': loss_type, 'tqfm': tqfm, 'training_time': training_time,
                'optimal_value': tqfm.optimal_value, 'success': True}
    except Exception as e:
        print(f"[{name}] Error in {loss_type}: {e}", flush=True)
        traceback.print_exc()
        return {'loss_type': loss_type, 'error': str(e), 'success': False}


def run_parallel_training(config: TrainingConfig, X_train, y_train, X_val, y_val, X_test, y_test,
                          loss_functions: Optional[Sequence[str]] = None):
    """Train every loss in parallel from the shared initial theta, then evaluate on the test set."""
    if loss_functions is not None:
        config.losses = tuple(loss_functions)
    config.validate()
    os.makedirs(config.results_dir, exist_ok=True)

    tag = f"depth{config.depth}_ansatz{config.type_ansatz}"
    init_theta_file = f"{config.init_theta_source_dir}/shared_init_theta_{tag}_run{config.run_id}.npy"
    if not os.path.exists(init_theta_file):
        raise FileNotFoundError(f"shared_init_theta file not found: {init_theta_file}")
    shared_init_theta = np.load(init_theta_file)

    print(f"\n{'=' * 80}\nPARALLEL TRAINING CONFIGURATION\n{'=' * 80}")
    print(f"Run ID: {config.run_id} | depth {config.depth} | ansatz {config.type_ansatz} | {config.optimizer_name}, "
          f"maxiter {config.maxiter}, warmup {config.warmup_iterations}")
    print(f"Samples train/val/test: {len(X_train)}/{len(X_val)}/{len(X_test)} | losses: {', '.join(config.losses)}")
    print(f"Simulation: {'exact statevector' if config.shots is None else f'{config.shots} shots, noise {config.noise}'}")
    print(f"Init theta: {init_theta_file} (shape {shared_init_theta.shape})\n{'=' * 80}\n", flush=True)

    base_args = {'X_train': X_train, 'y_train': y_train, 'X_val': X_val, 'y_val': y_val,
                 'init_theta': shared_init_theta, 'depth': config.depth, 'type_ansatz': config.type_ansatz,
                 'optimizer_name': config.optimizer_name, 'maxiter': config.maxiter,
                 'warmup_iterations': config.warmup_iterations, 'results_dir': config.results_dir,
                 'run_id': config.run_id, 'shots': config.shots, 'noise': config.noise,
                 'hs_estimator': config.hs_estimator}

    trained_models, training_times = {}, {}
    start = time.time()
    with ProcessPoolExecutor(max_workers=len(config.losses)) as executor:
        futures = {executor.submit(train_single_loss, {**base_args, 'loss_type': loss}): loss for loss in config.losses}
        for future in as_completed(futures):
            result = future.result()
            if result['success']:
                trained_models[result['loss_type']] = result['tqfm']
                training_times[result['loss_type']] = result['training_time']
                print(f"OK  {result['loss_type']:25} | optimal={result['optimal_value']:.6f} | "
                      f"time={result['training_time']:.2f}s", flush=True)
            else:
                print(f"ERR {result['loss_type']:25} | FAILED: {result.get('error', 'Unknown')}", flush=True)
    total_time = time.time() - start

    np.save(f"{config.results_dir}/shared_init_theta_{tag}_run{config.run_id}.npy", shared_init_theta)

    from src.classifier import ClassicalClassifier
    from src.kernel_estimate import KernelMatrix
    X_tv, y_tv = np.concatenate([X_train, X_val]), np.concatenate([y_train, y_val])
    test_accuracies, train_accuracies, best_cs = {}, {}, {}
    for loss_type, tqfm in trained_models.items():
        if tqfm.best_params is None:
            print(f"ERR {loss_type:25} | skipped (best_params is None)")
            test_accuracies[loss_type] = train_accuracies[loss_type] = None
            continue
        train_acc = tqfm.train_accuracy_history[-1] if tqfm.train_accuracy_history else None  # last checkpoint
        if config.shots is None:
            K_tv = KernelMatrix.compute_kernel_matrix_with_inner_products(X_tv, X_tv, tqfm.best_params, tqfm.circuit)
            K_te = KernelMatrix.compute_kernel_matrix_with_inner_products(X_test, X_tv, tqfm.best_params, tqfm.circuit)
        else:
            K_tv = KernelMatrix.compute_kernel_matrix_shots(X_tv, X_tv, tqfm.best_params, tqfm.circuit, sampler=tqfm.sampler)
            K_te = KernelMatrix.compute_kernel_matrix_shots(X_test, X_tv, tqfm.best_params, tqfm.circuit, sampler=tqfm.sampler)
        _, test_acc, _, best_c = ClassicalClassifier.evaluate_model(K_tv, K_te, y_tv, y_test)
        test_accuracies[loss_type], train_accuracies[loss_type], best_cs[loss_type] = test_acc, train_acc, best_c
        print(f"OK  {loss_type:25} | train acc {train_acc} | test acc {test_acc:.4f} | best C {best_c}", flush=True)

    from src.feature_map import FIDELITY_CLIP_MIN
    zero_fidelity_counts = {}
    for loss_type, tqfm in trained_models.items():
        history = np.array(getattr(tqfm, 'zero_fidelity_history', []))
        if history.size:
            zero_fidelity_counts[loss_type] = {
                'evaluations': len(history), 'samples_per_evaluation': len(tqfm.y_train),
                'zero_fidelities': int(history.sum()), 'evaluations_with_zero': int(np.sum(history.sum(axis=1) > 0)),
                'zero_fidelities_per_class': history.sum(axis=0).tolist()}

    timing_data = {
        'total_parallel_time': total_time,
        'individual_training_times': training_times,
        'test_accuracies': test_accuracies,
        'train_accuracies': train_accuracies,
        'best_C': best_cs,
        'configuration': {
            'run_id': config.run_id, 'depth': config.depth, 'type_ansatz': config.type_ansatz,
            'optimizer_name': config.optimizer_name, 'maxiter': config.maxiter,
            'warmup_iterations': config.warmup_iterations, 'shots': config.shots,
            'n_train': config.n_train, 'n_val': config.n_val, 'n_test': config.n_test,
            'init_theta_source': init_theta_file,
            'losses': list(config.losses), 'noise': config.noise, 'fidelity_clip_min': FIDELITY_CLIP_MIN,
            'hs_estimator': config.hs_estimator if 'hilbert_schmidt' in config.losses and config.shots else None,
            'class_patterns': {loss: None if getattr(t, 'class_patterns', None) is None  # DL/TA have no targets
                               else {str(int(k)): v for k, v in t.class_patterns.items()}
                               for loss, t in trained_models.items()},
            'driver': 'hpc/parallel_training.py (reconstructed)',
        },
        'zero_fidelity_counts': zero_fidelity_counts,
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
    }
    timing_filename = f"{config.results_dir}/training_times_{tag}_run{config.run_id}.json"
    with open(timing_filename, 'w') as f:
        json.dump(timing_data, f, indent=2)
    print(f"Training times saved to: {timing_filename} (total {total_time / 60:.1f} min)", flush=True)
    return trained_models, shared_init_theta, test_accuracies
