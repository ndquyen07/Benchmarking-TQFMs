"""
Parallel training of TQFM with multiple loss functions.
Uses shared_init_theta loaded from results_losses_gaussian folder
instead of generating a new random initialization.
"""
import numpy as np
import pickle
import time
import os
import json
from dataclasses import dataclass
from typing import Dict, List, Optional, Any
from concurrent.futures import ProcessPoolExecutor, as_completed

from sklearn.datasets import make_gaussian_quantiles
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from qiskit_algorithms.optimizers import COBYLA, SPSA, ADAM

from src.paramertrized_circuit import ParametrizedCircuit


def software_versions() -> Dict[str, str]:
    """Versions that affect the optimization trajectory (COBYLA comes from scipy)."""
    import platform
    import scipy
    import qiskit
    import qiskit_algorithms
    return {'python': platform.python_version(), 'numpy': np.__version__, 'scipy': scipy.__version__,
            'qiskit': qiskit.__version__, 'qiskit_algorithms': qiskit_algorithms.__version__}


# Configuration constants
LOSS_FUNCTIONS = ["pre_determine_inner", "hilbert_schmidt", "log_likelihood_macro"]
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
    n_train: int = 200
    n_val: int = 100
    n_test: int = 200
    results_dir: str = "/data/ndquyen/qfm/results_losses_gaussian"
    init_theta_source_dir: str = "/data/ndquyen/qfm/results_losses_gaussian"
    losses: tuple = tuple(LOSS_FUNCTIONS)
    shots: Optional[int] = None  # None: exact statevector simulation; N: shot-based (Qiskit Aer), N shots
    depol_1q: float = 0.0
    depol_2q: float = 0.0
    readout_error: float = 0.0

    @property
    def noise(self) -> Dict[str, float]:
        return {'depol_1q': self.depol_1q, 'depol_2q': self.depol_2q, 'readout_error': self.readout_error}

    def validate(self):
        """Validate configuration parameters."""
        checks = [
            (self.depth >= 1, "depth must be >= 1"),
            (self.maxiter >= 1, "maxiter must be >= 1"),
            (self.warmup_iterations >= 0, "warmup_iterations must be >= 0"),
            (self.warmup_iterations < self.maxiter, "warmup_iterations must be < maxiter"),
            (self.type_ansatz in VALID_ANSATZ, f"ansatz must be one of {VALID_ANSATZ}"),
            (self.optimizer_name in VALID_OPTIMIZERS, f"optimizer must be one of {VALID_OPTIMIZERS}"),
            (self.n_train >= 10, "n_train must be >= 10"),
            (self.n_val >= 10, "n_val must be >= 10"),
            (self.n_test >= 10, "n_test must be >= 10"),
            (all(loss in LOSS_FUNCTIONS for loss in self.losses), f"losses must be in {LOSS_FUNCTIONS}"),
            (self.shots is None or self.shots >= 1, "shots must be >= 1"),
            (self.shots is not None or not any(self.noise.values()), "noise parameters need shots"),
        ]

        for condition, message in checks:
            if not condition:
                raise ValueError(message)


def create_optimizer(name: str, maxiter: int):
    """Factory function for creating optimizers."""
    optimizers = {
        "COBYLA": lambda: COBYLA(maxiter=maxiter),
        "SPSA": lambda: SPSA(maxiter=maxiter, learning_rate=0.05, perturbation=0.01),
        "ADAM": lambda: ADAM(maxiter=maxiter, lr=0.05)
    }
    return optimizers[name]()


def create_circuit(ansatz_type: str, num_qubits: int, depth: int):
    """Factory function for creating quantum circuits."""
    circuits = {
        "Universal": ParametrizedCircuit.Universal_circuit,
        "RealAmplitudes": ParametrizedCircuit.RealAmplitudes_circuit,
        "EfficientSU2": ParametrizedCircuit.EfficientSU2_circuit
    }
    return circuits[ansatz_type](num_qubits, depth)


def train_single_loss(args: Dict[str, Any]) -> Dict[str, Any]:
    """
    Train a single TQFM with specific loss function.
    Accepts dict to simplify multiprocessing parameter passing.

    Args:
        args: Dictionary containing all training parameters

    Returns:
        Dictionary with training results
    """
    # Import in subprocess (required for multiprocessing on Windows)
    from src.feature_map import TrainableQuantumFeatureMap
    import multiprocessing as mp

    loss_type = args['loss_type']
    process_name = mp.current_process().name

    print(f"[{process_name}] Starting {loss_type} training")

    try:
        # Create TQFM (exact statevector simulation, or shot-based when shots is set)
        if args['shots'] is None:
            tqfm = TrainableQuantumFeatureMap(
                depth=args['depth'],
                type_ansatz=args['type_ansatz'],
                type_loss=loss_type,
                warmup_iterations=args['warmup_iterations']
            )
        else:
            from src.feature_map_shots import ShotTrainableQuantumFeatureMap
            from src.shot_simulation import create_noise_model
            tqfm = ShotTrainableQuantumFeatureMap(
                depth=args['depth'],
                type_ansatz=args['type_ansatz'],
                type_loss=loss_type,
                warmup_iterations=args['warmup_iterations'],
                shots=args['shots'],
                noise_model=create_noise_model(**args['noise'])
            )

        # Train
        start_time = time.time()
        optimizer = create_optimizer(args['optimizer_name'], args['maxiter'])
        tqfm.fit(
            args['X_train'], args['y_train'],
            args['X_val'], args['y_val'],
            optimizer=optimizer,
            init_theta=args['init_theta'].copy()
        )
        training_time = time.time() - start_time

        print(f"[{process_name}] {loss_type} completed in {training_time:.2f}s")

        # Save model
        model_filename = (
            f"{args['results_dir']}/tqfm_{loss_type}_"
            f"depth{args['depth']}_ansatz{args['type_ansatz']}_"
            f"iter{args['maxiter']}_run{args['run_id']}.pkl"
        )
        with open(model_filename, 'wb') as f:
            pickle.dump(tqfm, f)
        print(f"[{process_name}] Saved to {model_filename}")

        return {
            'loss_type': loss_type,
            'tqfm': tqfm,
            'training_time': training_time,
            'optimal_value': tqfm.optimal_value,
            'model_filename': model_filename,
            'success': True
        }

    except Exception as e:
        print(f"[{process_name}] Error in {loss_type}: {e}")
        import traceback
        traceback.print_exc()
        return {
            'loss_type': loss_type,
            'error': str(e),
            'success': False
        }


def main_parallel(config: Optional[TrainingConfig] = None, **kwargs) -> tuple:
    """
    Run TQFM training with multiple loss functions in parallel.
    Uses shared_init_theta loaded from init_theta_source_dir.

    Args:
        config: TrainingConfig object, or pass parameters as kwargs

    Returns:
        Tuple of (trained_models_dict, shared_init_theta, test_accuracies)
    """
    # Create config from kwargs if not provided
    if config is None:
        config = TrainingConfig(**kwargs)

    config.validate()

    # Setup
    os.makedirs(config.results_dir, exist_ok=True)

    # Generate data - total samples = n_train + n_val + n_test
    n_total = config.n_train + config.n_val + config.n_test
    X_all, y_all = make_gaussian_quantiles(
        mean=None, cov=1.0, n_samples=n_total, n_features=2, n_classes=3,
        random_state=config.run_id
    )

    # First split: separate test set
    X_temp, X_test, y_temp, y_test = train_test_split(
        X_all, y_all, test_size=config.n_test, random_state=42
    )
    # Second split: separate train and val from remaining data
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=config.n_val, random_state=42
    )

    # Scale the data
    scaler = MinMaxScaler(feature_range=(-1, 1))
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    # Load shared_init_theta from source directory
    init_theta_file = (
        f"{config.init_theta_source_dir}/shared_init_theta_"
        f"depth{config.depth}_ansatz{config.type_ansatz}_run{config.run_id}.npy"
    )
    if not os.path.exists(init_theta_file):
        raise FileNotFoundError(
            f"shared_init_theta file not found: {init_theta_file}\n"
            f"Make sure results_losses_gaussian contains the required .npy files."
        )
    shared_init_theta = np.load(init_theta_file)
    print(f"Loaded shared_init_theta from: {init_theta_file}  (shape={shared_init_theta.shape})")

    # Print configuration
    print(f"\n{'='*80}")
    print("PARALLEL TRAINING CONFIGURATION")
    print(f"{'='*80}")
    print(f"Run ID:              {config.run_id}")
    print(f"Depth:               {config.depth}")
    print(f"Ansatz:              {config.type_ansatz}")
    print(f"Optimizer:           {config.optimizer_name}")
    print(f"Max iterations:      {config.maxiter}")
    print(f"Warmup iterations:   {config.warmup_iterations}")
    print(f"Training samples:    {len(X_train)}")
    print(f"Validation samples:  {len(X_val)}")
    print(f"Test samples:        {len(X_test)}")
    print(f"Loss functions:      {', '.join(config.losses)}")
    print(f"Simulation:          "
          f"{'exact statevector' if config.shots is None else f'{config.shots} shots, noise {config.noise}'}")
    print(f"Init theta source:   {init_theta_file}")
    print(f"{'='*80}\n")

    # Prepare arguments for each loss function
    base_args = {
        'X_train': X_train, 'y_train': y_train,
        'X_val': X_val, 'y_val': y_val,
        'init_theta': shared_init_theta,
        'depth': config.depth,
        'type_ansatz': config.type_ansatz,
        'optimizer_name': config.optimizer_name,
        'maxiter': config.maxiter,
        'warmup_iterations': config.warmup_iterations,
        'results_dir': config.results_dir,
        'run_id': config.run_id,
        'shots': config.shots,
        'noise': config.noise
    }

    training_args = [
        {**base_args, 'loss_type': loss} for loss in config.losses
    ]

    # Parallel training
    trained_models = {}
    training_times = {}
    start_time = time.time()

    import multiprocessing as mp
    num_workers = min(len(config.losses), mp.cpu_count())
    print(f"Starting parallel training with {num_workers} workers...\n")

    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        # Submit all jobs
        future_to_loss = {
            executor.submit(train_single_loss, args): args['loss_type']
            for args in training_args
        }

        # Collect results
        for future in as_completed(future_to_loss):
            loss_type = future_to_loss[future]
            try:
                result = future.result()
                if result['success']:
                    trained_models[loss_type] = result['tqfm']
                    training_times[loss_type] = result['training_time']
                    print(f"✓ {loss_type:25} | optimal={result['optimal_value']:.6f} | "
                          f"time={result['training_time']:.2f}s")
                else:
                    print(f"✗ {loss_type:25} | FAILED: {result.get('error', 'Unknown')}")
            except Exception as exc:
                print(f"✗ {loss_type:25} | EXCEPTION: {exc}")

    total_time = time.time() - start_time

    # Save a copy of the loaded init_theta in the output directory for reference
    init_filename = (
        f"{config.results_dir}/shared_init_theta_"
        f"depth{config.depth}_ansatz{config.type_ansatz}_run{config.run_id}.npy"
    )
    np.save(init_filename, shared_init_theta)

    # Evaluate test accuracy for each trained model
    from src.kernel_estimate import KernelMatrix
    from src.classifier import ClassicalClassifier

    print(f"\n{'='*80}")
    print("EVALUATING TEST ACCURACY")
    print(f"{'='*80}")

    # Combine train and val for final evaluation
    X_train_val = np.concatenate([X_train, X_val], axis=0)
    y_train_val = np.concatenate([y_train, y_val], axis=0)

    test_accuracies = {}
    train_accuracies = {}

    for loss_type, tqfm in trained_models.items():
        if tqfm.best_params is not None:
            # Get train accuracy from training history (last value)
            train_acc = tqfm.train_accuracy_history[-1] if tqfm.train_accuracy_history else None

            # Compute kernel matrices using combined train+val data (shot runs: with the model's sampler)
            if config.shots is None:
                kernel_train_val = KernelMatrix.compute_kernel_matrix_with_inner_products(
                    X_train_val, X_train_val, tqfm.best_params, tqfm.circuit
                )
                kernel_test = KernelMatrix.compute_kernel_matrix_with_inner_products(
                    X_test, X_train_val, tqfm.best_params, tqfm.circuit
                )
            else:
                kernel_train_val = KernelMatrix.compute_kernel_matrix_shots(
                    X_train_val, X_train_val, tqfm.best_params, tqfm.circuit, sampler=tqfm.sampler
                )
                kernel_test = KernelMatrix.compute_kernel_matrix_shots(
                    X_test, X_train_val, tqfm.best_params, tqfm.circuit, sampler=tqfm.sampler
                )

            # Evaluate with SVC (GridSearchCV finds best C using train+val)
            _, test_acc, _, best_c = ClassicalClassifier.evaluate_model(
                kernel_train_val, kernel_test, y_train_val, y_test
            )

            test_accuracies[loss_type] = test_acc
            train_accuracies[loss_type] = train_acc

            train_acc_str = f"{train_acc*100:.2f}%" if train_acc is not None else "N/A"
            print(f"✓ {loss_type:25} | Train Acc: {train_acc_str} | "
                  f"Test Acc: {test_acc*100:.2f}% | Best C: {best_c}")
        else:
            print(f"✗ {loss_type:25} | Skipped (best_params is None)")
            test_accuracies[loss_type] = None
            train_accuracies[loss_type] = None

    # Shot runs: target outcomes never observed (p = 0, clipped to FIDELITY_CLIP_MIN in the log loss)
    from src.feature_map import FIDELITY_CLIP_MIN
    zero_fidelity_counts = {}
    for loss_type, tqfm in trained_models.items():
        history = np.array(getattr(tqfm, 'zero_fidelity_history', []))
        if history.size:
            zero_fidelity_counts[loss_type] = {
                'evaluations': len(history),
                'samples_per_evaluation': len(tqfm.y_train),
                'zero_fidelities': int(history.sum()),
                'evaluations_with_zero': int(np.sum(history.sum(axis=1) > 0)),
                'zero_fidelities_per_class': history.sum(axis=0).tolist(),
            }

    # Save training times and metadata
    timing_data = {
        'total_parallel_time': total_time,
        'individual_training_times': training_times,
        'test_accuracies': test_accuracies,
        'train_accuracies': train_accuracies,
        'configuration': {
            'run_id': config.run_id,
            'depth': config.depth,
            'type_ansatz': config.type_ansatz,
            'optimizer_name': config.optimizer_name,
            'maxiter': config.maxiter,
            'warmup_iterations': config.warmup_iterations,
            'n_train': config.n_train,
            'n_val': config.n_val,
            'n_test': config.n_test,
            'losses': list(config.losses),
            'shots': config.shots,
            'noise': config.noise,
            'fidelity_clip_min': FIDELITY_CLIP_MIN,
            'init_theta_source': init_theta_file
        },
        'software': software_versions(),
        'zero_fidelity_counts': zero_fidelity_counts,
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')
    }

    timing_filename = (
        f"{config.results_dir}/training_times_"
        f"depth{config.depth}_ansatz{config.type_ansatz}_run{config.run_id}.json"
    )
    with open(timing_filename, 'w') as f:
        json.dump(timing_data, f, indent=2)

    print(f"Training times saved to: {timing_filename}")

    # Summary
    print(f"\n{'='*80}")
    print("TRAINING SUMMARY")
    print(f"{'='*80}")
    print(f"Total time:          {total_time:.2f}s ({total_time/60:.2f} min)")
    print(f"Successful:          {len(trained_models)}/{len(config.losses)}")
    print(f"Results saved in:    {config.results_dir}/")
    print(f"\nTest Accuracy Summary:")
    for loss_type in config.losses:
        if loss_type in test_accuracies and test_accuracies[loss_type] is not None:
            print(f"  {loss_type:25} | {test_accuracies[loss_type]*100:.2f}%")
        else:
            print(f"  {loss_type:25} | N/A")
    print(f"{'='*80}\n")

    return trained_models, shared_init_theta, test_accuracies


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description='Parallel TQFM training with multiple loss functions (init from Eff results)'
    )
    parser.add_argument("--run_id", type=int, default=0)
    parser.add_argument("--depth", type=int, default=1)
    parser.add_argument("--ansatz", type=str, default="RealAmplitudes")
    parser.add_argument("--optimizer", type=str, default="COBYLA")
    parser.add_argument("--maxiter", type=int, default=1000)
    parser.add_argument("--warmup", type=int, default=200)
    parser.add_argument("--n_train", type=int, default=200)
    parser.add_argument("--n_val", type=int, default=100)
    parser.add_argument("--n_test", type=int, default=200)
    parser.add_argument("--results_dir", type=str,
                        default="/data/ndquyen/qfm/results_losses_gaussian")
    parser.add_argument("--init_theta_source_dir", type=str,
                        default="/data/ndquyen/qfm/results_losses_gaussian")
    parser.add_argument("--losses", nargs="+", default=LOSS_FUNCTIONS, choices=LOSS_FUNCTIONS)
    parser.add_argument("--shots", type=int, default=None,
                        help="shot-based simulation with this many shots (default: exact statevector)")
    parser.add_argument("--depol_1q", type=float, default=0.0, help="1-qubit depolarizing error (needs --shots)")
    parser.add_argument("--depol_2q", type=float, default=0.0, help="2-qubit depolarizing error (needs --shots)")
    parser.add_argument("--readout_error", type=float, default=0.0,
                        help="readout bit-flip probability (needs --shots)")

    args = parser.parse_args()

    config = TrainingConfig(
        run_id=args.run_id,
        depth=args.depth,
        type_ansatz=args.ansatz,
        optimizer_name=args.optimizer,
        maxiter=args.maxiter,
        warmup_iterations=args.warmup,
        n_train=args.n_train,
        n_val=args.n_val,
        n_test=args.n_test,
        results_dir=args.results_dir,
        init_theta_source_dir=args.init_theta_source_dir,
        losses=tuple(args.losses),
        shots=args.shots,
        depol_1q=args.depol_1q,
        depol_2q=args.depol_2q,
        readout_error=args.readout_error
    )

    main_parallel(config)
