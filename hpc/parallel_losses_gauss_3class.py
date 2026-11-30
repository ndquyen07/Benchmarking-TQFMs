"""
Parallel training of TQFM with multiple loss functions.
Refactored for better maintainability and efficiency.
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
    results_dir: str = "/data/ndquyen/qfm/results_losses_gaussian_new_init"
    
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


def create_circuit(ansatz_type: str, num_qubits: int, depth: int) -> ParametrizedCircuit:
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
        # Create TQFM
        tqfm = TrainableQuantumFeatureMap(
            depth=args['depth'],
            type_ansatz=args['type_ansatz'],
            type_loss=loss_type,
            warmup_iterations=args['warmup_iterations']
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
    
    Args:
        config: TrainingConfig object, or pass parameters as kwargs
        
    Returns:
        Tuple of (trained_models_dict, shared_init_theta)
    """
    # Create config from kwargs if not provided
    if config is None:
        config = TrainingConfig(**kwargs)
    
    config.validate()
    
    # Setup
    os.makedirs(config.results_dir, exist_ok=True)
    
    # Generate data - total samples = n_train + n_val + n_test
    n_total = config.n_train + config.n_val + config.n_test
    X_all, y_all = make_gaussian_quantiles(mean=None, cov=1.0, n_samples=n_total, n_features=2, n_classes=3, random_state=config.run_id)
    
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

    # Create circuit to determine parameter count
    circuit = create_circuit(config.type_ansatz, X_train.shape[1], config.depth)
    num_params = len(circuit.parameters) - X_train.shape[1]
    # Seeded by (run_id, depth) so every run is reproducible
    rng = np.random.default_rng([config.run_id, config.depth])
    shared_init_theta = rng.uniform(-np.pi, np.pi, num_params)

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
    print(f"Loss functions:      {len(LOSS_FUNCTIONS)}")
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
        'run_id': config.run_id
    }
    
    training_args = [
        {**base_args, 'loss_type': loss} for loss in LOSS_FUNCTIONS
    ]

    # Parallel training
    trained_models = {}
    training_times = {}
    start_time = time.time()
    
    import multiprocessing as mp
    num_workers = min(len(LOSS_FUNCTIONS), mp.cpu_count())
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

    # Save shared initial theta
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
            
            # Compute kernel matrices using combined train+val data
            kernel_train_val = KernelMatrix.compute_kernel_matrix_with_inner_products(
                X_train_val, X_train_val, tqfm.best_params, tqfm.circuit
            )
            kernel_test = KernelMatrix.compute_kernel_matrix_with_inner_products(
                X_test, X_train_val, tqfm.best_params, tqfm.circuit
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
            'n_test': config.n_test
        },
        'software': software_versions(),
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
    print(f"Successful:          {len(trained_models)}/{len(LOSS_FUNCTIONS)}")
    print(f"Results saved in:    {config.results_dir}/")
    print(f"\nTest Accuracy Summary:")
    for loss_type in LOSS_FUNCTIONS:
        if loss_type in test_accuracies and test_accuracies[loss_type] is not None:
            print(f"  {loss_type:25} | {test_accuracies[loss_type]*100:.2f}%")
        else:
            print(f"  {loss_type:25} | N/A")
    print(f"{'='*80}\n")

    return trained_models, shared_init_theta, test_accuracies


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description='Parallel TQFM training with multiple loss functions'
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
    parser.add_argument("--results_dir", type=str, default=TrainingConfig.results_dir)
    parser.add_argument("--overwrite", action="store_true",
                        help="rerun even if results for this run and depth already exist")
    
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
        results_dir=args.results_dir
    )

    done_file = (f"{config.results_dir}/training_times_"
                 f"depth{config.depth}_ansatz{config.type_ansatz}_run{config.run_id}.json")
    if os.path.exists(done_file) and not args.overwrite:
        print(f"Skipping: {done_file} already exists (use --overwrite to rerun)")
    else:
        main_parallel(config)
