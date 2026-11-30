"""
Parallel training of TQFM for Ansatz Ablation Study.
Comparing EfficientSU2 (CNOT) vs TwoLocal (CZ).
"""
import numpy as np
import pickle
import time
import os
import json
from dataclasses import dataclass
from typing import Dict, List, Optional, Any
from concurrent.futures import ProcessPoolExecutor, as_completed

from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from qiskit_algorithms.optimizers import COBYLA, SPSA, ADAM

from src.paramertrized_circuit import ParametrizedCircuit


# Configuration constants
ANSATZ_TYPES = ["TwoLocal", "EfficientSU2"] # So sánh CZ vs CNOT
VALID_OPTIMIZERS = ["COBYLA", "SPSA", "ADAM"]


@dataclass
class TrainingConfig:
    """Configuration for TQFM training."""
    run_id: int = 0
    depth: int = 2 # Nên để depth >= 2 để thấy rõ tác dụng của vướng víu
    loss_type: str = "log_likelihood_macro" # Cố định loss function
    optimizer_name: str = "COBYLA"
    maxiter: int = 1000
    warmup_iterations: int = 200
    n_train: int = 100
    n_val: int = 50
    n_test: int = 100
    results_dir: str = "/data/ndquyen/qfm/results_ablation_cnot_cz"
    
    def validate(self):
        """Validate configuration parameters."""
        checks = [
            (self.depth >= 1, "depth must be >= 1"),
            (self.maxiter >= 1, "maxiter must be >= 1"),
            (self.warmup_iterations >= 0, "warmup_iterations must be >= 0"),
            (self.warmup_iterations < self.maxiter, "warmup_iterations must be < maxiter"),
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


def create_circuit(ansatz_type: str, num_qubits: int, depth: int):
    """Factory function for creating quantum circuits."""
    circuits = {
        "Universal": ParametrizedCircuit.Universal_circuit,
        "RealAmplitudes": ParametrizedCircuit.RealAmplitudes_circuit,
        "EfficientSU2": ParametrizedCircuit.EfficientSU2_circuit,
        "TwoLocal": ParametrizedCircuit.TwoLocal_circuit # Đảm bảo mày có hàm này trong ParametrizedCircuit nhé
    }
    return circuits[ansatz_type](num_qubits, depth)


def train_single_ansatz(args: Dict[str, Any]) -> Dict[str, Any]:
    """
    Train a single TQFM with specific ansatz.
    """
    from src.feature_map import TrainableQuantumFeatureMap
    import multiprocessing as mp
    
    ansatz_type = args['type_ansatz']
    process_name = mp.current_process().name
    
    print(f"[{process_name}] Starting {ansatz_type} training")

    try:
        # Create TQFM
        tqfm = TrainableQuantumFeatureMap(
            depth=args['depth'],
            type_ansatz=ansatz_type,
            type_loss=args['loss_type'],
            warmup_iterations=args['warmup_iterations']
        )

        # Train
        start_time = time.time()
        optimizer = create_optimizer(args['optimizer_name'], args['maxiter'])
        tqfm.fit(
            args['X_train'], args['y_train'], 
            args['X_val'], args['y_val'],
            optimizer=optimizer,
            init_theta=args['init_theta'].copy() # Dùng chung init_theta
        )
        training_time = time.time() - start_time

        print(f"[{process_name}] {ansatz_type} completed in {training_time:.2f}s")

        # Save model
        model_filename = (
            f"{args['results_dir']}/tqfm_{args['loss_type']}_"
            f"depth{args['depth']}_ansatz{ansatz_type}_"
            f"iter{args['maxiter']}_run{args['run_id']}.pkl"
        )
        with open(model_filename, 'wb') as f:
            pickle.dump(tqfm, f)
        print(f"[{process_name}] Saved to {model_filename}")

        return {
            'ansatz_type': ansatz_type,
            'tqfm': tqfm,
            'training_time': training_time,
            'optimal_value': tqfm.optimal_value,
            'model_filename': model_filename,
            'success': True
        }

    except Exception as e:
        print(f"[{process_name}] Error in {ansatz_type}: {e}")
        import traceback
        traceback.print_exc()
        return {
            'ansatz_type': ansatz_type,
            'error': str(e),
            'success': False
        }


def main_parallel(config: Optional[TrainingConfig] = None, **kwargs) -> tuple:
    if config is None:
        config = TrainingConfig(**kwargs)
    
    config.validate()
    os.makedirs(config.results_dir, exist_ok=True)
    
    # Generate data
    n_total = config.n_train + config.n_val + config.n_test
    X_all, y_all = make_moons(n_samples=n_total, noise=0.15, random_state=config.run_id)
    
    X_temp, X_test, y_temp, y_test = train_test_split(X_all, y_all, test_size=config.n_test, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=config.n_val, random_state=42)

    # Scale the data (Rất quan trọng cho TQFM)
    scaler = MinMaxScaler(feature_range=(-1, 1))
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    # Vì TwoLocal (CZ) và EfficientSU2 (CNOT) có cùng cấu trúc tham số Ry, Rz
    # nên chúng có đúng cùng số lượng params. Ta tạo 1 mảng init_theta cho cả 2.
    circuit = create_circuit("EfficientSU2", X_train.shape[1], config.depth)
    num_params = len(circuit.parameters) - X_train.shape[1]
    shared_init_theta = np.random.uniform(-np.pi, np.pi, num_params)

    print(f"\n{'='*80}")
    print("PARALLEL ABLATION STUDY: CNOT vs CZ (EfficientSU2 vs TwoLocal)")
    print(f"{'='*80}")
    print(f"Loss type:           {config.loss_type}")
    print(f"Depth:               {config.depth}")
    print(f"Ansatzes:            {ANSATZ_TYPES}")
    print(f"Num Parameters:      {num_params}")
    print(f"{'='*80}\n")

    base_args = {
        'X_train': X_train, 'y_train': y_train,
        'X_val': X_val, 'y_val': y_val,
        'init_theta': shared_init_theta,
        'depth': config.depth,
        'loss_type': config.loss_type,
        'optimizer_name': config.optimizer_name,
        'maxiter': config.maxiter,
        'warmup_iterations': config.warmup_iterations,
        'results_dir': config.results_dir,
        'run_id': config.run_id
    }
    
    # Loop over ansatz types instead of loss functions
    training_args = [
        {**base_args, 'type_ansatz': ansatz} for ansatz in ANSATZ_TYPES
    ]

    trained_models = {}
    training_times = {}
    start_time = time.time()
    
    import multiprocessing as mp
    num_workers = min(len(ANSATZ_TYPES), mp.cpu_count())
    print(f"Starting parallel training with {num_workers} workers...\n")
    
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        future_to_ansatz = {
            executor.submit(train_single_ansatz, args): args['type_ansatz']
            for args in training_args
        }

        for future in as_completed(future_to_ansatz):
            ansatz_type = future_to_ansatz[future]
            try:
                result = future.result()
                if result['success']:
                    trained_models[ansatz_type] = result['tqfm']
                    training_times[ansatz_type] = result['training_time']
                    print(f"✓ {ansatz_type:25} | optimal={result['optimal_value']:.6f} | time={result['training_time']:.2f}s")
                else:
                    print(f"✗ {ansatz_type:25} | FAILED: {result.get('error', 'Unknown')}")
            except Exception as exc:
                print(f"✗ {ansatz_type:25} | EXCEPTION: {exc}")

    total_time = time.time() - start_time

    # Save shared initial theta
    init_filename = (
        f"{config.results_dir}/shared_init_theta_"
        f"depth{config.depth}_CNOT_vs_CZ_run{config.run_id}.npy"
    )
    np.save(init_filename, shared_init_theta)

    # Evaluate test accuracy
    from src.kernel_estimate import KernelMatrix
    from src.classifier import ClassicalClassifier
    
    print(f"\n{'='*80}")
    print("EVALUATING TEST ACCURACY")
    print(f"{'='*80}")
    
    X_train_val = np.concatenate([X_train, X_val], axis=0)
    y_train_val = np.concatenate([y_train, y_val], axis=0)
    
    test_accuracies = {}
    train_accuracies = {}
    
    for ansatz_type, tqfm in trained_models.items():
        if tqfm.best_params is not None:
            train_acc = tqfm.train_accuracy_history[-1] if tqfm.train_accuracy_history else None
            
            kernel_train_val = KernelMatrix.compute_kernel_matrix_with_inner_products(
                X_train_val, X_train_val, tqfm.best_params, tqfm.circuit
            )
            kernel_test = KernelMatrix.compute_kernel_matrix_with_inner_products(
                X_test, X_train_val, tqfm.best_params, tqfm.circuit
            )
            
            _, test_acc, _, best_c = ClassicalClassifier.evaluate_model(
                kernel_train_val, kernel_test, y_train_val, y_test
            )
            
            test_accuracies[ansatz_type] = test_acc
            train_accuracies[ansatz_type] = train_acc
            
            train_acc_str = f"{train_acc*100:.2f}%" if train_acc is not None else "N/A"
            print(f"✓ {ansatz_type:25} | Train Acc: {train_acc_str} | Test Acc: {test_acc*100:.2f}% | Best C: {best_c}")
        else:
            print(f"✗ {ansatz_type:25} | Skipped (best_params is None)")
            test_accuracies[ansatz_type] = None
            train_accuracies[ansatz_type] = None

    # Save timing and metadata
    timing_data = {
        'total_parallel_time': total_time,
        'individual_training_times': training_times,
        'test_accuracies': test_accuracies,
        'train_accuracies': train_accuracies,
        'configuration': {
            'run_id': config.run_id,
            'depth': config.depth,
            'optimizer_name': config.optimizer_name,
            'loss_type': config.loss_type,
            'maxiter': config.maxiter
        },
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')
    }
    
    timing_filename = (
        f"{config.results_dir}/training_stats_"
        f"depth{config.depth}_CNOT_vs_CZ_run{config.run_id}.json"
    )
    with open(timing_filename, 'w') as f:
        json.dump(timing_data, f, indent=2)

    print(f"\n{'='*80}")
    print("ABLATION STUDY SUMMARY (CNOT vs CZ)")
    print(f"{'='*80}")
    print(f"Total time:          {total_time:.2f}s")
    for ansatz in ANSATZ_TYPES:
        acc = test_accuracies.get(ansatz)
        print(f"  {ansatz:25} | {acc*100:.2f}%" if acc else f"  {ansatz:25} | N/A")
    print(f"{'='*80}\n")

    return trained_models, shared_init_theta, test_accuracies


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Ablation Study: CNOT vs CZ Ansatz')
    parser.add_argument("--run_id", type=int, default=0)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--loss", type=str, default="log_likelihood_macro")
    parser.add_argument("--maxiter", type=int, default=1000)
    
    args = parser.parse_args()

    config = TrainingConfig(
        run_id=args.run_id,
        depth=args.depth,
        loss_type=args.loss,
        maxiter=args.maxiter
    )

    main_parallel(config)