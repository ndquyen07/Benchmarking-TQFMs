"""
Shot-based TrainableQuantumFeatureMap (Qiskit Aer Sampler, optionally with a noise model).

Everything the optimizer sees is estimated from measurement counts, as on hardware: fidelities to the
class basis states come from measuring |psi(x, theta)>, state overlaps |<psi(x)|psi(x')>|^2 from inversion
tests (src.shot_simulation). The loss formulas are those of src.feature_map.

The logged diagnostics (rhos, self_overlaps, pairwise_overlaps, pairwise_distances) and exact_loss_history
are computed from the ideal, noise-free statevectors at the same theta, exactly as in
TrainableQuantumFeatureMap, so they can be compared directly with the statevector runs.
"""
import numpy as np
from qiskit import QuantumCircuit
from typing import Dict, List, Optional

from src.feature_map import TrainableQuantumFeatureMap
from src.shot_simulation import (
    create_sampler,
    batch_measure_probabilities,
    fidelity_to_basis_state,
    batch_inversion_test_overlaps,
    kernel_matrix_from_bound_circuit,
    compute_kernel_matrix_shots,
)

FIDELITY_LOSSES = {'pre_determine_inner', 'inner_product', 'log_likelihood_macro'}
SHOT_LOSSES = FIDELITY_LOSSES | {'hilbert_schmidt', 'kernel_target_alignment'}


def shot_hilbert_schmidt_loss(class_samples: List[np.ndarray], circuit_with_theta: QuantumCircuit,
                              data_params: List, sampler) -> float:
    """HilbertSchmidtLoss with Tr(rho_i rho_j) = mean overlap over all sample pairs of classes i, j."""
    num_classes = len(class_samples)
    num_pairs = num_classes * (num_classes - 1) // 2
    if num_pairs == 0:
        return 0.0

    # Build all pairs for all (o_ii, o_jj, o_ij) blocks in one sampler.run() call.
    all_pairs: List[tuple] = []
    block_sizes: List[tuple] = []  # (n_ii, n_jj, n_ij) per class pair

    for i in range(num_classes - 1):
        for j in range(i + 1, num_classes):
            si, sj = class_samples[i], class_samples[j]
            ii_pairs = [(a, b) for a in si for b in si]
            jj_pairs = [(a, b) for a in sj for b in sj]
            ij_pairs = [(a, b) for a in si for b in sj]
            all_pairs.extend(ii_pairs)
            all_pairs.extend(jj_pairs)
            all_pairs.extend(ij_pairs)
            block_sizes.append((len(ii_pairs), len(jj_pairs), len(ij_pairs)))

    # Single batched execution across all class pairs
    all_overlaps = batch_inversion_test_overlaps(
        circuit_with_theta, data_params, all_pairs, sampler
    )

    # Unpack results
    loss = 0.0
    cursor = 0
    for (n_ii, n_jj, n_ij) in block_sizes:
        o_ii = float(np.mean(all_overlaps[cursor: cursor + n_ii]))
        cursor += n_ii
        o_jj = float(np.mean(all_overlaps[cursor: cursor + n_jj]))
        cursor += n_jj
        o_ij = float(np.mean(all_overlaps[cursor: cursor + n_ij]))
        cursor += n_ij
        loss += max(0.0, o_ii + o_jj - 2 * o_ij)

    return 1 - 0.5 * loss / num_pairs


def shot_hilbert_schmidt_loss_upper(class_samples: List[np.ndarray], circuit_with_theta: QuantumCircuit,
                                    data_params: List, sampler) -> float:
    """shot_hilbert_schmidt_loss without its repeated inversion tests.

    |<psi_a|psi_b>|^2 is symmetric, so within a class only the pairs a < b and the diagonal a = a are measured
    (n (n + 1) / 2 instead of n^2 inversion tests; the diagonal is measured, not set to 1, since noise lowers it),
    and Tr(rho_i^2) of each class is measured once and reused for all its class pairs. Same expected loss up to the
    small asymmetry noise gives the two orderings of a pair (about 1e-5 in the loss, below the shot noise).
    """
    num_classes = len(class_samples)
    num_pairs = num_classes * (num_classes - 1) // 2
    if num_pairs == 0:
        return 0.0

    # One sampler.run() for every block: per class the diagonal and the pairs a < b, then the cross-class pairs
    all_pairs: List[tuple] = []
    for samples in class_samples:
        n = len(samples)
        all_pairs.extend((samples[a], samples[a]) for a in range(n))
        all_pairs.extend((samples[a], samples[b]) for a in range(n) for b in range(a + 1, n))
    for i in range(num_classes - 1):
        for j in range(i + 1, num_classes):
            all_pairs.extend((a, b) for a in class_samples[i] for b in class_samples[j])
    overlaps = np.asarray(batch_inversion_test_overlaps(circuit_with_theta, data_params, all_pairs, sampler))

    purity, cursor = [], 0
    for samples in class_samples:
        n = len(samples)
        n_off = n * (n - 1) // 2
        diag, off = overlaps[cursor: cursor + n], overlaps[cursor + n: cursor + n + n_off]
        purity.append((diag.sum() + 2 * off.sum()) / n ** 2)  # Tr(rho^2) = mean over all ordered pairs
        cursor += n + n_off
    loss = 0.0
    for i in range(num_classes - 1):
        for j in range(i + 1, num_classes):
            n_ij = len(class_samples[i]) * len(class_samples[j])
            o_ij = float(overlaps[cursor: cursor + n_ij].mean())
            cursor += n_ij
            loss += max(0.0, purity[i] + purity[j] - 2 * o_ij)

    return 1 - 0.5 * loss / num_pairs


# Estimators of the Hilbert-Schmidt (DL) loss: 'all_pairs' measures every ordered pair, 'upper' avoids repeats
HS_ESTIMATORS = {'all_pairs': shot_hilbert_schmidt_loss, 'upper': shot_hilbert_schmidt_loss_upper}


def shot_kernel_target_alignment_loss(class_samples: List[np.ndarray], circuit_with_theta: QuantumCircuit,
                                      data_params: List, sampler) -> float:
    """KernelTargetAlignmentLoss on the training kernel estimated by inversion tests."""
    num_classes = len(class_samples)
    X = np.concatenate(class_samples)  # grouped by class
    kernel = kernel_matrix_from_bound_circuit(circuit_with_theta, data_params, X, X, sampler)
    sizes = np.array([len(s) for s in class_samples], dtype=float)
    cls = np.repeat(np.arange(num_classes), sizes.astype(int))
    weight = 1.0 / sizes[cls]
    ideal = np.where(cls[:, None] == cls[None, :], 1.0, -1.0 / (num_classes - 1)) * np.outer(weight, weight)
    alignment = np.sum(kernel * ideal) / (np.linalg.norm(kernel) * np.linalg.norm(ideal))
    return 1.0 - alignment


class ShotTrainableQuantumFeatureMap(TrainableQuantumFeatureMap):
    """Trainable Quantum Feature Map trained on shot-based (optionally noisy) estimates."""

    def __init__(self, depth: int = 1, type_ansatz: str = "RealAmplitudes",
                 type_loss: str = "log_likelihood_macro", warmup_iterations: int = 200,
                 shots: int = 1024, noise_model=None, sampler=None,
                 accuracy_check_interval: int = 100, hs_estimator: str = 'all_pairs'):
        super().__init__(depth=depth, type_ansatz=type_ansatz, type_loss=type_loss,
                         warmup_iterations=warmup_iterations)
        if hs_estimator not in HS_ESTIMATORS:
            raise ValueError(f"hs_estimator must be one of {list(HS_ESTIMATORS)}")
        self.hs_estimator = hs_estimator
        self.shots = shots
        self.noise_model = noise_model
        self.sampler = sampler if sampler is not None else create_sampler(shots, noise_model=noise_model)
        # How often (in loss evaluations) the shot-based train/val kernel accuracy that drives best_params
        # is checked; each check measures O(n_train * (n_train + n_val)) inversion tests.
        self.accuracy_check_interval = max(1, int(accuracy_check_interval))
        self.exact_loss_history = []  # noise-free loss at every theta the optimizer evaluated
        # Per evaluation and class: samples whose target outcome got 0 counts (p = 0, clipped to
        # FIDELITY_CLIP_MIN in the log loss); fidelity losses only
        self.zero_fidelity_history = []


    def choose_class_patterns(self, X: np.ndarray, y: np.ndarray) -> Dict[int, str]:
        """As TrainableQuantumFeatureMap.choose_class_patterns, with measured basis-state probabilities."""
        unique_labels = np.unique(y)
        num_basis_states = 2 ** self.num_qubits

        if len(unique_labels) > num_basis_states:
            raise ValueError(
                f"Number of classes ({len(unique_labels)}) exceeds "
                f"available basis states ({num_basis_states})"
            )

        basis_states = [format(n, f'0{self.num_qubits}b') for n in range(num_basis_states)]
        class_indices = {label: np.where(y == label)[0] for label in unique_labels}
        class_samples = {label: X[idx] for label, idx in class_indices.items()}

        data_params = self.circuit.parameters[:X.shape[1]]
        theta_params = self.circuit.parameters[X.shape[1]:]
        circuit_with_theta = self.circuit.assign_parameters(dict(zip(theta_params, self.init_theta)))

        inner_products = np.zeros((len(unique_labels), num_basis_states))
        for label_idx, label in enumerate(unique_labels):
            quasi_dists = batch_measure_probabilities(
                circuit_with_theta, data_params, class_samples[label], self.sampler
            )
            prob_sum = np.zeros(num_basis_states)
            for quasi_dist in quasi_dists:
                for state_idx, prob in quasi_dist.items():
                    prob_sum[int(state_idx)] += prob
            inner_products[label_idx, :] = prob_sum / len(class_samples[label])

        # Greedy assignment: iteratively select highest inner product
        final_assignment = {}
        for _ in range(len(unique_labels)):
            row_idx, col_idx = np.unravel_index(np.argmax(inner_products), inner_products.shape)
            label = unique_labels[row_idx]
            final_assignment[label] = basis_states[col_idx]
            inner_products[row_idx, :] = -np.inf
            inner_products[:, col_idx] = -np.inf

        return dict(sorted(final_assignment.items()))


    def _shot_loss(self, class_samples: List[np.ndarray], circuit_with_theta: QuantumCircuit,
                   data_params: List) -> float:
        """Loss of the configured strategy, estimated from measurement counts.

        Returns (loss, measured fidelities per class, or None for the overlap-based losses).
        """
        if self.type_loss in FIDELITY_LOSSES:
            # One sampler.run() for the whole training set, split back per class
            quasi_dists = batch_measure_probabilities(
                circuit_with_theta, data_params, np.concatenate(class_samples), self.sampler
            )
            fidelities, cursor = [], 0
            for label, samples in zip(self.unique_labels, class_samples):
                basis_label = self.class_patterns[label]
                fidelities.append(np.array([
                    fidelity_to_basis_state(qd, basis_label)
                    for qd in quasi_dists[cursor: cursor + len(samples)]
                ]))
                cursor += len(samples)
            return self.loss_strategy.compute(None, self.num_classes, inner_products=fidelities), fidelities

        if self.type_loss == 'hilbert_schmidt':
            estimator = HS_ESTIMATORS[getattr(self, 'hs_estimator', 'all_pairs')]  # models pickled before the option
            return estimator(class_samples, circuit_with_theta, data_params, self.sampler), None

        if self.type_loss == 'kernel_target_alignment':
            return (shot_kernel_target_alignment_loss(class_samples, circuit_with_theta, data_params, self.sampler),
                    None)

        raise ValueError(f"Loss type {self.type_loss} has no shot-based estimator")


    def _track_accuracies(self, X: np.ndarray, y: np.ndarray, theta: np.ndarray,
                          circuit_template: QuantumCircuit, rho_list: List[np.ndarray]) -> None:
        """Kernel SVM accuracy with shot-based kernels (the quantum-classifier metrics are not tracked)."""
        from src.classifier import ClassicalClassifier

        kernel_train = compute_kernel_matrix_shots(X, X, theta, circuit_template, self.sampler)
        kernel_val = compute_kernel_matrix_shots(self.X_val, X, theta, circuit_template, self.sampler)
        train_acc, val_acc = ClassicalClassifier.calculate_accuracy_fix(
            kernel_train, kernel_val, y, self.y_val
        )

        self.train_accuracy_history.append(train_acc)
        self.val_accuracy_history.append(val_acc)

        if self.iteration_counter >= self.warmup_iterations and val_acc > self.best_val_acc:
            self.best_val_acc = val_acc
            self.best_params = theta.copy()


    def _loss(self, theta: np.ndarray, store_history: bool = True) -> float:
        """Shot-based loss; history, accuracies and counters are kept as in TrainableQuantumFeatureMap._loss."""
        is_batch_probe = np.ndim(theta) > 1
        theta = np.ravel(theta)

        theta_params = self.circuit.parameters[self.X_train.shape[1]:]
        theta_dict = {theta_params[k]: theta[k] for k in range(len(theta_params))}
        circuit_with_theta = self.circuit.assign_parameters(theta_dict)
        data_params = self.circuit.parameters[:self.X_train.shape[1]]

        class_samples = [self.X_train[self.y_train == label] for label in self.unique_labels]
        loss, shot_fidelities = self._shot_loss(class_samples, circuit_with_theta, data_params)
        loss = float(np.real(loss))

        if store_history and not is_batch_probe:
            if shot_fidelities is not None:
                self.zero_fidelity_history.append([int(np.sum(f == 0.0)) for f in shot_fidelities])
            # Noise-free states at the same theta, for the diagnostics and exact_loss_history
            rho_list, fidelities, statevectors = self._compute_class_density_matrices(
                self.X_train, self.y_train, circuit_with_theta, data_params, self.target_states
            )
            exact_loss = self.loss_strategy.compute(
                rho_list, self.num_classes,
                inner_products=fidelities,
                statevectors=statevectors,
                target_states=self.target_states,
                labels=self.unique_labels
            )
            self.exact_loss_history.append(float(np.real(exact_loss)))
            self._store_history(rho_list, loss)

            if self.iteration_counter % self.accuracy_check_interval == 0:
                self._track_accuracies(self.X_train, self.y_train, theta, self.circuit, rho_list)
                self.accuracy_iteration_indices.append(self.iteration_counter)

            self.function_eval_counter += 1
            self.iteration_counter += 1
            zeros = f", p = 0: {sum(self.zero_fidelity_history[-1])}" if shot_fidelities is not None else ""
            print(f"Iteration {self.iteration_counter}: loss = {loss:.6f}, "
                  f"exact loss = {self.exact_loss_history[-1]:.6f}, best_val_acc = {self.best_val_acc:.4f}{zeros}")

        return loss


    def fit(self, X_train: np.ndarray, y_train: np.ndarray,
            X_val: np.ndarray, y_val: np.ndarray, optimizer,
            init_theta: Optional[np.ndarray] = None,
            circuit: Optional[QuantumCircuit] = None) -> None:
        if self.type_loss not in SHOT_LOSSES:
            raise ValueError(f"Loss type {self.type_loss} has no shot-based estimator")
        print(f"Shot-based simulation: {self.shots} shots, "
              f"noise model: {'none' if self.noise_model is None else self.noise_model.noise_instructions}")
        super().fit(X_train, np.ravel(y_train).astype(int), X_val, np.ravel(y_val).astype(int),
                    optimizer, init_theta=init_theta, circuit=circuit)


    def _reset_history(self) -> None:
        super()._reset_history()
        self.exact_loss_history = []
        self.zero_fidelity_history = []
