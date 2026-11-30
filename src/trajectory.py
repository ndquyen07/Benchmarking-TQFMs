"""
Fast replay of TQFM training with every parameter vector logged.

Replicates TrainableQuantumFeatureMap.fit: the states come from the numpy simulator of src.param_shift
(equal to qiskit's up to ~1e-16), the class density matrices and fidelities are formed exactly as in
_compute_class_density_matrices, the loss is the same LossStrategy, and the optimizer call is the one of
qiskit_algorithms' COBYLA: scipy.optimize.minimize(method='COBYLA',
options={'maxiter': maxiter, 'disp': False, 'rhobeg': 1.0}, tol=None).
"""
from typing import Dict, Optional, Tuple

import numpy as np
from scipy.optimize import minimize

from src.feature_map import LOSS_STRATEGIES
from src.param_shift import simulate


def tqfm_loss(theta: np.ndarray, X: np.ndarray, y: np.ndarray, depth: int, loss_type: str,
              targets: Optional[Dict] = None) -> float:
    """Loss computed as TrainableQuantumFeatureMap._loss does, on numpy-simulated states."""
    psi = simulate(theta, X, depth)
    labels = np.unique(y)
    rho_list, fidelities, statevectors = [], [], []
    for label in labels:
        states = psi[y == label]
        rho_list.append(sum(np.outer(s, np.conj(s)) for s in states) / len(states))
        fidelities.append(np.array([np.abs(np.vdot(s, targets[label])) ** 2 for s in states])
                          if targets is not None else np.array([]))
        statevectors.append(states)
    loss = LOSS_STRATEGIES[loss_type].compute(rho_list, len(labels), inner_products=fidelities,
                                              statevectors=statevectors, labels=labels)
    return float(np.real(loss))


def replay(X: np.ndarray, y: np.ndarray, init_theta: np.ndarray, depth: int, loss_type: str,
           targets: Optional[Dict] = None, maxiter: int = 2000) -> Tuple[np.ndarray, np.ndarray]:
    """Run the training; returns (theta of every function evaluation, loss of every evaluation)."""
    thetas, losses = [], []

    def fun(theta):
        loss = tqfm_loss(theta, X, y, depth, loss_type, targets)
        thetas.append(np.array(theta, copy=True))
        losses.append(loss)
        return loss

    minimize(fun, np.array(init_theta, copy=True), method='COBYLA', jac=None, bounds=None,
             options={'maxiter': maxiter, 'disp': False, 'rhobeg': 1.0}, tol=None)
    return np.array(thetas), np.array(losses)
