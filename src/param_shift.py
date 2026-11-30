"""
Exact gradients of the TQFM losses by the parameter-shift rule.

In ParametrizedCircuit.EfficientSU2_circuit every trainable pair (a, b) sits in one rotation
R(a * x_q + b) with a Pauli generator, so each sample's state obeys the parameter-shift rule
    d rho_x / d phi = [rho_x(phi + pi/2) - rho_x(phi - pi/2)] / 2
for every gate angle phi. With the chain rule dL/dtheta = sum_x Tr(Lambda_x d rho_x / dtheta), where
Lambda_x = dL / d rho_x is derived analytically for each loss, this gives exact gradients.

The circuit is simulated directly in numpy, vectorized over samples, in qiskit's qubit ordering.
"""
from typing import Dict, List, Optional, Tuple

import numpy as np

FIDELITY_CLIP_MIN = 1e-7  # as in src.feature_map


def circuit_gates(num_qubits: int, depth: int) -> List[Tuple[str, int, Optional[int]]]:
    """Gates of ParametrizedCircuit.EfficientSU2_circuit as (kind, qubit, index of the scale parameter a)."""
    gates, p = [], 0
    for layer in range(depth + 1):
        if layer > 0:
            gates += [('cx', q, None) for q in range(num_qubits - 1)]
        for kind in ('ry', 'rz'):
            for q in range(num_qubits):
                gates.append((kind, q, p))
                p += 2
    return gates


def simulate(theta: np.ndarray, X: np.ndarray, depth: int, shift: Optional[Tuple[int, float]] = None) -> np.ndarray:
    """Statevectors (num_samples, 2**num_qubits); `shift` = (gate index, angle) adds angle to that gate."""
    M, n = X.shape
    psi = np.zeros((M,) + (2,) * n, dtype=complex)
    psi[(slice(None),) + (0,) * n] = 1.0
    for g, (kind, q, p) in enumerate(circuit_gates(n, depth)):
        if kind == 'cx':  # control q, target q + 1; tensor axis of qubit k is n - k
            control = [slice(None)] * (n + 1)
            control[n - q] = 1
            psi[tuple(control)] = np.flip(psi[tuple(control)], axis=n - q - 1).copy()
            continue
        angle = theta[p] * X[:, q] + theta[p + 1]
        if shift is not None and shift[0] == g:
            angle = angle + shift[1]
        c, s = np.cos(angle / 2), np.sin(angle / 2)
        if kind == 'ry':
            U = np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2).astype(complex)
        else:
            zero = np.zeros_like(angle)
            U = np.stack([np.stack([np.exp(-0.5j * angle), zero], -1), np.stack([zero, np.exp(0.5j * angle)], -1)], -2)
        psi = np.moveaxis(psi, n - q, -1)
        psi = np.einsum('m...b,mcb->m...c', psi, U)
        psi = np.moveaxis(psi, -1, n - q)
    return psi.reshape(M, 2 ** n)


def _ideal_kernel(y: np.ndarray) -> np.ndarray:
    # Class-size-rescaled ideal kernel: +1 within / -1/(C-1) between classes, as KernelTargetAlignmentLoss
    _, idx, sizes = np.unique(y, return_inverse=True, return_counts=True)
    C = len(sizes)
    w = 1.0 / sizes[idx]
    return np.where(idx[:, None] == idx[None, :], 1.0, -1.0 / (C - 1)) * np.outer(w, w)


def loss_and_lambda(loss_type: str, psi: np.ndarray, y: np.ndarray,
                    targets: Optional[Dict] = None) -> Tuple[float, np.ndarray]:
    """Loss value (same formulas as src.feature_map) and Lambda_x = dL/drho_x, shape (M, d, d)."""
    M, d = psi.shape
    labels, idx, sizes = np.unique(y, return_inverse=True, return_counts=True)
    C = len(labels)
    P = np.einsum('ma,mb->mab', psi, psi.conj())  # rho_x of each sample

    if loss_type in ('pre_determine_inner', 'log_likelihood_macro'):
        t = np.array([targets[label] for label in labels])[idx]  # target basis state of each sample's class
        fid = np.abs(np.einsum('ma,ma->m', t.conj(), psi)) ** 2
        T = np.einsum('ma,mb->mab', t, t.conj())
        weight = 1.0 / (C * sizes[idx])
        if loss_type == 'pre_determine_inner':
            return 1.0 - np.sum(weight * fid), -weight[:, None, None] * T
        clipped = np.clip(fid, FIDELITY_CLIP_MIN, 1.0)
        dfid = np.where(fid >= FIDELITY_CLIP_MIN, -1.0 / clipped, 0.0)
        return float(np.sum(weight * -np.log(clipped))), (weight * dfid)[:, None, None] * T

    if loss_type == 'hilbert_schmidt':
        rho = np.array([P[idx == c].mean(axis=0) for c in range(C)])
        pairs = C * (C - 1) / 2
        S = sum(np.real(np.trace((rho[a] - rho[b]) @ (rho[a] - rho[b]))) for a in range(C) for b in range(a + 1, C))
        grad_rho = np.array([-sum(rho[c] - rho[o] for o in range(C) if o != c) / pairs for c in range(C)])
        return 1.0 - 0.5 * S / pairs, grad_rho[idx] / sizes[idx][:, None, None]

    if loss_type == 'kernel_target_alignment':
        K = np.abs(psi @ psi.conj().T) ** 2
        T = _ideal_kernel(y)
        nK, nT, KT = np.linalg.norm(K), np.linalg.norm(T), np.sum(K * T)
        TP, KP = np.einsum('xj,jab->xab', T, P), np.einsum('xj,jab->xab', K, P)
        dTA = (2 * TP * nK - KT * 2 * KP / nK) / (nK ** 2 * nT)
        return 1.0 - KT / (nK * nT), -dTA

    raise ValueError(f'Unknown loss type: {loss_type}')


def loss_and_gradient(theta: np.ndarray, X: np.ndarray, y: np.ndarray, depth: int, loss_type: str,
                      targets: Optional[Dict] = None) -> Tuple[float, np.ndarray]:
    """Loss and its exact gradient w.r.t. theta by the parameter-shift rule."""
    psi = simulate(theta, X, depth)
    loss, Lam = loss_and_lambda(loss_type, psi, y, targets)
    grad = np.zeros(len(theta))
    for g, (kind, q, p) in enumerate(circuit_gates(X.shape[1], depth)):
        if kind == 'cx':
            continue
        quad = [np.real(np.einsum('ma,mab,mb->m', s.conj(), Lam, s))
                for s in (simulate(theta, X, depth, (g, np.pi / 2)), simulate(theta, X, depth, (g, -np.pi / 2)))]
        dphi = (quad[0] - quad[1]) / 2  # dL/d(gate angle), per sample
        grad[p] = np.sum(X[:, q] * dphi)
        grad[p + 1] = np.sum(dphi)
    return loss, grad


def basis_targets(class_patterns: Dict, num_qubits: int) -> Dict:
    """Target statevectors from TrainableQuantumFeatureMap.class_patterns (bitstrings in qiskit order)."""
    out = {}
    for label, pattern in class_patterns.items():
        v = np.zeros(2 ** num_qubits, dtype=complex)
        v[int(pattern, 2)] = 1.0
        out[label] = v
    return out
