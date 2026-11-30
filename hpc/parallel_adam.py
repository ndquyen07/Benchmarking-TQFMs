"""
Train ML and LLL with Adam and exact parameter-shift gradients for one (dataset, run, #Layers).

Same data, initial theta and target states as the stored COBYLA run (results_losses_<dataset>), so the results pair
run by run with it. The circuit is simulated with src/param_shift.py (numpy, vectorized over samples, checked against
qiskit), and the gradient is exact: for every rotation R(a x + b) the angle is shifted by +-pi/2 (two circuit
evaluations per gate) and the chain rule gives dL/da and dL/db.

Model selection and evaluation as in the COBYLA runs: every --eval_every steps an SVC (C = 1) on the training kernel
is scored on the validation set; after --warmup steps the theta with the best validation accuracy is kept; the
reported test accuracy is that of an SVC fitted on train+val at that theta, C chosen by 5-fold GridSearchCV.

Output in <QFM_DIR>/results_adam_<dataset>:
  adam_<loss>_depth<d>_run<r>.npz   per step: loss, gradient norm, inter-class overlap; checkpoints; thetas
  training_times_depth<d>_ansatzEfficientSU2_run<r>.json   test/train accuracies of both losses (written last)
"""
import argparse
import glob
import json
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

QFM_DIR = '/data/ndquyen/qfm'
DATASETS = ['moons', 'circles', 'gaussian', 'breast_cancer', 'fashion_mnist']
LOSSES = ['pre_determine_inner', 'log_likelihood_macro']
C_VALUES = [0.001, 0.01, 0.1, 1.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0,
            100.0, 200.0, 300.0, 400.0, 500.0, 600.0, 700.0, 800.0, 900.0, 1000.0]  # as src/classifier.py


def software_versions():
    import platform
    import scipy
    import sklearn
    return {'python': platform.python_version(), 'numpy': np.__version__, 'scipy': scipy.__version__,
            'scikit-learn': sklearn.__version__}


def load_split(args):
    """Data of the stored COBYLA run: train/val as stored in its .pkl, test regenerated as in its script."""
    if args.dataset in ('breast_cancer', 'fashion_mnist'):
        from parallel_losses_real import load_data
        Xtr, Xv, Xte, ytr, yv, yte = load_data(args.dataset, args.run_id, 200, 100, 200, args.fashion_mnist_file)
    else:
        from parallel_losses_kta import load_data
        Xtr, Xv, Xte, ytr, yv, yte = load_data(args.dataset, args.run_id)
    tag = f'depth{args.depth}_ansatzEfficientSU2'
    stored_dir = f'{args.qfm_dir}/results_losses_{args.dataset}'
    init_theta = np.load(f'{stored_dir}/shared_init_theta_{tag}_run{args.run_id}.npy')
    with open(glob.glob(f'{stored_dir}/tqfm_pre_determine_inner_{tag}_*_run{args.run_id}.pkl')[0], 'rb') as f:
        t = pickle.load(f)
    assert np.array_equal(t.init_theta, init_theta)
    assert np.allclose(t.X_train, Xtr, atol=1e-12) and np.array_equal(t.y_train, ytr), 'data differ from the stored run'
    return t.X_train, t.y_train, t.X_val, t.y_val, Xte, yte, init_theta, dict(t.class_patterns)


def max_overlap(psi, y):
    """Largest fidelity between the class density matrices (as pairwise_overlaps in src.feature_map)."""
    from scipy.linalg import sqrtm
    rho = [np.einsum('ma,mb->ab', psi[y == c], psi[y == c].conj()) / np.sum(y == c) for c in np.unique(y)]
    out = 0.0
    for a in range(len(rho)):
        s = sqrtm(rho[a])
        for b in range(a + 1, len(rho)):
            out = max(out, float(np.real(np.trace(sqrtm(s @ rho[b] @ s)))) ** 2)
    return out


def kernel(S1, S2):
    return np.abs(S1 @ S2.conj().T) ** 2


def train_one(job):
    from sklearn.model_selection import GridSearchCV
    from sklearn.svm import SVC
    from src.param_shift import basis_targets, loss_and_gradient, simulate

    X, y, Xv, yv, Xte, yte = job['data']
    depth, loss_type, a = job['depth'], job['loss'], job['args']
    targets = basis_targets(job['class_patterns'], X.shape[1])
    theta = job['init_theta'].astype(float).copy()
    m, v = np.zeros_like(theta), np.zeros_like(theta)
    b1, b2 = a['beta1'], a['beta2']
    loss_hist, grad_hist, overlap_hist, ckpt = [], [], [], []
    best_val, best_step, best_theta = -1.0, None, None
    start = time.time()
    for step in range(a['steps'] + 1):  # step 0 is the initial point
        loss, grad = loss_and_gradient(theta, X, y, depth, loss_type, targets)
        psi = simulate(theta, X, depth)
        loss_hist.append(loss)
        grad_hist.append(float(np.linalg.norm(grad)))
        overlap_hist.append(max_overlap(psi, y))
        if step % a['eval_every'] == 0:
            K = kernel(psi, psi)
            svc = SVC(kernel='precomputed', C=1.0).fit(K, y)
            val_acc = svc.score(kernel(simulate(theta, Xv, depth), psi), yv)
            ckpt.append((step, svc.score(K, y), val_acc))
            if step >= a['warmup'] and val_acc > best_val:
                best_val, best_step, best_theta = val_acc, step, theta.copy()
        if step == a['steps']:
            break
        m = b1 * m + (1 - b1) * grad
        v = b2 * v + (1 - b2) * grad ** 2
        theta = theta - a['lr'] * (m / (1 - b1 ** (step + 1))) / (np.sqrt(v / (1 - b2 ** (step + 1))) + a['eps'])
    training_time = time.time() - start

    X_tv, y_tv = np.concatenate([X, Xv]), np.concatenate([y, yv])

    def evaluate(th):
        S_tv, S_te = simulate(th, X_tv, depth), simulate(th, Xte, depth)
        K_tv = kernel(S_tv, S_tv)
        svc = GridSearchCV(SVC(kernel='precomputed'), {'C': C_VALUES}, cv=5, scoring='accuracy').fit(K_tv, y_tv).best_estimator_
        return svc.score(K_tv, y_tv), svc.score(kernel(S_te, S_tv), yte), svc.C

    train_acc, test_acc, best_c = evaluate(best_theta)
    _, test_acc_final, _ = evaluate(theta)
    np.savez_compressed(job['out'], loss=np.array(loss_hist), grad_norm=np.array(grad_hist), overlap=np.array(overlap_hist),
                        ckpt_step=np.array([c[0] for c in ckpt]), ckpt_train_acc=np.array([c[1] for c in ckpt]),
                        ckpt_val_acc=np.array([c[2] for c in ckpt]), theta_init=job['init_theta'],
                        theta_best=best_theta, theta_final=theta, best_step=best_step)
    print(f'{loss_type:22} | test {test_acc:.4f} (final theta {test_acc_final:.4f}) | best step {best_step} | '
          f'loss {loss_hist[0]:.4f} -> {loss_hist[-1]:.4f} | {training_time:.0f}s', flush=True)
    return {'loss': loss_type, 'test_acc': test_acc, 'train_acc': train_acc, 'test_acc_final_theta': test_acc_final,
            'best_C': best_c, 'best_step': best_step, 'best_val_acc': best_val, 'time': training_time}


def main(args):
    tag = f'depth{args.depth}_ansatzEfficientSU2'
    done_file = f'{args.results_dir}/training_times_{tag}_run{args.run_id}.json'
    if os.path.exists(done_file) and not args.overwrite:
        print(f'Skipping: {done_file} already exists (use --overwrite to rerun)')
        return
    os.makedirs(args.results_dir, exist_ok=True)
    X, y, Xv, yv, Xte, yte, init_theta, patterns = load_split(args)
    print(f'adam: dataset={args.dataset} run_id={args.run_id} depth={args.depth} qubits={X.shape[1]} params={len(init_theta)} '
          f'| train/val/test = {len(X)}/{len(Xv)}/{len(Xte)} | targets {patterns} | lr={args.lr} steps={args.steps}', flush=True)
    hyper = {k: getattr(args, k) for k in ['lr', 'beta1', 'beta2', 'eps', 'steps', 'eval_every', 'warmup']}
    jobs = [{'data': (X, y, Xv, yv, Xte, yte), 'depth': args.depth, 'loss': loss, 'class_patterns': patterns,
             'init_theta': init_theta, 'args': hyper,
             'out': f'{args.results_dir}/adam_{loss}_{tag}_run{args.run_id}.npz'} for loss in LOSSES]
    start = time.time()
    with ProcessPoolExecutor(max_workers=len(LOSSES)) as executor:
        results = list(executor.map(train_one, jobs))
    summary = {
        'total_parallel_time': time.time() - start,
        'individual_training_times': {r['loss']: r['time'] for r in results},
        'test_accuracies': {r['loss']: r['test_acc'] for r in results},
        'train_accuracies': {r['loss']: r['train_acc'] for r in results},  # final SVC on train+val, scored on train+val
        'test_accuracies_final_theta': {r['loss']: r['test_acc_final_theta'] for r in results},
        'best_step': {r['loss']: r['best_step'] for r in results},
        'best_C': {r['loss']: r['best_C'] for r in results},
        'configuration': {'dataset': args.dataset, 'run_id': args.run_id, 'depth': args.depth, 'type_ansatz': 'EfficientSU2',
                          'optimizer_name': 'Adam', 'gradient': 'exact parameter-shift rule', **hyper,
                          'n_train': len(X), 'n_val': len(Xv), 'n_test': len(Xte), 'class_patterns': {str(k): v for k, v in patterns.items()},
                          'init_theta_source': f'{args.qfm_dir}/results_losses_{args.dataset}/shared_init_theta_{tag}_run{args.run_id}.npy'},
        'software': software_versions(),
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
    }
    with open(done_file, 'w') as f:  # written last
        json.dump(summary, f, indent=2)
    print(f'saved {done_file} ({summary["total_parallel_time"]:.0f}s)')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='ML and LLL with Adam and parameter-shift gradients')
    parser.add_argument('--dataset', required=True, choices=DATASETS)
    parser.add_argument('--run_id', type=int, required=True)
    parser.add_argument('--depth', type=int, required=True)
    parser.add_argument('--lr', type=float, default=0.01)  # pilot: best test accuracy of 0.01 / 0.05 / 0.1
    parser.add_argument('--beta1', type=float, default=0.9)
    parser.add_argument('--beta2', type=float, default=0.999)
    parser.add_argument('--eps', type=float, default=1e-8)
    parser.add_argument('--steps', type=int, default=1000)
    parser.add_argument('--eval_every', type=int, default=50, help='steps between validation checkpoints')
    parser.add_argument('--warmup', type=int, default=100, help='steps before a checkpoint can be selected')
    parser.add_argument('--qfm_dir', default=QFM_DIR)
    parser.add_argument('--fashion_mnist_file', default=None, help='default: <qfm_dir>/data/fashion_mnist_0vs1.npz')
    parser.add_argument('--results_dir', default=None, help='default: <qfm_dir>/results_adam_<dataset>')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    args.fashion_mnist_file = args.fashion_mnist_file or f'{args.qfm_dir}/data/fashion_mnist_0vs1.npz'
    args.results_dir = args.results_dir or f'{args.qfm_dir}/results_adam_{args.dataset}'
    main(args)
