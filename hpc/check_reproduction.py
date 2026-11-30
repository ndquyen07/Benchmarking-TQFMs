"""
Check whether this machine's software reproduces the stored runs before submitting new jobs.

Reruns short optimizations (120 function evaluations) from the saved shared_init_theta and compares
their ML and LLL loss trajectories with the stored .pkl files. A different COBYLA (scipy) version shows
up right after COBYLA's initial simplex, so 120 evaluations are enough.

Usage (from the hpc folder on the cluster): srun -c 3 python3.13 check_reproduction.py
"""
import argparse
import glob
import os
import pickle
import subprocess
import sys
import tempfile

import numpy as np

CHECKS = [  # (results folder, script that starts from the saved init theta, run, depth, stored runs it represents)
    ('results_losses_moons', 'parallel_losses_moon_from_Eff.py', 1, 1, 'moons/circles runs 1-20 (2026-03-09)'),
    ('results_losses_gaussian', 'parallel_losses_gauss_3class_from_Eff.py', 1, 1, 'gaussian #Layers 1-3 (2026-02-11)'),
    ('results_losses_gaussian', 'parallel_losses_gauss_3class_from_Eff.py', 1, 4, 'gaussian #Layers 4-6 (2026-04-14)'),
]
LOSSES = ['pre_determine_inner', 'log_likelihood_macro']  # DL skipped: its normalization changed for gaussian #Layers 1-3
N_EVALS = 120


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    parser.add_argument('--qfm_dir', default='/data/ndquyen/qfm', help='folder containing the results_losses_* folders')
    args = parser.parse_args()

    import platform
    import qiskit
    import qiskit_algorithms
    import scipy
    print(f'python {platform.python_version()}, numpy {np.__version__}, scipy {scipy.__version__}, '
          f'qiskit {qiskit.__version__}, qiskit_algorithms {qiskit_algorithms.__version__}\n')

    for folder, script, run, depth, label in CHECKS:
        stored_dir = os.path.join(args.qfm_dir, folder)
        with tempfile.TemporaryDirectory() as tmp:
            proc = subprocess.run(
                [sys.executable, script, '--run_id', str(run), '--depth', str(depth), '--ansatz', 'EfficientSU2',
                 '--maxiter', str(N_EVALS), '--warmup', '50', '--results_dir', tmp,
                 '--init_theta_source_dir', stored_dir],
                capture_output=True, text=True, env=dict(os.environ, PYTHONIOENCODING='utf-8'))
            if proc.returncode != 0:
                print(f'[{label}] rerun FAILED:\n{proc.stderr[-2000:]}')
                continue
            verdicts = []
            for loss in LOSSES:
                pattern = f'tqfm_{loss}_depth{depth}_*_run{run}.pkl'
                with open(glob.glob(os.path.join(tmp, pattern))[0], 'rb') as f:
                    new = np.asarray(pickle.load(f).loss_history)
                with open(glob.glob(os.path.join(stored_dir, pattern))[0], 'rb') as f:
                    old = np.asarray(pickle.load(f).loss_history[:len(new)])
                diff = np.flatnonzero(np.abs(new - old) > 1e-12)
                verdicts.append('identical' if not len(diff) else f'differs from evaluation {diff[0]}')
        same = all(v == 'identical' for v in verdicts)
        print(f'[{label}] {"REPRODUCED" if same else "NOT reproduced"}: '
              + ', '.join(f'{l}: {v}' for l, v in zip(LOSSES, verdicts)))


if __name__ == '__main__':
    main()
