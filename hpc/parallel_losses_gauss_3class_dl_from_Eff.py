"""
Parallel TQFM training on the 3-class Gaussian dataset -- DL loss (hilbert_schmidt) ONLY, with hardware noise.

Same as parallel_losses_gauss_3class_loglik_from_Eff.py (the noisy LLL experiment) with the loss
switched to hilbert_schmidt (one worker). Loads the SAME shared init_theta from
results_losses_gauss_3class_Eff so results pair run by run with the noisy LLL and ML runs.
Run with --hs_estimator upper (run_dl_noisy_local.sh): the shot-based DL estimator without repeated circuits.
Uses shot-based inversion-test simulation.
"""
import argparse

from sklearn.datasets import make_gaussian_quantiles
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

from parallel_training import (
    TrainingConfig,
    add_common_cli_args,
    config_from_args,
    run_parallel_training,
)

# Only the DL loss (instead of the default 3-loss set).
LOSS_FUNCTIONS = ["hilbert_schmidt"]


def load_gauss_data(config: TrainingConfig):
    n_total = config.n_train + config.n_val + config.n_test
    X_all, y_all = make_gaussian_quantiles(
        mean=None, cov=1.0, n_samples=n_total, n_features=2, n_classes=3,
        random_state=config.run_id,
    )

    X_temp, X_test, y_temp, y_test = train_test_split(
        X_all, y_all, test_size=config.n_test, random_state=42, stratify=y_all
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=config.n_val, random_state=42, stratify=y_temp
    )

    scaler = MinMaxScaler(feature_range=(-1, 1))
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    return X_train, y_train, X_val, y_val, X_test, y_test


def main():
    parser = argparse.ArgumentParser(
        description="Parallel TQFM training on gauss 3-class dataset -- DL loss only "
                    "(shot-based, init from Eff results)"
    )
    add_common_cli_args(
        parser,
        results_dir="/data/ndquyen/qfm/results_losses_gauss_3class_dl_from_Eff",
        init_theta_source_dir="/data/ndquyen/qfm/results_losses_gauss_3class_Eff",
    )
    args = parser.parse_args()

    config = config_from_args(
        args,
        default_results_dir="/data/ndquyen/qfm/results_losses_gauss_3class_dl_from_Eff",
        default_init_dir="/data/ndquyen/qfm/results_losses_gauss_3class_Eff",
    )
    data = load_gauss_data(config)
    run_parallel_training(config, *data, loss_functions=LOSS_FUNCTIONS)


if __name__ == "__main__":
    main()
