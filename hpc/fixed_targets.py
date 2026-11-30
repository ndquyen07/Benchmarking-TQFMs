"""
Train with the target basis states of the noisy LLL run instead of choosing them again.

With shots, choose_class_patterns picks the targets greedily from measured basis-state probabilities at the initial
theta. Several of these choices are near ties (gap below 0.01 in 19 of the 140 greedy steps of the 60 noisy LLL runs),
so choosing again for ML could give a run other targets than its LLL pair. use_lll_targets() makes the ML run use
the targets its LLL run trained with (noisy_lll_targets.json), so the two runs differ only in the loss.

The targets travel in an environment variable and install() patches choose_class_patterns in every process that
imports the wrapper script: the main process, and worker processes whether they are forked (they inherit the patch)
or spawned (they re-import the main script, whose top level calls install()).
"""
import json
import os

import numpy as np

TARGETS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'noisy_lll_targets.json')
ENV = 'TQFM_FIXED_TARGETS'


def _choose_class_patterns(self, X, y):
    patterns = json.loads(os.environ[ENV])
    labels = np.unique(y)
    if sorted(str(int(label)) for label in labels) != sorted(patterns):
        raise ValueError(f'labels {labels} do not match the fixed targets {patterns}')
    return {label: patterns[str(int(label))] for label in labels}


def install():
    """Patch choose_class_patterns when fixed targets are set (no-op otherwise)."""
    if ENV not in os.environ:
        return
    from src.feature_map import TrainableQuantumFeatureMap
    TrainableQuantumFeatureMap.choose_class_patterns = _choose_class_patterns
    try:
        from src.feature_map_shots import ShotTrainableQuantumFeatureMap
        ShotTrainableQuantumFeatureMap.choose_class_patterns = _choose_class_patterns
    except ImportError:
        pass


def use_lll_targets(dataset, run_id):
    with open(TARGETS_FILE) as f:
        patterns = json.load(f)[dataset][str(run_id)]
    os.environ[ENV] = json.dumps(patterns)
    install()
    print(f'Targets fixed to those of the noisy LLL run {run_id}: {patterns}', flush=True)
