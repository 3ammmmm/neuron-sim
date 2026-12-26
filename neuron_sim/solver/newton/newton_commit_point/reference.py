# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/solver.py (MuJoCo 4.1.0).
# Changes: isolate the selected Newton endpoint.
from typing import NamedTuple

import numpy as np

from neuron_sim.solver.core.solver_common.reference import init_context


class CommitPoint(NamedTuple):
    qacc: np.ndarray
    efc_force: np.ndarray


def newton_commit_point(model, data, qacc, search, alpha):
    """Commit one selected step length per environment and rebuild its row forces."""
    endpoint = qacc + alpha[:, None] * search
    return CommitPoint(endpoint, init_context(model, data, endpoint).efc_force)
