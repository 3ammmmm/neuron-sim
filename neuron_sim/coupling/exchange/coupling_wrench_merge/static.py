"""World-space reaction blocks for a single shared rigid step."""

from typing import NamedTuple

import numpy as np

from neuron_sim.types import Binding

STAGES = ()


class Source(NamedTuple):
    """One family, (E,S) slots. Vectors are rigid-side quantities at point.

    SPH/FEM/cloth/cable use force, MPM impulse, PBD signed multiplier.
    Optional moment is about point, in the corresponding angular units.
    """

    family: str
    source_id: np.ndarray
    body_id: np.ndarray
    active: np.ndarray
    start: np.ndarray
    end: np.ndarray
    point: np.ndarray
    reaction: np.ndarray
    moment: np.ndarray | None = None


class Merge(NamedTuple):
    body_impulse: np.ndarray
    angular_impulse: np.ndarray
    support_impulse: np.ndarray
    support_angular_impulse: np.ndarray
    body_force: np.ndarray
    body_torque: np.ndarray
    xfrc_applied: np.ndarray
    source_valid: np.ndarray


BINDING = Binding('coupling_wrench_merge', ('xipos', 'fixed', 'step_start', 'step_end', 'sources'), Merge._fields)
