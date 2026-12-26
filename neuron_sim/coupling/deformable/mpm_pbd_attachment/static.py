"""Local MPM/PBD attachment ports; history lasts one step."""

from typing import NamedTuple

import numpy as np

from neuron_sim.types import Binding

STAGES = ()


class History(NamedTuple):
    timestep: np.floating
    constraint_id: np.ndarray
    target_id: np.ndarray
    node_id: np.ndarray
    weights: np.ndarray
    compliance: np.ndarray
    multiplier: np.ndarray
    valid: np.ndarray


class Result(NamedTuple):
    particle_slot: np.ndarray
    particle_anchor: np.ndarray
    node_anchor: np.ndarray
    particle_response: np.ndarray
    node_response: np.ndarray
    claimed_slot: np.ndarray
    initial_multiplier: np.ndarray
    multiplier: np.ndarray
    valid: np.ndarray
    particle_correction: np.ndarray
    node_correction: np.ndarray
    particle_position: np.ndarray
    particle_velocity: np.ndarray
    node_position: np.ndarray
    node_velocity: np.ndarray
    history: History


BINDING = Binding(
    'mpm_pbd_attachment',
    ('timestep', 'particle_position', 'particle_velocity', 'particle_inv_mass', 'particle_valid',
     'material_id', 'node_position', 'node_velocity', 'node_inv_mass', 'node_valid', 'node_id',
     'constraint_id', 'target_id', 'bindings', 'weights', 'compliance', 'constraint_valid',
     'iterations', 'history', 'warm_start'),
    Result._fields,
)
