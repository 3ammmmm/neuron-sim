"""Batch ports for an ordered cable with two prescribed reel supports."""

from typing import NamedTuple

import numpy as np

from neuron_sim.types import Binding

STAGES = ()


class State(NamedTuple):
    """Node vectors (E,N,3); first material coordinate, span and direction (E,)."""

    position: np.ndarray
    velocity: np.ndarray
    origin: np.ndarray
    deployed: np.ndarray
    reverse: np.ndarray


class CableDualReel(NamedTuple):
    """Interval, travel and works (E,2); segment fields (E,N-1); reaction (E,N,3)."""

    state: State
    interval: np.ndarray
    remaining: np.ndarray
    actual_change: np.ndarray
    reference_length: np.ndarray
    tension: np.ndarray
    reaction: np.ndarray
    no_response: np.ndarray
    work: np.ndarray
    support_work: np.ndarray


BINDING = Binding(
    'cable_dual_reel',
    State._fields + ('inv_mass', 'segment_weight', 'capacity', 'request', 'travel',
                     'endpoint_position', 'endpoint_velocity', 'external_force'),
    State._fields + CableDualReel._fields[1:],
)
