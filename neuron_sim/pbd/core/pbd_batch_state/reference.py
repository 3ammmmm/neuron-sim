"""Standalone PBD batches with shared, slot-indexed distance bindings."""

from dataclasses import dataclass, fields
from typing import NamedTuple

import numpy as np

from neuron_sim.pbd.scheduling.pbd_frame_history.reference import FrameHistory
from neuron_sim.pbd.scheduling.pbd_variable_history.reference import pbd_variable_history


@dataclass(frozen=True, eq=False)
class Binding:
    """Shared initial data. Endpoints index node_id, not the previous binding."""

    node_id: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    inv_mass: np.ndarray
    constraint_id: np.ndarray
    endpoints: np.ndarray
    rest_length: np.ndarray
    compliance: np.ndarray

    def __post_init__(self):
        for field in fields(self):
            value = np.array(getattr(self, field.name), copy=True)
            value.flags.writeable = False
            object.__setattr__(self, field.name, value)
        for ids in (self.node_id, self.constraint_id):
            if ids.ndim != 1 or ids.dtype.kind != 'i' or np.any(ids < 0) or len(np.unique(ids)) != len(ids):
                raise ValueError('expected unique nonnegative signed integer IDs')
        nodes, edges = len(self.node_id), len(self.constraint_id)
        if (self.endpoints.shape != (edges, 2) or self.endpoints.dtype.kind not in 'iu'
                or np.any(self.endpoints < 0) or np.any(self.endpoints >= nodes)
                or np.any(self.endpoints[:, 0] == self.endpoints[:, 1])):
            raise ValueError('expected distinct in-range node slots')
        dtype = self.position.dtype
        if dtype not in (np.float32, np.float64):
            raise TypeError('expected float32 or float64')
        for value, shape in ((self.position, (nodes, 3)), (self.velocity, (nodes, 3)),
                             (self.inv_mass, (nodes,)), (self.rest_length, (edges,)), (self.compliance, (edges,))):
            if value.shape != shape or value.dtype != dtype or not np.isfinite(value).all():
                raise ValueError('incompatible binding values')
            if value.ndim == 1 and np.any(value < 0):
                raise ValueError('negative mass or constraint parameter')

    def keys(self):
        pairs = np.sort(self.node_id[self.endpoints], axis=1)
        return zip(self.constraint_id, map(tuple, pairs), self.rest_length, self.compliance, strict=True)


class BatchState(NamedTuple):
    binding: Binding
    position: np.ndarray
    velocity: np.ndarray
    multiplier: np.ndarray
    history_valid: np.ndarray
    timestep: np.ndarray


class BatchStep(NamedTuple):
    state: BatchState
    predicted_position: np.ndarray
    claimed_slot: np.ndarray
    initial_multiplier: np.ndarray


def initialize(binding: Binding, nenv: int) -> BatchState:
    if not isinstance(nenv, (int, np.integer)) or isinstance(nenv, bool) or nenv < 0:
        raise ValueError('expected nonnegative environment count')
    position = np.broadcast_to(binding.position, (nenv, *binding.position.shape)).copy()
    velocity = np.broadcast_to(binding.velocity, position.shape).copy()
    velocity[:, binding.inv_mass == 0] = 0
    shape = (nenv, len(binding.constraint_id))
    return BatchState(binding, position, velocity, np.zeros(shape, position.dtype), np.zeros(shape, bool),
                      np.zeros(nenv, position.dtype))


def reset(state: BatchState, mask) -> BatchState:
    """Restore only selected rows, without sharing writable state with the source."""
    if not isinstance(mask, np.ndarray) or mask.dtype != np.bool_ or mask.shape != (len(state.position),):
        raise ValueError('expected boolean (nenv,) reset mask')
    fresh = initialize(state.binding, np.count_nonzero(mask))
    result = BatchState(state.binding, *(value.copy() for value in state[1:]))
    for target, source in zip(result[1:], fresh[1:], strict=True):
        target[mask] = source
    return result


def migrate(state: BatchState, binding: Binding) -> BatchState:
    """Rebind by ID. Fixed nodes use the new anchors; distance multipliers are unoriented."""
    if binding.position.dtype != state.position.dtype:
        raise TypeError('cannot change batch precision')
    result = initialize(binding, len(state.position))
    nodes = {key: slot for slot, key in enumerate(state.binding.node_id)}
    for slot, key in enumerate(binding.node_id):
        if key in nodes and binding.inv_mass[slot] > 0:
            old = nodes[key]
            result.position[:, slot] = state.position[:, old]
            result.velocity[:, slot] = state.velocity[:, old]
    edges = {key: slot for slot, key in enumerate(state.binding.keys())}
    for slot, key in enumerate(binding.keys()):
        if key in edges and binding.inv_mass[binding.endpoints[slot]].any():
            old = edges[key]
            valid = state.history_valid[:, old]
            result.history_valid[:, slot] = valid
            result.multiplier[valid, slot] = state.multiplier[valid, old]
    result.timestep[:] = state.timestep
    return result


def advance(state: BatchState, timestep, acceleration, iterations, *, constraint_valid=None) -> BatchStep:
    """Advance all environments by one common step. Claims refer to the current binding."""
    binding = state.binding
    shape = state.multiplier.shape
    if constraint_valid is None:
        constraint_valid = np.ones(shape, bool)
    mass = np.broadcast_to(binding.inv_mass, state.position.shape[:2])
    rest = np.broadcast_to(binding.rest_length, shape)
    compliance = np.broadcast_to(binding.compliance, shape)
    durations = state.timestep[state.history_valid.any(axis=1)]
    history = None
    if durations.size:
        if not np.all(durations == durations[0]):
            raise ValueError('expected one previous step duration across active histories')
        history = FrameHistory(durations[0], np.broadcast_to(binding.constraint_id, shape), binding.endpoints,
                               rest, compliance, state.history_valid, state.multiplier)
    frame = pbd_variable_history(timestep, state.position, state.velocity, acceleration, mass, rest, compliance,
                                 binding.endpoints, np.ones(mass.shape, bool), constraint_valid, iterations,
                                 binding.constraint_id, history=history)
    updated = BatchState(binding, frame.position, frame.velocity, frame.history.multiplier, frame.history.valid,
                         np.full(shape[0], frame.history.timestep, state.position.dtype))
    return BatchStep(updated, frame.predicted_position, frame.claimed_slot, frame.initial_multiplier)
