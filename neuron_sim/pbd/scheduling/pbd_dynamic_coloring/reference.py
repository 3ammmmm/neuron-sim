"""Rebuild writable-edge conflicts and project a distance network by color."""

from typing import NamedTuple

import numpy as np

from neuron_sim.pbd.scheduling.pbd_dynamic_topology.reference import EdgeHistory, pbd_dynamic_topology
from neuron_sim.pbd.core.pbd_velocity_recovery.reference import pbd_velocity_recovery


class DynamicColoringStep(NamedTuple):
    count: np.ndarray
    source_slot: np.ndarray
    conflicts: np.ndarray
    colors: np.ndarray
    overflow: np.ndarray
    migrated: np.ndarray
    history: EdgeHistory
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray


def _color(topology, inv_mass, budget):
    ids = topology.history.edge_id
    colors = np.full(ids.shape, -1, dtype=np.intp)
    conflicts = np.zeros((*ids.shape, ids.shape[1]), dtype=bool)
    for env, count in enumerate(topology.count):
        graph = conflicts[env]
        offsets = topology.node_offsets[env]
        for node in np.flatnonzero((inv_mass[env] > 0) & (np.diff(offsets) > 1)):
            edges = topology.incident_edges[env, offsets[node]:offsets[node + 1]]
            graph[np.ix_(edges, edges)] = True
        np.fill_diagonal(graph, False)
        spill = budget
        for edge in np.argsort(ids[env, :count]):
            used = set(colors[env, graph[edge]])
            color = 0
            while color in used:
                color += 1
            if color >= budget:
                color = spill
                spill += 1
            colors[env, edge] = color
    return conflicts, colors


def _groups(colors, history, inv_mass):
    if not np.array_equal(colors >= 0, history.edge_id >= 0):
        raise ValueError('each active edge needs a color')
    for color in range(colors.max(initial=-1) + 1):
        env, edge = np.nonzero(colors == color)
        nodes = history.endpoints[env, edge]
        weights = inv_mass[env[:, None], nodes]
        rows, ends = np.nonzero(weights > 0)
        writers = env[rows] * inv_mass.shape[1] + nodes[rows, ends]
        if len(np.unique(writers)) != len(writers):
            raise ValueError(f'conflicting writable particle in color {color}')
        yield env, edge, nodes, weights


def pbd_dynamic_coloring(timestep, position, velocity, acceleration, inv_mass, rest_length, compliance,
                         endpoints, edge_id, valid, constraint_valid, iterations, color_budget,
                         previous=None) -> DynamicColoringStep:
    """Use dynamic_topology slots and history, with distinct endpoints per live edge.

    Both conflict axes, colors and history use compact indices (source_slot
    maps back to input). In ascending ID order take the first free color
    below color_budget, otherwise assign a unique serial color starting at
    color_budget. Zero budget serializes all edges. Padding has color -1.
    Each round commits colors in ascending order, including serial colors.
    """
    for value in (iterations, color_budget):
        if not isinstance(value, (int, np.integer)) or isinstance(value, bool) or value < 0:
            raise ValueError('expected nonnegative integer iterations and color budget')
    topology = pbd_dynamic_topology(timestep, position, velocity, acceleration, inv_mass, rest_length,
                                    compliance, endpoints, edge_id, valid, constraint_valid, 0, previous)
    if not np.isfinite(inv_mass[valid]).all():
        raise ValueError('expected finite inverse mass')
    history = topology.history
    pairs = history.endpoints
    if np.any((history.edge_id >= 0) & (pairs[..., 0] == pairs[..., 1])):
        raise ValueError('expected distinct endpoints')
    budget = min(int(color_budget), edge_id.shape[1])
    conflicts, colors = _color(topology, inv_mass, budget)
    groups = list(_groups(colors, history, inv_mass))
    dt = position.dtype.type(timestep)
    projected = topology.predicted_position.copy()
    for _ in range(iterations):
        for env, edge, nodes, weights in groups:
            slots = topology.source_slot[env, edge]
            left, right = nodes.T
            delta = projected[env, left] - projected[env, right]
            length = np.hypot.reduce(delta, axis=1)
            response = weights.sum(axis=1)
            solve = (length > 0) & (response > 0)
            alpha = compliance[env, slots] / (dt * dt)
            residual = length - rest_length[env, slots] + alpha * history.multiplier[env, edge]
            change = -residual[solve] / (response[solve] + alpha[solve])
            correction = change[:, None] * (delta[solve] / length[solve, None])
            history.multiplier[env[solve], edge[solve]] += change
            for side, shift in enumerate((correction, -correction)):
                moving = weights[solve, side] > 0
                rows = env[solve][moving]
                cols = nodes[solve, side][moving]
                projected[rows, cols] += inv_mass[rows, cols, None] * shift[moving]
    recovered = pbd_velocity_recovery(dt, position, projected, inv_mass, valid)
    return DynamicColoringStep(topology.count, topology.source_slot, conflicts, colors, colors >= budget,
                               topology.migrated, history, topology.predicted_position, projected, recovered)
