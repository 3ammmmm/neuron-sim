"""Local cable snapshots. No host layout registration or mesh generation."""

from typing import NamedTuple

import numpy as np

from neuron_sim.cable.core.cable_remesh import reference as cable_remesh
from neuron_sim.cable.core.cable_viscoelastic import reference as cable_viscoelastic


class Binding(NamedTuple):
    """Shared material constants, keyed by cable ID rather than storage slot."""

    stiffness: float
    transient_stiffness: float
    relaxation_time: float
    expansion: float = 0
    reference_temperature: float = 0


class State(NamedTuple):
    """All fields start with (env, cable slot). IDs use -1 for unused slots.

    Node tails are (capacity,), segment tails (capacity-1,); vectors append XYZ.
    Like CableMesh, a segment occupies the first of two successive live slots.
    arc is absolute material coordinate, decreasing in storage iff reverse.
    Temperature is the mass-specific transported scalar; other edge fields
    are totals, not densities. Node velocity is distinct from edge momentum.
    """

    cable_id: np.ndarray
    reverse: np.ndarray
    node_id: np.ndarray
    arc: np.ndarray
    fixed: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    reference_length: np.ndarray
    mass: np.ndarray
    momentum: np.ndarray
    plastic_stretch: np.ndarray
    internal_extension: np.ndarray
    temperature: np.ndarray


class Response(NamedTuple):
    state: State
    tension: np.ndarray
    node_force: np.ndarray
    reaction: np.ndarray


def _layout(nodes, dtype):
    if len(nodes) != 3 or np.dtype(dtype) not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 arc (env, cable, node)')
    batch = nodes[:2]
    edges = (*batch, max(0, nodes[-1] - 1))
    shapes = (batch, batch, nodes, nodes, nodes, (*nodes, 3), (*nodes, 3),
              edges, edges, (*edges, 3), edges, edges, edges)
    for name, shape in zip(State._fields, shapes, strict=True):
        kind = np.int64 if name.endswith('_id') else bool if name in ('fixed', 'reverse') else dtype
        yield name, shape, kind


def empty(nenv, ncable, capacity, dtype):
    """Allocate an independent batch with all cable and node slots vacant."""
    specs = _layout((nenv, ncable, capacity), dtype)
    return State(*(np.full(shape, -1 if name.endswith('_id') else 0, kind) for name, shape, kind in specs))


def _rows(state):
    for name, shape, kind in _layout(state.arc.shape, state.arc.dtype):
        value = getattr(state, name)
        valid = value.dtype.kind == 'i' if name.endswith('_id') else value.dtype == kind
        if not valid or value.shape != shape:
            raise ValueError(f'invalid shape or dtype for {name}')
    if np.any(state.cable_id < -1) or np.any(state.node_id < -1) or np.any(state.fixed & (state.node_id < 0)):
        raise ValueError('invalid ID or anchor')
    rows = {}
    for index, key in np.ndenumerate(state.cable_id):
        slots = np.flatnonzero(state.node_id[index] >= 0)
        if key == -1:
            if slots.size:
                raise ValueError('node without cable')
            continue
        identity = (index[0], int(key))
        if identity in rows or np.unique(state.node_id[index][slots]).size != slots.size:
            raise ValueError('duplicate cable or node identity')
        segments = slots[:-1]
        if state.reverse[index]:
            slots, segments = slots[::-1], segments[::-1]
        arc = state.arc[index][slots]
        if not np.isfinite(arc).all() or np.any(np.diff(arc) <= 0):
            raise ValueError('invalid material interval')
        for field in (state.position, state.velocity):
            if not np.isfinite(field[index][slots]).all():
                raise ValueError('invalid motion')
        for field in state[7:]:
            if not np.isfinite(field[index][segments]).all():
                raise ValueError('invalid material')
        if (np.any(state.reference_length[index][segments] <= 0) or np.any(state.mass[index][segments] < 0)
                or np.any(state.plastic_stretch[index][segments] < 0)
                or np.any(state.internal_extension[index][segments] < 0)):
            raise ValueError('invalid material totals')
        rows[identity] = index, slots, segments, arc
    return rows


def reset(state, initial, mask):
    """Replace complete selected environments, including topology and padding."""
    _rows(state)
    _rows(initial)
    mask = np.asarray(mask)
    if mask.shape != state.arc.shape[:1] or mask.dtype != bool:
        raise ValueError('expected boolean environment mask')
    result = State(*(value.copy() for value in state))
    for target, source in zip(result, initial, strict=True):
        if target.shape != source.shape or target.dtype != source.dtype:
            raise ValueError('incompatible reset layout')
        target[mask] = source[mask]
    return result


def _totals(state, index, segments):
    mass = state.mass[index][segments]
    return np.column_stack((state.reference_length[index][segments], mass, state.momentum[index][segments],
                            state.plastic_stretch[index][segments], state.internal_extension[index][segments],
                            mass * state.temperature[index][segments]))


def restore(previous, initial):
    """Transfer onto caller-supplied meshes in the same environment order.

    initial supplies new cables, exposed nodes, new anchors and uniform feed
    per target segment outside the old span. Surviving anchors must remain.
    Exact material points retain motion; inserted interior points interpolate.
    Integrate extensive histories and thermal content over the old intervals,
    then recover specific temperature. Neither input is modified.
    """
    old = _rows(previous)
    new = _rows(initial)
    if previous.arc.dtype != initial.arc.dtype or len(previous.arc) != len(initial.arc):
        raise ValueError('incompatible environments or precision')
    result = State(*(value.copy() for value in initial))
    for identity, (target, nodes, segments, arc) in new.items():
        if identity not in old:
            continue
        source, slots, edges, cuts = old[identity]
        anchors = cuts[previous.fixed[source][slots]]
        if not np.isin(anchors, arc[initial.fixed[target][nodes]]).all():
            raise ValueError('cannot remove a fixed material point')
        if not cuts.size:
            continue
        for node, point in zip(nodes, arc, strict=True):
            if point < cuts[0] or point > cuts[-1]:
                continue
            right = np.searchsorted(cuts, point)
            if initial.fixed[target][node] and point not in anchors:
                continue
            for dest, origin in ((result.position, previous.position), (result.velocity, previous.velocity)):
                values = origin[source]
                if cuts[right] == point:
                    dest[target][node] = values[slots[right]]
                else:
                    weight = (point - cuts[right - 1]) / (cuts[right] - cuts[right - 1])
                    dest[target][node] = (1 - weight) * values[slots[right - 1]] + weight * values[slots[right]]

        totals = _totals(previous, source, edges)
        feed = _totals(initial, target, segments)
        for edge, (slot, left, right) in enumerate(zip(segments, arc[:-1], arc[1:], strict=True)):
            start, stop = max(left, cuts[0]), min(right, cuts[-1])
            if stop <= start:
                continue
            moved = cable_remesh._integrate(cuts, totals, start, stop)
            if start != left or stop != right:
                moved = moved + feed[edge] * (((start - left) + (right - stop)) / (right - left))
            address = (*target, slot)
            result.reference_length[address], result.mass[address] = moved[:2]
            result.momentum[address] = moved[2:5]
            result.plastic_stretch[address], result.internal_extension[address] = moved[5:7]
            original = np.searchsorted(cuts, left)
            if moved[1] and original < edges.size and cuts[original] == left and cuts[original + 1] == right:
                result.temperature[address] = previous.temperature[source][edges[original]]
            else:
                result.temperature[address] = moved[7] / moved[1] if moved[1] else 0
    return result


def run(bindings, state, dt):
    """Evaluate the viscoelastic response at restored geometry, advancing only relaxation history.

    bindings maps cable IDs to shared Binding values. dt is scalar or (nenv,).
    Thermal expansion acts on the original reference, not the plastic offset.
    """
    rows = _rows(state)
    step = np.broadcast_to(np.asarray(dt, dtype=state.arc.dtype), state.arc.shape[:1])
    tension = np.zeros_like(state.mass)
    force = np.zeros_like(state.position)
    reaction = np.zeros_like(force)
    history = state.internal_extension.copy()
    for (env, key), (index, nodes, segments, _) in rows.items():
        if not segments.size:
            continue
        material = bindings[key]
        delta = state.temperature[index][segments] - material.reference_temperature
        rest = state.reference_length[index][segments] * (1 + material.expansion * delta)
        rest += state.plastic_stretch[index][segments]
        order = np.arange(segments.size)
        response = cable_viscoelastic.run(
            state.position[index][None, nodes], np.column_stack((order, order + 1)), rest,
            material.stiffness, material.transient_stiffness, material.relaxation_time,
            history[index][segments], step[env], fixed=state.fixed[index][nodes])
        tension[index][segments] = response.tension[0]
        history[index][segments] = response.internal_extension[0]
        force[index][nodes] = response.node_force[0]
        reaction[index][nodes] = response.reaction[0]
    return Response(state._replace(internal_extension=history), tension, force, reaction)
