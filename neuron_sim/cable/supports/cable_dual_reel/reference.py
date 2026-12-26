"""Two-ended payout with one material budget and unilateral length limits."""

import numpy as np

from neuron_sim.cable.supports.cable_dual_reel.static import BINDING, CableDualReel, State
from neuron_sim.cable.core.cable_tension_limit import reference as cable_tension_limit

__all__ = ['BINDING', 'CableDualReel', 'State', 'run']


def _allocate(command, deployed, capacity):
    payout = np.maximum(command, 0)
    takeup = np.maximum(-command, 0)
    feed = payout.sum(axis=1)
    draw = takeup.sum(axis=1)
    reserve = capacity - deployed

    def share(demand, available):
        return np.divide(available, demand, out=np.ones_like(demand), where=demand > available)

    actual = payout * share(feed, reserve + draw)[:, None] - takeup * share(draw, deployed + feed)[:, None]
    span = np.clip(deployed + (feed - draw), 0, capacity)
    return actual, span


def run(state: State, inv_mass, segment_weight, capacity, request, travel, endpoint_position,
        endpoint_velocity, external_force, dt, iterations) -> CableDualReel:
    """Advance an open chain. All pairs are in node order (first, last).

    Request is signed distance (+ feeds); travel is the absolute stroke left
    for this step. Clip locally, exchange opposite flows, then divide scarce
    material proportionally among requests of the constrained sign. Capacity
    limits span, not absolute coordinates. Fixed nonnegative segment weights
    partition the new span, including after complete retraction.

    Prescribed support positions at entry advance with constant velocity.
    Sweep in increasing material order even when node order is reversed.
    Work is drive work on the cable (-terminal tension times actual feed);
    support_work separately includes translation against the support load.
    Feed result.state back with fresh commands and support data each step.
    """
    position = state.position
    dtype = position.dtype
    if (position.ndim != 3 or position.shape[1] < 2 or position.shape[2] != 3
            or dtype not in (np.float32, np.float64) or state.velocity.shape != position.shape
            or state.velocity.dtype != dtype):
        raise ValueError('expected matching float32/64 (nenv, nnode >= 2, 3) states')
    nenv, nodes = position.shape[:2]

    def field(value, *shape):
        array = np.broadcast_to(np.asarray(value, dtype=dtype), (nenv, *shape))
        if not np.isfinite(array).all():
            raise ValueError('expected finite cable fields')
        return array

    dt = np.asarray(dt, dtype=dtype)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected positive scalar dt')
    reverse = np.broadcast_to(state.reverse, (nenv,))
    if reverse.dtype != np.bool_:
        raise ValueError('expected boolean material direction')
    origin, deployed, capacity = map(field, (state.origin, state.deployed, capacity))
    travel = field(travel, 2)
    weights = field(segment_weight, nodes - 1)
    mass_inv = field(inv_mass, nodes).copy()
    if (np.any(deployed < 0) or np.any(deployed > capacity) or np.any(travel < 0)
            or np.any(weights < 0) or np.any(mass_inv < 0)):
        raise ValueError('invalid material budget, stroke, segment weight or inverse mass')

    def orient(array):
        mask = reverse.reshape((nenv,) + (1,) * (array.ndim - 1))
        return np.where(mask, array[:, ::-1], array)

    total = orient(weights).sum(axis=1, keepdims=True)
    if np.any(total <= 0):
        raise ValueError('expected positive total segment weight')
    command = np.clip(field(request, 2), -travel, travel)
    actual, span = _allocate(command, deployed, capacity)
    start = origin + np.where(reverse, actual[:, 0], -actual[:, 0])
    interval = np.stack((start, start + np.where(reverse, -span, span)), axis=1)
    lengths = span[:, None] * (weights / total)

    ends = [0, -1]
    speed = field(endpoint_velocity, 2, 3)
    initial = field(position, nodes, 3).copy()
    initial[:, ends] = field(endpoint_position, 2, 3) + dt * speed
    mass_inv[:, ends] = 0
    edges = np.column_stack((np.arange(nodes - 1), np.arange(1, nodes)))
    projected = cable_tension_limit.run(
        orient(initial), orient(field(state.velocity, nodes, 3)), orient(mass_inv), edges,
        orient(lengths), orient(field(external_force, nodes, 3)), dt, iterations,
    )
    velocity = orient(projected.velocity)
    velocity[:, ends] = speed
    next_state = State(orient(projected.position), velocity, start, span, reverse.copy())
    tension = orient(projected.tension)
    reaction = orient(projected.reaction)
    fixed = mass_inv == 0
    return CableDualReel(next_state, interval, capacity - span, actual, lengths, tension, reaction,
                         fixed[:, :-1] & fixed[:, 1:], -tension[:, ends] * actual,
                         dt * (reaction[:, ends] * speed).sum(axis=2))
