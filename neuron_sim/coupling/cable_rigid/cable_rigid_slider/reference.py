"""Frictionless rigid sliders on a frozen piecewise-linear material chain."""

from typing import NamedTuple

import numpy as np

from neuron_sim.coupling.cable_rigid.cable_rigid_slider.static import BINDING as BINDING
from neuron_sim.primitives.vector_math import reference as _math


class SliderStep(NamedTuple):
    velocity: np.ndarray
    body_velocity: np.ndarray
    omega: np.ndarray
    arc_length: np.ndarray
    segment: np.ndarray
    fraction: np.ndarray
    next_segment: np.ndarray
    next_fraction: np.ndarray
    point: np.ndarray
    anchor_position: np.ndarray
    relative_velocity: np.ndarray
    relative_speed: np.ndarray
    stopped: np.ndarray
    impulse: np.ndarray
    node_impulse: np.ndarray
    body_impulse: np.ndarray
    angular_impulse: np.ndarray
    reaction: np.ndarray
    body_reaction: np.ndarray
    angular_reaction: np.ndarray


def _locate(ends, distance):
    index = min(ends.searchsorted(distance, side='right'), len(ends) - 1)
    start = ends[index - 1] if index else ends.dtype.type(0)
    return index, (distance - start) / (ends[index] - start)


def _slide(response, tangent, relative):
    normal = np.cross(tangent, np.eye(3, dtype=tangent.dtype)[np.argmin(abs(tangent))])
    basis = np.stack((normal, np.cross(tangent, normal)))
    impulse = basis.T @ np.linalg.solve(basis @ response @ basis.T, -basis @ relative)
    return impulse, tangent @ (relative + response @ impulse)


def run(position, velocity, inv_mass, rest_length, xpos, xquat, body_velocity, omega,
        body_inv_mass, inv_inertia, body_id, anchor, arc_length, dt, fixed=False, active=True) -> SliderStep:
    """Project velocities once in slot order, including repeated nodes and bodies.

    States are world (env, node/body, 3), unit wxyz xquat maps local COM
    offsets to world, and inv_inertia is world SPD for mobile bodies. Zero
    inverse mass or fixed prescribes the input velocity. Reactions cancel
    applied impulses on supports. No pose integration or gap correction:
    angular momentum balance assumes coincident entry point and anchor.

    arc_length (env, slot) measures rest length; body_id, local anchor and
    active broadcast over slots. dt broadcasts over environments. Disabled
    slots (-1 or inactive), zero dt and unusable chains pass through with
    segment -1. Zero rest spans are omitted. Collapsed current spans cost
    no travel; an entry inside one remains dormant until it reopens.

    Point, relative velocity (body minus cable) and impulse on body use
    entry weights. Transport signed projected speed around corners without
    bend impulses. On reaching either end, replace the free solve by a full
    stop at the frozen entry Jacobian. Exit weights belong to the next step.
    """
    dtype = position.dtype
    if dtype not in (np.float32, np.float64) or any(
        state.dtype != dtype for state in (velocity, xpos, xquat, body_velocity, omega)
    ):
        raise TypeError('expected matching float32 or float64 states')
    if position.ndim != 3 or position.shape[-1] != 3 or position.shape[1] < 2 or velocity.shape != position.shape:
        raise ValueError('expected matching (env, node, 3) states with at least two nodes')
    nenv, nnode = position.shape[:2]
    if (xpos.ndim != 3 or xpos.shape[::2] != (nenv, 3) or body_velocity.shape != xpos.shape
            or omega.shape != xpos.shape or xquat.shape != (*xpos.shape[:2], 4)):
        raise ValueError('expected matching body states and wxyz quaternions')
    arc = np.array(arc_length, dtype=dtype, copy=True)
    if arc.ndim != 2 or len(arc) != nenv:
        raise ValueError('expected (env, slot) material coordinates')
    slots = arc.shape
    owner = np.broadcast_to(body_id, slots)
    active = np.broadcast_to(active, slots)
    fixed = np.broadcast_to(fixed, position.shape[:2])
    if active.dtype != np.bool_ or fixed.dtype != np.bool_:
        raise TypeError('expected boolean masks')
    if owner.dtype.kind not in 'iu' or np.any((owner < -1) | (owner >= xpos.shape[1])):
        raise ValueError('expected body indices or -1')

    def field(value, shape):
        return np.broadcast_to(np.asarray(value, dtype=dtype), shape)

    dt = field(dt, (nenv,))
    rest = field(rest_length, (nenv, nnode - 1))
    node_inv = field(inv_mass, position.shape[:2])
    body_inv = field(body_inv_mass, xpos.shape[:2])
    for value in (dt, rest, node_inv, body_inv):
        if not np.all(np.isfinite(value) & (value >= 0)):
            raise ValueError('expected finite nonnegative time, lengths and inverse masses')
    node_inv = np.where(fixed, 0, node_inv)
    inertia = field(inv_inertia, (*xpos.shape[:2], 3, 3))
    local = field(anchor, (*slots, 3))
    wire, linear, spin = velocity.copy(), body_velocity.copy(), omega.copy()
    node_impulse, body_impulse, angular = (np.zeros_like(state) for state in (wire, linear, spin))
    segment = np.full(slots, -1, dtype=np.int32)
    next_segment = segment.copy()
    fraction, next_fraction, speed = (np.zeros_like(arc) for _ in range(3))
    point, world, relative, impulse = (np.zeros((*slots, 3), dtype=dtype) for _ in range(4))
    stopped = np.zeros(slots, dtype=bool)
    eye = np.eye(3, dtype=dtype)
    delta = np.diff(position, axis=1)
    lengths = np.linalg.norm(delta, axis=-1)
    for env in range(nenv):
        edges = np.flatnonzero(rest[env] > 0)
        material = np.cumsum(rest[env, edges])
        distance = np.cumsum(lengths[env, edges])
        moving = np.flatnonzero(lengths[env, edges] > 0)
        if not moving.size or not dt[env]:
            continue
        for slot in np.flatnonzero(active[env] & (owner[env] >= 0)):
            key = env, slot
            body = env, owner[key]
            arc[key] = np.clip(arc[key], 0, material[-1])
            index, weight = _locate(material, arc[key])
            edge = edges[index]
            length = lengths[env, edge]
            if not length:
                continue
            segment[key], fraction[key] = edge, weight
            nodes = env, slice(edge, edge + 2)
            weights = np.array([1 - weight, weight], dtype=dtype)
            tangent = delta[env, edge] / length
            arm = _math.rotate(local[key], xquat[body])
            point[key] = weights @ position[nodes]
            world[key] = xpos[body] + arm
            relative[key] = linear[body] + np.cross(spin[body], arm) - weights @ wire[nodes]
            diagonal = body_inv[body] + weights**2 @ node_inv[nodes]
            response = diagonal * eye
            if body_inv[body]:
                skew = np.cross(eye, arm)
                response += skew @ inertia[body] @ skew.T
            if not diagonal:
                next_segment[key], next_fraction[key] = edge, weight
                continue
            applied, slip = _slide(response, tangent, relative[key])
            start = distance[index - 1] if index else dtype.type(0)
            travel = start + weight * length + dt[env] * slip
            if (travel <= 0 and slip < 0) or (travel >= distance[-1] and slip > 0):
                stopped[key] = True
                applied = np.linalg.solve(response, -relative[key])
                slip = 0
            speed[key] = slip
            if stopped[key] or slip != 0:
                target, ratio = _locate(distance[moving], np.clip(travel, 0, distance[-1]))
                index, weight = moving[target], ratio
                base = material[index - 1] if index else dtype.type(0)
                arc[key] = base + weight * (material[index] - base)
            next_segment[key], next_fraction[key] = edges[index], weight
            torque = np.cross(arm, applied)
            load = -weights[:, None] * applied
            impulse[key] = applied
            node_impulse[nodes] += load
            body_impulse[body] += applied
            angular[body] += torque
            mobile = node_inv[nodes][:, None]
            np.add(wire[nodes], mobile * load, out=wire[nodes], where=mobile > 0)
            if body_inv[body]:
                linear[body] += body_inv[body] * applied
                spin[body] += inertia[body] @ torque

    support = body_inv[..., None] == 0
    return SliderStep(wire, linear, spin, arc, segment, fraction, next_segment, next_fraction,
                      point, world, relative, speed, stopped, impulse, node_impulse, body_impulse, angular,
                      np.where(node_inv[..., None] == 0, -node_impulse, 0),
                      np.where(support, -body_impulse, 0), np.where(support, -angular, 0))
