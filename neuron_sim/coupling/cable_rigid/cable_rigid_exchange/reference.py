"""Tension-only links between cable_batch_state material points and cable_rigid_coupling rigid ends."""

from typing import NamedTuple

import numpy as np

from neuron_sim.cable.core.cable_bending_geometry.reference import _normalize
from neuron_sim.coupling.cable_rigid.cable_rigid_coupling import reference as cable_rigid_coupling
from neuron_sim.coupling.cable_rigid.cable_rigid_exchange.static import BINDING as BINDING
from neuron_sim.primitives.vector_math import reference as _math


class Exchange(NamedTuple):
    active: np.ndarray
    cable_slot: np.ndarray
    left: np.ndarray
    right: np.ndarray
    fraction: np.ndarray
    material: np.ndarray
    point: np.ndarray
    point_velocity: np.ndarray
    anchor_position: np.ndarray
    anchor_velocity: np.ndarray
    tension: np.ndarray
    point_force: np.ndarray
    node_force: np.ndarray
    body_force: np.ndarray
    body_torque: np.ndarray
    node_impulse: np.ndarray
    body_impulse: np.ndarray
    angular_impulse: np.ndarray
    committed: np.ndarray
    history_id: np.ndarray
    history_impulse: np.ndarray


def _lookup(ids):
    live = np.flatnonzero(ids >= 0)
    table = {ids[slot]: slot for slot in live}
    if len(table) != len(live) or np.any(ids < -1):
        raise ValueError('duplicate or invalid identity')
    return table


def _locate(cable_id, reverse, node_id, arc, connection_id, target_cable, target_node, coordinate):
    cable_slot, left, right = np.full((3, *connection_id.shape), -1, dtype=np.int64)
    fraction, material = np.zeros((2, *connection_id.shape), dtype=arc.dtype)
    for env, row in enumerate(cable_id):
        cables = _lookup(row)
        grids = {}
        for slot, ids in enumerate(node_id[env]):
            nodes = _lookup(ids)
            slots = np.flatnonzero(ids >= 0)
            if reverse[env, slot]:
                slots = slots[::-1]
            values = arc[env, slot, slots]
            if (row[slot] < 0 and nodes) or not np.isfinite(values).all() or np.any(np.diff(values) <= 0):
                raise ValueError('invalid material interval')
            grids[slot] = nodes, slots, values
        for link in _lookup(connection_id[env]).values():
            index = env, link
            slot = cables.get(target_cable[index])
            if slot is None:
                continue
            nodes, slots, values = grids[slot]
            key = target_node[index]
            if key >= 0:
                if key not in nodes:
                    continue
                left[index] = right[index] = nodes[key]
                material[index] = arc[env, slot, nodes[key]]
            else:
                value = coordinate[index]
                if not len(values) or not values[0] <= value <= values[-1]:
                    continue
                material[index] = value
                if len(values) == 1:
                    left[index] = right[index] = slots[0]
                else:
                    end = min(np.searchsorted(values, value, side='right'), len(values) - 1)
                    left[index], right[index] = slots[end - 1:end + 1]
                    fraction[index] = (value - values[end - 1]) / (values[end] - values[end - 1])
            cable_slot[index] = slot
    return cable_slot, left, right, fraction, material


def _links(point, speed, owner, anchor, rest, stiffness, damping, xpos, xquat, linear, omega, dt):
    shape = owner.shape
    active = owner >= 0
    body = np.nonzero(active)[0], owner[active]
    arm = _math.rotate(anchor[active], xquat[body])
    end, end_speed = np.zeros_like(point), np.zeros_like(speed)
    end[active] = xpos[body] + arm
    end_speed[active] = linear[body] + np.cross(omega[body], arm)
    length, tangent = _normalize(end - point)
    rate = np.sum((end_speed - speed) * tangent, axis=-1)
    taut = active & (length > rest) & (stiffness * (length - rest) + damping * rate > 0)

    edges = np.arange(2 * shape[1]).reshape(2, -1).T
    paired = np.concatenate((point, end), axis=1)
    owners = np.concatenate((np.full_like(owner, -1), owner), axis=1)
    zero = np.zeros_like(xpos)
    step = cable_rigid_coupling.run(
        paired, np.concatenate((speed, end_speed), axis=1), 0, edges, rest, stiffness, damping,
        paired, 0, 0, owners, np.concatenate((np.zeros_like(anchor), anchor), axis=1),
        xpos, xquat, linear, omega, np.zeros_like(xpos[..., 0]), np.eye(3, dtype=xpos.dtype),
        zero, zero, 0, dt, edge_valid=taut, body_fixed=True)
    return end, end_speed, step.cable.tension, step.cable.node_force[:, :shape[1]], step.body_force, step.body_torque


def run(cable_id, reverse, node_id, arc, position, velocity, connection_id, target_cable,
        target_node, coordinate, body_id, anchor, rest_length, stiffness, damping,
        xpos, xquat, body_velocity, omega, dt, frame, arc_frame, committed, history_id, history_impulse):
    """Return loads at frozen geometry, not an integration step. Apply forces OR impulses once.

    cable_batch_state nodes use (env, cable, slot); links and bodies use (env, index).
    Vectors append xyz, quaternions wxyz. target_node=-1 selects absolute material
    coordinate; otherwise follow that node ID. left/right are slots in ascending
    material order. A link pulls only beyond its positive rest length.

    connection_id=-1 disables a link. Assign a fresh ID when replacing a link
    or changing its target/owner. Carry the final three fields forward, initially
    -1, -1 and zero. History sums world impulses on the cable by live link ID,
    including across slot changes and slack, never across exit. Frame stamps
    are per environment; arc_frame travels with the supplied material snapshot.
    """
    dtype = arc.dtype
    if arc.ndim != 3 or connection_id.ndim != 2 or xpos.ndim != 3 or dtype not in (np.float32, np.float64):
        raise ValueError('expected floating cable grid and batched connections')
    batch = (len(arc),)
    links = (*batch, connection_id.shape[1])
    bodies = (*batch, xpos.shape[1])

    def check(shape, kind, *arrays):
        for array in arrays:
            if array.shape != shape or not (array.dtype.kind == 'i' if kind is int else array.dtype == kind):
                raise ValueError('incompatible tensor shape or dtype')

    check(batch, int, frame, arc_frame, committed)
    if np.any(frame != arc_frame) or np.any(frame <= committed) or np.any(frame < 0):
        raise ValueError('stale interval or already committed frame')
    check(arc.shape[:2], int, cable_id)
    check(arc.shape[:2], bool, reverse)
    check(arc.shape, int, node_id)
    check((*arc.shape, 3), dtype, position, velocity)
    check(links, int, connection_id, target_cable, target_node, body_id, history_id)
    check(links, dtype, coordinate, rest_length, stiffness, damping)
    check((*links, 3), dtype, anchor, history_impulse)
    check((*bodies, 3), dtype, xpos, body_velocity, omega)
    check((*bodies, 4), dtype, xquat)
    dt = np.broadcast_to(np.asarray(dt, dtype=dtype), batch)
    enabled = connection_id >= 0
    if np.any(enabled & ((body_id < 0) | (body_id >= bodies[1]) | (target_cable < 0) | (target_node < -1))):
        raise ValueError('invalid connection target')
    if not np.isfinite(coordinate[enabled & (target_node == -1)]).all() or not np.isfinite(dt).all():
        raise ValueError('invalid coordinate or step')
    slot, left, right, fraction, material = _locate(
        cable_id, reverse, node_id, arc, connection_id, target_cable, target_node, coordinate)
    active = slot >= 0
    env = np.nonzero(active)[0]
    start = env, slot[active], left[active]
    end = env, slot[active], right[active]
    weight = fraction[active, None]

    def gather(field):
        result = np.zeros_like(anchor)
        result[active] = (1 - weight) * field[start] + weight * field[end]
        return result

    point, speed = gather(position), gather(velocity)
    ends, speeds, tension, load, force, torque = _links(
        point, speed, np.where(active, body_id, -1), anchor, np.where(active, rest_length, 1),
        np.where(active, stiffness, 0), np.where(active, damping, 0), xpos, xquat, body_velocity, omega, dt)
    node_force = np.zeros_like(position)
    np.add.at(node_force, start, (1 - weight) * load[active])
    np.add.at(node_force, end, weight * load[active])
    history = load * dt[:, None, None]
    for row, ids in enumerate(history_id):
        previous = _lookup(ids)
        for index in np.flatnonzero(active[row]):
            old = previous.get(connection_id[row, index])
            if old is not None:
                history[row, index] += history_impulse[row, old]
    step = dt[:, None, None]
    return Exchange(active, slot, left, right, fraction, material, point, speed, ends, speeds, tension, load,
                    node_force, force, torque, node_force * step[:, None], force * step, torque * step,
                    frame.copy(), np.where(active, connection_id, -1), history)
