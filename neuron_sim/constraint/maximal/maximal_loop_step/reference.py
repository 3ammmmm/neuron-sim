"""Recover closed point constraints at the supplied pose, without time integration."""

import numpy as np

from neuron_sim.constraint.maximal.maximal_loop_step.static import BINDING as BINDING
from neuron_sim.constraint.maximal.maximal_loop_step.static import LoopModel, layout
from neuron_sim.constraint.maximal.maximal_loop_velocity import reference as maximal_loop_velocity
from neuron_sim.constraint.maximal.maximal_position_projection import reference as maximal_position_projection
from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.types import Data


def _cycles(nbody, ends, enabled):
    """Track forest paths to component roots as edge bitsets in joint ID order."""
    root = np.broadcast_to(np.arange(nbody), (len(enabled), nbody))
    path = np.zeros((*root.shape, len(ends)), bool)
    active = np.zeros_like(enabled)
    closure = np.zeros_like(enabled)
    for slot, (left, right) in enumerate(ends):
        same = root[:, left] == root[:, right]
        closure[:, slot] = enabled[:, slot] & same
        route = path[:, left] ^ path[:, right]
        route[:, slot] = True
        active |= closure[:, slot, None] & route
        merge = (enabled[:, slot] & ~same)[:, None] & (root == root[:, right, None])
        root = np.where(merge, root[:, left, None], root)
        path ^= merge[..., None] & route[:, None]
    return active, closure


def run(model: LoopModel, data: Data) -> Data:
    """Project only edges in enabled cycles, including parallel constraints.

    World COM state uses unit body-to-world wxyz; inverse inertia and anchor
    offsets are body-local. Fixed and kinematic ends keep their prescribed
    state. Position sweeps precede velocity sweeps at the recovered pose.
    Histories store end 1 minus end 0 residuals before and after each sweep;
    impulse is the total on end 1. Each call replaces all history slots.
    """
    for spec, shape, dtype in layout(model, data.nenv, data.dtype):
        value = getattr(data, spec.name)
        if value.shape != shape or value.dtype != dtype:
            raise ValueError(f'expected {spec.name} of shape {shape} and dtype {dtype}')
    order = np.argsort(model.joint_id)
    restore = np.argsort(order)
    ends = model.body_id[order]
    active, closure = _cycles(model.nbody, ends, data.enabled[:, order])
    support = data.fixed | data.kinematic
    mass = np.where(support, 0, data.inv_mass)
    inertia = np.where(support[..., None, None], 0, data.inv_inertia)
    anchors = np.where(active[..., None, None], data.local_anchor[:, order], 0)
    xpos, xquat = data.xpos, data.xquat
    velocity, omega = data.velocity, data.omega
    position_history = np.empty_like(data.position_history)
    for step in range(model.position_iterations + 1):
        pose = maximal_position_projection.run(xpos, xquat, velocity, omega, mass, inertia, ends, anchors,
                                               int(step > 0), active)
        xpos, xquat = pose.xpos, pose.xquat
        position_history[:, step, order] = np.where(active[..., None], pose.residual, 0)

    rotation = _math.quat_to_mat(xquat)
    world = rotation @ inertia @ rotation.swapaxes(-1, -2)
    arm = _math.rotate(anchors, xquat[:, ends])
    identity = np.eye(3, dtype=data.dtype)
    skew = np.cross(identity, arm[..., None, :])
    response = (skew @ world[:, ends] @ skew.swapaxes(-1, -2)).sum(axis=2)
    response += mass[:, ends].sum(axis=2)[..., None, None] * identity
    response = np.where(active[..., None, None], response, 0)
    no_response = ~np.any(response.diagonal(axis1=-2, axis2=-1) > 0, axis=-1)
    velocity_history = np.empty_like(data.velocity_history)
    impulse = np.zeros_like(data.impulse)
    for step in range(model.velocity_iterations + 1):
        speed = maximal_loop_velocity.run(xpos, xquat, velocity, omega, mass, inertia, ends, anchors,
                                          int(step > 0), active)
        velocity, omega = speed.velocity, speed.omega
        velocity_history[:, step, order] = speed.residual
        impulse += speed.impulse

    live = active[:, restore]
    return data.replace(xpos=np.where(xpos == data.xpos, data.xpos, xpos), xquat=xquat,
                        velocity=np.where(velocity == data.velocity, data.velocity, velocity),
                        omega=np.where(omega == data.omega, data.omega, omega),
                        active=live, closure=closure[:, restore], history_id=np.where(live, model.joint_id, -1),
                        history_body_id=np.where(live[..., None], model.body_id, -1), impulse=impulse[:, restore],
                        position_history=position_history, velocity_history=velocity_history,
                        response=response[:, restore], no_response=no_response[:, restore])
