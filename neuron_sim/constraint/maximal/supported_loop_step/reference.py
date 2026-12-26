"""Recover enabled resident joints and cycle joints in one ordered sweep per round."""

import numpy as np

from neuron_sim.constraint.maximal.maximal_loop_step.reference import _cycles
from neuron_sim.constraint.maximal.maximal_loop_velocity import reference as maximal_loop_velocity
from neuron_sim.constraint.maximal.maximal_position_projection import reference as maximal_position_projection
from neuron_sim.constraint.maximal.supported_loop_step.static import BINDING as BINDING
from neuron_sim.constraint.maximal.supported_loop_step.static import layout, loop_model
from neuron_sim.primitives.vector_math import reference as _math


def run(model, data):
    """Project supplied COM states; residency never changes cycle or closure identity."""
    graph = loop_model(model)
    for spec, shape, dtype in layout(graph, data.nenv, data.dtype):
        value = getattr(data, spec.name)
        if value.shape != shape or value.dtype != dtype:
            raise ValueError(f'expected {spec.name} of shape {shape} and dtype {dtype}')

    order = np.argsort(graph.joint_id)
    restore = np.argsort(order)
    ends = graph.body_id[order]
    enabled = data.loop_enabled[:, order]
    cycle, closure = _cycles(graph.nbody, ends, enabled)
    active = cycle | (enabled & data.loop_resident[:, order])
    prescribed = data.loop_fixed | data.loop_kinematic
    mass = np.where(prescribed, 0, data.loop_inv_mass)
    inertia = np.where(prescribed[..., None, None], 0, data.loop_inv_inertia)
    anchors = np.where(active[..., None, None], data.loop_local_anchor[:, order], 0)
    constraints = mass, inertia, ends, anchors
    xpos, xquat = data.loop_xpos, data.loop_xquat
    velocity, omega = data.loop_velocity, data.loop_omega
    positions = np.empty_like(data.loop_position_history)
    for step in range(graph.position_iterations + 1):
        pose = maximal_position_projection.run(xpos, xquat, velocity, omega, *constraints, int(step > 0), active)
        xpos, xquat = pose.xpos, pose.xquat
        positions[:, step, order] = np.where(active[..., None], pose.residual, 0)

    speeds = np.empty_like(data.loop_velocity_history)
    impulse = np.zeros_like(data.loop_impulse)
    for step in range(graph.velocity_iterations + 1):
        speed = maximal_loop_velocity.run(xpos, xquat, velocity, omega, *constraints, int(step > 0), active)
        velocity, omega = speed.velocity, speed.omega
        speeds[:, step, order] = speed.residual
        impulse += speed.impulse

    rotation = _math.quat_to_mat(xquat)
    world = rotation @ inertia @ rotation.swapaxes(-1, -2)
    identity = np.eye(3, dtype=data.dtype)
    arms = _math.rotate(anchors, xquat[:, ends])
    skew = np.cross(identity, arms[..., None, :])
    blocks = skew @ world[:, ends] @ skew.swapaxes(-1, -2)
    response = blocks.sum(axis=2) + mass[:, ends].sum(axis=2)[..., None, None] * identity
    response = np.where(active[..., None, None], response, 0)[:, restore]
    live = active[:, restore]
    return data.replace(
        loop_xpos=np.where(xpos == data.loop_xpos, data.loop_xpos, xpos), loop_xquat=xquat,
        loop_velocity=np.where(velocity == data.loop_velocity, data.loop_velocity, velocity),
        loop_omega=np.where(omega == data.loop_omega, data.loop_omega, omega),
        loop_active=live, loop_cycle=cycle[:, restore], loop_closure=closure[:, restore],
        loop_history_id=np.where(live, graph.joint_id, -1),
        loop_history_body_id=np.where(live[..., None], graph.body_id, -1),
        loop_position_history=positions, loop_velocity_history=speeds, loop_impulse=impulse[:, restore],
        loop_response=response, loop_no_response=~np.any(response.diagonal(axis1=-2, axis2=-1) > 0, axis=-1))
