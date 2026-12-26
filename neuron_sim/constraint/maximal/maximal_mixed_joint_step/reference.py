"""Ordered maximal-coordinate joint sweeps followed by a single pose update."""

from typing import NamedTuple

import numpy as np

from neuron_sim.constraint.maximal.maximal_ball_joint import reference as maximal_ball_joint
from neuron_sim.constraint.maximal.maximal_free_motion import reference as maximal_free_motion
from neuron_sim.constraint.maximal.maximal_hinge import reference as maximal_hinge
from neuron_sim.constraint.maximal.maximal_joint_limit import reference as maximal_joint_limit
from neuron_sim.constraint.maximal.maximal_motor import reference as maximal_motor
from neuron_sim.constraint.maximal.maximal_slider import reference as maximal_slider
from neuron_sim.primitives.vector_math import reference as _math


class Joint(NamedTuple):
    """Static family and endpoints, with parameters broadcast over environments.

    local_anchor and hinge local_axis have trailing shape (2, 3); a single
    hinge axis broadcasts to both ends. Slider local_axis is (3,) on end 0
    and refquat is the desired relative wxyz orientation. limits are lower,
    upper. reference selects the nearest hinge twist. max_force is a torque
    for hinges. Ball joints ignore all axis parameters.
    """

    kind: str
    body_id: tuple[int, int]
    local_anchor: object = ((0, 0, 0), (0, 0, 0))
    valid: object = True
    local_axis: object = (0, 0, 1)
    refquat: object = (1, 0, 0, 0)
    limits: object = (-np.inf, np.inf)
    reference: object = 0
    target_speed: object = 0
    max_force: object = 0


class MixedJointStepResult(NamedTuple):
    velocity: np.ndarray
    omega: np.ndarray
    xpos: np.ndarray
    xquat: np.ndarray
    velocity_history: np.ndarray
    omega_history: np.ndarray
    limit_impulse: np.ndarray
    motor_impulse: np.ndarray
    no_response: np.ndarray


def run(xpos, xquat, velocity, omega, mass, inertia, force, torque, gravity, dt,
        joints, beta, iterations, fixed=False, kinematic=False) -> MixedJointStepResult:
    """Start from maximal_free_motion velocities at the input pose.

    Sweep the ordered Joint sequence (ball, hinge or slider) exactly iterations
    times. Each responding block is followed by its stops then its motor, with
    beta shared by block and stops. Both beta and dt broadcast to (nenv,).
    Histories use (env, round, body, xyz); impulse totals use (env, round,
    joint) with an extra lower/upper axis for limits. Round zero is free motion
    with zero totals. no_response (env, sweep, joint) excludes round zero.
    """
    if iterations < 0:
        raise ValueError('expected nonnegative iterations')
    free = maximal_free_motion.run(xpos, xquat, velocity, omega, mass, inertia, force, torque,
                                   gravity, dt, fixed, kinematic)
    nenv, nbody = xpos.shape[:2]
    dtype = xpos.dtype
    dt = np.broadcast_to(np.asarray(dt, dtype=dtype), (nenv,))
    dynamic = free.inv_mass > 0
    linear, spin = free.velocity, free.omega
    shape = (nenv, iterations + 1)
    speeds = np.empty(shape + (nbody, 3), dtype=dtype)
    spins = np.empty_like(speeds)
    speeds[:, 0], spins[:, 0] = linear, spin
    motors = np.zeros(shape + (len(joints),), dtype=dtype)
    stops = np.zeros(motors.shape + (2,), dtype=dtype)
    inactive = np.empty((nenv, iterations, len(joints)), dtype=bool)

    def field(value, *tail):
        return np.broadcast_to(np.asarray(value, dtype=dtype), (nenv, *tail))

    blocks = []
    for joint in joints:
        ends = np.asarray(joint.body_id)
        if (ends.shape != (2,) or not np.issubdtype(ends.dtype, np.integer) or ends[0] == ends[1]
                or np.any((ends < 0) | (ends >= nbody))):
            raise ValueError('expected distinct in-range integer endpoints')
        pose = (xpos[:, ends], xquat[:, ends], field(joint.local_anchor, 2, 3))
        inverse = (free.inv_inertia[:, ends], free.inv_mass[:, ends])
        if joint.kind == 'hinge':
            axes = field(joint.local_axis, 2, 3)
            project, geometry, axis = maximal_hinge.run, (axes,), axes[:, 0]
        elif joint.kind == 'slider':
            axis = field(joint.local_axis, 3)
            project, geometry = maximal_slider.run, (axis, field(joint.refquat, 4))
        elif joint.kind == 'ball':
            project, geometry, axis = maximal_ball_joint.run, (), None
        else:
            raise ValueError('expected ball, hinge or slider')
        blocks.append((ends, pose, inverse, project, geometry, axis))

    for sweep in range(iterations):
        for index, joint in enumerate(joints):
            ends, pose, inverse, project, geometry, axis = blocks[index]
            current = linear[:, ends], spin[:, ends]
            result = project(*pose, *geometry, *current, *inverse, beta, dt, joint.valid)
            respond = result.committed if joint.kind == 'slider' else ~result.no_response
            inactive[:, sweep, index] = ~respond
            if axis is not None:
                axial = (*inverse, _math.normalize(axis), joint.kind == 'hinge', joint.limits, joint.reference)
                limit = maximal_joint_limit.run(*pose, result.velocity, result.omega, *axial, beta, dt,
                                                respond, stops[:, sweep, index])
                result = maximal_motor.run(*pose, limit.velocity, limit.omega, *axial, joint.target_speed,
                                           joint.max_force, dt, respond, motors[:, sweep, index])
                stops[:, sweep + 1, index] = limit.impulse
                motors[:, sweep + 1, index] = result.impulse
            commit = (dynamic[:, ends] & respond[:, None])[..., None]
            linear[:, ends] = np.where(commit, result.velocity, current[0])
            spin[:, ends] = np.where(commit, result.omega, current[1])
        speeds[:, sweep + 1], spins[:, sweep + 1] = linear, spin

    position = xpos + dt[:, None, None] * linear
    direction, speed = _math.normalize_with_norm(spin)
    delta = _math.axis_angle_to_quat(direction, dt[:, None] * speed)
    orientation = _math.normalize(_math.quat_mul(delta, xquat))
    return MixedJointStepResult(linear, spin, np.where(dynamic[..., None], position, xpos),
                                np.where(dynamic[..., None], orientation, xquat),
                                speeds, spins, stops, motors, inactive)
