"""Short maximal-coordinate trajectories, with one ordered projection sweep per step."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.constraint.maximal.maximal_ball_joint import reference as maximal_ball_joint
from neuron_sim.constraint.maximal.maximal_fixed import reference as maximal_fixed
from neuron_sim.constraint.maximal.maximal_free_motion import reference as maximal_free_motion
from neuron_sim.constraint.maximal.maximal_hinge import reference as maximal_hinge
from neuron_sim.constraint.maximal.maximal_slider import reference as maximal_slider

DT = 1 / 32
BETA = 1 / 32


class State(NamedTuple):
    xpos: np.ndarray
    xquat: np.ndarray
    velocity: np.ndarray
    omega: np.ndarray


class Chain(NamedTuple):
    mass: np.ndarray
    inertia: np.ndarray
    anchors: np.ndarray
    ref_pos: np.ndarray


class Step(NamedTuple):
    free: maximal_free_motion.FreeMotionResult
    joints: tuple
    state: State


def scene(dtype, nenv=7, moving=True):
    """Bodies 0..4: prescribed support, hinge, ball, slider, fixed attachment."""
    mass = np.asarray([2, 1.2, 1.5, 1, 1.3], dtype=dtype)
    inertia = mass[:, None, None] * np.array([[.8, .1, 0], [.1, .7, .05], [0, .05, .9]], dtype=dtype)
    anchors = np.array([
        [[.2, .1, -.1], [-.15, .05, .1]],
        [[.1, -.2, .15], [-.2, .1, .05]],
        [[.12, .1, .2], [-.1, -.2, .1]],
        [[.1, .15, -.1], [-.1, .1, .05]],
    ], dtype=dtype)
    ref_pos = np.array([.05, -.1, .15], dtype=dtype)
    phase = np.linspace(.12, .36, nenv, dtype=dtype)
    axis = np.array([2, -1, 2], dtype=dtype) / 3
    orientation = _math.axis_angle_to_quat(axis, phase)
    xquat = np.repeat(orientation[:, None], len(mass), axis=1)
    offsets = anchors[:, 0] - anchors[:, 1]
    offsets[2, 1] += .18
    offsets[3] += ref_pos
    xpos = np.zeros((nenv, len(mass), 3), dtype=dtype)
    xpos[:, 1:] = _math.rotate(offsets.cumsum(axis=0), orientation[:, None])
    velocity = np.zeros_like(xpos)
    omega = np.zeros_like(xpos)
    if moving:
        velocity[:, 0] = phase[:, None] * np.array([.5, -.3, .2], dtype=dtype)
        omega[:, 0] = [.25, -.16, .12]
    omega[:, 1] = [.4, -.1, .22]
    omega[:, 2] = [-.3, .27, .35]
    velocity[:, 3] = [.12, .3, -.25]
    velocity[:, 4] = [-.1, .18, .1]
    omega[:, 4] = [.2, -.4, -.12]
    return Chain(mass, inertia, anchors, ref_pos), State(xpos, xquat, velocity, omega)


def advance(chain, state, force, torque):
    """Use only free speeds and start-pose inverse masses, not the free trial pose."""
    xpos, xquat, _, _ = state
    nenv = len(xpos)
    free = maximal_free_motion.run(*state, chain.mass, chain.inertia, force, torque, [0, 0, -.4], DT,
                                   fixed=np.arange(len(chain.mass)) == 0)
    velocity, omega = free.velocity.copy(), free.omega.copy()
    basis = np.eye(3, dtype=xpos.dtype)
    identity = np.broadcast_to(np.array([1, 0, 0, 0], dtype=xpos.dtype), (nenv, 4))
    geometry = (
        (maximal_hinge, np.broadcast_to(basis[0], (nenv, 2, 3))),
        (maximal_ball_joint,),
        (maximal_slider, np.broadcast_to(basis[1], (nenv, 3)), identity),
        (maximal_fixed, np.repeat(identity[:, None], 2, axis=1), np.broadcast_to(chain.ref_pos, (nenv, 3)), identity),
    )
    joints = []
    for index, (module, *extra) in enumerate(geometry):
        pair = [index, index + 1]
        local = np.broadcast_to(chain.anchors[index], (nenv, 2, 3))
        result = module.run(xpos[:, pair], xquat[:, pair], local, *extra, velocity[:, pair], omega[:, pair],
                            free.inv_inertia[:, pair], free.inv_mass[:, pair], BETA, DT, True)
        joints.append(result)
        velocity[:, pair], omega[:, pair] = result.velocity, result.omega

    axis, speed = _math.normalize_with_norm(omega)
    delta = _math.axis_angle_to_quat(axis, DT * speed)
    orientation = _math.normalize(_math.quat_mul(delta, xquat))
    orientation[:, 0] = np.where(speed[:, :1] == 0, xquat[:, 0], orientation[:, 0])
    return Step(free, tuple(joints), State(xpos + DT * velocity, orientation, velocity, omega))


def trajectory(chain, initial, force, torque):
    """Yield snapshots for environment-first loads (nenv, nstep, nbody, 3)."""
    state = initial
    for linear, angular in zip(force.swapaxes(0, 1), torque.swapaxes(0, 1), strict=True):
        step = advance(chain, state, linear, angular)
        yield step
        state = step.state
