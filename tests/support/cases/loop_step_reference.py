"""Two pinned bars, with an optional joint between their free tips."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.constraint.maximal.maximal_free_motion import reference as maximal_free_motion
from neuron_sim.constraint.maximal.maximal_loop_velocity import reference as maximal_loop_velocity
from neuron_sim.constraint.maximal.maximal_position_projection import reference as maximal_position_projection

DT = 1 / 32
EDGES = np.array([[0, 1], [0, 2], [1, 2], [2, 1]])
ANCHORS = np.array([
    [[0, -2, 0], [0, -1, -1]], [[0, 2, 0], [0, 1, -1]],
    [[0, 1, 1], [0, -1, 1]], [[0, -1, 1], [0, 1, 1]],
]) / 4


class State(NamedTuple):
    xpos: np.ndarray
    xquat: np.ndarray
    velocity: np.ndarray
    omega: np.ndarray


class Frame(NamedTuple):
    free: State
    state: State
    edges: np.ndarray
    valid: np.ndarray
    points: np.ndarray
    speeds: np.ndarray
    position_error: np.ndarray
    velocity_error: np.ndarray


def initial_state(dtype, count):
    def batch(values):
        return np.tile(np.array(values, dtype=dtype), (count, 1, 1))

    return State(batch([[0, 0, 0], [0, -0.27, 0.26], [0, 0.28, 0.23]]), batch([[1, 0, 0, 0]] * 3),
                 batch([[0, 0, 0], [0, 0.25, -0.5], [0, -0.25, 0.125]]),
                 batch([[0, 0, 0], [0.375, 0, 0], [-0.25, 0, 0]]))


def support(dtype, frame):
    time = frame * DT
    angle = time / 2 + time**2
    return State(np.array([0, time**2, -time / 4], dtype),
                 np.array([np.cos(angle / 2), np.sin(angle / 2), 0, 0], dtype),
                 np.array([0, 2 * time, -0.25], dtype), np.array([0.5 + 2 * time, 0, 0], dtype))


def anchor_motion(state, anchors, edges):
    arms = _math.rotate(anchors, state.xquat[:, edges])
    return state.xpos[:, edges] + arms, state.velocity[:, edges] + np.cross(state.omega[:, edges], arms)


def loop_step(previous, frame, paths, order=(0, 1, 2, 3)):
    """Advance a batch; paths selects neither, either or both directed tip joints per environment."""
    dtype = previous.xpos.dtype
    current = State(*(field.copy() for field in previous))
    for field, target in zip(current, support(dtype, frame), strict=True):
        field[:, 0] = target
    force = np.broadcast_to(np.array([[0, 0, 0], [0, 2, -3], [0, -1, -2]], dtype), current.xpos.shape)
    torque = np.broadcast_to(np.array([[0, 0, 0], [-0.25, 0, 0], [0.5, 0, 0]], dtype), current.xpos.shape)
    motion = maximal_free_motion.run(*current, np.ones(3, dtype), np.eye(3, dtype=dtype) / 8,
                                     force, torque, 0, DT, kinematic=[True, False, False])
    free = State(motion.xpos, motion.xquat, motion.velocity, motion.omega)
    edges = EDGES[list(order)]
    anchors = ANCHORS[list(order)].astype(dtype)
    valid = np.column_stack((np.ones((len(paths), 2), bool), paths))[:, order]
    inverse = np.array([0, 8, 8], dtype)[:, None, None] * np.eye(3, dtype=dtype)
    graph = motion.inv_mass, inverse, edges, anchors
    pose = maximal_position_projection.run(*free, *graph, iterations=40, valid=valid)
    speed = maximal_loop_velocity.run(pose.xpos, pose.xquat, pose.velocity, pose.omega, *graph,
                                      iterations=64, valid=valid)
    state = State(pose.xpos, pose.xquat, speed.velocity, speed.omega)
    points, speeds = anchor_motion(state, anchors, edges)
    return Frame(free, state, edges, valid, points, speeds, pose.residual, speed.residual)
