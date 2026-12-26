"""Multi-step component. Times are seconds; loads are left samples in world axes.

Hold the prescribed COM frame over each window. Carry only material motion between
samples. Report post-step node position/velocity and pre-step exchange diagnostics.
"""

from itertools import pairwise
from typing import NamedTuple

import numpy as np

from neuron_sim.coupling.fem_rigid.fem_rigid_exchange.static import ExchangeData, make_data
from neuron_sim.coupling.fem_rigid.fem_rigid_exchange.reference import bind
from neuron_sim.types import Model
from tests.support.cases.fem_cycle_reference import assemble, forces

PARTITIONS = ((2, 2, 2, 2), (1, 2, 5))
TICK = 1 / 128
EXCHANGE = ('point_position', 'point_velocity', 'anchor_position', 'anchor_velocity',
            'point_force', 'node_force', 'body_force', 'body_torque')


class Step(NamedTuple):
    start: float
    stop: float
    active: np.ndarray
    stiffness: np.ndarray


class Schedule(NamedTuple):
    model: Model
    reference: np.ndarray
    material: np.ndarray
    initial: ExchangeData
    windows: tuple


def schedule(nenv, partition, seed=0):
    """Return loaded, mid-window release and disconnected windows on one continuous mesh."""
    if not isinstance(nenv, (int, np.integer)) or isinstance(nenv, bool) or nenv < 1:
        raise ValueError('expected a positive environment count')
    ticks = np.asarray(partition)
    if (ticks.ndim != 1 or ticks.dtype.kind not in 'iu' or len(ticks) < 3 or np.any(ticks < 1)
            or np.any(ticks > 8) or ticks.sum() != 8):
        raise ValueError('expected at least three positive integer durations totalling eight ticks')
    reference = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, -1, 0], [0, 0, -1]], np.float32)
    tets = np.array([[0, 1, 2, 3], [0, 1, 4, 5]])
    points = np.array([[.25, .125, .25], [.125, -.25, -.125]], np.float32)
    arms = np.array([[.25, -.125, .375], [-.25, .375, .125]], np.float32)
    model = bind(reference, tets, points, np.arange(2)[:, None], np.zeros(2, int), arms, 1)
    material = np.array([[2, 3], [3, 2], [0, 0], [0, 0], [24, 30]], np.float32)
    initial = make_data(model, nenv)
    rng = np.random.default_rng(seed)
    initial.position[:] = reference
    initial.position[:, 1, 1] = rng.uniform(.05, .125, nenv)
    initial.velocity[:] = rng.uniform(-.125, .125, initial.velocity.shape)
    initial.fixed[:, 5] = True
    initial.velocity[:, 5] = 0
    initial.xpos[:] = [.125, -.25, .125]
    initial.xquat[:] = .5
    initial.body_velocity[:] = [.25, -.125, .375]
    initial.omega[:] = [.5, -.25, .75]
    initial.damping[:] = [.25, .375]
    windows = []
    for frame in range(3):
        edges = (8 * frame + np.cumsum([0, *map(int, ticks)])) * TICK
        steps = []
        for index, (start, stop) in enumerate(pairwise(edges)):
            active = np.full((nenv, 2), frame == 0 or (frame == 1 and index < len(ticks) - 1))
            if frame == 1 and index:
                active[:, 1] = False
            stiffness = np.empty((nenv, 2), np.float32)
            stiffness[:] = [1 + index / 2, 2 - index / 8]
            steps.append(Step(start, stop, active, stiffness))
        windows.append(tuple(steps))
    return Schedule(model, reference, material, initial, tuple(windows))


def _sample(plan, mesh, valid, step, position, velocity):
    state = plan.initial
    dt = step.stop - step.start
    weights = np.array([[.375, .25, .125, .25, 0, 0], [.5, .125, 0, 0, .25, .125]])
    point = weights @ position
    speed = weights @ velocity
    arms = np.roll(plan.model.local_anchor.astype(float), 1, axis=-1)
    anchor = state.xpos + arms
    motion = state.body_velocity + np.cross(state.omega, arms)
    spring = step.stiffness[..., None] * (anchor - point)
    drag = state.damping[..., None] * (motion - speed)
    load = np.where(step.active[..., None], spring + drag, 0)
    external = weights.T @ load
    internal = forces(mesh, position, valid)[-1].sum(axis=1)
    delta = dt * (internal + external) / mesh.mass.sum(axis=-1, keepdims=True)
    end_speed = np.where(state.fixed[..., None], velocity, velocity + delta)
    end = np.where(state.fixed[..., None], position, position + dt * end_speed)
    return dict(point_position=point, point_velocity=speed, anchor_position=anchor, anchor_velocity=motion,
                point_force=load, node_force=external, body_force=-load.sum(axis=1, keepdims=True),
                body_torque=np.cross(arms, -load).sum(axis=1, keepdims=True), position=end, velocity=end_speed)


def _settle(steps, samples):
    start, stop = steps[0].start, steps[-1].stop
    durations = [min(stop, step.stop) - max(start, step.start) for step in steps]
    return {name: np.einsum('s,sebc->ebc', durations, [sample[field] for sample in samples])
            for name, field in [('linear_impulse', 'body_force'), ('angular_impulse', 'body_torque')]}


def _mesh(plan):
    valid = np.ones((plan.initial.nenv, plan.model.ntet), bool)
    return assemble(plan.reference, plan.model.tets, plan.material, valid), valid


def reference_windows(plan):
    """Yield independent float64 trajectories in the same schema as the measured windows."""
    mesh, valid = _mesh(plan)
    position, velocity = plan.initial.position.astype(float), plan.initial.velocity.astype(float)
    for steps in plan.windows:
        samples = []
        for step in steps:
            sample = _sample(plan, mesh, valid, step, position, velocity)
            position, velocity = sample['position'], sample['velocity']
            samples.append(dict(start=step.start, stop=step.stop, active=step.active.copy(),
                                duration=step.active * (step.stop - step.start), **sample))
        yield dict(start=steps[0].start, stop=steps[-1].stop, substeps=samples, **_settle(steps, samples))


def _ratio(actual, expected, label):
    value = np.asarray(actual)
    assert value.shape == expected.shape and value.dtype.kind == 'f' and np.isfinite(value).all(), label
    return np.max(abs(value.astype(float) - expected) / (16 * np.finfo(np.float32).eps * (1 + abs(expected))))


def check_sequence(plan, measured):
    """Check ordered window dicts: start, stop, substeps, linear_impulse, angular_impulse.

    Substeps contain start, stop, active, duration (env, link), EXCHANGE fields,
    position and velocity. Return maximum normalized replay and free-trajectory errors.
    """
    state = plan.initial
    mesh, valid = _mesh(plan)
    position, velocity = state.position, state.velocity
    replay_max = trajectory_max = 0.
    assert len(measured) == len(plan.windows), 'window count'
    for steps, window, free_total in zip(plan.windows, measured, reference_windows(plan), strict=True):
        assert (window['start'], window['stop']) == (steps[0].start, steps[-1].stop), 'window bounds'
        assert len(window['substeps']) == len(steps), 'substep count'
        samples = []
        for step, actual, free in zip(steps, window['substeps'], free_total['substeps'], strict=True):
            assert (actual['start'], actual['stop']) == (step.start, step.stop), 'substep bounds'
            np.testing.assert_array_equal(actual['active'], free['active'], strict=True)
            assert np.shape(actual['duration']) == step.active.shape, 'duration'
            np.testing.assert_array_equal(actual['duration'], free['duration'])
            expected = _sample(plan, mesh, valid, step, position.astype(float), velocity.astype(float))
            samples.append(expected)
            for key, entry in [('position', position), ('velocity', velocity)]:
                np.testing.assert_array_equal(actual[key][state.fixed], entry[state.fixed])
            position, velocity = actual['position'], actual['velocity']
            for key, target in expected.items():
                ratio = _ratio(actual[key], target, key)
                assert ratio <= 1, (key, ratio)
                replay_max = max(replay_max, ratio)
                trajectory_max = max(trajectory_max, _ratio(actual[key], free[key], key))
            np.testing.assert_array_equal(actual['point_force'][~step.active], 0)
            for key in ('node_force', 'body_force', 'body_torque'):
                np.testing.assert_array_equal(actual[key][~step.active.any(axis=1)], 0)
        for key, target in _settle(steps, samples).items():
            ratio = _ratio(window[key], target, key)
            assert ratio <= 1, (key, ratio)
            if not any(step.active.any() for step in steps):
                np.testing.assert_array_equal(window[key], 0)
            replay_max = max(replay_max, ratio)
            trajectory_max = max(trajectory_max, _ratio(window[key], free_total[key], key))
    return replay_max, trajectory_max
