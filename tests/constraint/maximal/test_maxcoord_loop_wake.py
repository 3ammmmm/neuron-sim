"""Independent graph traversal and full mass/constraint saddle-point solve.

Exercise the complete frame transition on both NKI execution levels.
"""

import inspect
from itertools import count
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from neuron_sim.constraint.maximal.maxcoord_loop_wake import reference as loop
from neuron_sim.constraint.maximal.maxcoord_loop_wake import reference as numpy_ref
from neuron_sim.constraint.maximal.maxcoord_loop_wake.static import BINDING
from tests.support import compiled

equal = np.testing.assert_array_equal


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _scene(dtype, count=1):
    rng = np.random.default_rng(56)
    pairs = np.array([[1, 2], [0, 1], [2, 0], [3, 4], [4, 5], [5, 3], [2, 6], [6, 3], [0, 1], [6, 7]])
    bodies = (count, 8)
    slots = (count, len(pairs))
    quat = rng.normal(size=bodies + (4,))
    quat /= np.linalg.norm(quat, axis=-1, keepdims=True)
    fixed = np.zeros(bodies, bool)
    fixed[:, 6:] = True
    velocity = rng.uniform(-0.2, 0.2, bodies + (6,)).astype(dtype)
    velocity[:, 6:] = 0
    return dict(xpos=np.zeros(bodies + (3,), dtype), xquat=quat.astype(dtype), qvel=velocity,
                qacc_warmstart=np.full_like(velocity, 3), sleeping=~fixed, quiet_time=np.full(bodies, 2, dtype),
                mass=rng.uniform(1, 2, bodies).astype(dtype),
                inertia=np.array([[1.5, 0.1, 0], [0.1, 1, 0.2], [0, 0.2, 1.2]], dtype),
                force=np.zeros(bodies + (3,), dtype), torque=np.zeros(bodies + (3,), dtype), body_id=pairs,
                local_anchor=rng.uniform(-0.4, 0.4, slots + (2, 3)).astype(dtype), valid=np.ones(slots, bool),
                previous_valid=np.ones(slots, bool), dt=dtype(0.125), regularization=dtype(0.5),
                linear_threshold=dtype(0.05), angular_threshold=dtype(0.05), sleep_duration=dtype(2),
                fixed=fixed, kinematic=np.zeros(bodies, bool))


def _rotation(quat):
    matrix = np.empty(9)
    mujoco.mju_quat2Mat(matrix, quat.astype(float))
    return matrix.reshape(3, 3)


def _reference(data, env):
    pairs = data['body_id']
    valid = data['valid'][env]
    asleep = data['sleeping'][env]
    dynamic = (data['mass'][env] > 0) & ~data['fixed'][env] & ~data['kinematic'][env]
    rotation = [_rotation(quat) for quat in data['xquat'][env]]
    initial = data['qvel'][env].astype(float)
    initial[asleep & dynamic] = 0
    graph = [set() for _ in dynamic]
    source = np.any(data['force'][env] != 0, axis=1) | np.any(data['torque'][env] != 0, axis=1)
    jac = np.zeros((len(pairs), 3, len(dynamic), 6))
    for slot, (left, right) in enumerate(pairs):
        if valid[slot] != data['previous_valid'][env, slot]:
            source[[left, right]] = True
        if not valid[slot]:
            continue
        for end, body in enumerate((left, right)):
            arm = rotation[body] @ data['local_anchor'][env, slot, end]
            block = np.column_stack((np.eye(3), np.cross(np.eye(3), arm).T))
            jac[slot, :, body] = block if end else -block
        if dynamic[left] and dynamic[right]:
            graph[left].add(right)
            graph[right].add(left)
        elif dynamic[left] != dynamic[right]:
            relative = jac[slot].reshape(3, -1) @ initial.ravel()
            if np.linalg.norm(relative) > data['linear_threshold']:
                source[[left, right]] = True
    labels = np.full(len(dynamic), -1)
    wake = np.zeros_like(dynamic)
    for root in np.flatnonzero(dynamic):
        if labels[root] >= 0:
            continue
        group = set()
        pending = {root}
        while pending:
            body = pending.pop()
            group.add(body)
            pending.update(graph[body] - group)
        members = list(group)
        labels[members] = root
        wake[members] = source[members].any() or np.any(asleep[members] != asleep[root])
    active = dynamic & (wake | ~asleep)
    enabled = valid & active[pairs].any(axis=1)
    bodies = np.flatnonzero(active)
    rows = 3 * enabled.sum()
    width = 6 * len(bodies)
    system = np.zeros((width + rows, width + rows))
    rhs = np.zeros(width + rows)
    for index, body in enumerate(bodies):
        offset = 6 * index
        world = rotation[body] @ data['inertia'] @ rotation[body].T
        spin = initial[body, 3:]
        system[offset:offset+3, offset:offset+3] = data['mass'][env, body] * np.eye(3)
        system[offset+3:offset+6, offset+3:offset+6] = world
        rhs[offset:offset+3] = data['force'][env, body]
        rhs[offset+3:offset+6] = data['torque'][env, body] - np.cross(spin, world @ spin)
    rhs[:width] *= float(data['dt'])
    selected = jac[enabled].reshape(rows, len(dynamic), 6)
    system[width:, :width] = selected[:, active].reshape(rows, width)
    system[:width, width:] = -system[width:, :width].T
    system[width:, width:] = np.eye(rows) * data['regularization']
    rhs[width:] = -selected.reshape(rows, initial.size) @ initial.ravel()
    solution = np.linalg.solve(system, rhs)
    expected = data['qvel'][env].astype(float)
    expected[active] = initial[active] + solution[:width].reshape(-1, 6)
    impulse = np.zeros((len(pairs), 3))
    impulse[enabled] = solution[width:].reshape(-1, 3)
    return labels, wake, active, enabled, expected, impulse


def _reference_check(data):
    before = {name: value.copy() for name, value in data.items()}
    result = loop.run(**data)
    for name, value in data.items():
        equal(value, before[name])
    dtype = data['qvel'].dtype
    peak = 0
    for env in range(len(result.active)):
        labels, wake, active, enabled, expected, impulse = _reference(data, env)
        actual = result.body_island[env]
        equal(actual < 0, labels < 0)
        equal(actual[:, None] == actual, labels[:, None] == labels)
        equal(result.wake[env], wake)
        equal(result.first_awake[env], wake & data['sleeping'][env])
        equal(result.active[env], active)
        equal(result.joint_active[env], enabled)
        equal(result.sleeping[env], data['sleeping'][env] & ~wake)
        equal(result.quiet_time[env], np.where(active, 0, data['quiet_time'][env]))
        equal(result.qacc_warmstart[env], np.where(wake[:, None], 0, data['qacc_warmstart'][env]))
        equal(result.qvel[env, ~active], data['qvel'][env, ~active])
        equal(result.impulse[env, ~enabled], 0)
        for got, target in ((result.qvel[env], expected), (result.impulse[env], impulse)):
            assert got.dtype == dtype
            ratio = np.abs(got - target) / (16 * np.finfo(dtype).eps * (1 + np.abs(target)))
            assert np.all(ratio <= 1), ratio.max()
            peak = max(peak, ratio.max(initial=0))
    equal(result.flags, 0)
    equal(result.previous_valid, data['valid'])
    return result


@pytest.mark.parametrize('count', [1, 7, 129])
def test_mixed_graph(dtype, count):
    data = _scene(dtype, count)
    rng = np.random.default_rng(560)
    data['valid'][:] = rng.random(data['valid'].shape) > 0.35
    data['previous_valid'][:] = data['valid']
    data['previous_valid'][1::4, 3] ^= True
    data['force'][::3, 0] = [1, -2, 0.5]
    data['torque'][1::3, 4] = [0.5, 0, 1]
    data['sleeping'][2::5, 1] = False
    data['qvel'][2::5, 1, 3] = 0.5
    data['qvel'][3::7, 6, 0] = 0.25
    data['fixed'][::5, 6] = False
    data['kinematic'][::5, 6] = True
    data['mass'][1::5, 6] = 0
    data['fixed'][1::5, 6] = False
    _reference_check(data)


def test_closed_duplicate_shared_fixed(dtype):
    data = _scene(dtype)
    data['local_anchor'][:, 8] = data['local_anchor'][:, 1]
    data['force'][0, 0, 1] = 2
    result = _reference_check(data)
    equal(result.active[0], [True, True, True, False, False, False, False, False])
    assert np.all(np.linalg.norm(result.impulse[0, [0, 1, 2, 6, 8]], axis=1) > 0)
    assert np.any(result.omega[0, 2] != 0)


def test_broken_chain(dtype):
    data = _scene(dtype)
    data['valid'][:, [2, 6, 8]] = False
    data['previous_valid'][:] = data['valid']
    data['torque'][0, 0, 2] = 2
    result = _reference_check(data)
    equal(result.first_awake[0, :3], True)
    assert np.any(result.velocity[0, 2] != 0)


def test_rotating_support(dtype):
    data = _scene(dtype)
    data['fixed'][0, 6] = False
    data['kinematic'][0, 6] = True
    data['xquat'][0, 6] = [1, 0, 0, 0]
    data['qvel'][0, 6, 5] = 1
    data['local_anchor'][0, 6, 1] = [0.25, 0, 0]
    data['local_anchor'][0, 7, 0] = [0, 0, 1]
    result = _reference_check(data)
    equal(result.wake[0], [True, True, True, False, False, False, False, False])


def test_switch_history(dtype):
    data = _scene(dtype)
    data['valid'][0, [0, 2, 6]] = False
    data['previous_valid'][:] = data['valid']
    for enabled in (False, True, False, False):
        data['valid'][0, 0] = enabled
        result = loop.run(**data)
        changed = enabled != data['previous_valid'][0, 0]
        equal(result.wake[0, :3], changed)
        equal(result.first_awake[0, :3], changed & data['sleeping'][0, :3])
        equal(result.joint_active[0, 0], enabled)
        equal(result.sleeping[0, 3:6], True)
        equal(result.qvel[0, 3:], data['qvel'][0, 3:])
        elapsed = 0 if data['sleeping'][0, 0] else data['dt']
        equal(result.quiet_time[0, :3], 0 if changed else data['quiet_time'][0, :3] + elapsed)
        for field in ('qvel', 'qacc_warmstart', 'sleeping', 'quiet_time', 'previous_valid'):
            data[field] = getattr(result, field)


def test_join_split_moving_loop(dtype):
    data = _scene(dtype)
    data['body_id'][8] = [1, 4]
    data['valid'][0, 8] = False
    data['previous_valid'][:] = data['valid']
    data['force'][0, 0, 0] = 4
    for enabled in (False, True, False):
        data['valid'][0, 8] = enabled
        result = _reference_check(data)
        if enabled:
            equal(result.first_awake[0, :6], [False, False, False, True, True, True])
            assert np.any(result.impulse[0, 8] != 0)
            assert np.any(result.qvel[0, 5] != 0)
        else:
            assert result.body_island[0, 1] != result.body_island[0, 4]
            equal(result.impulse[0, 8], 0)
        data['force'].fill(0)
        for field in ('qvel', 'qacc_warmstart', 'sleeping', 'quiet_time', 'previous_valid'):
            data[field] = getattr(result, field)


def test_empty_sleep_deadline(dtype):
    data = _scene(dtype)
    for field in ('valid', 'previous_valid', 'local_anchor'):
        data[field] = data[field][:, :0]
    data['body_id'] = data['body_id'][:0]
    data['sleeping'][0, :2] = False
    data['quiet_time'][0, :2] = [1.875, 0.25]
    data['qvel'][0, :2] = 0
    result = loop.run(**data)
    equal(result.sleeping[0, :2], [True, False])
    equal(result.quiet_time[0, :2], [2, 0.375])
    equal(result.qacc_warmstart[0, 0], 0)
    equal(result.qacc_warmstart[0, 1], 3)
    assert result.impulse.shape == (1, 0, 3)


def test_binding_and_no_source(dtype):
    assert loop.BINDING is BINDING
    assert tuple(inspect.signature(loop.run).parameters) == BINDING.reads
    assert loop.LoopWakeResult._fields == BINDING.writes
    data = _scene(dtype)
    data['force'][0, 6] = 10
    result = _reference_check(data)
    equal(result.active, False)
    equal(result.impulse, 0)


LIMIT = 16 * np.finfo(np.float32).eps
HISTORY = ('qvel', 'qacc_warmstart', 'sleeping', 'quiet_time', 'previous_valid')


@pytest.fixture(params=['nki', 'trn2'])
def launch(request, tmp_path):
    compiler = None if request.param == 'nki' else compiled.namespace()
    batches = count()

    def execute(kernel, args):
        if compiler is None:
            return kernel.simulate_batch(*args)
        folder = tmp_path / str(next(batches))
        folder.mkdir()
        path, result = compiler['compile_trn2'](kernel.function, *args, artifacts_dir=str(folder),
                                                simulate_compiled=True)
        assert path and Path(path).stat().st_size > 0
        return result

    return execute


def _build(data, group=1):
    from neuron_sim.constraint.maximal.maxcoord_loop_wake import kernel as device
    from neuron_sim.runtime import conv as _conv

    assert device.BINDING is BINDING is numpy_ref.BINDING
    kernel = device.build(G=group, nbody=data['mass'].shape[1], body_id=data['body_id'])
    assert (kernel.reads, kernel.writes) == (BINDING.reads, BINDING.writes)
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    return kernel


def _run(launch, kernel, data, reference):
    nenv, bodies = data['mass'].shape
    fields = dict(data)
    fields['inertia'] = np.broadcast_to(data['inertia'], (nenv, bodies, 3, 3))
    for name in ('dt', 'regularization', 'linear_threshold', 'angular_threshold', 'sleep_duration'):
        fields[name] = np.broadcast_to(data[name], (nenv,))
    batches = [launch(kernel, args) for args in kernel.batches(SimpleNamespace(nenv=nenv, **fields))]
    assert len(batches) == (nenv + 128 * kernel.G - 1) // (128 * kernel.G)
    arrays = dict(zip(kernel.output_names, zip(*batches, strict=True), strict=True))
    result = {}
    for name, target in reference._asdict().items():
        if not target.size:
            assert name not in arrays
            result[name] = np.empty_like(target)
            continue
        value = np.concatenate(arrays[name]).reshape(-1, *target.shape[1:])[:nenv]
        assert value.dtype == (np.float32 if target.dtype == np.float32 else np.int32)
        if target.dtype == bool:
            assert np.isin(value, [0, 1]).all()
        result[name] = value.astype(target.dtype, copy=False)
    return numpy_ref.LoopWakeResult(**result)


def _kernel_check(actual, reference):
    peak = 0.
    for name, expected in reference._asdict().items():
        value = getattr(actual, name)
        if expected.dtype != np.float32:
            np.testing.assert_array_equal(value, expected, err_msg=name)
            continue
        if name not in ('impulse', 'qvel'):
            np.testing.assert_array_equal(value.view(np.uint32), expected.view(np.uint32), err_msg=name)
            continue
        inactive = ~reference.joint_active if name == 'impulse' else ~reference.active
        np.testing.assert_array_equal(value[inactive].view(np.uint32), expected[inactive].view(np.uint32), err_msg=name)
        assert np.isfinite(value).all() and np.isfinite(expected).all()
        target = expected.astype(np.float64)
        ratio = np.abs(value - target) / (LIMIT * (1 + np.abs(target)))
        fraction = ratio.max(initial=0.)
        assert fraction <= 1, (name, fraction, np.unravel_index(ratio.argmax(), ratio.shape))
        peak = max(peak, fraction)


def _step(launch, kernel, data, ref_data=None):
    reference = numpy_ref.run(**(data if ref_data is None else ref_data))
    actual = _run(launch, kernel, data, reference)
    _kernel_check(actual, reference)
    return actual, reference


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('case', ['duplicate', 'chain', 'support', 'mixed', 'locked', 'deadline', 'fault', 'invalid'])
def test_components(launch, case):
    data = _scene(np.float32, 1)
    if case == 'duplicate':
        data['local_anchor'][:, 8] = data['local_anchor'][:, 1]
        data['force'][0, 0, 1] = 2
    elif case == 'chain':
        data['valid'][:, [2, 6, 8]] = False
        data['torque'][0, 0, 2] = 2
    elif case == 'support':
        data['fixed'][0, 6] = False
        data['kinematic'][0, 6] = True
        data['xquat'][0, 6] = [1, 0, 0, 0]
        data['qvel'][0, 6, 5] = 1
        data['local_anchor'][0, 6, 1] = [.25, 0, 0]
        data['local_anchor'][0, 7, 0] = [0, 0, 1]
    elif case == 'mixed':
        data['sleeping'][0, 1] = False
        data['qvel'][0, 1, 3] = .5
    elif case == 'locked':
        data['force'][0, 6] = 10
        data['torque'][0, 7] = 3
        data['qvel'][0, 7, 0] = -0.
        data['qacc_warmstart'][0, 6, 2] = -0.
    elif case == 'deadline':
        data['sleeping'][0, :6] = False
        data['quiet_time'][0, [0, 4]] = [1.875, .25]
        data['qvel'].fill(0)
    elif case == 'fault':
        data['sleeping'][0, :6] = False
        data['quiet_time'][0, 2] = -1
    else:
        data['valid'][0, [1, 2, 8]] = False
        data['local_anchor'][~data['valid']] = np.nan
        data['force'][0, 1, 0] = -1
    data['previous_valid'][:] = data['valid']
    actual, _ = _step(launch, _build(data), data)
    if case in ('duplicate', 'chain', 'support', 'mixed'):
        np.testing.assert_array_equal(actual.wake[0], [1, 1, 1, 0, 0, 0, 0, 0])
        assert np.any(actual.qvel[0, 2] != 0)
        assert not actual.qacc_warmstart[0, :3].any()
    elif case == 'deadline':
        np.testing.assert_array_equal(actual.sleeping[0, :6], [1, 1, 1, 0, 0, 0])
        np.testing.assert_array_equal(actual.qacc_warmstart[0, 3:6], 3)
    elif case == 'fault':
        assert actual.flags[0] != 0


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('nenv,group', [(7, 2), (129, 1)])
def test_environment_isolation(launch, nenv, group):
    data = _scene(np.float32, nenv)
    rng = np.random.default_rng(156)
    data['valid'][:] = rng.random(data['valid'].shape) > .35
    data['previous_valid'][:] = data['valid']
    data['previous_valid'][1::4, 3] ^= True
    data['force'][::3, 0] = [1, -2, .5]
    data['torque'][1::3, 4] = [.5, 0, 1]
    data['sleeping'][2::5, 1] = False
    data['qvel'][3::7, 6, 0] = .25
    data['fixed'][::5, 6] = False
    data['kinematic'][::5, 6] = True
    data['fixed'][1::5, 6] = False
    data['mass'][1::5, 6] = 0
    data['regularization'] = rng.uniform(.3, .9, nenv).astype(np.float32)
    data['dt'] = rng.uniform(.04, .15, nenv).astype(np.float32)
    data['force'][-1, 5] = [-3, 1, 2]
    actual, _ = _step(launch, _build(data, group), data)
    assert actual.first_awake[-1, 5] and not actual.first_awake[0, 5]


@pytest.mark.simulator
@pytest.mark.compiled
def test_join_split_history(launch):
    data = _scene(np.float32, 1)
    data['body_id'][8] = [1, 4]
    data['valid'][0, [2, 8]] = False
    data['previous_valid'][:] = data['valid']
    data['force'][0, 0, 0] = 4
    kernel = _build(data)
    ref_data = data.copy()
    for frame, enabled in enumerate((False, True, False, False)):
        data['valid'][0, [2, 8]] = enabled
        actual, reference = _step(launch, kernel, data, ref_data)
        np.testing.assert_array_equal(actual.joint_active[0, [2, 8]], enabled)
        if frame == 1:
            np.testing.assert_array_equal(actual.first_awake[0, :6], [0, 0, 0, 1, 1, 1])
        if frame == 2:
            assert actual.wake[0, :6].all()
        data['force'].fill(0)
        for name in HISTORY:
            data[name] = getattr(actual, name)
            ref_data[name] = getattr(reference, name)


@pytest.mark.simulator
@pytest.mark.compiled
def test_without_edges(launch):
    data = _scene(np.float32, 1)
    data['body_id'] = data['body_id'][:0]
    for name in ('valid', 'previous_valid', 'local_anchor'):
        data[name] = data[name][:, :0]
    data['sleeping'][0, :2] = False
    data['quiet_time'][0, :2] = [1.875, .25]
    data['qvel'][0, :2] = 0
    actual, _ = _step(launch, _build(data), data)
    np.testing.assert_array_equal(actual.quiet_time[0, :2], [2, .375])
    assert actual.impulse.shape == (1, 0, 3)
