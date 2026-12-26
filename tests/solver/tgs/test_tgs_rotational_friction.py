"""Closed-form torque cases and independent dense angular Jacobian replay.

Compare every contact and body substep with the float32 replay.
"""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from neuron_sim.solver.tgs.tgs_rotational_friction.reference import advance
from neuron_sim.solver.tgs.tgs_rotational_friction import reference as numpy_ref
from tests.support import compiled
from tests.support.chip_probe import resources


def _scene(dtype, count=1, slots=1, steps=4):
    unit = np.eye(3, dtype=dtype)
    quat = np.zeros((count, 3, 4), dtype)
    quat[..., 0] = 1
    inertia = np.tile(unit, (count, 3, 1, 1))
    inertia[:, 0] = 0
    pairs = np.array([[0, 1], [1, 2], [2, 0]])[:slots]
    return dict(xquat=quat, angular=np.zeros((count, 3, 3), dtype), inv_inertia=inertia,
                body=np.tile(pairs, (count, 1, 1)), frame=np.tile(unit, (count, slots, steps, 1, 1)),
                normal_impulse=np.ones((count, slots, steps), dtype), friction=np.ones((count, slots, 3), dtype),
                valid=np.ones((count, slots), bool), timestep=0.5, iterations=2)


def _reference_check(name, actual, expected, dtype):
    assert actual.dtype == dtype and actual.shape == expected.shape
    error = np.abs(actual.astype(float) - expected)
    ratio = error / (16 * np.finfo(dtype).eps * (1 + np.abs(expected)))
    peak = ratio.max(initial=0)
    assert peak <= 1, (name, np.unravel_index(ratio.argmax(), ratio.shape), peak)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('axis', range(3))
@pytest.mark.parametrize('speed', [-4, 0.5, 4])
def test_single_axis(dtype, axis, speed):
    data = _scene(dtype, steps=1)
    data['inv_inertia'][0, 0] = np.eye(3) * 0.5
    data['inv_inertia'][0, 1] *= 1.5
    data['angular'][0, 1, axis] = speed
    data['friction'][0, 0] = [0.25, 0.5, 1]
    result = advance(**data)
    direction = np.eye(3)[axis]
    torque = -np.sign(speed) * min(abs(speed) / 2, (0.25, 0.5, 1)[axis]) * direction
    np.testing.assert_array_equal(result.relative[0, 0, 0], speed * direction)
    np.testing.assert_array_equal(result.response, 2)
    np.testing.assert_array_equal(result.impulse[0, 0, 0], torque)
    np.testing.assert_array_equal(result.delta, result.impulse)
    spins = np.array([-0.5 * torque, speed * direction + 1.5 * torque, np.zeros(3)])
    np.testing.assert_array_equal(result.angular[0, :, 0], spins)
    half = spins[:, axis, None] / 4
    expected = np.column_stack((np.cos(half), np.sin(half) * direction))
    _reference_check('xquat', result.xquat[0, :, 0], expected, dtype)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_changing_budget(dtype):
    data = _scene(dtype)
    data['angular'][0, 0, 1] = 3
    data['normal_impulse'][0, 0] = [1, 0, 4, 0.5]
    result = advance(**data)
    np.testing.assert_array_equal(result.impulse[0, 0, 1], 0)
    _reference_check('impulse', result.impulse[0, 0, :, 1], np.array([1, 0, 3, 0.5]), dtype)
    _reference_check('delta', result.delta[0, 0, :, 1], np.array([1, -1, 3, -2.5]), dtype)
    _reference_check('relative', result.relative[0, 0, :, 1], np.array([-3, -2, -3, 0]), dtype)
    _reference_check('angular', result.angular[0, 1, :, 1], np.array([1, 0, 3, 0.5]), dtype)
    np.testing.assert_array_equal(result.angular[0, 0, :, 1], 3)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_frame_change(dtype):
    data = _scene(dtype, steps=3)
    data['angular'][0, 1, 0] = 2
    data['frame'][0, 0, 1:] = [[0, 1, 0], [-1, 0, 0], [0, 0, 1]]
    data['friction'][0, 0] = [1, 0.5, 0]
    data['normal_impulse'][0, 0] = [1, 2, 1]
    result = advance(**data)
    np.testing.assert_array_equal(result.impulse[0, 0], [[-1, 0, 0], [0, 1, 0], [0, 0.5, 0]])
    np.testing.assert_array_equal(result.delta[0, 0], [[-1, 0, 0], [0, 0, 0], [0, -0.5, 0]])
    np.testing.assert_array_equal(result.angular[0, 1, :, 0], [1, 1, 1.5])


def _matrix(quat):
    values = np.empty(9)
    mujoco.mju_quat2Mat(values, quat)
    return values.reshape(3, 3)


def _replay(data, env):
    fields = ('xquat', 'angular', 'inv_inertia', 'frame', 'normal_impulse', 'friction')
    quat, spin, inertia, frame, load, friction = (data[key][env].astype(float) for key in fields)
    slots, steps = load.shape
    velocity = spin.ravel()
    history = np.zeros(3 * slots)
    trace = []
    for step in range(steps):
        inverse = np.zeros((velocity.size, velocity.size))
        for index, local in enumerate(inertia):
            rotation = _matrix(quat[index])
            block = slice(3 * index, 3 * index + 3)
            inverse[block, block] = rotation @ local @ rotation.T
        jac = np.zeros((history.size, velocity.size))
        bounds = np.zeros_like(history)
        for slot in np.flatnonzero(data['valid'][env]):
            rows = slice(3 * slot, 3 * slot + 3)
            axes = frame[slot, step]
            for sign, index in zip((-1, 1), data['body'][env, slot], strict=True):
                jac[rows, 3 * index:3 * index + 3] = sign * axes
            bounds[rows] = friction[slot] * load[slot, step]
            if step:
                history[rows] = (axes @ frame[slot, step - 1].T) @ history[rows]
        entry = jac @ velocity
        system = jac @ inverse @ jac.T
        diagonal = system.diagonal()
        history[diagonal <= 0] = 0
        current = history.copy()
        for _ in range(data['iterations']):
            for row in np.flatnonzero(diagonal > 0):
                residual = entry[row] + system[row] @ (current - history)
                trial = current[row] - residual / diagonal[row]
                current[row] = max(-bounds[row], min(bounds[row], trial))
        change = current - history
        velocity += inverse @ jac.T @ change
        history = current.copy()
        for index, world in enumerate(spin):
            local = _matrix(quat[index]).T @ world
            mujoco.mju_quatIntegrate(quat[index], local, data['timestep'] / steps)
        contacts = [value.reshape(slots, 3) for value in (entry, diagonal, current, change)]
        trace.append((*contacts, spin.copy(), quat.copy()))
    return tuple(np.stack(field, axis=1) for field in zip(*trace, strict=True))


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('count,slots,sweeps', [(1, 0, 1), (1, 1, 3), (7, 3, 1), (7, 3, 4), (129, 3, 2)])
def test_replay(dtype, count, slots, sweeps):
    data = _scene(dtype, count, slots)
    data['iterations'] = sweeps
    rng = np.random.default_rng(51)
    def orientations(shape):
        quat = rng.normal(size=(*shape, 4))
        quat /= np.linalg.norm(quat, axis=-1, keepdims=True)
        return quat

    data['xquat'][:] = orientations(data['xquat'].shape[:-1])
    frames = orientations(data['frame'].shape[:-2])
    for index in np.ndindex(frames.shape[:-1]):
        data['frame'][index] = _matrix(frames[index])
    data['inv_inertia'][:, 1] = [[1, 0.25, 0], [0.25, 0.75, -0.125], [0, -0.125, 0.5]]
    data['inv_inertia'][:, 2] = np.diag([0.5, 1.25, 0.75])
    for name, low, high in [('angular', -0.5, 0.5), ('normal_impulse', 0, 1), ('friction', 0, 0.5)]:
        data[name][:] = rng.uniform(low, high, data[name].shape)
    if count > 1:
        data['valid'][1::3, 1] = False
        invalid = ~data['valid']
        data['body'][invalid] = -99
        for name in ('frame', 'normal_impulse', 'friction'):
            data[name][invalid] = np.nan
    for value in data.values():
        if isinstance(value, np.ndarray):
            value.setflags(write=False)
    result = advance(**data)
    expected = zip(*(_replay(data, env) for env in range(count)), strict=True)
    for name, actual, reference in zip(result._fields, result, expected, strict=True):
        _reference_check(name, actual, np.stack(reference), dtype)
    for field in result[:4]:
        np.testing.assert_array_equal(field[~data['valid']], 0)
    np.testing.assert_array_equal(result.angular[:, 0], np.repeat(data['angular'][:, :1], 4, axis=1))


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_no_response(dtype):
    data = _scene(dtype)
    data['inv_inertia'][:] = 0
    data['angular'][0, 1, 2] = 1
    result = advance(**data)
    np.testing.assert_array_equal(result.relative[0, 0, :, 2], 1)
    for field in (result.response, result.impulse, result.delta):
        np.testing.assert_array_equal(field, 0)
    np.testing.assert_array_equal(result.angular, np.repeat(data['angular'][:, :, None], 4, axis=2))
    np.testing.assert_array_equal(result.xquat[0, 0], np.tile([1, 0, 0, 0], (4, 1)))


CASES = ('twist', 'roll1', 'roll2', 'unload', 'reframe', 'fixed', 'stationary', 'no_response', 'padding',
         'shared', 'reversed', 'tail')


def _inputs(case):
    if case in ('twist', 'roll1', 'roll2'):
        data = _scene(np.float32, steps=1)
        axis = CASES.index(case)
        data['iterations'] = 1
        data['inv_inertia'][0, 0] = .5 * np.eye(3)
        data['inv_inertia'][0, 1] *= 1.5
        data['angular'][0, 1, axis] = (4., -.5, -4.)[axis]
        data['friction'][0, 0] = [.25, .5, 1.]
        return data
    if case in ('unload', 'reframe', 'fixed', 'stationary', 'no_response'):
        data = _scene(np.float32, steps=4)
        if case == 'unload':
            data['angular'][0, 0, 1] = 3
            data['normal_impulse'][0, 0] = [1, 0, 4, .5]
        elif case == 'reframe':
            data['angular'][0, 1, 0] = 2
            data['frame'][0, 0, 1:] = [[0, 1, 0], [-1, 0, 0], [0, 0, 1]]
            data['normal_impulse'][0, 0] = [1, 2, 1, 0]
            data['friction'][0, 0] = [1, .5, 0]
        elif case == 'fixed':
            data['angular'][0, 0] = [-0., .75, -.25]
            data['angular'][0, 1] = [-.75, .125, .5]
            data['friction'][0, 0] = [0., .1, .125]
        elif case == 'no_response':
            data['inv_inertia'][:] = 0
            data['angular'][0, 1, 2] = 1
        return data

    count = 129 if case == 'tail' else 7
    data = _scene(np.float32, count, slots=3, steps=3)
    data['iterations'] = 3 if case == 'shared' else 2
    rng = np.random.default_rng(151 + CASES.index(case))
    quat = rng.normal(size=data['xquat'].shape)
    data['xquat'][:] = quat / np.linalg.norm(quat, axis=-1, keepdims=True)
    for frame in data['frame'].reshape(-1, 3, 3):
        orientation = rng.normal(size=4)
        frame[:] = _matrix(orientation / np.linalg.norm(orientation))
    data['inv_inertia'][:, 1] = [[1, .25, 0], [.25, .75, -.125], [0, -.125, .5]]
    data['inv_inertia'][:, 2] = np.diag([.5, 1.25, .75])
    for name, low, high in [('angular', -.5, .5), ('normal_impulse', 0., 1.), ('friction', 0., .5)]:
        data[name][:] = rng.uniform(low, high, data[name].shape)
    data['normal_impulse'][::2, 0, 1] = 0
    if case in ('reversed', 'tail'):
        data['body'][::2] = data['body'][::2, :, ::-1].copy()
        data['body'][1::2] = np.roll(data['body'][1::2], 1, axis=1)
    if case in ('padding', 'tail'):
        data['valid'][1::3, 1] = False
        data['valid'][0] = False
        invalid = ~data['valid']
        data['body'][invalid] = [-99, 9000]
        for name in ('frame', 'normal_impulse', 'friction'):
            data[name][invalid] = np.nan
    return data


def _compiled(data, folder):
    from neuron_sim.solver.tgs.tgs_rotational_friction import kernel

    compiler = compiled.fresh()
    compile_bir = compiler._compile_bir_to_neff

    def observe(graph, options, inputs):
        args = (*options.neuronx_cc_args, '--internal-print-after=coloring_allocator_sb')
        return compile_bir(graph, replace(options, neuronx_cc_args=args), inputs)

    count, slots, steps = data['normal_impulse'].shape
    bodies = data['angular'].shape[1]
    leaf = kernel.build(nbody=bodies, nslot=slots, steps=steps, iterations=data['iterations'])
    inputs = SimpleNamespace(nenv=count, **data)
    inputs.timestep = np.full(count, inputs.timestep, np.float32)
    batches = []
    for index, args in enumerate(leaf.batches(inputs)):
        path = folder / str(index)
        path.mkdir()
        with patch.object(compiler, '_compile_bir_to_neff', observe):
            neff, outputs = compiler.compile_trn2(leaf.function, *args, artifacts_dir=str(path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        stats = resources(path)
        assert 0 < stats['sbuf_bytes_per_partition'] <= leaf.sbuf_peak <= 212984
        batches.append(outputs)
    tails = [(slots, steps, 3)] * 4 + [(bodies, steps, 3), (bodies, steps, 4)]
    return kernel.RotationalTrace(*(np.concatenate(parts).reshape(-1, *tail)[:count]
                                    for parts, tail in zip(zip(*batches, strict=True), tails, strict=True)))


def _kernel_check(case, data, actual):
    reference = numpy_ref.advance(**data)
    fixed = ~(data['inv_inertia'] != 0).any(axis=(-1, -2))
    stationary = (reference.angular == 0).all(axis=-1).all(axis=-1)
    prescribed = np.broadcast_to(data['angular'][fixed, None, :], actual.angular[fixed].shape)
    np.testing.assert_array_equal(actual.angular[fixed].view('u4'), prescribed.view('u4'))
    np.testing.assert_array_equal(actual.xquat[stationary].view('u4'), reference.xquat[stationary].view('u4'))
    for field in actual[:4]:
        np.testing.assert_array_equal(field[~data['valid']], 0.)
    for field in (actual.response, actual.impulse, actual.delta):
        np.testing.assert_array_equal(field[reference.response == 0], 0.)
    if case == 'unload':
        np.testing.assert_array_equal(actual.impulse[0, 0, 1], 0.)
        np.testing.assert_array_equal(actual.delta[0, 0, :2, 1], [1., -1.])
        assert actual.impulse[0, 0, 2, 1] > 0
    if case == 'reframe':
        np.testing.assert_array_equal(actual.impulse[0, 0, :2], [[-1, 0, 0], [0, 1, 0]])
        np.testing.assert_array_equal(actual.delta[0, 0, 1], 0.)
    if case in ('twist', 'roll1', 'roll2'):
        axis = CASES.index(case)
        closed = (-.25, .25, 1.)[axis]
        assert abs(float(actual.impulse[0, 0, 0, axis]) - closed) <= 16 * np.finfo(np.float32).eps * (1 + abs(closed))
    for name, result, expected in zip(reference._fields, actual, reference, strict=True):
        assert result.shape == expected.shape and result.dtype == expected.dtype == np.float32
        assert np.isfinite(result).all() and np.isfinite(expected).all()
        error = np.abs(result.astype(float) - expected)
        scale = 1 + np.abs(expected.astype(float))
        if name == 'delta':
            axes = np.where(data['valid'][..., None, None, None], data['frame'], 0.)
            world = np.einsum('...ij,...i->...j', axes, reference.impulse)
            history = np.zeros_like(expected, dtype=float)
            history[:, :, 1:] = np.einsum('...ij,...j->...i', axes[:, :, 1:], world[:, :, :-1])
            history[reference.response <= 0] = 0
            scale = data['iterations'] * (1 + np.abs(reference.impulse.astype(float)) + np.abs(history))
        ratio = error / (16 * np.finfo(np.float32).eps * scale)
        worst = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio.max() <= 1, (name, worst, result[worst], expected[worst])


@pytest.mark.simulator
@pytest.mark.parametrize('case', CASES)
def test_level1(case):
    from neuron_sim.solver.tgs.tgs_rotational_friction import kernel

    data = _inputs(case)
    with patch.object(numpy_ref, 'advance', side_effect=AssertionError('unexpected reference call')):
        result = kernel.advance(**data)
    _kernel_check(case, data, result)


@pytest.mark.compiled
@pytest.mark.parametrize('case', CASES)
def test_level2(case, tmp_path):
    data = _inputs(case)
    _kernel_check(case, data, _compiled(data, tmp_path))
