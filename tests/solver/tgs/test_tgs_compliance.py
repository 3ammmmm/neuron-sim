"""Closed-form normal contacts and a dense, scalar contact-space replay.

Replay the same raw contacts and recurrent physical ports at both NKI levels.
"""

from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from tests.support import compiled
from neuron_sim.solver.tgs.tgs_compliance import reference as numpy_ref
from neuron_sim.solver.tgs.tgs_compliance.reference import tgs_compliance


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def _scene(dtype, environments=1, slots=1):
    bodies = (environments, 3)
    contacts = (environments, slots)
    return dict(xpos=np.zeros((*bodies, 3), dtype), xquat=np.tile(np.array([1, 0, 0, 0], dtype), (*bodies, 1)),
                linear=np.zeros((*bodies, 3), dtype), angular=np.zeros((*bodies, 3), dtype),
                inv_mass=np.tile(np.array([0, 1, 1], dtype), (environments, 1)),
                inv_inertia=np.zeros((*bodies, 3, 3), dtype), body=np.tile([0, 1], (*contacts, 1)),
                anchor=np.zeros((*contacts, 2, 3), dtype), normal=np.tile(np.array([1, 0, 0], dtype), (*contacts, 1)),
                gap0=np.zeros(contacts, dtype), compliance=np.zeros(contacts, dtype), damping=np.zeros(contacts, dtype),
                valid=np.ones(contacts, bool), timestep=0.25, substeps=1, iterations=4)


@pytest.mark.parametrize('gap, compliance, damping, expected', [
    (-0.5, 0, 8, 3), (-0.5, 1/16, 0, 1.5), (-0.5, 1/16, 8, 1.25), (0, 1/16, 8, 0.75),
    (0.5, 1/16, 8, 0), (0.25, 0, 0, 0), (0.125, 1/16, 8, 0.375),
])
def test_unit_mass(dtype, gap, compliance, damping, expected):
    data = _scene(dtype)
    data['linear'][0, 1, 0] = -1
    data['gap0'][:] = gap
    trace = tgs_compliance(**(data | dict(compliance=compliance, damping=damping)))
    np.testing.assert_array_equal(trace.impulse, expected)
    np.testing.assert_array_equal(trace.linear[0, 1, 0], [expected - 1, 0, 0])
    np.testing.assert_array_equal(trace.xpos[0, 1, 0], [(expected - 1)/4, 0, 0])


@pytest.mark.parametrize('steps', [1, 2, 4, 8])
def test_substep_duration(dtype, steps):
    data = _scene(dtype)
    data.update(timestep=1, substeps=steps, compliance=0.25, damping=2)
    data['gap0'][:] = -0.25
    data['linear'][0, 1, 0] = -0.5
    trace = tgs_compliance(**data)
    duration = 1 / steps
    stiffness = 4
    drag = 2 + duration * stiffness
    force = (0.25 * stiffness + 0.5 * drag) / (1 + duration * drag)
    _check(trace.impulse[..., 0], np.array([[duration * force]]), dtype, 'first impulse')
    _check(trace.softness, np.full((1, 1, steps), 1 / (duration * drag)), dtype, 'softness')


@pytest.mark.parametrize('rounds, expected', [(1, [0.25, 0.75]), (2, [0, 1]), (5, [0, 1])])
def test_unload_shared_body(dtype, rounds, expected):
    data = _scene(dtype, slots=2)
    data['gap0'][:] = [-0.125, -0.25]
    data['compliance'][0, 0] = 1/16
    trace = tgs_compliance(**(data | dict(iterations=rounds)))
    np.testing.assert_array_equal(trace.impulse[0, :, 0], expected)
    np.testing.assert_array_equal(trace.linear[0, 1, 0], [1, 0, 0])


def test_release_and_reenable(dtype):
    data = _scene(dtype)
    data.update(timestep=1, substeps=4, valid=np.array([[[True, False, True, True]]]), compliance=1/16)
    data['linear'][0, 1, 0] = -1
    trace = tgs_compliance(**data)
    np.testing.assert_array_equal(trace.gap.ravel(), [0, 0, -0.25, -0.1875])
    np.testing.assert_array_equal(trace.impulse.ravel(), [0.5, 0, 0.75, 0.25])
    np.testing.assert_array_equal(trace.linear[0, 1, :, 0], [-0.5, -0.5, 0.25, 0.5])


def test_no_response(dtype):
    data = _scene(dtype, slots=2)
    data['inv_mass'][:] = 0
    data['compliance'][0, 1] = 0.25
    data['linear'][0, 0, 0] = 1
    with np.errstate(all='raise'):
        trace = tgs_compliance(**(data | dict(substeps=2)))
    np.testing.assert_array_equal(trace.impulse, 0)
    np.testing.assert_array_equal(trace.response, 0)
    np.testing.assert_array_equal(trace.gap[0], [[0, -0.125], [0, -0.125]])
    np.testing.assert_array_equal(trace.xpos[0, 0, :, 0], [0.125, 0.25])
    for name in ('linear', 'angular', 'xquat'):
        np.testing.assert_array_equal(getattr(trace, name), np.repeat(data[name][:, :, None], 2, axis=2))


def _rotation(quat):
    matrix = np.empty(9)
    mujoco.mju_quat2Mat(matrix, quat)
    return matrix.reshape(3, 3)


def _replay(data, env):
    steps = data['substeps']
    duration = data['timestep'] / steps
    pos, quat, linear, angular, mass, inertia, anchor, normal, gap0, compliance, damping = (
        data[name][env].astype(float) for name in ('xpos', 'xquat', 'linear', 'angular', 'inv_mass', 'inv_inertia',
                                                  'anchor', 'normal', 'gap0', 'compliance', 'damping'))
    pairs = data['body'][env]
    velocity = np.column_stack((linear, angular)).ravel()
    weight = np.zeros((velocity.size, velocity.size))
    for index, value in enumerate(mass):
        start = 6 * index
        weight[start:start+3, start:start+3] = value * np.eye(3)
        weight[start+3:start+6, start+3:start+6] = inertia[index]
    result = {name: np.zeros((len(pairs), steps)) for name in ('gap', 'bias', 'softness', 'response', 'impulse')}
    result['arm'] = np.zeros((len(pairs), steps, 2, 3))
    for name in ('xpos', 'xquat', 'linear', 'angular'):
        result[name] = np.empty((len(pos), steps, data[name].shape[-1]))
    initial = {}
    for step in range(steps):
        jac = np.zeros((len(pairs), velocity.size))
        for slot in np.flatnonzero(data['valid'][env].any(axis=-1)):
            offset = np.zeros(3)
            for side, index in enumerate(pairs[slot]):
                sign = 2 * side - 1
                lever = _rotation(quat[index]) @ anchor[slot, side]
                offset += sign * (pos[index] + lever)
                if data['valid'][env, slot, step]:
                    result['arm'][slot, step, side] = lever
                    start = 6 * index
                    jac[slot, start:start+6] = sign * np.r_[normal[slot], np.cross(lever, normal[slot])]
            initial.setdefault(slot, offset)
            if not data['valid'][env, slot, step]:
                continue
            gap = gap0[slot] + normal[slot] @ (offset - initial[slot])
            result['gap'][slot, step] = gap
            speed_bias = gap / duration
            if compliance[slot]:
                stiffness = 1 / compliance[slot]
                drag = damping[slot] + stiffness * duration
                result['softness'][slot, step] = 1 / (duration * drag)
                if gap < 0:
                    speed_bias = gap * stiffness / drag
            result['bias'][slot, step] = speed_bias
        matrix = jac @ weight @ jac.T
        result['response'][:, step] = matrix.diagonal()
        rhs = -jac @ velocity - result['bias'][:, step]
        impulse = result['impulse'][:, step]
        for _ in range(data['iterations']):
            for slot in range(len(pairs)):
                if matrix[slot, slot] > 0:
                    other = sum(matrix[slot, col] * impulse[col] for col in range(len(pairs)) if col != slot)
                    diagonal = matrix[slot, slot] + result['softness'][slot, step]
                    impulse[slot] = max(0, (rhs[slot] - other) / diagonal)
        velocity += weight @ jac.T @ impulse
        linear, angular = np.split(velocity.reshape(-1, 6), 2, axis=1)
        pos += duration * linear
        for index, spin in enumerate(angular):
            if spin.any():
                mujoco.mju_quatIntegrate(quat[index], _rotation(quat[index]).T @ spin, duration)
        for name, value in zip(('xpos', 'xquat', 'linear', 'angular'), (pos, quat, linear, angular), strict=True):
            result[name][:, step] = value
    return result


def _check(actual, expected, dtype, name):
    assert actual.dtype == dtype and actual.shape == expected.shape
    ratio = np.abs(actual.astype(float) - expected) / (16 * np.finfo(dtype).eps * (1 + np.abs(expected)))
    assert np.all(ratio <= 1), (name, ratio.max(), np.unravel_index(ratio.argmax(), ratio.shape))
    return ratio.max(initial=0)


@pytest.mark.parametrize('environments, slots, steps, rounds', [
    (1, 0, 2, 1), (1, 3, 4, 1), (7, 3, 2, 5), (129, 4, 4, 3),
])
def test_dense_replay(dtype, environments, slots, steps, rounds):
    data = _scene(dtype, environments, slots)
    rng = np.random.default_rng(47)
    data.update(timestep=1, substeps=steps, iterations=rounds, valid=np.ones((environments, slots, steps), bool))
    data['body'][:] = np.array([[0, 1], [1, 2], [0, 2], [2, 1]])[:slots]
    data['inv_mass'][:, 1:] = rng.uniform(0.5, 1.5, (environments, 2))
    data['inv_inertia'][:, 1:] = [[0.75, 0.125, 0], [0.125, 1, 0], [0, 0, 0.5]]
    for name in ('xpos', 'linear', 'angular', 'anchor'):
        data[name][:] = rng.uniform(-0.125, 0.125, data[name].shape)
    data['linear'][:, 0] = data['angular'][:, 0] = 0
    data['xquat'][:, 1] = [0.5, -0.5, 0.5, 0.5]
    data['normal'][:] = np.array([[1, 0, 0], [0.6, 0.8, 0], [0, 1, 0], [0, 0, 1]])[:slots]
    data['gap0'][:] = rng.uniform(-0.125, 0.0625, (environments, slots))
    data['compliance'][:] = [0, 0.125, 0.25, 0.0625][:slots]
    data['damping'][:] = [1, 0, 2, 1][:slots]
    if slots == 4:
        data['valid'][::2, 1, 1] = False
        data['valid'][::3, 2, 0] = False
        data['valid'][::5, 3] = False
        data['body'][::5, 3] = [-1, 99]
        for name in ('anchor', 'normal', 'compliance', 'damping', 'gap0'):
            data[name][::5, 3] = np.nan
    before = {name: value.copy() for name, value in data.items() if isinstance(value, np.ndarray)}
    with np.errstate(all='raise'):
        trace = tgs_compliance(**data)
    for name, value in before.items():
        np.testing.assert_array_equal(data[name], value)
    assert np.all(trace.impulse >= 0)
    reference = [_replay(data, env) for env in range(environments)]
    ratios = {}
    for name in reference[0]:
        actual = getattr(trace, name)
        expected = np.stack([row[name] for row in reference])
        ratios[name] = _check(actual, expected, dtype, name)
        if name in ('xpos', 'xquat', 'linear', 'angular'):
            np.testing.assert_array_equal(actual[:, 0], expected[:, 0])
        else:
            np.testing.assert_array_equal(actual[~data['valid']], 0)


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('compiler', marks=pytest.mark.compiled)])
def level(request):
    if request.param == 'nki':
        return None
    compiler = compiled.fresh()

    def launch(kernel, *inputs):
        neff, outputs = compiler.compile_trn2(kernel.function, *inputs, simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        return outputs

    return launch


def _run(data, level):
    from neuron_sim.solver.tgs.tgs_compliance import kernel as device

    changes = []
    apply = numpy_ref.tgs_apply_normal_impulse

    def record(*args):
        changes.append(args[-2].copy())
        return apply(*args)

    with patch.object(numpy_ref, 'tgs_apply_normal_impulse', record):
        reference = numpy_ref.tgs_compliance(**data)
    nenv, slots = data['gap0'].shape
    delta = np.asarray(changes, np.float32).reshape(data['substeps'], data['iterations'], slots, nenv)
    with patch.object(numpy_ref, 'tgs_compliance', side_effect=AssertionError('host solver')):
        actual = device.tgs_compliance(**data, launch=level)
    expected = reference._asdict() | {'delta_impulse': delta.transpose(3, 2, 0, 1)}
    return actual, expected


def _compare(result, rows):
    actual, expected = result
    for name, value in expected.items():
        _check(getattr(actual, name)[rows], value[rows], np.float32, name)
    active = expected['response'][rows] > 0
    assert actual.active.dtype == np.bool_
    np.testing.assert_array_equal(actual.active[rows], active)
    for name in ('impulse', 'delta_impulse', 'response'):
        np.testing.assert_array_equal(getattr(actual, name)[rows][~active], 0.)
    for name in ('linear', 'angular', 'xpos', 'xquat'):
        np.testing.assert_array_equal(getattr(actual, name)[rows, 0], expected[name][rows, 0])


def _mixed(nenv):
    data = _scene(np.float32, nenv, 2)
    rng = np.random.default_rng(147)
    data.update(substeps=4, iterations=2, timestep=1., valid=np.ones((nenv, 2, 4), bool))
    data['body'][::2, 1] = [1, 2]
    data['body'][1::2, 0] = [2, 1]
    data['inv_inertia'][:, 1:] = [[.75, .125, 0], [.125, 1, 0], [0, 0, .5]]
    data['normal'][:, 1] = [.6, .8, 0]
    data['xquat'][:, 1] = [.5, -.5, .5, .5]
    for name in ('linear', 'angular', 'xpos', 'anchor'):
        field = data[name]
        field[:] = rng.uniform(-.125, .125, field.shape)
    data['linear'][:, 0] = data['angular'][:, 0] = 0
    data['gap0'][:] = rng.uniform(-.125, .0625, (nenv, 2))
    data['compliance'][:, 1] = rng.uniform(.015625, .25, nenv)
    data['damping'][:] = rng.uniform(0, 4, (nenv, 2))
    data['valid'][::5, 0, 1] = False
    data['valid'][::7, 1, 0] = False
    data['valid'][::11, 1] = False
    data['body'][::11, 1] = [-1, 99]
    for name in ('anchor', 'normal', 'gap0', 'damping', 'compliance'):
        data[name][::11, 1] = np.nan
    return data


@pytest.fixture(scope='module')
def mixed(level):
    data = _mixed(129)
    return data, _run(data, level)


@pytest.mark.parametrize('rows', [slice(0, 128), slice(128, 129)], ids=['full', 'tail'])
def test_shared_rotating_contacts(mixed, rows):
    data, result = mixed
    _compare(result, rows)
    actual, _ = result
    for name in ('arm', 'gap', 'bias', 'softness'):
        np.testing.assert_array_equal(getattr(actual, name)[rows][~data['valid'][rows]], 0.)
    replay = [_replay(data, index) for index in range(rows.start, rows.stop)]
    for name in replay[0]:
        _check(getattr(actual, name)[rows], np.stack([item[name] for item in replay]), np.float32, name)


CASES = ('hard', 'undamped', 'damped', 'touching', 'separating', 'just_closing', 'closing', 'unload',
         'reload', 'immobile', 'disabled', 'delayed', 'reverse', 'free_spin', 'rebound')


@pytest.fixture(scope='module')
def analytic(level):
    data = _scene(np.float32, len(CASES), 2)
    data.update(substeps=3, iterations=2, timestep=.75, valid=np.ones((len(CASES), 2, 3), bool))
    data['valid'][:, 1] = False
    data['linear'][:, 1, 0] = -1
    data['gap0'][:7, 0] = [-.5, -.5, -.5, 0, .5, .25, .125]
    data['compliance'][:, 0] = 1/16
    data['compliance'][[0, 5], 0] = 0
    data['damping'][:7, 0] = [8, 0, 8, 8, 8, 0, 8]
    data['linear'][7] = 0
    data['valid'][7, 1] = True
    data['gap0'][7] = [-.125, -.25]
    data['valid'][8, 0, 1] = False
    data['inv_mass'][9] = 0
    data['valid'][10] = False
    data['valid'][11, 0, :2] = False
    data['body'][12, 0] = [1, 0]
    data['normal'][12, 0, 0] = -1
    data['angular'][13, 2] = [.25, -.5, .75]
    data['valid'][14, 1] = True
    data['body'][14, 1] = [1, 2]
    data['linear'][14, 2, 0] = -2
    data['gap0'][14] = [-.0625, 1.25]
    data['compliance'][14] = [0, .0625]
    return _run(data, level)


@pytest.mark.parametrize('case', CASES)
def test_projection(analytic, case):
    index = CASES.index(case)
    _compare(analytic, slice(index, index + 1))
    actual, _ = analytic
    if index < 7:
        expected = [3, 1.5, 1.25, .75, 0, 0, .375][index]
        _check(actual.impulse[index, 0, :1], np.array([expected]), np.float32, case)
    if case == 'unload':
        assert actual.delta_impulse[index, 0, 0, 1] < 0
    if case == 'reload':
        _check(actual.impulse[index, 0], np.array([.5, 0, .75]), np.float32, case)
    if case == 'rebound':
        np.testing.assert_array_equal(actual.impulse[index, 0] > 0, [True, False, True])
        assert actual.gap[index, 0, 2] > 0
    if case in ('immobile', 'disabled'):
        np.testing.assert_array_equal(actual.linear[index], analytic[1]['linear'][index])


@pytest.mark.parametrize('nenv,slots,timestep', [(1, 1, .0625), (7, 0, .375)])
def test_short_step_and_empty_slots(level, nenv, slots, timestep):
    data = _scene(np.float32, nenv, slots)
    data.update(iterations=1, timestep=timestep, compliance=.03125, damping=3.)
    data['linear'][:, 1, 0] = -1
    data['angular'][:, 2, 1] = .5
    _compare(_run(data, level), slice(None))
