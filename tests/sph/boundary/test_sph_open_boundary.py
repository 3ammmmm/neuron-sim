"""Identical open-boundary transactions on both CPU verification levels."""

from collections import deque
from copy import deepcopy
from math import fsum
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.sph.core.sph_fluid_step.reference import sph_fluid_step
from neuron_sim.sph.boundary.sph_open_boundary.reference import sph_open_boundary
from tests.support import compiled as compiled_support


def _reference_case(dtype, nenv=1, capacity=8, ninlet=2):
    env, slot = np.indices((nenv, capacity))
    number = env * 17 + slot
    valid = number % 4 != 1
    pos = np.stack((number % 5 - 2, slot % 3, env % 3 - 1), axis=-1).astype(dtype)
    vel = np.stack((slot - 4, 1 - slot, env % 7), axis=-1).astype(dtype) / dtype(3)
    mass = (number % 9 + 1).astype(dtype) / dtype(7)
    if dtype == np.float64:
        vel = np.round(vel * 16) / 16
        mass = np.round(mass * 16) / 16
    pos[~valid] = np.nan
    mass[~valid] = np.nan
    state = dict(pos=pos, vel=vel, mass=mass, valid=valid, particle_id=slot.copy(),
                 density=np.full(slot.shape, 87, dtype), force=np.full(pos.shape, -91, dtype),
                 phase=np.full(slot.shape, -8, np.int32))
    batch, source, sample = np.indices((nenv, ninlet, 3))
    label = batch * 6 + source * 3 + sample
    xyz = np.stack((-sample - 1, -source, batch % 2), axis=-1).astype(dtype)
    speed = (xyz + 2) / dtype(8 if dtype == np.float64 else 7)
    weight = (label % 13 + 1).astype(dtype) / dtype(4 if dtype == np.float64 else 5)
    samples = dict(pos=xyz, vel=speed, mass=weight, density=weight + 10,
                   force=np.zeros_like(xyz), phase=label.astype(np.int32))
    index = np.indices((nenv, ninlet)).sum(axis=0)
    return dict(state=state, planes=np.array([[1, 0, 0, .5], [0, 1, -1, 1.5]], dtype), samples=samples,
                rate=(index % 4 + 2).astype(dtype), dt=np.full(nenv, .5, dtype),
                budget=np.full(index.shape, .125, dtype), cursor=index + 2,
                next_id=np.arange(nenv) + 100, reset=np.zeros(nenv, bool))


def _queue(case):
    state = deepcopy(case['state'])
    samples = case['samples']
    budget = case['budget'].astype(float)
    cursor = case['cursor'].copy()
    next_id = case['next_id'].copy()
    removed = np.zeros_like(state['valid'])
    inlet = np.full_like(state['particle_id'], -1)
    unmet = np.zeros_like(cursor)
    emitted = np.zeros_like(cursor)
    for env, occupied in enumerate(state['valid']):
        if case['reset'][env]:
            for name, field in state.items():
                field[env] = -1 if name == 'particle_id' else 0
            budget[env] = cursor[env] = next_id[env] = 0
            continue
        holes = deque()
        for slot, live in enumerate(occupied):
            if live:
                point = state['pos'][env, slot].tolist()
                if all(fsum(coord * axis for coord, axis in zip(point, plane[:3], strict=True)) <= plane[3]
                       for plane in case['planes'].tolist()):
                    continue
                removed[env, slot] = True
                for name, field in state.items():
                    field[env, slot] = -1 if name == 'particle_id' else 0
            holes.append(slot)
        for source, rate in enumerate(case['rate'][env]):
            credit = budget[env, source] + float(rate) * float(case['dt'][env])
            while holes and credit >= 1:
                slot = holes.popleft()
                cycle = cursor[env, source] % samples['mass'].shape[2]
                for name in samples:
                    state[name][env, slot] = samples[name][env, source, cycle]
                occupied[slot] = True
                inlet[env, slot] = source
                state['particle_id'][env, slot] = next_id[env]
                next_id[env] += 1
                cursor[env, source] += 1
                emitted[env, source] += 1
                credit -= 1
            budget[env, source] = credit
            unmet[env, source] = int(credit)
    return dict(state=state, budget=budget, cursor=cursor, next_id=next_id, removed=removed,
                inlet=inlet, emitted=emitted, unmet=unmet, overflow=unmet.any(axis=1))


def _ledger(state, env):
    accounts = {}
    for slot in np.flatnonzero(state['valid'][env]):
        identity = state['particle_id'][env, slot]
        assert identity not in accounts
        mass = float(state['mass'][env, slot])
        accounts[identity] = mass * np.array([1., *state['vel'][env, slot]])
    return accounts


def _check(case):
    before = deepcopy(case)
    expected = _queue(case)
    result = sph_open_boundary(**case)
    dtype = case['state']['pos'].dtype
    peak = 0.
    if dtype == np.float32:
        active = case['state']['valid'] & ~case['reset'][:, None]
        positions = case['state']['pos'][active].astype(float)
        normals = case['planes'][:, :3].astype(float)
        limits = case['planes'][:, 3].astype(float)
        eps = 16 * np.finfo(np.float32).eps
        distances = positions @ normals.T - limits
        near = np.count_nonzero(abs(distances) < eps * (abs(limits) + 1))
        credit = case['budget'].astype(float) + case['rate'].astype(float) * case['dt'][:, None]
        threshold = np.maximum(1, np.rint(credit))
        near += np.count_nonzero((abs(credit - threshold) < eps * (threshold + 1)) & ~case['reset'][:, None])
        points = distances.size + credit[~case['reset']].size
        assert 100 * near <= points
    for name, value in expected.items():
        if name == 'state':
            for field, data in value.items():
                np.testing.assert_array_equal(result[name][field], data, strict=True)
        elif name == 'budget':
            assert result[name].dtype == dtype
            if dtype == np.float64 or np.array_equal(value, value.astype(dtype)):
                np.testing.assert_array_equal(result[name], value)
            else:
                bound = 16 * np.finfo(np.float32).eps * (abs(value) + 1)
                ratio = abs(result[name].astype(float) - value) / bound
                assert np.all(ratio <= 1)
                peak = ratio.max(initial=0.)
        else:
            np.testing.assert_array_equal(result[name], value, strict=True)
    for name, value in before.items():
        if isinstance(value, dict):
            for field in value:
                np.testing.assert_array_equal(case[name][field], value[field], strict=True)
        else:
            np.testing.assert_array_equal(case[name], value, strict=True)
    for env, reset in enumerate(case['reset']):
        old = {} if reset else _ledger(before['state'], env)
        new = _ledger(expected['state'], env)
        for direction, entries, other in [('in', new, old), ('out', old, new)]:
            terms = [entries[key] for key in entries.keys() - other.keys()]
            reference = np.array([fsum(term[axis] for term in terms) for axis in range(4)])
            mass = result['mass_' + direction]
            momentum = result['momentum_' + direction]
            assert mass.dtype == momentum.dtype == dtype
            assert mass.shape == case['dt'].shape and momentum.shape == (len(mass), 3)
            actual = np.array([mass[env], *momentum[env]], float)
            if dtype == np.float64 or not terms:
                np.testing.assert_array_equal(actual, reference)
            else:
                bound = 16 * np.finfo(np.float32).eps * (np.abs(terms).sum(axis=0) + 1)
                ratio = np.abs(actual - reference) / bound
                assert np.all(ratio <= 1)
                peak = max(peak, ratio.max())
    return result


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('mode', ['reuse', 'full', 'exact', 'drain', 'idle', 'empty', 'no_inlets', 'wrap'])
def test_transfer(dtype, mode):
    case = _reference_case(dtype, nenv=64 if mode == 'full' else 1, capacity=0 if mode == 'empty' else 8,
                           ninlet=0 if mode == 'no_inlets' else 2)
    if mode in ('full', 'idle'):
        case['planes'] = np.empty((0, 4), dtype)
    if mode == 'full':
        case['state']['pos'][:] = 0
        case['state']['mass'][:] = 1
        case['state']['valid'][:] = True
        case['rate'][0] = [1000000, 9]
    if mode in ('idle', 'drain'):
        case['rate'][:] = 0
    if mode == 'exact':
        case['planes'] = np.empty((0, 4), dtype)
        case['rate'][:] = 2
    if mode == 'wrap':
        case['rate'][:] = 31
    result = _check(case)
    if mode == 'reuse':
        assert np.any(result['removed'] & (result['inlet'] >= 0))
    if mode == 'exact':
        assert result['state']['valid'].all() and not result['overflow'].any()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_continuous_queue(dtype, nenv):
    case = _reference_case(dtype, nenv)
    case['dt'][::3] = .25
    case['rate'][:, 1] = 5
    for step in range(7):
        case['reset'][:] = False
        if step == 3:
            case['reset'][::4] = True
        if step == 4:
            case['rate'][:] = 0
            case['planes'] = np.array([[1, 0, 0, -10.5]], dtype)
        if step == 5:
            case['planes'] = np.empty((0, 4), dtype)
        result = _check(case)
        for name in ('state', 'budget', 'cursor', 'next_id'):
            case[name] = result[name]


def test_on_plane_and_double_exit():
    case = _reference_case(np.float64)
    case['state']['pos'][0, 4, 1] = 2
    case['planes'] = np.array([[2., 0, 0, 0], [0, 1, 0, 1.]])
    case['rate'][:] = 0
    result = _check(case)
    assert not result['removed'][0, 7]
    assert result['removed'][0, 4]


def test_fractional_rate_and_zero_time():
    case = _reference_case(np.float32, nenv=7)
    case['dt'][::2] = 0
    case['dt'][1::2] = .37
    case['rate'][:] = [3.1, .7]
    result = _check(case)
    assert not result['emitted'][::2].any()
    assert (result['emitted'][1::2, 0] == 1).all()


def test_large_integer_identity():
    case = _reference_case(np.float32)
    case['cursor'] += 2**54
    case['next_id'] += 2**54
    _check(case)


def test_fluid_step_then_reuse():
    case = _reference_case(np.float64, capacity=2)
    state = case['state']
    state['pos'][0, 0] = [0, 0, 0]
    state['vel'][0, 0] = [2, 0, 0]
    advanced = sph_fluid_step(state['pos'], state['vel'], state['mass'], state['valid'],
                              np.zeros(3), 1., 1., 1, 1., 1., 0., 0., .5, eos='linear')
    state.update(pos=advanced['pos'], vel=advanced['vel'])
    result = _check(case)
    assert result['removed'][0, 0] and result['state']['valid'].all()
    assert result['momentum_out'][0, 0] == 2 * state['mass'][0, 0]


@pytest.mark.parametrize('bad', ['rate', 'dt', 'budget', 'mass', 'plane', 'missing', 'cursor', 'identity'])
def test_invalid_input(bad):
    case = _reference_case(np.float64)
    if bad == 'mass':
        case['samples']['mass'][0, 0, 0] = np.nan
    elif bad == 'plane':
        case['planes'][0, :3] = 0
    elif bad == 'missing':
        del case['samples']['force']
    elif bad == 'identity':
        case['next_id'][0] = np.iinfo(np.int64).max
    else:
        case[bad].flat[0] = -1
    with pytest.raises(OverflowError if bad == 'identity' else ValueError):
        sph_open_boundary(**case)


EPS = 16 * np.finfo(np.float32).eps


def _kernel_case(mode, envs):
    count = 0 if mode == 'empty' else 7
    inlets = 0 if mode == 'drain' else 2
    env, slot = np.indices((envs, count))
    code = env * 10 + slot
    pos = np.stack((slot % 4 - 1, slot % 3, env % 3), -1).astype(np.float32)
    vel = np.stack((code - 4, 3 - slot, slot - 1), -1).astype(np.float32) / 7
    valid = (slot + env) % 4 != 1
    state = dict(pos=pos, vel=vel, mass=(code % 11 + 1).astype(np.float32) / 3, valid=valid,
                 particle_id=code + 2**48, phase=code.astype(np.int32) - 100, density=vel[..., 0].copy(),
                 history=np.full((*slot.shape, 2), -99., np.float32), ready=slot % 2 == 0)
    batch, source, step = np.indices((envs, inlets, 3))
    label = batch * 6 + source * 3 + step
    points = np.stack((-step, -source, batch % 2), -1).astype(np.float32)
    samples = dict(pos=points, vel=(points + 1.25) / 3, mass=(label % 9 + 1).astype(np.float32) / 5,
                   phase=label.astype(np.int32) + 2**29, density=points[..., 0] + 42,
                   history=np.stack((label, -label), -1).astype(np.float32), ready=label % 2 != 0)
    planes = np.array([[1, 0, 0, .5], [0, 1, -.25, 1.25]], np.float32)
    rate = np.full((envs, inlets), 4., np.float32)
    dt = np.full(envs, .5, np.float32)
    budget = np.full(rate.shape, .375, np.float32)
    cursor = np.indices(rate.shape).sum(axis=0) + 2**56 - 1
    reset = np.zeros(envs, bool)
    if mode in ('full', 'debt', 'wrap', 'idle'):
        planes = planes[:0]
        valid[:] = mode != 'wrap'
    if mode == 'wrap':
        rate[:, 0] = 10
        rate[:, 1] = 15
    if mode == 'idle':
        rate[:] = 0
    if mode == 'partial':
        reset[1::3] = True
        dt[::3] = 0
        valid[::3] = True
        pos[::3] = 0
    if mode == 'fraction':
        rate[:] = [1.36, 3.26]
        dt[:] = .47
    if mode == 'tail':
        reset[3::7] = True
        rate[-1] = [0, 15]
        pos[-1, 0, 0] = .5
    if mode == 'reuse':
        rate[:] = [2, 3]
    if mode == 'priority':
        rate[:] = [19, 9]
    pos[~valid] = np.nan
    state['mass'][~valid] = np.nan
    return dict(state=state, samples=samples, planes=planes, rate=rate, dt=dt, budget=budget, cursor=cursor,
                next_id=np.arange(envs) + 2**60 - 1, reset=reset)


def _compare(case, actual, expected):
    active = ~case['reset']
    planes = case['planes'].astype(float)
    points = case['state']['pos'][case['state']['valid'] & active[:, None]].astype(float)
    distances = points @ planes[:, :3].T - planes[:, 3]
    near = np.count_nonzero(abs(distances) < EPS * (abs(planes[:, 3]) + 1))
    credit = (case['budget'].astype(float) + case['rate'].astype(float) * case['dt'][:, None])[active]
    threshold = np.maximum(1, np.rint(credit))
    near += np.count_nonzero(abs(credit - threshold) < EPS * (threshold + 1))
    total = distances.size + credit.size
    assert 100 * near <= total
    assert actual.keys() == expected.keys() and actual['state'].keys() == expected['state'].keys()
    for name, value in expected['state'].items():
        np.testing.assert_array_equal(actual['state'][name], value, strict=True, err_msg=name)
    bounds = {'budget': EPS * (np.abs(expected['budget'].astype(float)) + 1)}
    for side, records, mask in [('out', case['state'], expected['removed']),
                                ('in', expected['state'], expected['inlet'] >= 0)]:
        mass = np.where(mask, records['mass'], 0.).astype(float)
        velocity = np.where(mask[..., None], records['vel'], 0.).astype(float)
        bounds['mass_' + side] = EPS * (abs(mass).sum(axis=1) + 1)
        bounds['momentum_' + side] = EPS * (abs(mass[..., None] * velocity).sum(axis=1) + 1)
    worst = 0.
    for name, value in expected.items():
        if name in bounds:
            assert actual[name].shape == value.shape and actual[name].dtype == value.dtype == np.float32
            ratio = abs(actual[name].astype(float) - value) / bounds[name]
            assert (ratio <= 1).all(), (name, ratio.max())
            worst = max(worst, ratio.max(initial=0.))
            np.testing.assert_array_equal(actual[name][value == 0], 0.)
        elif name != 'state':
            np.testing.assert_array_equal(actual[name], value, strict=True, err_msg=name)


def _launch(level, case, folder):
    import nki
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.sph.boundary.sph_open_boundary import kernel
    from tests.support.kernel_contract_checks import simulator_only

    batches = (len(case['reset']) + 127) // 128
    if level == 'nki':
        with simulator_only(), patch.object(nki, 'simulate', wraps=nki.simulate) as simulate:
            result = kernel.run(**case)
        assert simulate.call_count == batches
        return result
    compile_trn2 = compiled_support.namespace()['compile_trn2']
    paths = []

    def compiled(program, *args):
        path = folder / str(len(paths))
        path.mkdir(parents=True)
        neff, outputs = compile_trn2(program.function, *args, artifacts_dir=str(path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        paths.append(neff)
        return outputs

    with patch.object(_conv.Kernel, 'simulate_batch', compiled):
        result = kernel.run(**case)
    assert len(paths) == batches
    return result


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('mode,envs', [('full', 1), ('reuse', 1), ('priority', 7), ('wrap', 7),
                                      ('debt', 7), ('partial', 7), ('tail', 129), ('fraction', 7),
                                      ('idle', 1), ('drain', 7), ('empty', 1), ('continuous', 7)])
def test_transaction(level, mode, envs, tmp_path):
    case = _kernel_case(mode, envs)
    reference = case.copy()
    for frame in range(2 if mode in ('debt', 'continuous') else 1):
        if mode == 'debt' and frame:
            for inputs in (case, reference):
                inputs.update(planes=np.array([[1, 0, 0, .5]], np.float32), rate=np.zeros_like(case['rate']))
        expected = sph_open_boundary(**reference)
        for value in case.values():
            for field in value.values() if isinstance(value, dict) else (value,):
                field.setflags(write=False)
        actual = _launch(level, case, tmp_path / str(frame))
        _compare(reference, actual, expected)
        if mode == 'reuse':
            assert (actual['removed'] & (actual['inlet'] >= 0)).any()
            np.testing.assert_array_equal(actual['inlet'][0], [-1, 0, 1, -1, -1, -1, -1])
        if mode == 'debt':
            assert actual['emitted'].any() == bool(frame)
        if mode == 'partial':
            for key, value in case['state'].items():
                np.testing.assert_array_equal(actual['state'][key][::3], value[::3])
        for key in ('state', 'budget', 'cursor', 'next_id'):
            case[key], reference[key] = actual[key], expected[key]
