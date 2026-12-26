"""Both simulators must settle the same committed particles as the reference."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.sph.boundary.sph_open_enthalpy.reference import sph_open_enthalpy
from neuron_sim.sph.boundary.sph_open_enthalpy.reference import sph_open_enthalpy as reference
from tests.support import compiled


def _reference_case(dtype, nenv=1, capacity=7, sources=2):
    def material(label):
        divisor = dtype(8 if dtype == np.float64 else 7)
        weight = (label % 13 + 1).astype(dtype) / divisor
        fractions = np.stack((label % 8, 7 - label % 8, label % 3), axis=-1).astype(dtype) / divisor
        return dict(pos=np.zeros(label.shape + (3,), dtype), vel=np.stack((weight, -weight, weight * 2), -1),
                    mass=weight, material_id=(label % 5).astype(np.int32),
                    temperature=(label % 19 - 6).astype(dtype) / divisor,
                    heat_capacity=weight + dtype(2), concentration=fractions, conductivity=weight * 3,
                    fixed=label % 3 == 1, material_params=np.stack((weight, weight + 4), -1))

    env, slot = np.indices((nenv, capacity))
    label = env * 13 + slot
    state = material(label)
    state['pos'][..., 0] = label % 5 - 2
    state['pos'][..., 1] = label % 4 - 2
    state.update(valid=label % 6 != 1, particle_id=slot.copy(), cumulative_exchange=np.full_like(state['vel'], 91),
                 heat_rate=np.full_like(state['mass'], -37))
    for field in state.values():
        if field.dtype.kind == 'f':
            field[~state['valid']] = np.nan
    batch, inlet, record = np.indices((nenv, sources, 3))
    samples = material(100 + batch * 17 + inlet * 7 + record)
    samples['pos'][..., 0] = -record - 1
    index = np.indices((nenv, sources)).sum(axis=0)
    return dict(state=state, samples=samples, planes=np.array([[1, 0, 0, .5], [0, 1, 0, .5]], dtype),
                budget=np.full(index.shape, .375, dtype), cursor=index + 2, rate=(2 + index % 4).astype(dtype),
                dt=np.full(nenv, .5, dtype), next_id=np.arange(nenv) + 1000, reset=np.zeros(nenv, bool),
                history_fields=('heat_rate',))


def _amount(fields, key):
    mass = float(fields['mass'][key])
    heat = float(fields['heat_capacity'][key]) * float(fields['temperature'][key])
    return np.array([mass, heat, *(mass * float(value) for value in fields['concentration'][key])])


def _ledger(case):
    state = deepcopy(case['state'])
    samples = case['samples']
    credit = case['budget'].astype(float) + case['rate'].astype(float) * case['dt'][:, None]
    cursor = case['cursor'].copy()
    next_id = case['next_id'].copy()
    removed = np.zeros_like(state['valid'])
    inlet = np.full_like(state['particle_id'], -1)
    totals = np.zeros((2, len(next_id), 2 + state['concentration'].shape[-1]))
    scale = np.zeros_like(totals)
    for env, row in enumerate(state['valid']):
        if case['reset'][env]:
            credit[env] = cursor[env] = next_id[env] = 0
        for slot, occupied in enumerate(row):
            key = env, slot
            if occupied and not case['reset'][env]:
                point = state['pos'][key].astype(float)
                if not any(point @ plane[:3] > plane[3] for plane in case['planes']):
                    continue
                removed[key] = True
                amount = _amount(state, key)
                totals[1, env] += amount
                scale[1, env] += abs(amount)
            if removed[key] or case['reset'][env]:
                for name, field in state.items():
                    field[key] = -1 if name in ('particle_id', 'material_id') else 0
            source = next((idx for idx, balance in enumerate(credit[env]) if balance >= 1), None)
            if source is None:
                continue
            sample = env, source, cursor[env, source] % samples['mass'].shape[2]
            amount = _amount(samples, sample)
            totals[0, env] += amount
            scale[0, env] += abs(amount)
            for name, field in state.items():
                field[key] = samples[name][sample] if name in samples else 0
            state['valid'][key] = True
            state['particle_id'][key] = next_id[env]
            inlet[key] = source
            next_id[env] += 1
            cursor[env, source] += 1
            credit[env, source] -= 1
    unmet = credit.astype(np.int64)
    expected = dict(removed=removed, inlet=inlet, emitted=cursor - np.where(case['reset'][:, None], 0, case['cursor']),
                    unmet=unmet, overflow=unmet.any(axis=1), cursor=cursor, next_id=next_id)
    return state, expected, credit, totals, scale


def _inventory(state):
    total = np.zeros((len(state['valid']), 2 + state['concentration'].shape[-1]))
    for key in zip(*np.nonzero(state['valid']), strict=True):
        total[key[0]] += _amount(state, key)
    return total


def _check(case):
    before = deepcopy(case)
    target, expected, credit, totals, scale = _ledger(case)
    result = sph_open_enthalpy(**case)
    for name, value in before.items():
        if isinstance(value, dict):
            for field, array in value.items():
                np.testing.assert_array_equal(case[name][field], array, strict=True)
        else:
            np.testing.assert_array_equal(case[name], value)
    for name, value in expected.items():
        np.testing.assert_array_equal(result[name], value, strict=True)
    for name, value in target.items():
        np.testing.assert_array_equal(result['state'][name], value, strict=True, err_msg=name)
    dtype = case['state']['pos'].dtype
    ratios = []

    def compare(actual, reference, magnitude):
        assert actual.shape == reference.shape and actual.dtype == dtype
        if dtype == np.float64:
            np.testing.assert_array_equal(actual, reference)
        else:
            bound = 16 * np.finfo(np.float32).eps * (magnitude + 1)
            ratio = abs(actual.astype(float) - reference) / bound
            assert np.all(ratio <= 1)
            ratios.append(ratio.max(initial=0))

    compare(result['budget'], credit, abs(credit))
    for direction, suffix in enumerate(('in', 'out')):
        for name, channel in [('mass', 0), ('enthalpy', 1), ('species', slice(2, None))]:
            compare(result[f'{name}_{suffix}'], totals[direction, :, channel], scale[direction, :, channel])
    old = _inventory(case['state'])
    new = _inventory(result['state'])
    active = ~case['reset']
    net = np.column_stack([result[f'{name}_in'] - result[f'{name}_out']
                           for name in ('mass', 'enthalpy', 'species')])
    compare(net[active], (new - old)[active], (abs(old) + abs(new) + scale.sum(axis=0))[active])
    if ratios:
        factor = 16 * np.finfo(np.float32).eps
        positions = case['state']['pos'][case['state']['valid'] & active[:, None]].astype(float)
        planes = case['planes'].astype(float)
        gap = positions @ planes[:, :3].T - planes[:, 3]
        near = np.count_nonzero(abs(gap) < factor * (1 + abs(planes[:, 3])))
        requests = (credit + expected['emitted'])[active]
        threshold = np.maximum(1, np.rint(requests))
        near += np.count_nonzero(abs(requests - threshold) < factor * (1 + threshold))
        points = gap.size + requests.size
        assert 100 * near <= points
    return result


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_reuse_and_history(dtype):
    case = _reference_case(dtype)
    case['rate'][:] = [4, 6]
    result = _check(case)
    np.testing.assert_array_equal(result['inlet'], [[-1, 0, -1, 0, 1, -1, -1]])
    assert result['removed'][0, 3] and result['unmet'][0, 1] == 2


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_same_slot_opposite_transfers(dtype):
    case = _reference_case(dtype, capacity=1, sources=1)
    case['state']['pos'][:] = [2, 2, 0]
    case['state']['mass'][:] = 4
    case['state']['heat_capacity'][:] = 3
    case['state']['temperature'][:] = -2
    case['state']['concentration'][:] = [0, .25, 1]
    case['samples']['mass'][:] = 2
    case['samples']['heat_capacity'][:] = 5
    case['samples']['temperature'][:] = 7
    case['samples']['concentration'][:] = [.5, 1, 0]
    result = _check(case)
    np.testing.assert_array_equal(result['enthalpy_out'], [-6])
    np.testing.assert_array_equal(result['enthalpy_in'], [35])
    np.testing.assert_array_equal(result['species_out'], [[0, 1, 4]])
    np.testing.assert_array_equal(result['species_in'], [[1, 2, 0]])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_fewer_requests_than_departures(dtype):
    case = _reference_case(dtype)
    case['rate'][:] = [0, 2]
    result = _check(case)
    assert result['removed'].sum() == 2 and result['emitted'].sum() == 1


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_full_backlog_then_release(dtype):
    case = _reference_case(dtype, capacity=1)
    for step in range(6):
        if step:
            case['rate'].fill(0)
            case['state']['pos'][0, 0, 0] = 2
        result = _check(case)
        assert result['emitted'].sum() == (step in (1, 2))
        case.update({name: result[name] for name in ('state', 'cursor', 'budget', 'next_id')})


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_cycle_multiple_inlets(dtype):
    case = _reference_case(dtype, capacity=12, sources=3)
    case['state']['valid'].fill(False)
    case['rate'][:] = [10, 0, 14]
    result = _check(case)
    assert result['state']['valid'].all() and not result['overflow'].any()


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_mixed_batch(dtype):
    case = _reference_case(dtype, 129, 23, 4)
    case['reset'][::13] = True
    case['rate'] *= 2
    _check(case)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize(('nenv', 'capacity', 'sources'), [(0, 7, 2), (1, 0, 2), (1, 7, 0), (1, 0, 0)])
def test_empty_dimensions(dtype, nenv, capacity, sources):
    _check(_reference_case(dtype, nenv, capacity, sources))


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_fractional_credit_no_planes(dtype):
    case = _reference_case(dtype)
    case['planes'] = np.empty((0, 4), dtype)
    case['dt'][:] = dtype(.1)
    result = _check(case)
    assert not result['emitted'].any() and not result['removed'].any()


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize(('source', 'field', 'value'), [('state', 'temperature', np.nan),
                                                       ('samples', 'heat_capacity', 0),
                                                       ('samples', 'concentration', 1.1),
                                                       ('state', 'material_id', -1)])
def test_invalid_material(dtype, source, field, value):
    case = _reference_case(dtype)
    case[source][field].flat[0] = value
    with pytest.raises(ValueError):
        sph_open_enthalpy(**case)


CASES = ('reuse', 'blocked', 'depart', 'cycle', 'fraction', 'frames', 'tail', 'zero')
EPS = 16 * np.finfo(np.float32).eps


def _kernel_case(name):
    nenv = {'reuse': 1, 'tail': 129}.get(name, 7)
    slots = {'reuse': 1, 'cycle': 10, 'frames': 3, 'zero': 0}.get(name, 5)
    sources = 1 if name == 'reuse' else 2
    cycle = 5 if name == 'cycle' else 3
    channels = 2 if name == 'frames' else 3
    random = np.random.default_rng(147)

    def material(shape, tag):
        label = np.arange(np.prod(shape)).reshape(shape) + tag
        weight = (1 + label % 17).astype(np.float32) / 7
        return dict(pos=np.zeros((*shape, 3), np.float32), vel=random.normal(size=(*shape, 3)).astype(np.float32),
                    mass=weight, material_id=(label + 2**25).astype(np.int32), heat_capacity=weight + 2,
                    temperature=(label % 23 - 9).astype(np.float32) / 3,
                    concentration=random.random((*shape, channels), dtype=np.float32),
                    fixed=label % 2 == 0, params=np.stack((weight, -weight), axis=-1))

    env, slot = np.indices((nenv, slots))
    state = material(slot.shape, 0)
    state.update(particle_id=2**55 + slot, valid=np.ones_like(slot, bool),
                 cumulative_exchange=np.full_like(state['vel'], 13), history=np.full_like(state['mass'], -71))
    samples = material((nenv, sources, cycle), 1001)
    samples['pos'][..., 0] = -1 - np.arange(cycle)
    index = np.indices((nenv, sources)).sum(axis=0)
    case = dict(state=state, samples=samples, planes=np.array([[1, 1, 0, .5], [0, 1, -1, .75]], np.float32),
                budget=np.full(index.shape, .375, np.float32), cursor=2**56 + 65535 + index,
                rate=np.full(index.shape, 4, np.float32), dt=np.full(nenv, .5, np.float32),
                next_id=2**57 + 65535 + np.arange(nenv), reset=np.zeros(nenv, bool), history_fields=('history',))
    if name == 'reuse':
        state['pos'][:] = [1, 2, 0]
        state['temperature'][:] = -2
        state['heat_capacity'][:] = 3
        samples['temperature'][:] = 7
        samples['heat_capacity'][:] = 5
    elif name == 'blocked':
        case['rate'][:] = [11, 17]
        state['valid'][1:, 1] = False
    elif name == 'depart':
        state['pos'][..., 1] = 2
        case['rate'][:] = [0, 2]
    elif name == 'cycle':
        state['valid'][:] = False
        case['rate'][:] = [13, 12]
    elif name == 'fraction':
        case['planes'] = np.empty((0, 4), np.float32)
        state['valid'][:, 0] = False
        case['rate'][:] = [.75, 1]
    elif name == 'tail':
        state['valid'][:] = (env + slot) % 4 != 0
        state['pos'][..., 0] = (env + slot) % 5 - 2
        state['pos'][..., 2] = slot - 2
        case['reset'][::11] = True
        case['rate'][:] = 1 + index % 7
        samples['temperature'][case['reset']] = np.nan
    for field in state.values():
        if field.dtype.kind == 'f':
            field[~state['valid']] = np.nan
    return case


def _compare(actual, expected, case):
    from neuron_sim.sph.boundary.sph_open_enthalpy import kernel as device

    active = case['state']['valid'] & ~case['reset'][:, None]
    points = case['state']['pos'][active]
    near = 0
    for plane in case['planes']:
        distance = (points * plane[:3]).sum(axis=1) - plane[3]
        near += int(np.count_nonzero(abs(distance) < EPS * (abs(plane[3]) + 1)))
    assert near == 0
    assert actual.keys() == expected.keys() == set(device.BINDING.writes)
    assert actual['state'].keys() == expected['state'].keys()
    for key, field in expected['state'].items():
        np.testing.assert_array_equal(actual['state'][key], field, strict=True, err_msg=key)
        if field.dtype == np.float32:
            finite = np.isfinite(field)
            np.testing.assert_array_equal(actual['state'][key][finite].view(np.uint32), field[finite].view(np.uint32))
    worst = (0., '', 0)
    for key, target in expected.items():
        if key == 'state':
            continue
        value = actual[key]
        if target.dtype != np.float32 or key == 'budget':
            np.testing.assert_array_equal(value, target, strict=True, err_msg=key)
            continue
        assert value.dtype == target.dtype and value.shape == target.shape
        incoming = key.endswith('_in')
        fields = expected['state'] if incoming else case['state']
        events = expected['inlet'] >= 0 if incoming else expected['removed']
        mass = fields['mass']
        quantity = key.split('_')[0]
        if quantity == 'mass':
            terms = mass
        elif quantity == 'enthalpy':
            terms = fields['heat_capacity'] * fields['temperature']
        else:
            terms = mass[..., None] * fields['vel' if quantity == 'momentum' else 'concentration']
            events = events[..., None]
        magnitude = np.where(events, abs(terms), 0.).sum(axis=1, dtype=np.float64)
        ratio = abs(value.astype(np.float64) - target) / (EPS * (magnitude + 1))
        assert (ratio <= 1).all(), (key, ratio.max())
        np.testing.assert_array_equal(value[magnitude == 0], 0.)
        worst = max(worst, (float(ratio.max()), key, int(np.unravel_index(ratio.argmax(), ratio.shape)[0])))


def _exercise(name, launch):
    case = _kernel_case(name)
    for frame in range(3 if name == 'frames' else 1):
        if frame:
            case['state']['pos'][:, :frame, 0] = 2
            case['rate'].fill(0)
        expected = reference(**case)
        actual = launch(case)
        _compare(actual, expected, case)
        if name == 'blocked':
            assert actual['overflow'].all() and not actual['emitted'][0].any()
            assert actual['mass_in'][0] == actual['enthalpy_in'][0] == 0
            assert not actual['species_in'][0].any() and (actual['emitted'][1:, 0] == 1).all()
        elif name == 'reuse':
            assert actual['removed'][0, 0] and actual['inlet'][0, 0] == 0
            assert actual['enthalpy_out'][0] == -6 and actual['enthalpy_in'][0] == 35
            assert actual['unmet'][0, 0] == 1
        elif name == 'frames':
            np.testing.assert_array_equal(actual['emitted'].sum(axis=1), frame)
        case.update({key: actual[key] for key in ('state', 'budget', 'cursor', 'next_id')})


@pytest.mark.simulator
@pytest.mark.parametrize('name', CASES)
def test_nki(name, monkeypatch):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.sph.boundary.sph_open_enthalpy import kernel as device

    launches = []
    simulate = _conv.Kernel.simulate_batch

    def observe(kernel, *args):
        launches.append(kernel.segment)
        return simulate(kernel, *args)

    monkeypatch.setattr(_conv.Kernel, 'simulate_batch', observe)
    _exercise(name, lambda case: device.sph_open_enthalpy(**case))
    assert launches == [device.BINDING.segment] * {'tail': 2, 'frames': 3}.get(name, 1)


@pytest.mark.compiled
@pytest.mark.parametrize('name', CASES)
def test_trn2(name, tmp_path, monkeypatch):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.sph.boundary.sph_open_enthalpy import kernel as device

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
    compiler = compiled.fresh()
    count = 0

    def launch(case):
        nonlocal count
        model, data = device.prepare(**case)
        kernel = device.build(model)
        assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
        batches = []
        for args in kernel.batches(data):
            folder = tmp_path / str(count)
            folder.mkdir()
            count += 1
            neff, output = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                                simulate_compiled=True)
            stats = compiler.instruction_counts(folder)
            assert Path(neff).stat().st_size > 0 and stats['COPY_PREDICATED'] > 0
            assert output.shape == (128, 1, model.outputs, 1) and output.dtype == np.float32
            batches.append(output)
        return device.unpack(model, case['state'], batches)

    _exercise(name, launch)
    assert count == {'tail': 2, 'frames': 3}.get(name, 1)
