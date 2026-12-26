"""Cross-set calorimetry checked by scalar pairs and interval quadrature.

Exercise the complete particle exchange in both NKI execution tiers.
"""

import inspect
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.coupling.deformable.mpm_sph_heat import reference as numpy_ref
from neuron_sim.coupling.deformable.mpm_sph_heat.reference import ParticleHeat, mpm_sph_heat
from neuron_sim.coupling.deformable.mpm_sph_heat.static import BINDING, STAGES
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def _case(dtype, environments=1, mpm=1, sph=1):
    data = dict(mpm_conductivity=np.array([1, 3], dtype), sph_conductivity=np.array([1, 3], dtype),
                knot_temperature=np.array([[0, 2, 4], [0, 2, 4]], dtype),
                specific_heat=np.array([[2, 2, 2], [3, 2, 1]], dtype),
                reference_temperature=np.array([0, 2], dtype), reference_enthalpy=np.array([0, 7], dtype),
                smoothing_length=1, dt=.5, substeps=1)
    for side, count, temp in [('mpm', mpm, 0), ('sph', sph, 8)]:
        shape = (environments, count)
        data[side + '_position'] = np.zeros((*shape, 3), dtype)
        data[side + '_temperature'] = np.full(shape, temp, dtype)
        data[side + '_material'] = np.zeros(shape, np.int32)
        data[side + '_valid'] = np.ones(shape, bool)
        data[side + '_fixed'] = np.zeros(shape, bool)
    data['mpm_mass'] = np.ones((environments, mpm), dtype)
    data['sph_capacity'] = np.full((environments, sph), 4, dtype)
    return data


def test_binding():
    assert BINDING.segment == 'mpm_sph_heat' and STAGES == ()
    assert tuple(inspect.signature(mpm_sph_heat).parameters) == BINDING.reads
    assert ParticleHeat._fields == BINDING.writes


@pytest.mark.parametrize('left,right', [(False, False), (True, False), (False, True), (True, True)])
def test_pair_and_thermostats(dtype, left, right):
    data = _case(dtype)
    data['mpm_fixed'][:] = left
    data['sph_fixed'][:] = right
    result = mpm_sph_heat(**data)
    expected = (True, 4, 4, -4, 0 if left else 4, 0 if left else 2, 8 if right else 7,
                -4 if left else 0, 4 if right else 0)
    for field, value in zip(result, expected, strict=True):
        assert field.dtype == (bool if field is result.neighbor else dtype)
        assert field.item() == value


def test_shared_simultaneous(dtype):
    data = _case(dtype, mpm=2, sph=2)
    data['mpm_temperature'][:] = [0, 4]
    data['sph_temperature'][:] = [8, 2]
    data.update(substeps=2, dt=1)
    result = mpm_sph_heat(**data)
    np.testing.assert_array_equal(result.pair_heat, [[[6, .75], [3, -2.25]]])
    np.testing.assert_array_equal(result.mpm_temperature, [[3.375, 4.375]])
    np.testing.assert_array_equal(result.sph_temperature, [[5.75, 2.375]])


@pytest.mark.parametrize('start,end,heat', [(-1, 5, 12), (5, -1, -12), (1, 3, 4), (3, 1, -4)])
def test_crossing(dtype, start, end, heat):
    data = _case(dtype)
    data['mpm_material'][:] = 1
    data['mpm_mass'][:] = 1.5
    data['mpm_temperature'][:] = start
    data['sph_temperature'][:] = start + 2 * heat
    result = mpm_sph_heat(**data)
    assert result.mpm_temperature.item() == end
    assert result.mpm_heat.item() == 1.5 * heat
    assert result.sph_temperature.item() == start + 2 * heat - 1.5 * heat / 4


@pytest.mark.parametrize('mode', ['equal', 'insulated', 'zero_dt', 'boundary', 'outside'])
def test_no_exchange(dtype, mode):
    data = _case(dtype)
    if mode == 'equal':
        data['mpm_temperature'][:] = 8
    elif mode == 'insulated':
        data['mpm_conductivity'][:] = data['sph_conductivity'][:] = 0
    elif mode == 'zero_dt':
        data['dt'] = 0
    else:
        data['sph_position'][0, 0, 2] = 1 if mode == 'boundary' else 2
    result = mpm_sph_heat(**data)
    assert result.neighbor.item() == (mode not in ('boundary', 'outside'))
    for field in (result.pair_heat, result.mpm_heat, result.sph_heat, result.mpm_fixed_heat, result.sph_fixed_heat):
        assert not field.any()
    np.testing.assert_array_equal(result.mpm_temperature, data['mpm_temperature'])
    np.testing.assert_array_equal(result.sph_temperature, data['sph_temperature'])


@pytest.mark.parametrize('side', ['mpm', 'sph'])
def test_release_and_reuse(dtype, side):
    data = _case(dtype)
    assert mpm_sph_heat(**data).pair_heat.item() == 4
    data[side + '_valid'][:] = False
    data[side + '_material'][:] = -1
    data[side + '_position'][:] = np.nan
    data[side + '_temperature'][:] = -123
    released = mpm_sph_heat(**data)
    assert not released.neighbor.any() and not released.pair_heat.any()
    assert getattr(released, side + '_temperature').item() == -123
    assert released.mpm_specific_enthalpy.item() == 0
    data[side + '_valid'][:] = True
    data[side + '_material'][:] = 1
    data[side + '_position'][:] = 0
    data[side + '_temperature'][:] = 2 if side == 'mpm' else 4
    reused = mpm_sph_heat(**data)
    assert reused.pair_heat.item() == (4.5 if side == 'mpm' else 3)
    assert reused.mpm_specific_enthalpy.item() == (11.5 if side == 'mpm' else 3)


def test_migration(dtype):
    data = _case(dtype, sph=2)
    data['sph_position'][0, :, 1] = [.5, 1.5]
    first = mpm_sph_heat(**data)
    data['mpm_position'][0, 0, 1] = 2
    second = mpm_sph_heat(**data)
    np.testing.assert_array_equal(first.pair_heat, [[[27 / 16, 0]]])
    np.testing.assert_array_equal(second.pair_heat, [[[0, 27 / 16]]])


@pytest.mark.parametrize('mpm,sph', [(0, 2), (3, 0)])
def test_empty_set(dtype, mpm, sph):
    data = _case(dtype, mpm=mpm, sph=sph)
    result = mpm_sph_heat(**data)
    assert result.pair_heat.shape == (1, mpm, sph)
    assert not result.mpm_heat.any() and not result.sph_heat.any()
    np.testing.assert_array_equal(result.mpm_temperature, data['mpm_temperature'])
    np.testing.assert_array_equal(result.sph_temperature, data['sph_temperature'])


@pytest.mark.parametrize('field,value', [('substeps', 0), ('substeps', True), ('substeps', 1.5),
                                         ('dt', -1), ('smoothing_length', 0), ('mpm_material', -1),
                                         ('sph_material', 2), ('mpm_mass', 0), ('sph_capacity', 0)])
def test_invalid_input(dtype, field, value):
    data = _case(dtype)
    if isinstance(data[field], np.ndarray):
        data[field][:] = value
    else:
        data[field] = value
    with pytest.raises(ValueError):
        mpm_sph_heat(**data)


def _integrate(data, row, start, stop):
    knots = data['knot_temperature'][row]
    lower, upper = sorted((start, stop))
    edges = [lower, *(float(node) for node in knots if lower < node < upper), upper]
    area = sum((end - begin) * np.interp((begin + end) / 2, knots, data['specific_heat'][row])
               for begin, end in zip(edges[:-1], edges[1:], strict=True))
    return area if stop >= start else -area


def _temperature(data, row, start, change):
    if not change:
        return start
    spread = abs(change) / float(min(data['specific_heat'][row]))
    lower, upper = start - spread, start + spread
    for _ in range(56):
        middle = (lower + upper) / 2
        if _integrate(data, row, start, middle) < change:
            lower = middle
        else:
            upper = middle
    return (lower + upper) / 2


def _reference(data):
    left = data['mpm_temperature'].astype(float)
    right = data['sph_temperature'].astype(float)
    shape = (*left.shape, right.shape[1])
    pairs = np.zeros(shape)
    neighbor = np.zeros(shape, bool)
    enthalpy = np.zeros_like(left)
    gains = np.zeros_like(left), np.zeros_like(right)
    for env, (radius, duration) in enumerate(zip(data['smoothing_length'], data['dt'], strict=True)):
        for _ in range(data['substeps']):
            for source, target in np.ndindex(shape[1:]):
                mpm, sph = (env, source), (env, target)
                if not (data['mpm_valid'][mpm] and data['sph_valid'][sph]):
                    continue
                offset = data['mpm_position'][mpm].astype(float) - data['sph_position'][sph]
                squared = sum(component**2 for component in offset) / float(radius)**2
                if squared >= 1:
                    continue
                neighbor[env, source, target] = True
                first = float(data['mpm_conductivity'][data['mpm_material'][mpm]])
                second = float(data['sph_conductivity'][data['sph_material'][sph]])
                rate = 2 / (1 / first + 1 / second) * (1 - squared)**3
                heat = rate * (right[sph] - left[mpm]) * float(duration) / data['substeps']
                pairs[env, source, target] += heat
                gains[0][mpm] += heat
                gains[1][sph] -= heat
            for source in np.flatnonzero(data['mpm_valid'][env]):
                mpm = env, source
                row = data['mpm_material'][mpm]
                start = float(data['mpm_temperature'][mpm])
                change = 0 if data['mpm_fixed'][mpm] else gains[0][mpm] / data['mpm_mass'][mpm]
                ref = float(data['reference_temperature'][row])
                enthalpy[mpm] = data['reference_enthalpy'][row] + _integrate(data, row, ref, start) + change
                left[mpm] = _temperature(data, row, start, change)
            for target in np.flatnonzero(data['sph_valid'][env] & ~data['sph_fixed'][env]):
                sph = env, target
                right[sph] = data['sph_temperature'][sph] + gains[1][sph] / data['sph_capacity'][sph]
    return (neighbor, pairs, *gains, enthalpy, left, right,
            -gains[0] * data['mpm_fixed'], -gains[1] * data['sph_fixed'])


def _energy_ratios(data, result, reference, dtype):
    stored = np.zeros_like(reference[2])
    initial = np.zeros_like(stored)
    for index in zip(*np.nonzero(data['mpm_valid']), strict=True):
        row = data['mpm_material'][index]
        start = float(data['mpm_temperature'][index])
        mass = float(data['mpm_mass'][index])
        stored[index] = mass * _integrate(data, row, start, float(result.mpm_temperature[index]))
        initial[index] = mass * (float(data['reference_enthalpy'][row]) + _integrate(
            data, row, float(data['reference_temperature'][row]), start))
    capacity = data['sph_capacity'].astype(float)
    sph_initial = capacity * data['sph_temperature']
    sph_stored = capacity * result.sph_temperature - sph_initial
    for change, before, after, gain, supply in (
        (stored, initial, reference[4] * data['mpm_mass'], reference[2], reference[7]),
        (sph_stored, sph_initial, capacity * reference[6], reference[3], reference[8]),
    ):
        scale = abs(before) + abs(after) + abs(gain) + abs(supply)
        limit = 16 * np.finfo(dtype).eps * data['substeps'] * (1 + scale)
        yield np.max(abs(change - gain - supply) / limit)


def test_seeded_mixed_batch(dtype):
    rng = np.random.default_rng(6305)
    data = _case(dtype, 129, 3, 4)
    data.update(substeps=3, smoothing_length=rng.uniform(.7, 1.4, 129).astype(dtype),
                dt=rng.uniform(.05, .25, 129).astype(dtype))
    for side in ('mpm', 'sph'):
        shape = data[side + '_valid'].shape
        data[side + '_valid'][:] = rng.random(shape) > .15
        data[side + '_fixed'][:] = rng.random(shape) < .25
        data[side + '_material'][:] = rng.integers(2, size=shape)
        data[side + '_position'][:] = rng.uniform(-.6, .6, (*shape, 3))
        data[side + '_temperature'][:] = rng.uniform(-1, 5, shape)
    data['mpm_mass'][:] = rng.uniform(1, 3, (129, 3))
    data['sph_capacity'][:] = rng.uniform(2, 5, (129, 4))
    for field in data.values():
        if isinstance(field, np.ndarray):
            field.flags.writeable = False
    result = mpm_sph_heat(**data)
    reference = _reference(data)
    np.testing.assert_array_equal(result.neighbor, reference[0], strict=True)
    ratios = list(_energy_ratios(data, result, reference, dtype))
    for actual, expected in zip(result[1:], reference[1:], strict=True):
        assert actual.dtype == dtype and actual.shape == expected.shape
        ratios.append(np.max(abs(actual.astype(float) - expected) / (16 * np.finfo(dtype).eps * (1 + abs(expected)))))
    for side in ('mpm', 'sph'):
        held = data[side + '_fixed'] | ~data[side + '_valid'] | (getattr(result, side + '_heat') == 0)
        np.testing.assert_array_equal(getattr(result, side + '_temperature')[held], data[side + '_temperature'][held])
    assert max(ratios) <= 1


def _kernel_case(nenv=1, left=2, right=3, steps=2):
    case = dict(mpm_conductivity=np.array([1, 3], np.float32), sph_conductivity=np.array([2, 1, 0], np.float32),
                knot_temperature=np.array([[0, 2, 4], [-2, 1, 5]], np.float32),
                specific_heat=np.array([[2, 4, 2], [4, 1, 3]], np.float32),
                reference_temperature=np.array([1, -3], np.float32), reference_enthalpy=np.array([8, 5], np.float32),
                smoothing_length=1., dt=.375, substeps=steps)
    for side, count, temp in [('mpm', left, .5), ('sph', right, 12.)]:
        shape = nenv, count
        case[side + '_position'] = np.zeros((*shape, 3), np.float32)
        case[side + '_temperature'] = np.full(shape, temp, np.float32)
        case[side + '_material'] = np.broadcast_to(np.arange(count, dtype=np.int32) % 2, shape).copy()
        case[side + '_valid'] = np.ones(shape, bool)
        case[side + '_fixed'] = np.zeros(shape, bool)
    case['mpm_mass'] = np.ones((nenv, left), np.float32)
    case['sph_capacity'] = np.full((nenv, right), 4., np.float32)
    return case


def _compare(case, actual, expected):
    assert actual._fields == expected._fields == BINDING.writes
    delta = case['mpm_position'][:, :, None] - case['sph_position'][:, None, :]
    radius2 = np.asarray(case['smoothing_length'], np.float32).reshape(-1, 1, 1) ** 2
    live = case['mpm_valid'][:, :, None] & case['sph_valid'][:, None, :]
    near = live & (abs((delta * delta).sum(axis=-1) - radius2) < 16 * np.finfo(np.float32).eps * (1 + radius2))
    assert near.sum() <= .01 * near.size
    pair = abs(expected.pair_heat.astype(float))
    worst = (0., '', ())
    for name, got, want in zip(BINDING.writes, actual, expected, strict=True):
        assert got.shape == want.shape and got.dtype == want.dtype
        if name == 'neighbor':
            np.testing.assert_array_equal(got, want)
            continue
        assert np.isfinite(got).all()
        if not got.size:
            continue
        side = name.split('_')[0]
        if name.endswith('_temperature'):
            unchanged = want == case[name]
            assert got[unchanged].tobytes() == want[unchanged].tobytes()
        if name == 'pair_heat':
            assert got[want == 0].tobytes() == want[want == 0].tobytes()
        elif name.endswith('_heat') or name.endswith('_enthalpy'):
            idle = ~pair.any(axis=2 if side == 'mpm' else 1)
            if name.endswith('_enthalpy'):
                idle = ~case[side + '_valid']
            assert got[idle].tobytes() == want[idle].tobytes()
        reference = want.astype(float)
        bound = 16 * np.finfo(np.float32).eps * (abs(reference) + 1)
        if name.endswith('_heat') and name != 'pair_heat':
            bound = 16 * np.finfo(np.float32).eps * case['substeps'] * (1 + pair.sum(axis=2 if side == 'mpm' else 1))
            if name.endswith('_fixed_heat'):
                np.testing.assert_array_equal(got[~case[side + '_fixed']], 0.)
        ratio = abs(got - reference) / bound
        index = tuple(map(int, np.unravel_index(ratio.argmax(), ratio.shape)))
        worst = max(worst, (float(ratio[index]), name, index))
        assert ratio[index] <= 1, (name, index, got[index], want[index], ratio[index])


@pytest.fixture(params=['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def advance(request, tmp_path, monkeypatch):
    from nki import _config

    from neuron_sim.coupling.deformable.mpm_sph_heat import kernel as device
    from neuron_sim.runtime import conv as _conv
    from tests.support.compiled import compile_trn2

    simulate = _conv.Kernel.simulate_batch
    launches = []
    plans = {}
    original_frame = device.frame

    def frame(*args):
        plan, data = original_frame(*args)
        return plans.setdefault(plan, plan), data

    def launch(kernel, *args):
        assert kernel.reads == BINDING.reads and kernel.writes == BINDING.writes
        assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
        launches.append(kernel)
        if request.param == 'nki':
            outputs = simulate(kernel, *args)
        else:
            folder = tmp_path / str(len(launches))
            folder.mkdir()
            with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
                neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
            stats = resources(folder)
            assert 0 < stats['sbuf_bytes_per_partition'] <= kernel.sbuf_peak
            assert stats['instructions']['DMA'] == kernel.instructions['DMA'] == 29
        assert outputs[0].dtype == np.int32 and np.isin(outputs[0], (0, 1)).all()
        return outputs

    monkeypatch.setattr(device, 'frame', frame)
    monkeypatch.setattr(_conv.Kernel, 'simulate_batch', launch)

    def check(case):
        before = len(launches)
        expected = numpy_ref.mpm_sph_heat(**case)
        with monkeypatch.context() as guard:
            guard.delattr(numpy_ref, 'mpm_sph_heat')
            actual = device.mpm_sph_heat(**case)
        assert len(launches) - before == (len(case['mpm_mass']) + 127) // 128
        assert all(kernel is launches[0] for kernel in launches)
        _compare(case, actual, expected)
        return actual

    return check


@pytest.mark.simulator
@pytest.mark.parametrize('left,right', [(1, 5), (4, 1), (3, 4), (0, 2), (2, 0)])
def test_reductions(advance, left, right):
    case = _kernel_case(7, left, right, 1)
    case['mpm_mass'][:] = .75 + np.arange(left)
    case['sph_capacity'][:] = 2 + np.arange(right)
    case['mpm_temperature'] += np.arange(left)
    case['sph_temperature'] -= np.arange(right)
    case['dt'] = np.linspace(0, .4, 7, dtype=np.float32)
    advance(case)


@pytest.mark.simulator
@pytest.mark.parametrize('start,bath', [(-3., 30.), (8., -15.)])
def test_cross_intervals(advance, start, bath):
    case = _kernel_case(1, 2, 1, 4)
    case['mpm_temperature'].fill(start)
    case['sph_temperature'].fill(bath)
    case['sph_fixed'][:] = True
    case['dt'] = .875
    result = advance(case)
    assert (result.mpm_temperature > 4).all() if bath > start else (result.mpm_temperature < 0).all()


@pytest.mark.simulator
def test_thermostats(advance):
    case = _kernel_case(4)
    case['mpm_fixed'][1::2] = True
    case['sph_fixed'][2:] = True
    case['sph_material'][:, 2] = 2
    result = advance(case)
    assert result.neighbor.all() and not result.pair_heat[:, :, 2].any()
    assert result.mpm_fixed_heat[3].any() and result.sph_fixed_heat[3].any()


@pytest.mark.simulator
def test_empty_neighborhood(advance):
    case = _kernel_case(7)
    case['sph_position'][:, :, 2] = 1.25
    case['mpm_temperature'][0] = -0.
    assert not advance(case).neighbor.any()


@pytest.mark.simulator
def test_strict_radius_and_insulation(advance):
    case = _kernel_case(21, 2, 3, 1)
    case['mpm_conductivity'][1] = 0
    case['sph_material'][:, 1] = 2
    case['sph_position'][0, 0, 0] = 1.
    case['mpm_position'][0, 1, 0] = .25
    result = advance(case)
    assert not result.neighbor[0, 0, 0] and result.neighbor[0, 1, 0]
    assert not result.pair_heat[:, 1].any() and not result.pair_heat[:, :, 1].any()


@pytest.mark.simulator
def test_release_reuse(advance):
    case = _kernel_case(3)
    first = advance(case)
    for side in ('mpm', 'sph'):
        case[side + '_temperature'] = getattr(first, side + '_temperature').copy()
        case[side + '_valid'][:, 0] = False
        case[side + '_material'][:, 0] = -99
        case[side + '_position'][:, 0] = np.nan
        case[side + '_temperature'][:, 0] = -0.
    case['mpm_mass'][:, 0] = 0
    case['sph_capacity'][:, 0] = 0
    second = advance(case)
    for side, temp in [('mpm', 6.), ('sph', -4.)]:
        case[side + '_temperature'] = getattr(second, side + '_temperature').copy()
        case[side + '_valid'][:, 0] = True
        case[side + '_material'][:, 0] = 1
        case[side + '_position'][:, 0] = [2., .25, .125]
        case[side + '_temperature'][:, 0] = temp
    case['mpm_mass'][:, 0] = .875
    case['sph_capacity'][:, 0] = 3.
    case['specific_heat'][1, 1] = 2.
    third = advance(case)
    assert third.neighbor[:, 0, 0].all() and not third.neighbor[:, 0, 1:].any()
    assert (third.pair_heat[:, 0, 0] < 0).all()


@pytest.mark.simulator
def test_mixed_batches(advance):
    case = _kernel_case(129, 3, 5, 3)
    rng = np.random.default_rng(163)
    for side in ('mpm', 'sph'):
        pos = case[side + '_position']
        pos[:] = rng.uniform(-.6, .6, pos.shape)
        shape = pos.shape[:2]
        case[side + '_material'][:] = rng.integers(len(case[side + '_conductivity']), size=shape)
        case[side + '_valid'][:] = rng.random(shape) > .15
        case[side + '_fixed'][:] = rng.random(shape) < .25
        case[side + '_temperature'][:] = rng.uniform(-1, 10, shape)
    case['mpm_mass'][:] = rng.uniform(.5, 4, case['mpm_mass'].shape)
    case['sph_capacity'][:] = rng.uniform(1, 5, case['sph_capacity'].shape)
    case['smoothing_length'] = rng.uniform(.6, 1.2, 129).astype(np.float32)
    case['dt'] = rng.uniform(.05, .4, 129).astype(np.float32)
    advance(case)
