"""Independent piecewise time and energy balances for moving thermal sources.

Exercise the same moving-source frames before and after trn2 lowering.
"""

from inspect import signature
from math import sqrt
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.mpm.core.mpm_source_boundary_path.static import BINDING
from neuron_sim.mpm.core.mpm_source_boundary_path.reference import run
from neuron_sim.mpm.core.mpm_source_boundary_path import reference as numpy_ref

LIMIT = 16 * np.finfo(np.float32).eps


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _reference_case(dtype, count=1):
    def rows(values, kind=dtype):
        return np.repeat(np.array([values], kind), count, axis=0)

    return dict(position=rows([[0, 0, 0], [1, 0, 0], [2, 0, 0]]), mass=rows([1, 1, 1]),
                volume=rows([1, 1, 1]), material=rows([0, 0, 0], np.int32), valid=rows([1, 1, 1], bool),
                enthalpy=rows([0, 0, 0]), node_index=rows([[0], [1], [2]], np.int32), weight=rows([[1], [1], [1]]),
                neighbor_valid=rows([[1], [1], [1]], bool), grid_shape=(3, 1, 1), conductance=0,
                knot_temperature=np.array([[0, 2]], dtype), specific_heat=np.array([[1, 3]], dtype),
                reference_temperature=np.zeros(1, dtype), reference_enthalpy=np.zeros(1, dtype),
                substep_dt=rows([.25, .5, .25]), start=rows([[0, 0, 0], [2, 0, 0]]),
                end=rows([[2, 0, 0], [0, 0, 0]]), radius=rows([.5, .5]), power=rows([8, 0]),
                material_mask=rows([[1], [1]], bool), fixed=rows([0, 1, 0], bool), fixed_temperature=rows([0, 0, 0]))


def test_path_through_fixed_node(dtype):
    result = run(**_reference_case(dtype))
    assert tuple(signature(run).parameters) == BINDING.reads
    assert result._fields == BINDING.writes
    assert all(value.dtype == dtype for value in result)
    np.testing.assert_array_equal(result.source_particle_heat[0, :, 0], np.diag([2, 4, 2]))
    np.testing.assert_array_equal(result.step_fixed_heat[0, :, 1], [0, -4, 0])
    np.testing.assert_array_equal(result.step_enthalpy[0], [[2, 0, 0], [2, 0, 0], [2, 0, 2]])
    np.testing.assert_array_equal([result.input_heat, result.fixed_heat, result.enthalpy_change], [[8], [-4], [4]])


def test_half_windows(dtype):
    data = _reference_case(dtype)
    data.update(on_time=[.125, .5], off_time=[.5, .875])
    data['power'][0, 1] = 16
    result = run(**data)
    np.testing.assert_array_equal(result.supplied_heat[0], [[1, 0], [2, 4], [0, 2]])
    np.testing.assert_array_equal(result.particle_enthalpy, [[3, 0, 0]])
    np.testing.assert_array_equal(result.fixed_heat, [-6])


def test_single_interval_multiple_cells(dtype):
    data = _reference_case(dtype)
    data.update(substep_dt=[1], origin=[-2, 0, 0], spacing=[2, 1, 1])
    data['position'][0, :, 0] = [-2, 0, 2]
    data['start'][0, 0, 0] = -2
    data['radius'][:] = .375
    result = run(**data)
    np.testing.assert_array_equal(result.source_particle_heat[0, 0, 0], [1, 2, 1])
    np.testing.assert_array_equal(result.unabsorbed_heat[0, 0], [4, 0])
    np.testing.assert_array_equal(result.input_heat, [4])


def test_conduction_and_thermostat(dtype):
    data = _reference_case(dtype)
    data.update(enabled=False, conductance=.25, substep_dt=[1])
    data['fixed_temperature'][0, 1] = 2
    data['enthalpy'][0, 2] = 10
    result = run(**data)
    np.testing.assert_array_equal(result.grid_temperature[0, 0], [0, 2, 4])
    np.testing.assert_array_equal(result.conduction_heat[0, 0], [.5, 0, -.5])
    np.testing.assert_array_equal(result.particle_enthalpy, [[.5, 4, 9.5]])
    np.testing.assert_array_equal(result.fixed_heat, [4])
    data['enthalpy'][0, 2] = 0
    result = run(**data)
    np.testing.assert_array_equal(result.fixed_heat, [5])
    np.testing.assert_array_equal(result.enthalpy_change, [5])


def test_empty_source_axis(dtype):
    data = _reference_case(dtype)
    for field in ('start', 'end', 'radius', 'power', 'material_mask'):
        data[field] = data[field][:, :0]
    data['fixed_temperature'][0, 1] = .7
    data['enthalpy'][0, 1] = 1e8
    result = run(**data)
    assert result.source_particle_heat.shape == (1, 3, 0, 3)
    np.testing.assert_array_equal(result.input_heat, 0)
    np.testing.assert_array_equal(result.step_temperature[0, :, 1], dtype(.7))
    np.testing.assert_array_equal(result.step_fixed_heat[0, 1:], 0)


def test_diagonal_path(dtype):
    data = _reference_case(dtype)
    data.update(grid_shape=(3, 3, 3), substep_dt=[1], fixed=None, fixed_temperature=None)
    data['position'][0] = [[0, 0, 0], [1, 1, 1], [2, 2, 2]]
    data['node_index'][0, :, 0] = [0, 13, 26]
    data['end'][0, 0] = 2
    result = run(**data)
    np.testing.assert_array_equal(result.particle_enthalpy, [[1, 2, 1]])
    np.testing.assert_array_equal(result.unabsorbed_heat[0, 0], [4, 0])
    np.testing.assert_array_equal(result.fixed_heat, 0)


def test_zero_round_and_empty_nodes(dtype):
    data = _reference_case(dtype)
    data.update(substep_dt=[0, 1], conductance=1)
    data['valid'][0, 2] = False
    data['enthalpy'][0, 2] = -11
    data['fixed'][0, 2] = True
    data['fixed_temperature'][0] = [0, 2, np.nan]
    data['neighbor_valid'][0, 0] = False
    data['node_index'][0, 0] = -1
    result = run(**data)
    np.testing.assert_array_equal(result.step_enthalpy[0], [[0, 4, -11], [2, 4, -11]])
    np.testing.assert_array_equal(result.step_fixed_heat[0, :, 1], [4, -4])
    np.testing.assert_array_equal(result.unabsorbed_heat[0, :, 0], [0, 2])
    np.testing.assert_array_equal(result.conduction_heat, 0)


def test_reference_material_and_volume(dtype):
    data = _reference_case(dtype)
    data.update(substep_dt=[1], enabled=[True, False])
    for name in ('knot_temperature', 'specific_heat', 'reference_temperature', 'reference_enthalpy'):
        data[name] = data[name].repeat(2, axis=0)
    data['material_mask'] = np.array([[[True, False], [False, True]]])
    data['material'][0, 1] = 1
    data['position'][:] = 0
    data['volume'][0, 2] = 3
    data['end'][:] = 0
    data['power'][0, 1] = np.nan
    result = run(**data)
    np.testing.assert_array_equal(result.particle_enthalpy, [[2, 0, 6]])
    np.testing.assert_array_equal(result.supplied_heat[0, 0], [8, 0])


def test_shared_capacity_and_duplicate_slots(dtype):
    data = _reference_case(dtype)
    data.update(substep_dt=[1], enabled=False, conductance=1)
    data['fixed'][:] = False
    data['enthalpy'][0] = [0, 4, 1.5]
    data['node_index'] = np.array([[[0, 0], [0, 0], [1, 1]]])
    data['weight'] = np.ones((1, 3, 2), dtype)
    data['neighbor_valid'] = np.ones((1, 3, 2), bool)
    result = run(**data)
    np.testing.assert_array_equal(result.grid_temperature[0, 0], [1.5, 1, 0])
    np.testing.assert_array_equal(result.particle_enthalpy, [[-.125, 3.625, 2]])
    np.testing.assert_array_equal(result.enthalpy_change, [0])


def test_partial_constraint_and_reference(dtype):
    data = _reference_case(dtype)
    data.update(substep_dt=[1], enabled=False)
    data['mass'][0, 0] = 2
    data['reference_temperature'][:] = 2
    data['reference_enthalpy'][:] = 5
    data['enthalpy'][0] = [2, 1, 1]
    data['fixed_temperature'][0, 1] = 2
    data['node_index'] = np.array([[[0, 1], [1, 1], [2, 2]]])
    data['weight'] = np.array([[[3, 1], [1, 1], [1, 1]]], dtype)
    data['neighbor_valid'] = np.ones((1, 3, 2), bool)
    result = run(**data)
    np.testing.assert_array_equal(result.particle_enthalpy, [[4, 5, 1]])
    np.testing.assert_array_equal(result.fixed_heat, [6])
    np.testing.assert_array_equal(result.particle_temperature[0, 1:], [2, 0])


def test_two_frames_cross_knots(dtype):
    data = _reference_case(dtype)
    data['end'][:] = data['start']
    data['power'][0, 0] = 7
    first = run(**data)
    np.testing.assert_array_equal(first.particle_temperature, [[3, 0, 0]])
    np.testing.assert_array_equal(data['enthalpy'], 0)
    data['enthalpy'] = first.particle_enthalpy
    data['power'][0, 0] = -8
    second = run(**data)
    np.testing.assert_array_equal(second.step_enthalpy[0, :, 0], [5, 1, -1])
    np.testing.assert_array_equal(second.particle_temperature, [[-1, 0, 0]])
    np.testing.assert_array_equal(second.enthalpy_change, [-8])
    np.testing.assert_array_equal(first.particle_enthalpy, [[7, 0, 0]])


def _temperature(energy):
    if energy < 0:
        return energy
    return sqrt(1 + 2 * energy) - 1 if energy < 4 else 2 + (energy - 4) / 3


def _reference(data, env):
    state = data['enthalpy'][env].tolist()
    initial = sum(state)
    absorbed = compensation = elapsed = 0.
    records = []
    for duration in data['substep_dt'][env].tolist():
        supplied, missed, deposits = [], [], []
        for source in range(2):
            begin = max(elapsed, float(data['on_time'][env, source]))
            end = min(elapsed + duration, float(data['off_time'][env, source]))
            rate = float(data['power'][env, source])
            radius = float(data['radius'][env, source])
            supplied.append(rate * max(end - begin, 0))
            loss = 0.
            heat = [0., 0., 0.]
            for cell in range(4):
                left = max(begin, cell / 4)
                right = min(end, (cell + 1) / 4)
                if right <= left:
                    continue
                for sample in range(4):
                    time = left + (sample + .5) * (right - left) / 4
                    center = 3 - 4 * time if source else 4 * time - 1
                    weights = [max(0., radius**2 - (node - center)**2) for node in range(3)]
                    amount = rate * (right - left) / 4
                    if not sum(weights):
                        loss += amount
                    else:
                        for node in range(3):
                            heat[node] += amount * weights[node] / sum(weights)
            missed.append(loss)
            deposits.append(heat)
            absorbed += sum(heat)
            for node in range(3):
                state[node] += heat[node]
        elapsed += duration
        target = float(data['fixed_temperature'][env, 1])
        grid = [_temperature(state[0]), target, _temperature(state[2])]
        flow = [duration * (target - value) / 4 for value in grid]
        flow[1] = -sum(flow)
        goal = target + target**2 / 2
        reaction = goal - state[1] - flow[1]
        compensation += reaction
        state = [state[0] + flow[0], goal, state[2] + flow[2]]
        records.append((supplied, missed, deposits, grid, flow, [0., reaction, 0.], state.copy(),
                        list(map(_temperature, state))))
    return (state, list(map(_temperature, state)), absorbed, compensation, sum(state) - initial,
            *zip(*records, strict=True))


@pytest.mark.parametrize('count', [1, 7, 129])
def test_independent_balance(dtype, count):
    data = _reference_case(dtype, count)
    rng = np.random.default_rng(82)
    data['start'][:, :, 0] = [-1, 3]
    data['end'][:, :, 0] = [3, -1]
    data['substep_dt'][::2] = [.125, .625, .25]
    data['enthalpy'][:] = rng.uniform(.2, 3, (count, 3))
    data['fixed_temperature'][:, 1] = rng.uniform(.2, 1.8, count)
    data['power'][:] = rng.uniform(2, 9, (count, 2))
    data['radius'][:] = rng.uniform(.4, 1.3, (count, 2))
    data.update(conductance=.25, on_time=rng.uniform(0, .25, (count, 2)).astype(dtype),
                off_time=rng.uniform(.75, 1, (count, 2)).astype(dtype))
    result = run(**data)
    expected = list(zip(*(_reference(data, env) for env in range(count)), strict=True))
    largest = 0.
    for name, actual, values in zip(result._fields, result, expected, strict=True):
        reference = np.asarray(values, np.float64)
        assert actual.dtype == dtype and actual.shape == reference.shape
        scale = np.abs(reference) + 1
        if actual is result.enthalpy_change:
            scale = 3 * (np.abs(expected[0]).sum(axis=1) + np.abs(data['enthalpy'].astype(float)).sum(axis=1) + 1)
        ratio = np.abs(actual - reference) / (16 * np.finfo(dtype).eps * scale)
        largest = max(largest, ratio.max())
        assert np.all(ratio <= 1), (name, ratio.max())
    residual = result.enthalpy_change.astype(float) - result.input_heat - result.fixed_heat
    scale = 1 + np.abs(data['enthalpy'].astype(float)).sum(axis=1) + np.abs(expected[0]).sum(axis=1)
    scale += np.abs(expected[2]) + np.abs(expected[3])
    ratio = np.abs(residual) / (16 * np.finfo(dtype).eps * 3 * scale)
    assert np.all(ratio <= 1)
    largest = max(largest, ratio.max())
    np.testing.assert_array_equal(result.grid_temperature[:, :, 1], data['fixed_temperature'][:, 1:2].repeat(3, 1))


@pytest.mark.parametrize('field,value', [('substep_dt', [0]), ('substep_dt', [-1, 2]), ('spacing', 0),
                                         ('conductance', -1), ('off_time', -1)])
def test_invalid_configuration(dtype, field, value):
    data = _reference_case(dtype)
    data[field] = value
    with pytest.raises(ValueError):
        run(**data)


def _kernel_case(count=1):
    def rows(values, dtype=np.float32):
        return np.repeat(np.array([values], dtype), count, axis=0)

    return dict(position=rows([[0, 0, 0], [1, 0, 0], [2, 0, 0]]), mass=rows([1, 1, 1]),
                volume=rows([1, 1, 1]), material=rows([0, 0, 0], np.int32), valid=rows([1, 1, 1], bool),
                enthalpy=rows([0, 0, 0]), node_index=rows([[0], [1], [2]], np.int32),
                weight=rows([[1], [1], [1]]), neighbor_valid=rows([[1], [1], [1]], bool),
                knot_temperature=np.array([[0, 2, 5]], np.float32), specific_heat=np.array([[1, 3, 3]], np.float32),
                reference_temperature=np.zeros(1, np.float32), reference_enthalpy=np.zeros(1, np.float32),
                grid_shape=(3, 1, 1), conductance=0, substep_dt=rows([.25, .5, .25]),
                start=rows([[0, 0, 0], [2, 0, 0]]), end=rows([[2, 0, 0], [0, 0, 0]]),
                radius=rows([.5, .5]), power=rows([8, 0]), material_mask=rows([[1], [1]], bool),
                fixed=rows([0, 1, 0], bool), fixed_temperature=rows([0, 0, 0]))


def _compare(case, got, expected):
    from neuron_sim.mpm.core.mpm_source_boundary_path import kernel as device

    assert got._fields == expected._fields == device.BINDING.writes
    steps = expected.step_enthalpy.shape[1]
    scales = {'enthalpy_change': abs(case['enthalpy'].astype(float)).sum(1)
              + abs(expected.particle_enthalpy.astype(float)).sum(1),
              'fixed_heat': abs(expected.step_fixed_heat.astype(float)).sum((1, 2)),
              'input_heat': abs(expected.source_particle_heat.astype(float)).sum((1, 2, 3))}
    peak = 0.
    for name, actual, reference in zip(got._fields, got, expected, strict=True):
        assert actual.dtype == reference.dtype == np.float32 and actual.shape == reference.shape
        assert np.isfinite(actual).all()
        value = reference.astype(float)
        bound = LIMIT * (1 + scales.get(name, abs(value))) * (steps if name in scales else 1)
        ratio = abs(actual - value) / bound
        if ratio.size:
            index = np.unravel_index(ratio.argmax(), ratio.shape)
            assert ratio[index] <= 1, (name, index, actual[index], reference[index], ratio[index])
            if ratio[index] > peak:
                peak = ratio[index]
    np.testing.assert_array_equal(got.particle_enthalpy[~case['valid']], case['enthalpy'][~case['valid']])
    if case['fixed'] is not None:
        mask = np.broadcast_to(case['fixed'][:, None], got.grid_temperature.shape)
        np.testing.assert_array_equal(got.grid_temperature[mask], expected.grid_temperature[mask])
    residual = got.enthalpy_change.astype(float) - got.input_heat - got.fixed_heat
    balance = abs(residual) / (LIMIT * steps * (1 + sum(scales.values())))
    assert np.all(balance <= 1), balance.max()
    peak = max(peak, balance.max())


@pytest.fixture(params=['nki', 'trn2'])
def advance(request, monkeypatch, tmp_path):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.mpm.core.mpm_source_boundary_path import kernel as device

    simulate = _conv.Kernel.simulate_batch
    launches = 0
    if request.param == 'trn2':
        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        from tests.support import compiled

    def launch(kernel, *args):
        nonlocal launches
        launches += 1
        assert kernel.reads == numpy_ref.BINDING.reads and kernel.writes == numpy_ref.BINDING.writes
        assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
        if request.param == 'nki':
            return simulate(kernel, *args)
        folder = tmp_path / str(launches)
        folder.mkdir()
        neff, outputs = compiled.compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        return outputs

    monkeypatch.setattr(_conv.Kernel, 'simulate_batch', launch)

    def checked(case):
        before = launches
        expected = numpy_ref.run(**case)
        with monkeypatch.context() as guard:
            guard.delattr(numpy_ref, 'run')
            result = device.run(**case)
        assert launches - before == (len(case['mass']) + 127) // 128
        _compare(case, result, expected)
        return result

    return checked


@pytest.mark.simulator
@pytest.mark.compiled
def test_cross_fixed(advance):
    result = advance(_kernel_case())
    np.testing.assert_array_equal(result.source_particle_heat[0, :, 0], np.diag([2, 4, 2]))
    np.testing.assert_array_equal(result.step_fixed_heat[0, :, 1], [0, -4, 0])
    np.testing.assert_array_equal(result.step_enthalpy[0], [[2, 0, 0], [2, 0, 0], [2, 0, 2]])


@pytest.mark.simulator
@pytest.mark.compiled
def test_windows_overlap(advance):
    case = _kernel_case()
    case.update(on_time=[.125, .5], off_time=[.5, .875])
    case['power'][0, 1] = 16
    result = advance(case)
    np.testing.assert_array_equal(result.supplied_heat[0], [[1, 0], [2, 4], [0, 2]])
    np.testing.assert_array_equal(result.fixed_heat, [-6])


@pytest.mark.simulator
@pytest.mark.compiled
def test_diagonal(advance):
    case = _kernel_case()
    case.update(grid_shape=(3, 3, 3), substep_dt=[1], fixed=None, fixed_temperature=None)
    case['position'][0] = [[0, 0, 0], [1, 1, 1], [2, 2, 2]]
    case['node_index'][0, :, 0] = [0, 13, 26]
    case['end'][0, 0] = 2
    result = advance(case)
    np.testing.assert_array_equal(result.unabsorbed_heat, [[[4, 0]]])
    np.testing.assert_array_equal(result.particle_enthalpy, [[1, 2, 1]])


@pytest.mark.simulator
@pytest.mark.compiled
def test_anisotropic_faces(advance):
    case = _kernel_case()
    case.update(grid_shape=(1, 2, 2), substep_dt=[.5, .5], conductance=[0, .25, .5],
                origin=[0, -1, 2], spacing=[1, 2, .5], fixed=None, fixed_temperature=None)
    case['position'][0] = [[0, -1, 2], [0, -1, 2.5], [0, 1, 2.5]]
    case['node_index'][0, :, 0] = [0, 1, 3]
    case['enthalpy'][0] = [0, 4, 7]
    case['start'][0] = [[0, -2, 2], [0, 2, 2.5]]
    case['end'][0] = case['start'][0, ::-1].copy()
    case['radius'][0] = [1.25, 1.5]
    case['power'][0] = [3, -1]
    result = advance(case)
    assert np.all(result.conduction_heat[0, :, [0, 3]] != 0)
    np.testing.assert_array_equal(result.conduction_heat[0, :, 2], 0)


@pytest.mark.simulator
@pytest.mark.compiled
def test_zero_interval_and_empty_node(advance):
    case = _kernel_case()
    case.update(substep_dt=[0, 1], conductance=1)
    case['valid'][0, 2] = False
    case['enthalpy'][0, 2] = -11
    case['fixed'][0, 2] = True
    case['fixed_temperature'][0] = [0, 2, np.nan]
    case['neighbor_valid'][0, 0] = False
    case['node_index'][0, 0] = -1
    result = advance(case)
    np.testing.assert_array_equal(result.step_enthalpy[0], [[0, 4, -11], [2, 4, -11]])


@pytest.mark.simulator
@pytest.mark.compiled
def test_partial_clamp_and_duplicate_slots(advance):
    case = _kernel_case()
    case.update(substep_dt=[1], enabled=False, conductance=.5)
    case['mass'][0, 0] = 2
    case['reference_temperature'][:] = 2
    case['reference_enthalpy'][:] = 5
    case['enthalpy'][0] = [2, 1, 1]
    case['fixed_temperature'][0, 1] = 2
    case['node_index'] = np.array([[[0, 1], [1, 1], [2, 2]]])
    case['weight'] = np.array([[[3, 1], [1, 1], [1, 1]]], np.float32)
    case['neighbor_valid'] = np.ones((1, 3, 2), bool)
    result = advance(case)
    np.testing.assert_array_equal(result.fixed_heat, [8])
    np.testing.assert_array_equal(result.conduction_heat, [[[1, -2, 1]]])


@pytest.mark.simulator
@pytest.mark.compiled
def test_kernel_material_and_volume(advance):
    case = _kernel_case()
    case.update(substep_dt=[1], enabled=[True, False])
    for name in ('knot_temperature', 'specific_heat', 'reference_temperature', 'reference_enthalpy'):
        case[name] = case[name].repeat(2, axis=0)
    case['specific_heat'][1] = [3, 2, 1]
    case['material_mask'] = np.array([[[True, False], [False, True]]])
    case['material'][0, 1] = 1
    case['position'][:] = 0
    case['volume'][0, 2] = 3
    case['end'][:] = 0
    case['power'][0, 1] = np.nan
    case['fixed_temperature'][0, 1] = 2
    result = advance(case)
    np.testing.assert_array_equal(result.particle_enthalpy, [[2, 5, 6]])


@pytest.mark.simulator
@pytest.mark.compiled
def test_two_frames_readdress(advance):
    case = _kernel_case()
    case['end'][:] = case['start']
    case['power'][0, 0] = 7
    first = advance(case)
    np.testing.assert_array_equal(first.particle_enthalpy, [[7, 0, 0]])
    case['enthalpy'] = first.particle_enthalpy.copy()
    case['node_index'][0, :, 0] = [2, 0, 1]
    case['fixed_temperature'][0, 1] = 2
    case['power'][0, 0] = -8
    second = advance(case)
    np.testing.assert_array_equal(second.step_enthalpy[0, :, 0], [5, 1, -1])
    np.testing.assert_array_equal(second.particle_enthalpy, [[-1, 0, 4]])


@pytest.mark.simulator
@pytest.mark.compiled
def test_no_sources(advance):
    case = _kernel_case()
    for key in ('start', 'end', 'radius', 'power', 'material_mask'):
        case[key] = case[key][:, :0]
    case['fixed_temperature'][0, 1] = .7
    case['enthalpy'][0, 1] = 1e8
    result = advance(case)
    np.testing.assert_array_equal(result.step_temperature[0, :, 1], np.float32(.7))
    np.testing.assert_array_equal(result.step_fixed_heat[0, 1:], 0)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('count', [7, 129])
def test_dynamic_batch(advance, count):
    case = _kernel_case(count)
    rng = np.random.default_rng(182)
    case['start'][:, :, 0] = [-1, 3]
    case['end'][:, :, 0] = [3, -1]
    case['substep_dt'][::2] = [.125, .625, .25]
    case['enthalpy'][:] = rng.uniform(.2, 3, (count, 3))
    case['fixed_temperature'][:, 1] = rng.uniform(.2, 1.8, count)
    case['power'][:] = rng.uniform(2, 9, (count, 2))
    case['radius'][:] = rng.uniform(.4, 1.3, (count, 2))
    case['node_index'][1::2, :, 0] = [2, 0, 1]
    case.update(conductance=.25, on_time=rng.uniform(0, .25, (count, 2)).astype(np.float32),
                off_time=rng.uniform(.75, 1, (count, 2)).astype(np.float32))
    result = advance(case)
    assert np.any(result.conduction_heat) and np.any(result.unabsorbed_heat)


def _left_out_matches(result, clean, dropped, skip):
    """Environment 1 matches the clean run; environment 0 matches the run with the left-out particle made invalid,
    except the entries ``skip[name]`` (an index into the environment-0 array) that belong to that particle."""
    for name, value in zip(result._fields, result, strict=True):
        if not isinstance(value, np.ndarray):
            continue
        np.testing.assert_array_equal(value[1], getattr(clean, name)[1], err_msg=name)
        got, expected = value[0].copy(), getattr(dropped, name)[0].copy()
        if name in skip:
            got[skip[name]] = expected[skip[name]] = 0
        np.testing.assert_array_equal(got, expected, err_msg=name)


def _poison(case, field, index, bad):
    """``(poisoned, dropped)``: ``field[index]`` set to ``bad``, and the particle ``index`` made invalid instead."""
    poisoned = case | {field: case[field].copy()}
    poisoned[field][index] = bad
    dropped = case | {'valid': case['valid'].copy()}
    dropped['valid'][index] = False
    return poisoned, dropped


@pytest.mark.parametrize('field,bad', [('enthalpy', np.nan), ('enthalpy', np.inf), ('position', np.nan),
                                       ('position', np.inf)])
def test_non_finite_particle_leaves_only_itself_out(dtype, field, bad):
    """It takes no source, conduction or thermostat heat; its temperature is recovered from its kept enthalpy."""
    case = _reference_case(dtype, 2) | {'conductance': 1}
    poisoned, dropped = _poison(case, field, (0, 1), bad)
    clean, result, left_out = run(**case), run(**poisoned), run(**dropped)
    every_round = (slice(None), 1)
    _left_out_matches(result, clean, left_out, {
        'particle_enthalpy': (1,), 'particle_temperature': (1,), 'step_enthalpy': every_round,
        'step_temperature': every_round})
    np.testing.assert_array_equal(result.particle_enthalpy[0, 1], poisoned['enthalpy'][0, 1])
    np.testing.assert_array_equal(result.step_enthalpy[0, :, 1], poisoned['enthalpy'][0, 1])
    if field == 'position':
        still = run(**(case | {'power': np.zeros_like(case['power']), 'conductance': 0,
                               'fixed': np.zeros_like(case['fixed'])}))
        np.testing.assert_array_equal(result.particle_temperature[0, 1], still.particle_temperature[0, 1])
    else:
        assert np.isnan(result.particle_temperature[0, 1]) and np.isnan(result.step_temperature[0, :, 1]).all()
