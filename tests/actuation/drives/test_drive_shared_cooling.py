"""Independent nodal balances and closed forms for coupled drive cooling."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.actuation.drives.drive_shared_cooling import reference as numpy_ref
from neuron_sim.actuation.drives.drive_shared_cooling import reference as drive_shared_cooling
from tests.support import compiled


def _case(case, nenv):
    data = dict(winding_temperature=np.full((nenv, 3), 20, np.float32),
                sink_temperature=np.full((nenv, 2), 20, np.float32),
                current=np.tile(np.array([-4, 0, 0], np.float32), (nenv, 1)),
                group=np.array([0, 0, 1], np.int32), dt=1, resistance=2, winding_capacity=2,
                contact_resistance=0.5, sink_capacity=5, conductance=0, ambient=20, force_limit=12,
                winding_onset=24, winding_cutoff=80, sink_onset=30, sink_cutoff=70)
    if case == 'tail':
        rng = np.random.default_rng(108)

        def sample(low, high, width):
            return rng.uniform(low, high, (nenv, width)).astype(np.float32)

        data.update(winding_temperature=sample(10, 95, 5), sink_temperature=sample(12, 85, 4),
                    current=sample(-7, 7, 5), group=np.array([2, 0, 2, 3, 0], np.int32), dt=0.25,
                    resistance=sample(0, 3, 5), winding_capacity=sample(1, 6, 5), sink_capacity=sample(3, 12, 4),
                    contact_resistance=sample(0.15, 2, 5), conductance=sample(0, 3, 4), ambient=sample(10, 40, 1),
                    force_limit=sample(1, 10, 5), winding_onset=[25, 33, 28, 20, 32], sink_cutoff=[72, 80, 90, 75])
    elif case == 'zero':
        data.update(dt=0, winding_temperature=np.array([[24, 80, 40]], np.float32),
                    sink_temperature=np.array([[30, 70]], np.float32), conductance=3)
    elif case != 'single':
        data['current'][:] = [4, -3, 2]
        data.update(contact_resistance=[0.25, 1.5, 0.75], ambient=[12, 35], conductance=[1, 2],
                    sink_onset=[20, 19], sink_cutoff=[42, 55], sink_capacity=[4, 7], force_limit=[10, 11, 12])
        data['current'][:, 0] += np.arange(nenv, dtype=np.float32) / 4
        if case == 'insulated':
            data.update(conductance=0, group=np.array([1, 1, 1], np.int32))
    return data


def _launch(kernel, data, compiler, folder):
    nenv = len(data['current'])
    fields = {name: np.broadcast_to(data[name], (nenv, shape[2]))
              for name, shape in zip(kernel.reads, kernel.shapes, strict=True)}
    chunks = []
    for index, args in enumerate(kernel.batches(SimpleNamespace(nenv=nenv, **fields))):
        if compiler is None:
            outputs = kernel.simulate_batch(*args)
        else:
            artifacts = folder / str(index)
            artifacts.mkdir(parents=True)
            neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(artifacts),
                                                  simulate_compiled=True)
            assert neff and Path(neff).stat().st_size > 0
        chunks.append([array.reshape(128 * kernel.G, -1) for array in outputs])
    return {name: np.concatenate(parts)[:nenv] for name, parts in zip(kernel.writes, zip(*chunks, strict=True),
                                                                     strict=True)}


def _check(actual, expected, data):
    for name, reference in expected._asdict().items():
        result = actual[name]
        assert result.shape == reference.shape and result.dtype == reference.dtype == np.float32
        scale = np.abs(reference.astype(float))
        if name == 'ambient_heat':
            scale = data['dt'] * np.asarray(data['conductance'], float) * (
                np.abs(expected.sink_temperature.astype(float)) + np.abs(np.asarray(data['ambient'], float)))
        error = np.abs(result.astype(float) - reference)
        ratio = error / (16 * float(np.finfo(np.float32).eps) * (scale + 1))
        worst = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio.max() <= 1, (name, worst, result[worst], reference[worst])


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize(('case', 'nenv', 'frames'), [
    ('single', 1, 1), ('shared', 7, 1), ('regroup', 7, 2), ('insulated', 7, 1),
    ('heating', 7, 4), ('tail', 129, 1), ('zero', 1, 1),
])
def test_cooling(level, case, nenv, frames, tmp_path):
    from neuron_sim.actuation.drives.drive_shared_cooling import kernel as cooling

    compiler = None
    if level == 'trn2':
        compiler = compiled.fresh()
    data = _case(case, nenv)
    kernel = cooling.build(nu=data['current'].shape[1], ngroup=data['sink_temperature'].shape[1])
    reference = data.copy()
    for frame in range(frames):
        if case == 'regroup' and frame:
            data['group'] = reference['group'] = np.array([1, 0, 1], np.int32)
        actual = _launch(kernel, data, compiler, tmp_path / str(frame))
        expected = numpy_ref.run(**reference)
        _check(actual, expected, reference)
        if case == 'single':
            assert actual['winding_temperature'][0, 1] > 20 == actual['winding_temperature'][0, 2]
            assert 0 < actual['available_force'][0, 0] < 12
        if case == 'shared':
            assert np.all(actual['ambient_heat'][:, 0] > 0) and np.all(actual['ambient_heat'][:, 1] < 0)
        if case == 'insulated':
            np.testing.assert_array_equal(actual['ambient_heat'], 0)
            np.testing.assert_array_equal(actual['sink_temperature'][:, 0], 20)
        if case == 'heating':
            assert np.all(actual['sink_temperature'][:, 0] > data['sink_temperature'][:, 0])
            assert np.all(actual['available_force'][:, 0] < data['force_limit'][0])
        if case == 'zero':
            np.testing.assert_array_equal(actual['available_force'], [[12, 0, 0]])
            for name in ('winding_temperature', 'sink_temperature'):
                np.testing.assert_array_equal(actual[name], data[name])
        for name in ('winding_temperature', 'sink_temperature'):
            data[name] = actual[name]
            reference[name] = getattr(expected, name)


def _reference_case(dtype):
    return dict(winding_temperature=np.array([[20, 20, 20]], dtype), sink_temperature=np.array([[20, 20]], dtype),
                current=np.array([[-4, 0, 0]], dtype), dt=1, group=np.array([0, 0, 1]), resistance=2,
                winding_capacity=2, contact_resistance=0.5, sink_capacity=5, conductance=0, ambient=20,
                force_limit=12, winding_onset=24, winding_cutoff=80, sink_onset=30, sink_cutoff=70)


def _reference_check(actual, expected, dtype, scale=None):
    reference = np.asarray(expected, float)
    assert actual.shape == reference.shape and actual.dtype == dtype
    if scale is None:
        scale = np.abs(reference)
    bound = 16 * float(np.finfo(dtype).eps) * (scale + 1)
    ratio = np.max(np.abs(actual.astype(float) - reference) / bound, initial=0)
    assert ratio <= 1


def _dense(data):
    winding = data['winding_temperature'].astype(float)
    sink = data['sink_temperature'].astype(float)
    nenv, nu = winding.shape
    size = nu + sink.shape[1]
    group = data['group']
    dt = data['dt']

    def field(name, shape):
        return np.broadcast_to(np.asarray(data[name], float), shape)

    power = field('resistance', winding.shape) * data['current'].astype(float)**2
    capacity = np.hstack((field('winding_capacity', winding.shape), field('sink_capacity', sink.shape)))
    conductance = field('conductance', sink.shape)
    ambient = field('ambient', sink.shape)
    contacts = field('contact_resistance', winding.shape)
    initial = np.hstack((winding, sink))
    solution = np.empty((nenv, size))
    for row in range(nenv):
        matrix = np.diag(capacity[row])
        rhs = capacity[row] * initial[row]
        rhs[:nu] += dt * power[row]
        rhs[nu:] += dt * conductance[row] * ambient[row]
        matrix[nu:, nu:] += np.diag(dt * conductance[row])
        for drive, node in enumerate(group):
            edge = np.zeros(size)
            edge[drive], edge[nu + node] = 1, -1
            matrix += dt * np.outer(edge, edge) / contacts[row, drive]
        solution[row] = np.linalg.solve(matrix, rhs)
    end_winding, end_sink = solution[:, :nu], solution[:, nu:]
    force = field('force_limit', winding.shape).copy()
    for node, temp in [('sink', end_sink), ('winding', end_winding)]:
        start = field(node + '_onset', temp.shape)
        stop = field(node + '_cutoff', temp.shape)
        reduction = np.clip((temp - start) / (stop - start), 0, 1)
        if node == 'sink':
            reduction = reduction[:, group]
        force = np.minimum(force, data['force_limit'] * (1 - reduction))
    return end_winding, end_sink, power, dt * conductance * (end_sink - ambient), force


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_mixed_dense(dtype, nenv):
    rng = np.random.default_rng(803)
    data = _reference_case(dtype)
    data.update(winding_temperature=rng.uniform(12, 105, (nenv, 5)).astype(dtype),
                current=rng.uniform(-6, 6, (nenv, 5)).astype(dtype), dt=0.25,
                sink_temperature=rng.uniform(15, 94, (nenv, 4)).astype(dtype),
                group=np.array([2, 0, 2, 3, 0]), resistance=np.array([1, 2, 0, 0.5, 3], dtype),
                winding_capacity=np.array([3, 4, 5, 2, 1], dtype), sink_capacity=np.array([5, 12, 20, 7], dtype),
                contact_resistance=rng.uniform(0.1, 2, (nenv, 5)).astype(dtype),
                conductance=np.array([0, 2, 1, 3], dtype), ambient=rng.uniform(10, 40, (nenv, 1)).astype(dtype),
                force_limit=np.array([4, 0, 5, 9, 8], dtype), winding_onset=np.array([30, 31, 35, 32, 20], dtype),
                sink_cutoff=np.array([70, 80, 90, 75], dtype))
    before = {key: value.copy() for key, value in data.items() if isinstance(value, np.ndarray)}
    expected = _dense(data)
    result = drive_shared_cooling.run(**data)
    for name, actual, reference in zip(result._fields, result, expected, strict=True):
        scale = None
        if name == 'ambient_heat':
            scale = data['dt'] * data['conductance'] * (abs(expected[1]) + abs(data['ambient']))
        _reference_check(actual, reference, dtype, scale)
    for key, original in before.items():
        assert original.tobytes() == data[key].tobytes()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_single_source(dtype):
    result = drive_shared_cooling.run(**_reference_case(dtype))
    rise = 16 / 7
    _reference_check(result.sink_temperature, [[20 + rise, 20]], dtype)
    _reference_check(result.winding_temperature, [[28 + rise / 2, 20 + rise / 2, 20]], dtype)
    np.testing.assert_array_equal(result.loss_power, [[32, 0, 0]])
    assert result.available_force[0, 0] < 12
    assert result.winding_temperature[0, 1] > 20
    assert result.winding_temperature[0, 2] == result.sink_temperature[0, 1] == 20


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('conductance', [0, 3])
def test_energy_balance(dtype, conductance):
    data = _reference_case(dtype)
    data.update(conductance=conductance, ambient=12, current=np.array([[2, -3, 1]], dtype),
                winding_temperature=np.array([[45, 10, 31]], dtype), sink_temperature=np.array([[27, 35]], dtype))
    result = drive_shared_cooling.run(**data)
    winding = 2 * (result.winding_temperature - data['winding_temperature'])
    stored = 5 * (result.sink_temperature - data['sink_temperature'])
    stored[:, 0] += winding[:, :2].sum(axis=1)
    stored[:, 1] += winding[:, 2]
    _reference_check(stored + result.ambient_heat, [[26, 2]], dtype,
                     np.array([[2 * (45 + 10) + 5 * 27, 2 * 31 + 5 * 35]], float) * 2 + [[26, 2]])
    if not conductance:
        np.testing.assert_array_equal(result.ambient_heat, 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_contact_resistance(dtype):
    data = _reference_case(dtype)
    data.update(contact_resistance=[0.25, 2, 1], current=np.zeros((1, 3), dtype),
                sink_temperature=np.array([[50, 20]], dtype))
    result = drive_shared_cooling.run(**data)
    assert result.winding_temperature[0, 0] > result.winding_temperature[0, 1] > 20
    _reference_check(result.winding_temperature, _dense(data)[0], dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_empty_groups(dtype):
    data = _reference_case(dtype)
    data.update(winding_temperature=np.empty((1, 0), dtype), current=np.empty((1, 0), dtype),
                group=np.array([], int), sink_temperature=np.array([[40, 10]], dtype), conductance=5)
    result = drive_shared_cooling.run(**data)
    _reference_check(result.sink_temperature, [[30, 15]], dtype)
    _reference_check(result.ambient_heat, [[50, -25]], dtype)
    for field in (result.loss_power, result.winding_temperature, result.available_force):
        assert field.shape == (1, 0) and field.dtype == dtype


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_joint_limits_zero_step(dtype):
    data = _reference_case(dtype)
    data.update(dt=0, winding_temperature=np.array([[24, 52, 80], [66, -0., 20]], dtype),
                sink_temperature=np.array([[30, 20], [50, 70]], dtype), current=np.full((2, 3), -3, dtype))
    result = drive_shared_cooling.run(**data)
    for name in ('winding_temperature', 'sink_temperature'):
        assert getattr(result, name).tobytes() == data[name].tobytes()
    np.testing.assert_array_equal(result.available_force, [[12, 6, 0], [3, 6, 0]])
    np.testing.assert_array_equal(result.ambient_heat, 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_sink_derates_neighbor_and_recovers(dtype):
    data = _reference_case(dtype)
    data.update(sink_onset=21, sink_cutoff=29, winding_onset=60, conductance=5)
    reference = data.copy()
    history = []
    for step in range(24):
        if step == 8:
            data['current'].fill(0)
        expected = _dense(reference)
        reference.update(winding_temperature=expected[0], sink_temperature=expected[1])
        result = drive_shared_cooling.run(**data)
        _reference_check(result.winding_temperature, expected[0], dtype)
        _reference_check(result.sink_temperature, expected[1], dtype)
        _reference_check(result.available_force, expected[4], dtype)
        history.append(result.available_force[0, 1])
        data.update(winding_temperature=result.winding_temperature, sink_temperature=result.sink_temperature)
    assert 12 > history[0] > history[1] > history[7] > 0
    assert history[-1] == 12


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize(('name', 'bad'), [('sink_capacity', 0), ('winding_capacity', -1), ('resistance', -1),
                                         ('contact_resistance', 0), ('contact_resistance', np.inf), ('dt', -1),
                                         ('sink_onset', 70), ('winding_cutoff', 24), ('conductance', -1),
                                         ('group', [-1, 0, 0]), ('group', [0, 2, 0]), ('group', [0., 1., 0.])])
def test_invalid(dtype, name, bad):
    data = _reference_case(dtype)
    data[name] = bad
    with pytest.raises(ValueError):
        drive_shared_cooling.run(**data)
