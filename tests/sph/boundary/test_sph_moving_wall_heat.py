"""Independent scalar thermal network and exact small-system balances.

Float32 moving-wall frames on NKI and compiled trn2 programs.
"""

import inspect
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.sph.boundary.sph_moving_wall_heat.static import BINDING, STAGES
from neuron_sim.sph.boundary.sph_moving_wall_heat.reference import sph_moving_wall_heat
from tests.support import compiled
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def scene(dtype, count=1):
    def batch(values, kind=dtype):
        return np.repeat(np.array([values], dtype=kind), count, axis=0)

    return dict(pos=batch([[0, 0, 0], [0, 0, 0]]), temperature=batch([0, 4]),
                heat_capacity=batch([2, 2]), volume=batch([1, 1]), valid=batch([1, 1], bool),
                boundary_pos=batch([[0, 0, 0]]), boundary_volume=batch([1]), boundary_valid=batch([1], bool),
                wall_id=batch([0], np.int32), wall_temperature=batch([8]), wall_capacity=batch([4]),
                wall_conductivity=batch([np.pi / 45]), wall_fixed=batch([0], bool), wall_valid=batch([1], bool),
                dt=1, smoothing_length=1, iterations=2)


def scalar(data):
    pos = data['pos']
    dtype = pos.dtype.type
    count, size = pos.shape[:2]
    samples = data['wall_id'].shape[1]
    walls = data['wall_temperature'].shape[1]
    radius = dtype(data['smoothing_length'])
    step = np.broadcast_to(np.asarray(data['dt'], dtype), (count,))
    contact = np.zeros((count, size, samples), bool)
    conductance = np.zeros(contact.shape, dtype)
    transfer = np.zeros_like(conductance)
    initial = np.column_stack((data['temperature'], data['wall_temperature']))
    capacity = np.column_stack((data['heat_capacity'], data['wall_capacity']))
    result = initial.copy()
    heat = np.zeros_like(initial)
    supply = np.zeros((count, walls), dtype)
    for row in range(count):
        edges = {}
        incident = [[] for _ in range(size + walls)]
        for particle in range(size):
            for sample in range(samples):
                if not data['valid'][row, particle] or not data['boundary_valid'][row, sample]:
                    continue
                owner = int(data['wall_id'][row, sample])
                if not data['wall_valid'][row, owner]:
                    continue
                squared = dtype(0)
                for axis in range(3):
                    diff = pos[row, particle, axis] - data['boundary_pos'][row, sample, axis]
                    squared += diff * diff
                distance = np.sqrt(squared)
                if distance >= radius:
                    continue
                key = row, particle, sample
                contact[key] = True
                area = data['wall_conductivity'][row, owner] * data['volume'][row, particle]
                area *= data['boundary_volume'][row, sample]
                conductance[key] = area * (dtype(45 / np.pi) / radius**6 * (radius - distance))
                edges[key] = particle, size + owner
                incident[particle].append((key, 1))
                incident[size + owner].append((key, -1))
        peak = dtype(0)
        for node, links in enumerate(incident):
            if not links or (node >= size and data['wall_fixed'][row, node - size]):
                continue
            total = sum((step[row] * conductance[key] for key, _ in links), dtype(0))
            peak = max(peak, total / capacity[row, node])
        alpha = 1 / (1 + 2 * peak)
        for _ in range(data['iterations']):
            for key, (left, right) in edges.items():
                jump = result[row, right] - result[row, left]
                demand = step[row] * conductance[key] * jump
                transfer[key] += alpha * (demand - transfer[key])
            for node, links in enumerate(incident):
                net = sum((sign * transfer[key] for key, sign in links), dtype(0))
                heat[row, node] = net
                if node >= size and data['wall_fixed'][row, node - size]:
                    supply[row, node - size] = -net
                elif links:
                    result[row, node] = initial[row, node] + net / capacity[row, node]
    return dict(pair_valid=contact, pair_conductance=conductance, pair_heat=transfer,
                fluid_heat=heat[:, :size], wall_heat=heat[:, size:], external_heat=supply,
                temperature=result[:, :size], wall_temperature=result[:, size:])


def check(data):
    expected = scalar(data)
    actual = sph_moving_wall_heat(**data)
    assert tuple(actual) == BINDING.writes
    for name, value in expected.items():
        np.testing.assert_array_equal(actual[name], value, strict=True, err_msg=name)
    return actual


def test_binding():
    assert STAGES == () and BINDING.segment == 'sph_moving_wall_heat'
    parameters = tuple(inspect.signature(sph_moving_wall_heat).parameters)
    assert parameters == BINDING.reads + ('smoothing_length', 'iterations')


@pytest.mark.parametrize('count', [1, 7, 129])
@pytest.mark.parametrize('iterations', [0, 1, 6])
def test_network(dtype, count, iterations):
    rng = np.random.default_rng(660)
    data = scene(dtype, count)
    for name, size in [('pos', 5), ('boundary_pos', 6)]:
        data[name] = rng.uniform(-0.9, 0.9, (count, size, 3)).astype(dtype)
    for name, size in [('temperature', 5), ('wall_temperature', 3)]:
        data[name] = rng.uniform(-12, 35, (count, size)).astype(dtype)
    for name, size in [('heat_capacity', 5), ('volume', 5), ('wall_capacity', 3),
                       ('wall_conductivity', 3), ('boundary_volume', 6)]:
        data[name] = rng.uniform(0.125, 2, (count, size)).astype(dtype)
    data.update(valid=rng.random((count, 5)) > 0.1, boundary_valid=rng.random((count, 6)) > 0.1,
                wall_id=np.tile([2, 0, 1, 0, 2, 1], (count, 1)), wall_fixed=np.tile([False, True, False], (count, 1)),
                wall_valid=rng.random((count, 3)) > 0.1, dt=rng.uniform(0.01, 1, count).astype(dtype),
                smoothing_length=1.25, iterations=iterations)
    data['wall_capacity'][:, 1] = 0
    check(data)


@pytest.mark.parametrize('reverse', [False, True])
@pytest.mark.parametrize('fixed', [False, True])
def test_shared_balance(dtype, reverse, fixed):
    data = scene(dtype)
    sign = -1 if reverse else 1
    data['temperature'] *= sign
    data['wall_temperature'] *= sign
    data['wall_fixed'][:] = fixed
    if fixed:
        data['wall_capacity'][:] = 0
    initial = data['temperature'].copy()
    wall_initial = data['wall_temperature'].copy()
    result = check(data)
    expected = np.array([[5, 2.5] if fixed else [4.25, 1.75]], dtype) * sign
    np.testing.assert_array_equal(result['pair_heat'][:, :, 0], expected)
    np.testing.assert_array_equal(result['wall_heat'], -expected.sum(axis=1, keepdims=True))
    fluid_gain = (result['temperature'] - initial) * data['heat_capacity']
    wall_gain = (result['wall_temperature'] - wall_initial) * data['wall_capacity']
    np.testing.assert_array_equal(fluid_gain, expected)
    np.testing.assert_array_equal(fluid_gain.sum(axis=1, keepdims=True) + wall_gain, result['external_heat'])
    np.testing.assert_array_equal(data['temperature'], initial)
    np.testing.assert_array_equal(data['wall_temperature'], wall_initial)


def test_two_frames(dtype):
    data = scene(dtype)
    data['pos'][0, 1, 0] = 3
    first = check(data)
    np.testing.assert_array_equal(first['pair_valid'], [[[True], [False]]])
    data.update(temperature=first['temperature'], wall_temperature=first['wall_temperature'])
    data['boundary_pos'][0, 0, 0] = 3
    second = check(data)
    np.testing.assert_array_equal(second['pair_valid'], [[[False], [True]]])
    assert second['temperature'][0, 0] == first['temperature'][0, 0]
    assert second['temperature'][0, 1] > first['temperature'][0, 1]
    assert second['wall_temperature'][0, 0] < first['wall_temperature'][0, 0]


def test_support(dtype):
    data = scene(dtype, 129)
    data['boundary_pos'][:, 0, 0] = np.linspace(0, 2, 129, dtype=dtype)
    result = check(data)
    assert result['pair_valid'][:64].all()
    assert not result['pair_valid'][64:].any()
    if dtype == np.float32:
        distances = data['boundary_pos'][:, 0, 0]
        near = np.count_nonzero(abs(distances - 1) < 16 * np.finfo(dtype).eps * 2)
        assert near <= 0.01 * len(distances)


def test_empty_samples(dtype):
    data = scene(dtype)
    for name in ('boundary_pos', 'boundary_volume', 'boundary_valid', 'wall_id'):
        data[name] = data[name][:, :0]
    result = check(data)
    assert result['pair_heat'].shape == (1, 2, 0)
    assert not result['wall_heat'].any()


def test_split_sample(dtype):
    data = scene(dtype)
    for name in ('boundary_pos', 'boundary_volume', 'boundary_valid', 'wall_id'):
        data[name] = np.repeat(data[name], 2, axis=1)
    data['boundary_volume'] /= 2
    result = check(data)
    np.testing.assert_array_equal(result['pair_heat'], [[[2.125, 2.125], [0.875, 0.875]]])
    np.testing.assert_array_equal(result['wall_temperature'], [[6.5]])


@pytest.mark.parametrize('mode', ['withdraw', 'padding', 'outside', 'insulated', 'zero_dt', 'zero_rounds'])
def test_no_commit(dtype, mode):
    data = scene(dtype)
    first = check(data)
    data.update(temperature=first['temperature'], wall_temperature=first['wall_temperature'])
    if mode == 'withdraw':
        data['wall_valid'][:] = False
        data['wall_capacity'][:] = np.nan
        data['boundary_pos'][:] = np.nan
    elif mode == 'padding':
        data['boundary_valid'][:] = False
        data['wall_id'][:] = -99
    elif mode == 'outside':
        data['boundary_pos'][:] = 2
    elif mode == 'insulated':
        data['wall_conductivity'][:] = 0
    elif mode == 'zero_dt':
        data['dt'] = 0
    else:
        data['iterations'] = 0
    result = check(data)
    for name in ('fluid_heat', 'wall_heat', 'external_heat', 'pair_heat'):
        assert not result[name].any()
    for name in ('temperature', 'wall_temperature'):
        assert result[name].tobytes() == data[name].tobytes()


@pytest.mark.parametrize('name,value', [('wall_id', -1), ('wall_capacity', 0), ('dt', -1),
                                        ('smoothing_length', 0), ('iterations', True)])
def test_invalid(dtype, name, value):
    data = scene(dtype)
    if isinstance(data[name], np.ndarray):
        data[name][:] = value
    else:
        data[name] = value
    with pytest.raises(ValueError):
        sph_moving_wall_heat(**data)


def _scene(count, case):
    def batch(values, dtype=np.float32):
        return np.repeat(np.asarray(values, dtype)[None], count, axis=0)

    index = np.arange(count)
    frame = dict(pos=batch([[0, 0, 0], [.25, .125, -.125]]), temperature=batch([3, 12]),
                 heat_capacity=batch([2, 3]), volume=batch([.5, .25]), valid=batch([1, 1], bool),
                 boundary_pos=batch([[0, 0, 0], [.25, -.25, 0], [-.25, 0, .125]]),
                 boundary_volume=batch([.25, .375, .125]), boundary_valid=batch([1, 1, 1], bool),
                 wall_id=batch([1, 0, 1], np.int32), wall_temperature=batch([1, 18]),
                 wall_capacity=batch([2, .75]), wall_conductivity=batch([1, 2]),
                 wall_fixed=batch([0, 0], bool), wall_valid=batch([1, 1], bool),
                 dt=((index % 7 + 1) / 32).astype(np.float32))
    frame['temperature'][:, 0] += index / 128
    if case == 'shared':
        frame['dt'] = .25
    elif case == 'reverse':
        frame['wall_temperature'][:] = [22, -4]
        frame['wall_fixed'][:] = True
        frame['wall_capacity'][:] = 0
    elif case == 'tail':
        frame['wall_id'][index % 2 == 1, 2] = 0
        frame['wall_fixed'][:, 1] = index % 3 == 1
        frame['wall_valid'][:, 0] = index % 5 != 1
        frame['valid'][:, 1] = index % 7 != 2
        frame['boundary_pos'][:, 0, 2] = index / 100
    elif case == 'masked':
        frame['boundary_valid'][:, 2] = False
        frame['wall_id'][:, 2] = -9
        frame['boundary_pos'][:, 2] = np.nan
        frame['valid'][:, 1] = False
        frame['heat_capacity'][:, 1] = np.nan
        frame['temperature'][:, 1] = -0.
        frame['wall_valid'][:, 0] = False
        frame['wall_conductivity'][:, 0] = np.nan
        frame['wall_temperature'][:, 0] = np.nan
    elif case == 'isolation':
        frame['dt'][::2] = 0
        frame['wall_conductivity'][:, 0] = 0
        frame['boundary_pos'][:, 2, 0] = -2
    elif case == 'empty':
        for key in ('wall_id', 'boundary_pos', 'boundary_volume', 'boundary_valid'):
            frame[key] = frame[key][:, :0]
    return frame


def _compile(kernel, args, folder):
    from neuron_sim.runtime import conv as _conv

    compiler = compiled.fresh()
    compile_neff = compiler._compile_bir_to_neff

    def record(graph, options, inputs):
        flags = (*options.neuronx_cc_args, '--internal-print-after=coloring_allocator_sb')
        return compile_neff(graph, replace(options, neuronx_cc_args=flags), inputs)

    compiler._compile_bir_to_neff = record
    folder.mkdir()
    neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    stats = resources(folder)
    assert 0 < stats['sbuf_bytes_per_partition'] <= _conv.CAPACITY
    return outputs


def _check(frame, actual, expected, iterations, *, same_input=True):
    assert tuple(actual) == tuple(expected) == BINDING.writes
    np.testing.assert_array_equal(actual['pair_valid'], expected['pair_valid'], strict=True)
    terms = np.abs(expected['pair_heat'].astype(np.float64))
    wall = np.zeros_like(expected['wall_heat'], dtype=np.float64)
    env, particle, sample = np.nonzero(terms)
    np.add.at(wall, (env, frame['wall_id'][env, sample]), terms[env, particle, sample])
    sums = dict(fluid_heat=terms.sum(axis=2), wall_heat=wall, external_heat=wall)
    for name in BINDING.writes[1:]:
        value, reference = actual[name], expected[name]
        assert value.dtype == reference.dtype == np.float32 and value.shape == reference.shape
        exact = ~np.isfinite(reference) | (reference == 0)
        if same_input and name in ('temperature', 'wall_temperature'):
            exact |= reference == frame[name]
        np.testing.assert_array_equal(value[exact].view(np.uint32), reference[exact].view(np.uint32))
        error = np.abs(value[~exact].astype(np.float64) - reference[~exact])
        scale = sums.get(name, np.abs(reference.astype(np.float64)))[~exact] + 1
        bound = 16 * np.finfo(np.float32).eps * scale * (max(1, iterations) if name in sums else 1)
        ratio = (error / bound).max(initial=0)
        assert ratio <= 1, name


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case,count,iterations,group', [
    ('shared', 1, 4, 1), ('reverse', 7, 2, 1), ('tail', 129, 3, 1), ('masked', 7, 1, 2),
    ('isolation', 7, 2, 1), ('moving', 7, 3, 1), ('switch', 7, 3, 1), ('zero', 1, 0, 1), ('empty', 1, 1, 1),
])
def test_frames(level, case, count, iterations, group, tmp_path, monkeypatch):
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.sph.boundary.sph_moving_wall_heat import kernel as device

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    frame = _scene(count, case)
    reference = frame.copy()
    radius = .875 if case == 'reverse' else 1.
    sizes = (frame['pos'].shape[1], frame['wall_id'].shape[1], frame['wall_temperature'].shape[1])
    kernel = device.build(*(max(1, size) for size in sizes), radius, iterations, group)
    assert kernel.reads == BINDING.reads and kernel.writes == BINDING.writes
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    calls = 0

    def launch(*args):
        nonlocal calls
        calls += 1
        if level == 'nki':
            with _testing.simulator_only():
                outputs = kernel.simulate_batch(*args)
        else:
            outputs = _compile(kernel, args, tmp_path / str(calls))
        assert all(output.dtype == np.float32 for output in outputs)
        assert np.isin(outputs[0], [0., 1.]).all()
        return outputs

    frames = 3 if case in ('moving', 'switch') else 1
    for step in range(frames):
        if case == 'moving' and step:
            frame['boundary_pos'][:, :, 2] = 2 if step == 1 else .125
        if case == 'switch' and step:
            frame['wall_fixed'][:, 1] = step == 1
            frame['wall_id'][:, 2] = step - 1
            frame['boundary_valid'][:, 1] = step != 1
        separation = frame['pos'][:, :, None] - frame['boundary_pos'][:, None]
        distance = np.sqrt(np.sum(separation * separation, axis=-1))
        near = np.count_nonzero(np.abs(distance - radius) < 16 * np.finfo(np.float32).eps * (radius + 1))
        assert near * 100 <= distance.size
        expected = sph_moving_wall_heat(**reference, smoothing_length=radius, iterations=iterations)
        data, shape = device._prepare(**frame)
        actual = device._run(kernel, data, shape, launch)
        _check(reference, actual, expected, iterations, same_input=step == 0)
        if step:
            local = sph_moving_wall_heat(**frame, smoothing_length=radius, iterations=iterations)
            _check(frame, actual, local, iterations)
        if case == 'moving':
            assert actual['pair_valid'].any() == (step != 1)
        if case == 'switch':
            assert actual['external_heat'].any() == (step == 1)
        if case in ('shared', 'reverse'):
            assert actual['pair_valid'].all()
            assert (actual['pair_heat'][0, 0, 0] > 0) == (case == 'shared')
        if case == 'tail':
            assert actual['pair_valid'][0, 0, 0] and not actual['pair_valid'][128, 0, 0]
        for name in ('temperature', 'wall_temperature'):
            frame[name], reference[name] = actual[name], expected[name]
    assert calls == frames * ((count + 128 * group - 1) // (128 * group))


@pytest.mark.simulator
def test_nki_public_shared_balance():
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.sph.boundary.sph_moving_wall_heat import kernel as device

    frame = _scene(1, 'shared')
    frame['pos'][:] = 0
    frame['temperature'][:] = [0, 4]
    frame['volume'][:] = 1
    frame['heat_capacity'][:] = 2
    frame['boundary_valid'][:] = [True, False, False]
    frame['boundary_volume'][:] = 1
    frame['wall_temperature'][:, 1] = 8
    frame['wall_capacity'][:, 1] = 4
    frame['wall_conductivity'][:, 1] = np.pi / 45
    frame['dt'] = 1
    with _testing.simulator_only():
        actual = device.sph_moving_wall_heat(**frame, smoothing_length=1., iterations=2)
    _check(frame, actual, sph_moving_wall_heat(**frame, smoothing_length=1., iterations=2), 2)
    np.testing.assert_array_equal(actual['fluid_heat'], [[4.25, 1.75]])
    np.testing.assert_array_equal(actual['wall_heat'], [[0, -6]])
