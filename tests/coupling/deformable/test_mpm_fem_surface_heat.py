"""Closed-form checks for simultaneous particle and surface updates.

Independent float32 checks of both execution levels of the surface heat kernel.
"""

import inspect
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from neuron_sim.coupling.deformable.mpm_fem_surface_heat import static
from neuron_sim.coupling.deformable.mpm_fem_surface_heat import reference as heat
from neuron_sim.coupling.deformable.mpm_fem_surface_heat.static import BINDING
from neuron_sim.coupling.deformable.mpm_fem_surface_heat import reference as numpy_ref
from tests.support.chip_probe import resources

LIMIT = 16 * np.finfo(np.float32).eps


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def reference_case(dtype, count=1):
    def batch(values, kind=dtype):
        return np.repeat(np.array([values], kind), count, axis=0)

    return dict(mass=batch([2, 1]), particle_temperature=batch([4, 20]), material=batch([0, 1], int),
                valid=batch([True, True], bool), knot_temperature=np.array([[0, 16], [0, 32]], dtype),
                specific_heat=np.array([[2, 2], [4, 4]], dtype), reference_temperature=np.array([0, 4], dtype),
                reference_enthalpy=np.array([1, 0], dtype),
                position=batch([[1, 0, 0], [1, 4, 0], [1, 0, 2], [3, 0, 0]]),
                node_temperature=batch([8, 12, 16, 20]), capacity=batch([2, 2, 2, 2]),
                faces=np.array([[0, 1, 2], [1, 0, 3]]), samples=np.array([[0, 0]]),
                barycentric=np.array([[.25, .5, .25]], dtype), area_fraction=.5, conductance=2, dt=.25)


def test_binding():
    assert heat.BINDING is static.BINDING
    assert static.STAGES == ()
    assert static.BINDING.segment == 'mpm_fem_surface_heat'
    assert static.BINDING.reads == tuple(inspect.signature(heat.run).parameters)
    assert static.BINDING.writes == heat.SurfaceHeat._fields


def check_balance(data, result):
    equal(result.node_heat.sum(1) + result.particle_heat.sum(1), 0)
    particle = data['mass'] * (result.specific_enthalpy - result.initial_specific_enthalpy)
    node = data['capacity'] * (result.node_temperature - data['node_temperature'])
    equal(particle, result.particle_heat + result.particle_external_heat)
    equal(node, result.node_heat + result.node_external_heat)


def test_single_face(dtype):
    data = reference_case(dtype)
    for field in data.values():
        if isinstance(field, np.ndarray):
            field.flags.writeable = False
    result = heat.run(**data)
    assert result.active.dtype == np.bool_
    assert all(field.dtype == dtype for field in result[1:])
    equal(result.active, [[True]])
    equal(result.sample_area, [[2]])
    equal(result.sample_position, [[[1, 2, .5]]])
    equal(result.surface_temperature, [[12]])
    equal(result.sample_particle_temperature, [[4]])
    equal(result.sample_heat, [[8]])
    equal(result.particle_heat, [[8, 0]])
    equal(result.node_heat, [[-2, -4, -2, 0]])
    equal(result.node_temperature, [[7, 10, 15, 20]])
    equal(result.initial_specific_enthalpy, [[9, 64]])
    equal(result.specific_enthalpy, [[13, 64]])
    equal(result.particle_temperature, [[6, 20]])
    check_balance(data, result)


def test_shared_faces_and_particle(dtype):
    data = reference_case(dtype)
    data.update(samples=np.array([[0, 0], [1, 0], [0, 1]]),
                barycentric=np.array([[.25, .5, .25], [.5, .5, 0], [0, 1, 0]], dtype))
    result = heat.run(**data)
    equal(result.surface_temperature, [[12, 10, 8]])
    equal(result.sample_heat, [[8, -10, 4]])
    equal(result.node_heat, [[-1, 1, -2, 0]])
    equal(result.particle_heat, [[12, -10]])
    equal(result.particle_temperature, [[7, 17.5]])
    equal(result.specific_enthalpy, [[15, 54]])
    check_balance(data, result)


def test_two_steps_deformed(dtype):
    data = reference_case(dtype)
    first = heat.run(**data)
    data.update(particle_temperature=first.particle_temperature, node_temperature=first.node_temperature)
    data['position'][0, 2] = [5, 0, 0]
    second = heat.run(**data)
    equal(second.sample_position, [[[2, 2, 0]]])
    equal(second.sample_area, [[4]])
    equal(second.surface_temperature, [[10.5]])
    equal(second.sample_heat, [[9]])
    equal(second.initial_specific_enthalpy, [[13, 64]])
    equal(second.particle_temperature, [[8.25, 20]])
    equal(second.node_temperature, [[5.875, 7.75, 13.875, 20]])
    check_balance(data, second)


@pytest.mark.parametrize(('target', 'energy'), [(2, 3), (4, 8), (6, 14)])
def test_integrated_capacity(dtype, target, energy):
    data = reference_case(dtype)
    data['mass'][0, 0] = 1
    data['particle_temperature'][0, 0] = 0
    data['node_temperature'].fill(energy)
    data['knot_temperature'][0] = [0, 4]
    data['specific_heat'][0] = [1, 3]
    result = heat.run(**data)
    equal(result.specific_enthalpy, [[1 + energy, 64]])
    equal(result.particle_temperature, [[target, 20]])
    check_balance(data, result)


@pytest.mark.parametrize('fixed', [True, False])
def test_support(dtype, fixed):
    data = reference_case(dtype)
    data['capacity'][0, 1] = 0
    result = heat.run(**data, node_fixed=[False, True, False, False], particle_fixed=fixed)
    equal(result.node_heat, [[-2, -4, -2, 0]])
    equal(result.node_external_heat, [[0, 4, 0, 0]])
    equal(result.node_temperature, [[7, 12, 15, 20]])
    equal(result.particle_external_heat, [[-8 if fixed else 0, 0]])
    equal(result.particle_temperature, [[4 if fixed else 6, 20]])
    check_balance(data, result)


def test_zero_weight(dtype):
    data = reference_case(dtype)
    data['capacity'][0, 1] = 0
    data['barycentric'][0] = [1, 0, 0]
    result = heat.run(**data)
    equal(result.node_heat, [[-4, 0, 0, 0]])
    check_balance(data, result)


@pytest.mark.parametrize('reason', ['uniform', 'collapse', 'capacity', 'mass', 'invalid', 'sample_active',
                                    'env_active', 'dt', 'conductance', 'area_fraction'])
def test_no_response(dtype, reason):
    data = reference_case(dtype)
    if reason == 'uniform':
        data['node_temperature'].fill(4)
        data['barycentric'].fill(1 / 3)
    elif reason == 'collapse':
        data['position'][0, 2] = [1, 2, 0]
    elif reason == 'invalid':
        data['valid'][0, 0] = False
        data['material'][0, 0] = -1
    elif reason in ('capacity', 'mass'):
        data[reason][0, 0] = 0
    else:
        data[reason] = False if reason.endswith('active') else 0
    result = heat.run(**data)
    equal(result.active, [[reason == 'uniform']])
    if reason != 'uniform':
        for field in result[1:5]:
            equal(field, 0)
    for field in result[5:10]:
        equal(field, 0)
    equal(result.specific_enthalpy, result.initial_specific_enthalpy)
    for name in ('particle_temperature', 'node_temperature'):
        assert getattr(result, name).tobytes() == data[name].tobytes()


@pytest.mark.parametrize('count', [1, 7, 129])
def test_mixed_batch(dtype, count):
    data = reference_case(dtype, count)
    index = np.arange(count)
    height = np.linspace(1.1, 3.9, count, dtype=dtype)
    data['position'][:, 2, 2] = height
    data['particle_temperature'][:, 0] = 2 + index % 7
    data.update(env_active=index % 4 != 1, sample_active=(index % 5 != 2)[:, None],
                node_fixed=(index % 3 == 1)[:, None], dt=np.full(count, .13, dtype))
    result = heat.run(**data)
    live = (index % 4 != 1) & (index % 5 != 2)
    equal(result.active[:, 0], live)
    area = height.astype(np.float64) * live
    start = (2 + index % 7).astype(np.float64)
    load = 2 * float(dtype(.13)) * area * (12 - start)
    nodal = -load[:, None] * [.25, .5, .25, 0]
    support = np.where((index % 3 == 1)[:, None], -nodal, 0)
    final = [8, 12, 16, 20] + (nodal + support) / 2
    checks = [(result.sample_area[:, 0], area), (result.sample_heat[:, 0], load),
              (result.particle_heat[:, 0], load), (result.node_heat, nodal), (result.node_external_heat, support),
              (result.node_temperature, final), (result.specific_enthalpy[:, 0], 1 + 2 * start + load / 2),
              (result.particle_temperature[:, 0], start + load / 4)]
    for name, mask in [('particle_temperature', ~live), ('node_temperature', ~live | (index % 3 == 1))]:
        assert getattr(result, name)[mask].tobytes() == data[name][mask].tobytes()
    ratio = max(np.max(abs(actual.astype(np.float64) - expected) / (abs(expected) + 1))
                for actual, expected in checks) / (16 * np.finfo(dtype).eps)
    assert ratio <= 1


def test_reference_empty_mapping(dtype):
    data = reference_case(dtype)
    result = heat.run(**dict(data, samples=np.empty((0, 2), int), barycentric=np.empty((0, 3), dtype)))
    assert result.sample_position.shape == (1, 0, 3)
    equal(result.node_heat, 0)
    equal(result.particle_heat, 0)


@pytest.mark.parametrize(('field', 'value'), [('faces', [[0, 1, 4]]), ('samples', [[-1, 0]]),
                                             ('samples', [[0, 2]]), ('area_fraction', 1.1), ('dt', -1),
                                             ('conductance', np.nan), ('capacity', -2)])
def test_bad_mapping_or_parameter(dtype, field, value):
    data = reference_case(dtype)
    data[field] = value
    with pytest.raises(ValueError):
        heat.run(**data)


def kernel_case(count=1):
    def batch(values, dtype=np.float32):
        return np.repeat(np.array([values], dtype), count, axis=0)

    return dict(mass=batch([2, 1]), particle_temperature=batch([4, 20]), material=batch([0, 1], np.int32),
                valid=batch([True, True], bool), knot_temperature=np.array([[0, 16, 32], [0, 8, 32]], np.float32),
                specific_heat=np.array([[2, 2, 2], [4, 4, 4]], np.float32),
                reference_temperature=np.array([0, 4], np.float32), reference_enthalpy=np.array([1, 0], np.float32),
                position=batch([[1, 0, 0], [1, 4, 0], [1, 0, 2], [3, 0, 0]]),
                node_temperature=batch([8, 12, 16, 20]), capacity=batch([2, 2, 2, 2]),
                faces=np.array([[0, 1, 2], [1, 0, 3]]), samples=np.array([[0, 0], [1, 0], [0, 1]]),
                barycentric=np.array([[.25, .5, .25], [.5, .5, 0], [0, 1, 0]], np.float32),
                area_fraction=.5, conductance=2, dt=.25)


def compare(data, result, expected):
    assert result._fields == expected._fields == BINDING.writes
    equal(result.active, expected.active)
    assert result.active.dtype == np.bool_
    for name in BINDING.writes[1:]:
        actual, reference = getattr(result, name), getattr(expected, name)
        assert actual.shape == reference.shape and actual.dtype == reference.dtype == np.float32
        assert np.isfinite(actual).all(), name
        error = abs(actual.astype(np.float64) - reference) / (abs(reference.astype(np.float64)) + 1)
        ratio = error / LIMIT
        assert (ratio <= 1).all(), (name, ratio.max())
        if name in BINDING.writes[1:6]:
            equal(actual[~expected.active].view(np.uint32), 0)
    for side in ('particle', 'node'):
        heat = getattr(expected, side + '_heat')
        fixed = np.broadcast_to(data.get(side + '_fixed', False), heat.shape)
        idle = fixed | (heat == 0)
        name = side + '_temperature'
        equal(getattr(result, name)[idle].view(np.uint32), data[name][idle].view(np.uint32))
        equal(getattr(result, side + '_external_heat')[~fixed], 0)
    idle = (expected.particle_heat == 0) | data.get('particle_fixed', False)
    equal(result.initial_specific_enthalpy[idle].view(np.uint32), result.specific_enthalpy[idle].view(np.uint32))
    balance = result.particle_heat.sum(1, dtype=np.float64) + result.node_heat.sum(1, dtype=np.float64)
    scale = abs(expected.particle_heat).sum(1, dtype=np.float64) + abs(expected.node_heat).sum(1, dtype=np.float64)
    assert (abs(balance) <= LIMIT * (1 + scale)).all()


@pytest.fixture(params=['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def advance(request, monkeypatch, tmp_path):
    from nki import _config

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.coupling.deformable.mpm_fem_surface_heat import kernel as device

    simulate = _conv.Kernel.simulate_batch
    launches = 0
    if request.param == 'trn2':
        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        from tests.support import compiled

    def launch(kernel, *args):
        nonlocal launches
        launches += 1
        assert device.BINDING is BINDING and kernel.segment == BINDING.segment
        assert kernel.reads == BINDING.reads and kernel.writes == BINDING.writes
        assert 0 < kernel.sbuf_peak <= _conv.CAPACITY and kernel.instructions['DMA'] == 35
        if request.param == 'nki':
            results = simulate(kernel, *args)
        else:
            folder = tmp_path / str(launches)
            folder.mkdir()
            with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
                neff, results = compiled.compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                                      simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
            report = resources(folder)
            assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
            assert report['instructions']['DMA'] <= kernel.instructions['DMA']
        assert results[0].dtype == np.int32 and np.isin(results[0], [0, 1]).all()
        return results

    monkeypatch.setattr(_conv.Kernel, 'simulate_batch', launch)

    def checked(data):
        expected = numpy_ref.run(**data)
        before = launches
        with monkeypatch.context() as guard:
            guard.delattr(numpy_ref, 'run')
            result = device.run(**data)
        assert launches - before == (len(data['mass']) + 127) // 128
        compare(data, result, expected)
        return result

    return checked


@pytest.mark.simulator
def test_shared_reduction(advance):
    result = advance(kernel_case())
    equal(result.sample_heat, [[8, -10, 4]])
    equal(result.particle_heat, [[12, -10]])
    equal(result.node_heat, [[-1, 1, -2, 0]])
    equal(result.particle_temperature, [[7, 17.5]])
    equal(result.node_temperature, [[7.5, 12.5, 15, 20]])


@pytest.mark.simulator
def test_deformed_second_step(advance):
    data = kernel_case()
    data['sample_active'] = [True, False, False]
    first = advance(data)
    data.update(particle_temperature=first.particle_temperature, node_temperature=first.node_temperature)
    data['position'][0, 2] = [5, 0, 0]
    second = advance(data)
    equal(second.sample_position[0, 0], [2, 2, 0])
    equal(second.sample_area, [[4, 0, 0]])
    equal(second.sample_heat, [[9, 0, 0]])
    equal(second.initial_specific_enthalpy, first.specific_enthalpy)


@pytest.mark.simulator
@pytest.mark.parametrize('reason', ['collapse', 'capacity', 'mass', 'invalid', 'sample_active', 'env_active',
                                    'area_fraction', 'conductance', 'dt', 'uniform'])
def test_no_exchange(advance, reason):
    data = kernel_case(7)
    if reason == 'collapse':
        data['position'][:, 1] = data['position'][:, 0]
    elif reason == 'capacity':
        data['capacity'][:, 0] = 0
    elif reason == 'mass':
        data['mass'][:] = [0, -1]
    elif reason == 'invalid':
        data['valid'][:] = False
        data['material'][:] = -1
    elif reason == 'uniform':
        data['node_temperature'][:] = data['particle_temperature'][:] = 10
    else:
        data[reason] = False if reason.endswith('active') else 0
    result = advance(data)
    equal(result.active, reason == 'uniform')
    equal(result.sample_heat, 0)
    equal(result.node_heat, 0)
    equal(result.particle_heat, 0)


@pytest.mark.simulator
@pytest.mark.parametrize('fixed', [True, False])
def test_fixed_and_zero_weight(advance, fixed):
    data = kernel_case()
    data['capacity'][0, 1:3] = 0
    data.update(node_fixed=[False, True, False, False], particle_fixed=[False, fixed])
    result = advance(data)
    equal(result.active, [[False, True, True]])
    equal(result.node_external_heat, [[0, -5, 0, 0]])
    equal(result.particle_external_heat, [[0, 10 if fixed else 0]])


@pytest.mark.simulator
@pytest.mark.parametrize(('energy', 'target'), [(3, 2), (8, 4), (14, 6)])
def test_curve_crossing(advance, energy, target):
    data = kernel_case()
    data['mass'][0, 0] = 1
    data['particle_temperature'][0, 0] = 0
    data['node_temperature'][:] = energy
    data['knot_temperature'][0] = [0, 4, 8]
    data['specific_heat'][0] = [1, 3, 3]
    data['sample_active'] = [True, False, False]
    result = advance(data)
    equal(result.specific_enthalpy[0, 0], 1 + energy)
    equal(result.particle_temperature[0, 0], target)


@pytest.mark.simulator
def test_kernel_empty_mapping(advance):
    data = kernel_case(7)
    data.update(samples=np.empty((0, 2), int), faces=np.empty((0, 3), int),
                barycentric=np.empty((0, 3), np.float32))
    result = advance(data)
    assert result.sample_position.shape == (7, 0, 3)
    equal(result.specific_enthalpy[0], [9, 64])


@pytest.mark.simulator
def test_runtime_topology(advance):
    data = kernel_case(7)
    data['faces'][:] = [[3, 2, 0], [2, 1, 3]]
    data['samples'][:] = [[1, 1], [0, 1], [1, 0]]
    result = advance(data)
    assert (result.sample_heat[:, [0, 2]] < 0).all()
    assert (result.sample_heat[:, 1] > 0).all()


def mixed(count):
    data = kernel_case(count)
    index = np.arange(count)
    random = np.random.default_rng(164)
    data['position'] += random.uniform(-.2, .2, data['position'].shape).astype(np.float32)
    data['particle_temperature'][:, 0] += (index % 13) / 4
    data['node_temperature'][:, 2] += (index % 19) / 2
    data['specific_heat'][:] = [[2, 3, 2], [4, 3, 5]]
    data['material'][1::2] = [1, 0]
    data['valid'][2::9, 1] = False
    data['mass'][3::9, 0] = 0
    data['position'][4::9, 2] = data['position'][4::9, 0]
    data.update(env_active=index % 11 != 0, sample_active=index[:, None] % 7 != np.arange(3),
                node_fixed=index[:, None] % 6 == np.arange(4), particle_fixed=index[:, None] % 5 == np.arange(2),
                dt=.01 + (index % 17) / 100, area_fraction=[.2, .4, .6], conductance=[1.1, .9, .3])
    return data


@pytest.mark.simulator
def test_tail_isolation(advance):
    data = mixed(129)
    result = advance(data)
    assert not result.active[0].any() and result.active[-1].any()
    data['position'][1] *= 3
    data['node_temperature'][1] += 17
    changed = advance(data)
    assert not np.array_equal(result.sample_heat[1], changed.sample_heat[1])
    for before, after in zip(result, changed, strict=True):
        equal(before[2:], after[2:])
        equal(before[0], after[0])


@pytest.mark.simulator
def test_detect_reversed_gap(advance, monkeypatch):
    from neuron_sim.runtime import conv as _conv

    original = _conv.Context.binary

    def reverse(context, op, left, right=None):
        if op == 'sub' and left.shape == (3, 1) and right.shape == (3, 1):
            return original(context, op, right, left)
        return original(context, op, left, right)

    monkeypatch.setattr(_conv.Context, 'binary', reverse)
    with pytest.raises(AssertionError, match='sample_heat'):
        advance(kernel_case())
