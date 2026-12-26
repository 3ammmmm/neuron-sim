"""Closed-form ideal gas states, energy balance and spatial force checks.

Run identical dynamic gas states through NKI and lowered trn2 instructions.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.mpm.thermal.mpm_gas_energy.reference import mpm_gas_energy


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def scene(dtype, count=1):
    shape = (count, 2)

    def field(values):
        return np.broadcast_to(np.array(values, dtype), shape).copy()

    gradients = np.array([[1, 0, 1], [-1, -2, 0], [0, 2, -1]], dtype)
    return dict(mass=field([2, 4]), volume_before=field([2, 4]), volume_after=field([2, 4]),
                specific_energy=field([8, 6]), specific_heat=field([2, 3]), gamma=field([1.5, 2]),
                external_heat=field(0), particle_valid=np.ones(shape, bool), nnode=4,
                node_index=np.broadcast_to([[1, 0, 1], [2, 1, 0]], (*shape, 3)).copy(),
                weight_gradient=np.broadcast_to(gradients, (*shape, 3, 3)).copy(),
                neighbor_valid=np.ones((*shape, 3), bool))


def test_isochoric_heat(dtype):
    data = scene(dtype)
    data['external_heat'][:] = [8, -12]
    for value in data.values():
        if isinstance(value, np.ndarray):
            value.flags.writeable = False
    result = mpm_gas_energy(**data)
    np.testing.assert_array_equal(result.density, [[1, 1]])
    np.testing.assert_array_equal(result.pressure_before, [[4, 6]])
    np.testing.assert_array_equal(result.work, 0)
    np.testing.assert_array_equal(result.specific_energy, [[12, 3]])
    np.testing.assert_array_equal(result.temperature, [[6, 1]])
    np.testing.assert_array_equal(result.pressure, [[6, 3]])
    np.testing.assert_array_equal(result.grid_force, [[[-8, 32, -24], [-16, -32, 0], [24, 0, 24], [0, 0, 0]]])


def test_zero_energy_endpoints(dtype):
    data = scene(dtype)
    data['specific_energy'][0, 0] = 0
    data['external_heat'][:] = [4, -24]
    result = mpm_gas_energy(**data)
    np.testing.assert_array_equal(result.valid, [[True, True]])
    np.testing.assert_array_equal(result.pressure_before, [[0, 6]])
    np.testing.assert_array_equal(result.specific_energy, [[2, 0]])
    np.testing.assert_array_equal(result.pressure, [[1, 0]])
    np.testing.assert_array_equal(result.temperature, [[1, 0]])


def test_adiabatic_round_trip(dtype):
    data = scene(dtype)
    data['volume_after'][:] = [.5, 8]
    first = mpm_gas_energy(**data)
    np.testing.assert_array_equal(first.specific_energy, [[16, 3]])
    np.testing.assert_array_equal(first.pressure, [[32, 1.5]])
    np.testing.assert_array_equal(first.work, [[16, -12]])
    data.update(volume_before=data['volume_after'], volume_after=data['volume_before'],
                specific_energy=first.specific_energy)
    last = mpm_gas_energy(**data)
    np.testing.assert_array_equal(last.density, [[4, .5]])
    np.testing.assert_array_equal(last.pressure_before, [[32, 1.5]])
    np.testing.assert_array_equal(last.pressure, [[4, 6]])
    np.testing.assert_array_equal(last.specific_energy, [[8, 6]])
    np.testing.assert_array_equal(last.work, [[-16, 12]])


@pytest.mark.parametrize('count', [1, 7, 129])
def test_state_and_balance(dtype, count, record_property):
    data = scene(dtype, count)
    rng = np.random.default_rng(66)
    shape = data['mass'].shape
    for key, low, high in [('mass', 1, 5), ('volume_before', 1, 3), ('volume_after', .5, 4),
                           ('gamma', 1.2, 1.7), ('specific_energy', 5, 12), ('specific_heat', 1, 4),
                           ('external_heat', -1, 3)]:
        data[key] = rng.uniform(low, high, shape).astype(dtype)
    mass, old, new, gamma, energy, capacity, heat = (data[key].astype(float) for key in (
        'mass', 'volume_before', 'volume_after', 'gamma', 'specific_energy', 'specific_heat', 'external_heat'))
    initial = mass * energy
    load = initial * (gamma - 1)
    invariant = (load / old) * old**gamma
    compressed = invariant / new**gamma
    intermediate = compressed * new / (gamma - 1)
    final = intermediate + heat
    result = mpm_gas_energy(**data)
    assert result.valid.dtype == result.abnormal.dtype == bool
    np.testing.assert_array_equal(result.valid, np.ones(shape, bool))
    np.testing.assert_array_equal(result.abnormal, np.zeros(count, bool))
    peak = 0

    def check(actual, reference, scale=None):
        nonlocal peak
        assert actual.shape == reference.shape
        bound = 16 * np.finfo(dtype).eps * (1 + (abs(reference) if scale is None else scale))
        error = abs(actual.astype(float) - reference) / bound
        assert np.all(error <= 1), error.max()
        peak = max(peak, error.max())

    for value in result[:-2]:
        assert value.dtype == dtype
    check(result.density, mass / old)
    check(result.pressure_before, load / old)
    check(result.work, intermediate - initial, intermediate + initial)
    check(result.specific_energy, final / mass)
    check(result.temperature, final / (mass * capacity))
    check(result.pressure, compressed + (gamma - 1) * heat / new)
    residual = mass * result.specific_energy - initial - result.work - heat
    check(residual, np.zeros(shape), final + initial + abs(intermediate - initial) + abs(heat))
    grid = np.zeros((count, 4, 3))
    magnitude = np.zeros_like(grid)
    for env, particle, slot in np.ndindex(data['node_index'].shape):
        node = data['node_index'][env, particle, slot]
        force = load[env, particle] * data['weight_gradient'][env, particle, slot].astype(float)
        grid[env, node] += force
        magnitude[env, node] += abs(force)
    check(result.grid_force, grid, magnitude)
    check(result.grid_force.sum(axis=1), np.zeros((count, 3)), abs(grid).sum(axis=1))
    record_property('max_bound_ratio', float(peak))


@pytest.mark.parametrize('key,bad', [('volume_before', 0), ('volume_after', -1), ('volume_after', np.inf),
                                     ('specific_heat', 0), ('specific_heat', np.nan), ('gamma', 1),
                                     ('gamma', np.inf), ('mass', -1), ('specific_energy', -1),
                                     ('specific_energy', np.nan), ('external_heat', -17), ('external_heat', np.inf)])
def test_environment_isolation(dtype, key, bad):
    data = scene(dtype, 3)
    data['external_heat'][:] = 4
    data[key][1, 0] = bad
    data['node_index'][1] = -1
    with np.errstate(all='raise'):
        result = mpm_gas_energy(**data)
    np.testing.assert_array_equal(result.abnormal, [False, True, False])
    np.testing.assert_array_equal(result.valid, [[True, True], [False, False], [True, True]])
    np.testing.assert_array_equal(result.specific_energy[1], data['specific_energy'][1])
    np.testing.assert_array_equal(result.specific_energy[[0, 2]], [[10, 7], [10, 7]])
    for value in (result.density, result.pressure_before, result.work, result.temperature,
                  result.pressure, result.grid_force):
        np.testing.assert_array_equal(value[1], 0)
    np.testing.assert_array_equal(result.grid_force[[0, 2], 1], [[-16, -32, 0], [-16, -32, 0]])


def test_empty_and_unsupported(dtype):
    data = scene(dtype, 2)
    data['mass'][0, 0] = 0
    data['particle_valid'][0, 1] = False
    data['gamma'][0] = np.nan
    data['node_index'].fill(-1)
    data['neighbor_valid'][1, 0] = False
    data['weight_gradient'][1, 1] = 0
    data.update(external_heat=4, volume_after=2)
    result = mpm_gas_energy(**data)
    np.testing.assert_array_equal(result.abnormal, [False, False])
    np.testing.assert_array_equal(result.valid, [[False, False], [True, True]])
    np.testing.assert_array_equal(result.grid_force, 0)
    np.testing.assert_array_equal(result.specific_energy, [[8, 6], [10, 13]])
    np.testing.assert_array_equal(result.pressure, [[0, 0], [5, 26]])


@pytest.mark.parametrize('node', [-1, 4])
def test_active_index(dtype, node):
    data = scene(dtype)
    data['node_index'][0, 1, 0] = node
    with pytest.raises(IndexError, match='active node'):
        mpm_gas_energy(**data)


def _scene(case, count):
    def rows(values, dtype=np.float32):
        return np.tile(np.asarray(values, dtype)[None], (count,) + (1,) * np.ndim(values))

    data = dict(mass=rows([2, 4]), volume_before=rows([2, 4]), volume_after=rows([2, 4]),
                specific_energy=rows([8, 6]), specific_heat=rows([2, 3]), gamma=rows([1.5, 2]),
                external_heat=rows([0, 0]), particle_valid=rows([True, True], bool), nnode=4,
                node_index=rows([[1, 0, 1], [2, 1, 0]], np.int32), neighbor_valid=np.ones((count, 2, 3), bool),
                weight_gradient=rows([[[1, 0, 1], [-1, -2, 0], [0, 2, -1]], [[1, 2, 0], [0, -2, 1], [-1, 0, -1]]]))
    if case == 'isochoric':
        data['volume_before'][:] = data['volume_after'][:] = [2.8286633, 4]
        data['gamma'][:] = [1.6955916, 2]
    elif case == 'compression':
        data['volume_after'][:] = [.5, 1]
    elif case == 'expansion':
        data['volume_after'][:] = [8, 7]
    elif case == 'heat':
        data['external_heat'][:] = [8, -12]
    elif case == 'reversal':
        data['volume_after'][:] = [.71, 8.3]
        data['external_heat'][:] = [3, -.25]
    elif case == 'shared':
        data['node_index'].fill(2)
        data['neighbor_valid'][:, 0, 1] = False
        data['volume_after'][:] = [1.3, 5]
    elif case == 'masked':
        data['particle_valid'][0, 0] = False
        data['mass'][0, 1] = 0
        data['specific_energy'][0] = [np.nan, np.inf]
        data['gamma'][0] = np.nan
        data['neighbor_valid'][1, 0] = False
        data['weight_gradient'][1, 0] = np.nan
        data['weight_gradient'][1, 1] = 0
        data['node_index'][:2] = -1
        data['external_heat'].fill(4)
    elif case == 'bad':
        for index, (name, value) in enumerate((('mass', -1), ('volume_before', 0), ('volume_after', np.inf),
                                               ('gamma', 1), ('specific_energy', np.nan), ('specific_heat', 0),
                                               ('external_heat', -50), ('external_heat', np.inf),
                                               ('mass', np.nan), ('specific_energy', -1), ('gamma', np.nan),
                                               ('specific_heat', np.nan), ('volume_after', -1),
                                               ('specific_energy', 3e38))):
            data[name][index, index % 2] = value
    elif case == 'materials':
        rng = np.random.default_rng(166)
        for name, low, high in (('mass', 1, 5), ('volume_before', 1, 3), ('volume_after', .5, 4),
                                ('gamma', 1.2, 1.7), ('specific_energy', 5, 12), ('specific_heat', 1, 4),
                                ('external_heat', -1, 3), ('weight_gradient', -2, 2)):
            data[name][:] = rng.uniform(low, high, data[name].shape)
        data['node_index'][:] = rng.integers(0, data['nnode'], data['node_index'].shape)
        data['neighbor_valid'][:] = rng.random(data['neighbor_valid'].shape) > .16
    return data


def _compiled(data, folder):
    from neuron_sim.mpm.thermal.mpm_gas_energy import kernel as gas
    from tests.support import compiled

    compile_trn2 = compiled.namespace()['compile_trn2']
    count, particles, slots = data['node_index'].shape
    program = gas.build(nparticle=particles, nneighbor=slots, nnode=data['nnode'])
    batches = []
    for index, args in enumerate(program.batches(SimpleNamespace(nenv=count, **data))):
        path = folder / str(index)
        path.mkdir(parents=True)
        neff, results = compile_trn2(program.function, *args, artifacts_dir=str(path), simulate_compiled=True)
        assert neff and Path(neff).stat().st_size > 0
        batches.append(results)
    fields = []
    for name, chunks in zip(program.writes, zip(*batches, strict=True), strict=True):
        tail = {'grid_force': (data['nnode'], 3), 'abnormal': ()}.get(name, (particles,))
        value = np.concatenate(chunks)[:count].reshape(count, *tail)
        if name in ('valid', 'abnormal'):
            assert value.dtype == np.int32 and np.isin(value, [0, 1]).all()
            value = value.astype(bool)
        fields.append(value)
    return gas.GasEnergy(*fields)


def _check(data, result, reference, step):
    assert result._fields == reference._fields
    scales = np.zeros_like(reference.grid_force, dtype=float)
    active = reference.valid[..., None] & data['neighbor_valid'] & (data['weight_gradient'] != 0).any(axis=-1)
    env, particle, slot = np.nonzero(active)
    load = data['volume_before'][env, particle] * reference.pressure_before[env, particle]
    terms = load[:, None] * data['weight_gradient'][env, particle, slot]
    np.add.at(scales, (env, data['node_index'][env, particle, slot]), abs(terms))
    for name, expected in reference._asdict().items():
        actual = getattr(result, name)
        assert actual.shape == expected.shape and actual.dtype == expected.dtype
        if expected.dtype == bool:
            np.testing.assert_array_equal(actual, expected)
            continue
        assert expected.dtype == np.float32
        if name == 'grid_force':
            np.testing.assert_array_equal(actual[scales == 0], 0)
        else:
            np.testing.assert_array_equal(actual[~reference.valid], expected[~reference.valid])
        finite = np.isfinite(expected)
        np.testing.assert_array_equal(actual[~finite], expected[~finite])
        scale = abs(expected.astype(float))
        rounds = 1
        if name == 'work':
            valid = reference.valid
            initial = data['mass'][valid].astype(float) * data['specific_energy'][valid]
            scale[valid] = abs(initial) + abs(initial + expected[valid])
            rounds = step
        elif name == 'grid_force':
            scale = scales
            rounds = step
        error = abs(actual.astype(float)[finite] - expected[finite])
        ratio = error / (16 * np.finfo(np.float32).eps * rounds * (scale[finite] + 1))
        worst = np.argwhere(finite)[ratio.argmax()]
        assert ratio.max() <= 1, (name, worst, ratio.max())


@pytest.mark.simulator
@pytest.mark.parametrize('level', ['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case,count', [('isochoric', 1), ('compression', 1), ('expansion', 7), ('heat', 1),
                                        ('shared', 7), ('masked', 7), ('bad', 15), ('materials', 129),
                                        ('reversal', 7)])
def test_gas(level, case, count, tmp_path):
    from neuron_sim.mpm.thermal.mpm_gas_energy import kernel as gas
    from tests.support.kernel_contract_checks import simulator_only

    data = _scene(case, count)
    inputs = data.copy()
    for step in range(1, 3 if case == 'reversal' else 2):
        reference = mpm_gas_energy(**data)
        if level == 'nki':
            with simulator_only():
                result = gas.run(**inputs)
        else:
            result = _compiled(inputs, tmp_path / str(step))
        _check(data, result, reference, step)
        if case in ('isochoric', 'heat'):
            np.testing.assert_array_equal(result.work, 0)
        if case in ('heat', 'compression'):
            np.testing.assert_array_equal(result.grid_force[0, 1], [8, -32, 24])
        if case == 'reversal':
            for state, output in ((inputs, result), (data, reference)):
                state.update(volume_before=state['volume_after'], volume_after=state['volume_before'],
                             specific_energy=output.specific_energy, external_heat=np.zeros_like(output.work))


@pytest.mark.simulator
def test_nki_broadcast_and_active_index():
    from neuron_sim.mpm.thermal.mpm_gas_energy import kernel as gas
    from tests.support.kernel_contract_checks import simulator_only

    data = _scene('isochoric', 7)
    with simulator_only():
        result = gas.run(**dict(data, specific_heat=2., gamma=[1.5, 2.], external_heat=2.))
    np.testing.assert_array_equal(result.temperature, np.tile([4.5, 3.25], (7, 1)))
    data['node_index'][0, 0, 0] = -1
    with pytest.raises(IndexError, match='active node'):
        gas.run(**data)
