"""Analytic hydrostatics and independent directed-neighbor integration.

Compare every physical stage of the two NKI execution paths with the reference.
"""

import math
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.sph.core.sph_hydrostatic_balance.reference import sph_hydrostatic_balance
from neuron_sim.sph.core.sph_hydrostatic_balance.reference import sph_hydrostatic_balance as reference
from tests.support import compiled as compiled_support


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _column(dtype, size=6, nenv=1):
    shape = nenv, size
    pos = np.zeros((*shape, 3), dtype)
    pos[..., 2] = 1 - np.arange(size) / 4
    return dict(pos=pos, vel=np.zeros_like(pos), mass=np.full(shape, 0.25, dtype),
                valid=np.ones(shape, bool), density=np.full(shape, 2, dtype),
                pressure=16 * (1 - pos[..., 2]), reference_density=dtype(2),
                gravity=np.array([0, 0, -8], dtype), free_surface=np.array([0, 0, 1], dtype),
                smoothing_length=dtype(0.875), dt=dtype(0.03125))


def _reference(pos, vel, mass, valid, density, pressure, reference_density,
               gravity, free_surface, smoothing_length, dt):
    nenv, size = mass.shape
    radius = float(smoothing_length)
    pairs = np.full((nenv, size * (size - 1) // 2, 2), -1, np.int32)
    pair_force = np.zeros((*pairs.shape, 3))
    degree = np.zeros(mass.shape, np.int32)
    bad = valid & ((mass <= 0) | ~np.isfinite(mass))
    active = np.zeros_like(valid)
    background = np.zeros(mass.shape)
    residual = np.zeros(mass.shape)
    force = np.zeros(pos.shape)
    buoyancy = np.zeros(pos.shape)
    acceleration = np.zeros(pos.shape)
    new_pos, new_vel = pos.copy(), vel.copy()
    near, comparisons = 0, 0
    for env in range(nenv):
        field = np.broadcast_to(gravity, (nenv, 3))[env]
        plane = np.broadcast_to(free_surface, (nenv, 3))[env]
        rho0 = np.broadcast_to(reference_density, (nenv,))[env]
        step = np.broadcast_to(dt, (nenv,))[env]
        for particle in range(size):
            row = env, particle
            samples = (*pos[row], *vel[row], density[row], pressure[row])
            if not valid[row] or bad[row] or not all(map(math.isfinite, samples)) or density[row] <= 0:
                continue
            active[row] = True
            background[row] = rho0 * (field @ pos[row] - field @ plane)
            residual[row] = pressure[row] - background[row]
            buoyancy[row] = field - rho0 * field / density[row]

        slots = {}
        for first in np.flatnonzero(active[env]):
            row = env, first
            for second in np.flatnonzero(active[env]):
                other = env, second
                displacement = pos[other] - pos[row]
                distance2 = displacement @ displacement
                if first < second:
                    comparisons += 1
                    near += int(abs(distance2 - radius**2) < 16 * np.finfo(np.float32).eps * (1 + radius**2))
                if first == second or distance2 >= radius**2:
                    continue
                degree[row] += 1
                if first < second:
                    slots[first, second] = len(slots)
                    pairs[env, slots[first, second]] = first, second
                slot = slots[min(first, second), max(first, second)]
                derivative = 945 * (radius**2 - distance2)**2 / (32 * math.pi * radius**9)
                terms = residual[row] / density[row]**2 + residual[other] / density[other]**2
                contribution = -derivative * terms * mass[other] * displacement
                pair_force[env, slot, int(first > second)] = mass[row] * contribution
                force[row] += mass[row] * contribution
                acceleration[row] += contribution
            acceleration[row] += buoyancy[row]
            new_vel[row] += step * acceleration[row]
            new_pos[row] += step * new_vel[row]
    assert near <= 0.01 * comparisons
    return dict(background_pressure=background, perturbation_pressure=residual, buoyancy_acc=buoyancy,
                pair=pairs, pair_valid=pairs[..., 0] != -1, pair_force=pair_force, degree=degree,
                perturbation_force=force, acceleration=acceleration, pos=new_pos, vel=new_vel,
                active=active, bad_mass=bad)


def _check(data):
    expected = _reference(**{key: np.asarray(value, np.float64) if key != 'valid' else value
                             for key, value in data.items()})
    actual = sph_hydrostatic_balance(**data)
    dtype = data['pos'].dtype
    peak = 0.0
    for key, target in expected.items():
        value = actual[key]
        if target.dtype.kind != 'f':
            np.testing.assert_array_equal(value, target, strict=True)
            continue
        assert value.dtype == dtype and value.shape == target.shape
        finite = np.isfinite(target)
        np.testing.assert_array_equal(value[~finite], target[~finite])
        error = np.abs(value[finite] - target[finite])
        ratio = error / (16 * np.finfo(dtype).eps * (1 + np.abs(target[finite])))
        assert np.all(ratio <= 1), (key, ratio.max())
        peak = max(peak, ratio.max(initial=0))
    for key in ('pos', 'vel'):
        frozen = ~expected['active'] | (np.broadcast_to(data['dt'], (len(data['pos']),))[:, None] == 0)
        np.testing.assert_array_equal(actual[key][frozen], data[key][frozen])
    return actual


@pytest.mark.parametrize('size', [1, 3, 17])
def test_rest_column(dtype, size):
    data = _column(dtype, size)
    for _ in range(5):
        result = _check(data)
        np.testing.assert_array_equal(result['background_pressure'], data['pressure'])
        for key in ('perturbation_pressure', 'pair_force', 'acceleration', 'vel'):
            np.testing.assert_array_equal(result[key], 0)
        np.testing.assert_array_equal(result['pos'], data['pos'])
        data.update(pos=result['pos'], vel=result['vel'])


def test_tilted_plane(dtype):
    data = _column(dtype, 4)
    data['gravity'][:] = [2, -3, -4]
    data['free_surface'][:] = [1, -1, 2]
    data['pos'][0] = [[1, -1, 2], [1.375, -0.75, 2], [1.25, -1.5, 1.75], [1, -1, 2.25]]
    data['pressure'][0] = [0, 0, 6, -2]
    result = _check(data)
    np.testing.assert_array_equal(result['acceleration'], 0)


def test_density_contrast(dtype):
    data = _column(dtype, 3)
    data['density'][0] = [1, 2, 4]
    result = _check(data)
    np.testing.assert_array_equal(result['acceleration'][0, :, 2], [8, 0, -4])
    np.testing.assert_array_equal(result['perturbation_force'], 0)


@pytest.mark.parametrize('sign', [-1, 1])
def test_pressure_pulse(dtype, sign):
    data = _column(dtype)
    data['pressure'][0, 2] += sign * 0.5
    data['mass'][0, 1] *= 3
    result = _check(data)
    assert sign * result['vel'][0, 1, 2] > 0 > sign * result['vel'][0, 3, 2]


def test_zero_gravity_full_cloud(dtype):
    data = _column(dtype, 4)
    data['gravity'][:] = 0
    data['pos'][0, 1] = data['pos'][0, 0]
    data['pressure'][0] = [-1, 0.25, 1, 0]
    result = _check(data)
    assert result['pair_valid'].all()
    np.testing.assert_array_equal(result['pair_force'][0, 0], 0)
    np.testing.assert_array_equal(result['perturbation_pressure'], data['pressure'])
    assert np.any(result['acceleration'])


def test_invalid_particles(dtype):
    data = _column(dtype, 10)
    data['mass'][0, :4] = [0, -1, np.inf, np.nan]
    data['valid'][0, 3] = False
    data['density'][0, 4:6] = [0, np.nan]
    data['pressure'][0, 6] = np.inf
    data['pos'][0, 7, 0] = np.nan
    data['vel'][:] = 1
    data['pressure'][0, 8] += 1
    result = _check(data)
    assert result['pair_valid'].sum() == 1


def test_rebuild_after_drift(dtype):
    data = _column(dtype, 2)
    data['pos'][0, 1, 0] = 1
    data['vel'][0, 1, 0] = -2
    data['dt'] = dtype(0.25)
    data['pressure'][0, 0] = 1
    first = _check(data)
    assert not first['pair_valid'].any()
    data.update(pos=first['pos'], vel=first['vel'])
    second = _check(data)
    assert second['pair_valid'].all() and np.any(second['acceleration'])


def test_support_boundary(dtype):
    data = _column(dtype, 16)
    data['pos'][0, :, 0] = 2 * np.arange(16)
    data['pos'][0, :3] = [[0, 0, 1], [0.875, 0, 1], [0.5, 0, 1]]
    result = _check(data)
    np.testing.assert_array_equal(result['pair'][0, :2], [[0, 2], [1, 2]])


def test_oblique_moving_fluid(dtype):
    data = _column(dtype, 5)
    data['gravity'][:] = [0.73, -0.2, -1.31]
    data['free_surface'][:] = [0.1, 0.07, 1.12]
    data['pos'][0, :, 0] = [0.1, 0.23, -0.25, -0.17, 0.09]
    data['density'][0] = [1.84, 2.15, 1.9, 2.2, 1.99]
    data['pressure'][0] = [0.48, 1.2, 0.95, 1.8, 2.85]
    data['vel'][:] = [0.1, -0.3, 0.7]
    data['dt'] = dtype(0.03)
    _check(data)


@pytest.mark.parametrize(('name', 'value'), [('dt', -1), ('gravity', 1), ('reference_density', 0),
                                             ('smoothing_length', np.nan), ('free_surface', [1, 2])])
def test_invalid_parameters(dtype, name, value):
    data = _column(dtype)
    data[name] = value
    with pytest.raises(ValueError):
        sph_hydrostatic_balance(**data)


@pytest.mark.parametrize('nenv', [1, 129])
def test_combined_batch(dtype, nenv):
    rng = np.random.default_rng(640)
    data = _column(dtype, 8, nenv)
    for name in ('pos', 'vel', 'mass', 'density', 'pressure'):
        values = data[name]
        values += rng.integers(-3, 4, values.shape) / 32
    data['gravity'] = rng.integers(-4, 5, (nenv, 3)).astype(dtype) / 4
    data['gravity'][:, 2] -= 8
    data['free_surface'] = rng.integers(-4, 5, (nenv, 3)).astype(dtype) / 32
    data['free_surface'][:, 2] += 1
    data['reference_density'] = rng.integers(14, 19, nenv).astype(dtype) / 8
    data['dt'] = (np.arange(nenv, dtype=dtype) + 1) % 5 / 128
    data['valid'][1::3, ::2] = False
    data['valid'][2::11] = False
    data['smoothing_length'] = dtype(1.1)
    result = _check(data)
    assert np.any(result['buoyancy_acc']) and np.any(result['perturbation_force'])


TOL = 16 * np.finfo(np.float32).eps


def _case(name, nenv):
    size = 1 if name == 'isolated' else 4
    shape = nenv, size
    pos = np.zeros((*shape, 3), np.float32)
    pos[:, :, 2] = .25 - np.arange(size) * .25
    data = dict(pos=pos, vel=np.zeros_like(pos), mass=np.ones(shape, np.float32), valid=np.ones(shape, bool),
                density=np.full(shape, 2., np.float32), pressure=-16 * pos[:, :, 2], reference_density=2.,
                gravity=[0., 0., -8.], free_surface=[0., 0., 0.], smoothing_length=.875, dt=.03125)
    if name == 'tilted':
        pos[:] = [[.5, -.25, .25], [.25, 0., 0.], [.5, .25, 0.], [.25, .125, -.25]]
        data.update(gravity=[2., -3., -4.], free_surface=[.25, 0., 0.])
        data['pressure'][:] = [.5, 0., -.5, 1.25]
    elif name == 'pulse':
        data['pressure'][:, 1] -= .75
        data['mass'][:, 2] = 1.75
    elif name == 'isolated':
        data['density'][:, 0] = np.linspace(1., 3., nenv)
    elif name == 'zero_gravity':
        data['gravity'] = [0., 0., 0.]
        pos[:, 1] = pos[:, 0]
        data['pressure'][:] = [-1., .25, .75, 1.]
    elif name == 'invalid':
        data['valid'][0, 1] = False
        data['mass'][:3, 1] = [np.nan, -1., np.inf]
        data['density'][3, 1] = np.nan
        data['pressure'][4, 1] = np.inf
        pos[5, 1, 0] = np.nan
        data['vel'][6, 1, 1] = -np.inf
        data['pressure'][:, 2] += .5
        data['vel'][:, :, 2] = .25
    elif name == 'frozen':
        data['dt'] = 0.
        data['vel'][:] = [.1, -.2, .3]
        data['pressure'][:, 1] += 1.
    elif name == 'sparse':
        pos[:, 1, 0] = 2.
        pos[0, 1] = [.875, 0., .25]
        data['pressure'][:, 3] += .5
    elif name == 'mixed':
        rng = np.random.default_rng(164)
        for key in ('pos', 'vel', 'mass', 'density', 'pressure'):
            data[key] += rng.uniform(-.11, .11, data[key].shape).astype(np.float32)
        data.update(gravity=rng.uniform(-3., 3., (nenv, 3)).astype(np.float32),
                    free_surface=rng.uniform(-.3, .3, (nenv, 3)).astype(np.float32),
                    reference_density=rng.uniform(1., 3., nenv).astype(np.float32),
                    dt=np.arange(nenv, dtype=np.float32) % 5 / 128, smoothing_length=1.1)
        data['valid'][1::3, 1::2] = False
        data['valid'][2::11] = False
    return data


def _kernel_check(actual, data):
    expected = reference(**data)
    assert actual.keys() == expected.keys()
    active = expected['active']
    first, second = np.triu_indices(active.shape[1], 1)
    distance = np.sum((data['pos'][:, first] - data['pos'][:, second]) ** 2, axis=-1)
    cutoff = np.float32(data['smoothing_length']) ** 2
    near = np.count_nonzero(active[:, first] & active[:, second] & (abs(distance - cutoff) < TOL * (cutoff + 1)))
    assert near * 100 <= distance.size
    contributions = np.zeros_like(data['pos'], np.float64)
    env, slot = np.nonzero(expected['pair_valid'])
    for side in range(2):
        particles = expected['pair'][env, slot, side]
        np.add.at(contributions, (env, particles), abs(expected['pair_force'][env, slot, side]))
    scales = {'perturbation_force': contributions,
              'perturbation_pressure': abs(data['pressure'].astype(float)) + abs(expected['background_pressure']),
              'acceleration': abs(expected['buoyancy_acc']) + abs(expected['perturbation_force'].astype(float)) /
              np.where(active, data['mass'], 1.)[:, :, None]}
    worst = (0., '', 0)
    for name, target in expected.items():
        value = actual[name]
        assert value.shape == target.shape and value.dtype == target.dtype
        if target.dtype != np.float32:
            np.testing.assert_array_equal(value, target, err_msg=name)
            continue
        finite = np.isfinite(target)
        np.testing.assert_array_equal(value[~finite], target[~finite])
        error = np.zeros_like(target, np.float64)
        error[finite] = abs(value[finite].astype(float) - target[finite])
        scale = scales.get(name, abs(target.astype(float)))
        ratio = error / (TOL * (np.where(finite, scale, 0.) + 1.))
        if ratio.size:
            index = np.unravel_index(ratio.argmax(), ratio.shape)
            worst = max(worst, (float(ratio[index]), name, int(index[0])))
            assert ratio[index] <= 1., (name, index, value[index], target[index], ratio[index])
    frozen = ~active | (np.broadcast_to(data['dt'], (len(active),))[:, None] == 0)
    for name in ('pos', 'vel'):
        np.testing.assert_array_equal(actual[name][frozen].view(np.uint32), data[name][frozen].view(np.uint32))
    np.testing.assert_array_equal(actual['pair_force'][:, :, 0], -actual['pair_force'][:, :, 1])


@pytest.fixture(params=['nki', 'trn2'])
def launch(request, tmp_path, monkeypatch):
    if request.param == 'nki':
        return lambda leaf, args: leaf.simulate_batch(*args)
    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
    compiler = compiled_support.fresh()

    def compiled(leaf, args):
        folder = tmp_path / str(len(list(tmp_path.iterdir())))
        folder.mkdir()
        neff, outputs = compiler.compile_trn2(leaf.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        counts = compiler.instruction_counts(folder)
        assert Path(neff).stat().st_size and counts['COPY_PREDICATED'] and counts['RECIPROCAL']
        return outputs

    return compiled


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize(('name', 'nenv'), [('rest', 1), ('tilted', 7), ('pulse', 1), ('zero_gravity', 7),
                                          ('invalid', 7), ('isolated', 7), ('frozen', 1), ('sparse', 19),
                                          ('mixed', 129), ('switch', 1)])
def test_balance(launch, name, nenv):
    from neuron_sim.sph.core.sph_hydrostatic_balance import kernel

    data = _case(name, nenv)
    size = data['pos'].shape[1]
    leaf = kernel.build(size)
    for step in range(2 if name == 'switch' else 1):
        if step:
            data.update(gravity=[1., -.5, -4.], reference_density=1.5)
        batches = [launch(leaf, args) for args in leaf.batches(kernel.pack(**data))]
        assert len(batches) == (nenv + 127) // 128
        for batch in batches:
            for key, value in zip(leaf.writes, batch, strict=True):
                if key in ('active', 'bad_mass', 'pair_valid'):
                    assert value.dtype == np.int32 and np.isin(value, (0, 1)).all()
        actual = kernel.unpack(batches, nenv, size)
        _kernel_check(actual, data)
        if name in ('rest', 'tilted', 'switch') and not step:
            for field in ('perturbation_pressure', 'pair_force', 'acceleration', 'vel'):
                np.testing.assert_array_equal(actual[field], 0.)
            np.testing.assert_array_equal(actual['pos'], data['pos'])
        if name in ('pulse', 'zero_gravity', 'mixed') or step:
            assert np.any(actual['perturbation_force']) and np.any(actual['vel'] != data['vel'])


@pytest.mark.simulator
def test_nki_drift_rebuild(monkeypatch):
    from neuron_sim.sph.core.sph_hydrostatic_balance import kernel

    data = _case('rest', 7)
    data['pos'][:, 1, 0] = 1.
    data['vel'][:, 1, 0] = -2.
    data['dt'] = .25
    data['pressure'][:, 0] += 1.
    launches = []
    simulate = kernel.conv.Kernel.simulate_batch

    def observe(leaf, *args):
        launches.append(leaf.segment)
        return simulate(leaf, *args)

    monkeypatch.setattr(kernel.conv.Kernel, 'simulate_batch', observe)
    for degree in (0, 3):
        result = kernel.sph_hydrostatic_balance(**data)
        _kernel_check(result, data)
        np.testing.assert_array_equal(result['degree'][:, 1], degree)
        data.update(pos=result['pos'], vel=result['vel'])
    assert launches == ['sph_hydrostatic_balance'] * 2


@pytest.mark.simulator
def test_nki_reject_reversed_force(monkeypatch):
    from neuron_sim.sph.core.sph_hydrostatic_balance import kernel

    data = _case('pulse', 1)
    original = kernel._pairs

    def reversed_force(cx, *args):
        total = original(cx, *args)
        cx.issue('neg', total, total)
        return total

    monkeypatch.setattr(kernel, '_pairs', reversed_force)
    actual = kernel.sph_hydrostatic_balance(**data)
    with pytest.raises(AssertionError, match='perturbation_force'):
        _kernel_check(actual, data)
