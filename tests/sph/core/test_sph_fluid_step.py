"""Independent directed, scalar all-pairs checks for the full SPH step, then the kernel against the reference.

The kernel cases use identical inputs and checks for NKI and lowered trn2 execution.
"""

import math
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.sph.core.sph_fluid_step.reference import sph_fluid_step
from tests.support.chip_probe import resources


def _reference_scene(dtype, nenv=1, size=4):
    rng = np.random.default_rng(1101)
    shape = (nenv, size)
    return dict(pos=rng.uniform(-0.35, 0.35, (*shape, 3)).astype(dtype),
                vel=rng.normal(size=(*shape, 3)).astype(dtype), mass=rng.uniform(0.5, 2, shape).astype(dtype),
                valid=np.ones(shape, bool), origin=dtype([0.125, -0.25, 0]), cell_size=dtype(0.25),
                smoothing_length=dtype(1), capacity=size * (size - 1) // 2 + 2,
                reference_density=rng.uniform(1, 6, shape).astype(dtype),
                pressure_coefficient=rng.uniform(0.5, 3, shape).astype(dtype), viscosity=dtype(0.25),
                external_force=rng.normal(size=(*shape, 3)).astype(dtype),
                dt=np.linspace(0.01, 0.04, nenv, dtype=dtype), eos='linear')


def _reference(pos, vel, mass, valid, origin, cell_size, smoothing_length, capacity,
               reference_density, pressure_coefficient, viscosity, external_force, dt, eos):
    """Enumerate without cells; solve separately from each particle's point of view."""
    assert eos == 'linear'
    dtype = pos.dtype.type
    radius = dtype(smoothing_length)
    radius2 = radius * radius
    norm = dtype(315 / (64 * math.pi)) / (radius2 * radius)
    laplacian = dtype(45 / math.pi) / radius**6
    rest = np.broadcast_to(dtype(reference_density), mass.shape)
    stiffness = np.broadcast_to(dtype(pressure_coefficient), mass.shape)
    applied = np.broadcast_to(dtype(external_force), pos.shape)
    steps = np.broadcast_to(dtype(dt), (len(pos),))
    bad = valid & ((mass <= 0) | ~np.isfinite(mass))
    cell = np.zeros(pos.shape, np.int64)
    ids = np.full(mass.shape, -1, np.int32)
    count = np.zeros(len(pos), np.int64)
    pair = np.full((len(pos), capacity, 2), -1, np.int32)
    weight = np.zeros(pair.shape[:2], dtype)
    pressure_pair = np.zeros((*pair.shape, 3), dtype)
    viscous_pair = np.zeros_like(pressure_pair)
    degree = np.zeros(mass.shape, np.int32)
    density, pressure = np.zeros_like(mass), np.zeros_like(mass)
    push, drag, total = (np.zeros_like(pos) for _ in range(3))
    new_pos, new_vel = pos.copy(), vel.copy()
    for env in range(len(pos)):
        particles = np.flatnonzero(valid[env] & ~bad[env]).tolist()
        points = pos[env]
        for src in particles:
            for axis in range(3):
                cell[env, src, axis] = math.floor((float(points[src, axis]) - float(origin[axis])) / float(cell_size))
        ids[env, :len(particles)] = sorted(particles, key=lambda idx: tuple(cell[env, idx]))

        edges = {}
        for left, right in combinations(particles, 2):
            offsets = [points[left, axis] - points[right, axis] for axis in range(3)]
            squared = sum(value * value for value in offsets)
            if squared < radius2:
                if count[env] < capacity:
                    pair[env, count[env]] = left, right
                    edges[left, right] = count[env], squared
                count[env] += 1

        for src in particles:
            key = env, src
            terms = [norm * mass[key]]
            for dst in particles:
                edge = tuple(sorted((src, dst)))
                if edge in edges:
                    base = 1 - edges[edge][1] / radius2
                    terms.append(norm * (base * base * base) * mass[env, dst])
            density[key] = sum(sorted(terms))
            pressure[key] = stiffness[key] * (density[key] - rest[key])

        for src in particles:
            key = env, src
            for dst in particles:
                edge = tuple(sorted((src, dst)))
                if edge not in edges:
                    continue
                slot, squared = edges[edge]
                endpoint = env, slot, edge.index(src)
                degree[key] += 1
                other = env, dst
                base = 1 - squared / radius2
                slope = (-6 * norm / radius2) * (base * base)
                coeff = sum(pressure[item] / (density[item] * density[item]) for item in (key, other))
                weight[env, slot] = laplacian * (radius - dtype(math.sqrt(squared)))
                volumes = (mass[key] / density[key]) * (mass[other] / density[other])
                for axis in range(3):
                    gradient = slope * (points[src, axis] - points[dst, axis])
                    pressure_pair[endpoint][axis] = -mass[key] * mass[other] * coeff * gradient
                    speed = vel[other][axis] - vel[key][axis]
                    viscous_pair[endpoint][axis] = viscosity * volumes * weight[env, slot] * speed
                    push[key][axis] += pressure_pair[endpoint][axis]
                    drag[key][axis] += viscous_pair[endpoint][axis]
            for axis in range(3):
                total[key][axis] = push[key][axis] + drag[key][axis] + applied[key][axis]
                new_vel[key][axis] += steps[env] * (total[key][axis] / mass[key])
                new_pos[key][axis] += steps[env] * new_vel[key][axis]
    return dict(cell=cell, particle_id=ids, count=count, overflow=count > capacity, pair=pair,
                pair_valid=pair[..., 0] >= 0, degree=degree, density=density, pressure=pressure,
                pressure_pair=pressure_pair, viscous_pair=viscous_pair, viscosity_weight=weight,
                pressure_force=push, viscous_force=drag, force=push + drag, total_force=total,
                pos=new_pos, vel=new_vel, bad_mass=bad)


def _reference_check(data):
    expected = _reference(**data)
    for value in data.values():
        if isinstance(value, np.ndarray):
            value.flags.writeable = False
    with np.errstate(all='raise'):
        result = sph_fluid_step(**data)
    for name, field in expected.items():
        assert_array_equal(result[name], field, strict=True, err_msg=name)
    return result


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv,size', [(1, 0), (1, 1), (7, 6), (129, 3)])
def test_cloud(dtype, nenv, size):
    data = _reference_scene(dtype, nenv, size)
    data['smoothing_length'] = dtype(0.75)
    data['valid'][::3, 1::2] = False
    for _ in range(4):
        result = _reference_check(data)
        data.update(pos=result['pos'], vel=result['vel'])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('capacity', [0, 2, 6, 9])
def test_capacity(dtype, capacity):
    data = _reference_scene(dtype, 3)
    data['capacity'] = capacity
    data['pos'] *= dtype(0.5)
    data['valid'][1, 3] = False
    data['valid'][2] = False
    result = _reference_check(data)
    assert_array_equal(result['count'], [6, 3, 0])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_crossing(dtype):
    data = _reference_scene(dtype, size=2)
    data.update(pos=dtype([[[-1.25, 0, 0], [0, 0.125, 0]]]), vel=dtype([[[1, 0, 0], [0, 0, 0]]]),
                dt=dtype(0.25), pressure_coefficient=dtype(0.02), viscosity=dtype(0.001), external_force=0)
    counts = []
    for _ in range(13):
        result = _reference_check(data)
        counts.append(result['count'][0])
        data.update(pos=result['pos'], vel=result['vel'])
    assert counts[:3] == [0, 0, 1]
    assert counts[-1] == 0


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_rest(dtype):
    data = _reference_scene(dtype, size=2)
    data['pos'][:] = 0
    data['pos'][0, 1, 0] = 0.5
    data['mass'][:] = 1
    data['vel'][:] = 0
    scale = dtype(315 / (64 * math.pi))
    data.update(reference_density=scale + scale * dtype(27 / 64), external_force=0)
    result = _reference_check(data)
    assert_array_equal(result['pressure'], 0)
    assert_array_equal(result['pos'], data['pos'])
    assert_array_equal(result['vel'], 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_permutation(dtype):
    data = _reference_scene(dtype, 7, 3)
    data['pos'] *= dtype(0.5)
    original = _reference_check(data)
    order = [2, 0, 1]
    for name in ('pos', 'vel', 'mass', 'valid', 'external_force', 'reference_density', 'pressure_coefficient'):
        data[name] = data[name][::-1, order]
    data['dt'] = data['dt'][::-1]
    moved = _reference_check(data)
    for name in ('density', 'pressure', 'pressure_force', 'viscous_force', 'pos', 'vel'):
        assert_array_equal(moved[name], original[name][::-1, order], strict=True)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_invalid_mass(dtype):
    data = _reference_scene(dtype, size=7)
    data['mass'][0, :5] = [0, -1, np.nan, np.inf, np.nan]
    data['valid'][0, 4] = False
    data['pos'][0, :5] = np.nan
    data['capacity'] = 1
    _reference_check(data)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('mode', ['coincident', 'boundary', 'zero_dt', 'no_drag', 'no_pressure'])
def test_force_limits(dtype, mode):
    data = _reference_scene(dtype, size=2)
    data['pos'][:] = 0
    data['pos'][0, 1, 2] = {'coincident': 0, 'boundary': 1}.get(mode, 0.5)
    if mode == 'zero_dt':
        data['dt'] = 0
    if mode == 'no_drag':
        data['viscosity'] = 0
    if mode == 'no_pressure':
        data['pressure_coefficient'] = 0
    _reference_check(data)


CASES = ('cross', 'enter', 'leave', 'isolated', 'singleton', 'coincident', 'boundary', 'zero_capacity',
         'overflow', 'full', 'mixed', 'bad_mass', 'masked_nan', 'zero_dt', 'no_pressure', 'no_viscosity',
         'rest', 'tension', 'external', 'offset', 'tail', 'independent', 'bad_env', 'material')


def _kernel_scene(case):
    nenv = 129 if case == 'tail' else 1 if case in ('cross', 'singleton', 'enter', 'leave') else 7
    size = 1 if case == 'singleton' else 4
    shape = nenv, size
    random = np.random.default_rng(111)
    pos = random.uniform(-.6, .6, (*shape, 3)).astype(np.float32)
    vel = random.uniform(-.4, .4, pos.shape).astype(np.float32)
    mass = random.uniform(.5, 1.5, shape).astype(np.float32)
    valid = np.ones(shape, bool)
    applied = random.uniform(-.5, .5, pos.shape).astype(np.float32)
    data = dict(pos=pos, vel=vel, mass=mass, valid=valid, origin=(0., 0., 0.), cell_size=.25,
                smoothing_length=1., capacity=6, reference_density=2., pressure_coefficient=.75,
                viscosity=.125, external_force=applied, dt=np.linspace(.01, .05, nenv, dtype=np.float32), eos='linear')
    if case in ('cross', 'enter', 'leave'):
        pos.fill(0)
        pos[0, :, 0] = [0., -.625 if case != 'enter' else -2., 1.375 if case != 'leave' else 3., 5.]
        mass.fill(1)
        vel.fill(0)
        applied.fill(0)
        applied[0, 0, 0] = 10.
        data['dt'] = .25
    elif case == 'isolated':
        pos[:, :, 0] = 3 * np.arange(size)
    elif case == 'coincident':
        pos[:, 1] = pos[:, 0]
    elif case == 'boundary':
        pos.fill(0)
        pos[:, :, 0] = [-1., 0., .5, 1.]
    elif case in ('zero_capacity', 'overflow', 'full'):
        pos *= .25
        data['capacity'] = {'zero_capacity': 0, 'overflow': 2, 'full': 6}[case]
    elif case == 'mixed':
        valid[:] = random.random(shape) > .4
        valid[0] = False
    elif case == 'bad_mass':
        mass[:5, 1] = [0., -1., np.nan, np.inf, -np.inf]
        valid[1, 1] = False
    elif case == 'masked_nan':
        valid[:, 1] = False
        pos[:, 1] = [np.nan, np.inf, -np.inf]
        vel[:, 1] = applied[:, 1] = np.nan
        vel[2, 0, 0] = np.inf
    elif case == 'zero_dt':
        data['dt'][::2] = 0
    elif case == 'no_pressure':
        data['pressure_coefficient'] = 0.
    elif case == 'no_viscosity':
        data['viscosity'] = 0.
    elif case == 'rest':
        vel.fill(0)
        applied.fill(0)
        data['pressure_coefficient'] = 0.
    elif case == 'tension':
        data['reference_density'] = 7.
    elif case == 'external':
        data.update(pressure_coefficient=0., viscosity=0., external_force=[1., -2., .5])
    elif case == 'offset':
        data.update(origin=(.625, -.125, .375), cell_size=.5, smoothing_length=1.25)
    elif case == 'tail':
        valid[127] = False
        mass[128, 2] = np.nan
        pos[128] *= .25
    elif case == 'independent':
        for field in (pos, vel, applied, mass, data['dt']):
            field[:] = field[0]
        pos[3] += 5
        mass[3, 0] = -1
        applied[3] *= 10
    elif case == 'bad_env':
        pos[1:5, 0, 0] = [np.nan, np.inf, -np.inf, np.nan]
        mass[4, 0] = 0
    elif case == 'material':
        data.update(reference_density=random.uniform(1., 3., shape).astype(np.float32),
                    pressure_coefficient=random.uniform(.25, 1., size).astype(np.float32))
    return data


def _kernel_check(actual, expected, data, label):
    assert actual.keys() == expected.keys()
    inactive = ~data['valid'] | expected['bad_mass']
    fixed = inactive | (np.broadcast_to(data['dt'], (len(inactive),))[:, None] == 0)
    idle = expected['degree'] == 0
    exact = dict(pos=fixed, vel=fixed | (expected['total_force'] == 0).all(axis=-1),
                 density=inactive, pressure=inactive | (np.asarray(data['pressure_coefficient']) == 0),
                 total_force=idle, viscosity_weight=expected['viscosity_weight'] == 0)
    for name in ('pressure_pair', 'viscous_pair'):
        exact[name] = (expected[name] == 0).all(axis=(2, 3))
        assert_array_equal(actual[name][:, :, 0], -actual[name][:, :, 1])
    for name in ('pressure_force', 'viscous_force', 'force'):
        exact[name] = idle | (expected[name] == 0).all(axis=-1)
    worst = (0., 'density', 0)
    for name, target in expected.items():
        value = actual[name]
        if target.dtype.kind in 'bi':
            assert_array_equal(value, target, err_msg=name)
            continue
        assert value.dtype == target.dtype == np.float32
        assert_array_equal(value[exact[name]], target[exact[name]], strict=True, err_msg=name)
        finite = np.isfinite(target)
        assert_array_equal(np.isfinite(value), finite, err_msg=name)
        assert_array_equal(value[~finite], target[~finite], strict=True, err_msg=name)
        ref = target[finite].astype(np.float64)
        ratio = np.zeros(target.shape, np.float64)
        ratio[finite] = np.abs(value[finite] - ref) / (1 + np.abs(ref))
        if ratio.size and ratio.max() > worst[0]:
            worst = ratio.max(), name, np.unravel_index(ratio.argmax(), ratio.shape)[0]
    report = f'{label} ratio={worst[0]:.12g} field={worst[1]} env={worst[2]}'
    assert worst[0] <= 16 * np.finfo(np.float32).eps, report


def _exercise(case, launch):
    from neuron_sim.runtime.conv import CAPACITY
    from neuron_sim.sph.core.sph_fluid_step.kernel import bind

    state = _kernel_scene(case)
    reference = state.copy()
    leaf, data = bind(**state)
    assert 0 < leaf.sbuf_peak <= CAPACITY
    assert leaf.instructions['DMA'] == len(leaf.reads) + len(leaf.output_names)
    for frame in range(2 if case in ('cross', 'enter', 'leave', 'independent', 'tail') else 1):
        batches = [launch(leaf, args, frame, batch) for batch, args in enumerate(leaf.batches(data))]
        physical = dict(zip(leaf.output_names, zip(*batches, strict=True), strict=True))
        bad = np.zeros(data.nenv, bool)
        if case == 'bad_env':
            bad[1:4] = True
            reference['pos'] = reference['pos'].copy()
            reference['pos'][bad] = 0
        assert_array_equal(np.concatenate(physical.pop('bad_env')).reshape(-1)[:data.nenv], bad)
        with np.errstate(invalid='ignore'):
            expected = sph_fluid_step(**reference)
        actual = {}
        for name, target in expected.items():
            dtype = np.int32 if target.dtype.kind in 'bi' else np.float32
            if not target.size:
                assert name not in physical
                actual[name] = np.empty(target.shape, dtype)
                continue
            parts = physical.pop(name)
            assert all(tile.shape[:2] == (128, 1) and tile.dtype == dtype for tile in parts)
            actual[name] = np.concatenate(parts).reshape(-1, *target.shape[1:])[:data.nenv]
        assert not physical
        if case == 'bad_env':
            for outputs in (actual, expected):
                for name in outputs:
                    outputs[name] = outputs[name][~bad]
            reference.update(valid=data.valid[~bad], dt=data.dt[~bad])
        _kernel_check(actual, expected, reference, f'{case} frame={frame}')
        if case in ('cross', 'enter', 'leave'):
            assert actual['count'][0] == int(case != ('enter' if frame == 0 else 'leave'))
            assert actual['cell'][0, 0, 0] == 2 * frame
            if actual['count'][0]:
                assert_array_equal(actual['pair'][0, 0], [0, 1 + frame])
        if case == 'independent':
            for value in actual.values():
                assert_array_equal(value[:3], value[4:])
        data.pos, data.vel = actual['pos'], actual['vel']
        reference.update(pos=expected['pos'], vel=expected['vel'])


@pytest.mark.simulator
@pytest.mark.parametrize('case', CASES)
def test_level1(case):
    _exercise(case, lambda leaf, args, frame, batch: leaf.simulate_batch(*args))


@pytest.mark.compiled
@pytest.mark.parametrize('case', CASES)
def test_level2(case, tmp_path, monkeypatch):
    from nki import _config

    from neuron_sim.runtime.conv import CAPACITY
    from tests.support import compiled

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    compiler = compiled.namespace()['compile_trn2']

    def launch(leaf, args, frame, batch):
        folder = tmp_path / f'{frame}-{batch}'
        folder.mkdir()
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
            neff, outputs = compiler(leaf.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert neff and Path(neff).stat().st_size > 0
        stats = resources(folder)
        assert 0 < stats['sbuf_bytes_per_partition'] <= CAPACITY
        return outputs

    _exercise(case, launch)


@pytest.mark.simulator
@pytest.mark.parametrize('case', ['zero_capacity', 'material', 'bad_env'])
def test_level1_array(case):
    from neuron_sim.sph.core.sph_fluid_step.kernel import run

    state = _kernel_scene(case)
    if case == 'bad_env':
        with pytest.raises(ValueError, match='finite active positions'):
            run(**state)
        return
    expected = sph_fluid_step(**state)
    actual = run(**state, G=2)
    assert all(actual[name].dtype == target.dtype for name, target in expected.items())
    _kernel_check(actual, expected, state, case)
