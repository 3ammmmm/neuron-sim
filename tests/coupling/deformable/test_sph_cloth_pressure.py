"""Compare both device paths to the SPH/cloth pressure reference, including consecutive dynamic frames.

Closed forms and independent particle-by-material-point quadrature.
"""

import inspect
import math
from itertools import count
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.coupling.deformable.sph_cloth_pressure.static import BINDING, STAGES
from neuron_sim.coupling.deformable.sph_cloth_pressure.reference import sph_cloth_pressure
from neuron_sim.coupling.deformable.sph_cloth_pressure import reference as numpy_ref
from tests.support import compiled
from tests.support.chip_probe import resources

EPS = 16 * np.finfo(np.float32).eps


def _build(state):
    from neuron_sim.coupling.deformable.sph_cloth_pressure import kernel as device
    from neuron_sim.runtime.conv import CAPACITY

    kernel = device.build(count=state['pos'].shape[1], node_count=state['node_pos'].shape[1],
                          **{name: state[name] for name in BINDING.reads[9:12]})
    assert kernel.reads == BINDING.reads and kernel.writes == BINDING.writes
    assert kernel.sbuf_peak <= CAPACITY
    return kernel


@pytest.fixture(scope='module')
def shared():
    return _build(scene(np.float32))


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def execute(request, monkeypatch, tmp_path):
    from nki import _config

    from neuron_sim.coupling.deformable.sph_cloth_pressure import kernel as device
    from neuron_sim.runtime.conv import CAPACITY
    from tests.support import kernel_contract_checks as _testing

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
    if request.param == 'trn2':
        compile_trn2 = compiled.namespace()['compile_trn2']
        launches = count()

    def launch(kernel, state):
        batches = []
        for args in kernel.batches(device.prepare(**state)):
            if request.param == 'nki':
                with _testing.simulator_only():
                    outputs = kernel.simulate_batch(*args)
            else:
                folder = tmp_path / str(next(launches))
                folder.mkdir()
                with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
                    neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                                 simulate_compiled=True)
                assert Path(neff).stat().st_size > 0
                report = resources(folder)
                assert report['instructions']['DMA'] == kernel.instructions['DMA']
                assert 0 < report['sbuf_bytes_per_partition'] <= CAPACITY
            for name, value in zip(BINDING.writes, outputs, strict=True):
                if name in ('pair_valid', 'bad_mass'):
                    assert value.dtype == np.int32 and np.isin(value, [0, 1]).all()
                else:
                    assert value.dtype == np.float32
            batches.append(outputs)
        assert len(batches) == (len(state['pos']) + 127) // 128
        return device.unpack(batches, state)

    return launch


def _check(actual, expected, state):
    assert tuple(actual) == expected._fields == BINDING.writes
    worst = 0.
    for name, reference in expected._asdict().items():
        value = actual[name]
        assert value.shape == reference.shape and value.dtype == reference.dtype
        if reference.dtype == bool:
            np.testing.assert_array_equal(value, reference, err_msg=name)
        else:
            truth = reference.astype(float)
            error = abs(value.astype(float) - truth) / (EPS * (1 + abs(truth)))
            ratio = error.max(initial=0.)
            assert ratio <= 1, (name, ratio)
            worst = max(worst, ratio)
    for name, load in [('vel', expected.force), ('node_vel', expected.node_force)]:
        idle = ~load.any(axis=-1) | (np.asarray(state['dt']).reshape(-1, 1) == 0)
        before = state[name].copy()
        if name == 'node_vel':
            idle |= state['fixed']
            before[state['fixed']] = 0.
        np.testing.assert_array_equal(actual[name][idle].view(np.uint32), before[idle].view(np.uint32))
    np.testing.assert_array_equal(actual['fixed_reaction'][state['fixed']], -actual['node_force'][state['fixed']])
    np.testing.assert_array_equal(actual['fixed_reaction'][~state['fixed']], 0.)
    residual = actual['force'].astype(float).sum(axis=1) + actual['node_force'].astype(float).sum(axis=1)
    scale = abs(expected.force.astype(float)).sum(axis=1) + abs(expected.node_force.astype(float)).sum(axis=1)
    assert np.all(abs(residual) <= EPS * (1 + scale))


@pytest.mark.parametrize('case', ['shared', 'fixed', 'collapsed', 'far', 'coincident', 'paused', 'invalid',
                                  'zero_surface', 'material', 'empty', 'winding', 'single', 'random', 'support'])
def test_pressure(execute, shared, case):
    count = 129 if case in ('random', 'support') else 7 if case == 'invalid' else 1
    state = scene(np.float32, count)
    if case == 'fixed':
        state['fixed'][:, 1:3] = True
        state['node_mass'][:, 1:3] = 0
    elif case == 'collapsed':
        state['node_pos'][:, 0] = [.5, .5, 0]
    elif case == 'far':
        state['pos'] += 4
    elif case == 'coincident':
        state['pos'][:, 0, 2] = 0
    elif case == 'paused':
        state['dt'] = 0.
    elif case == 'invalid':
        state['mass'][:5, 0] = [0, -1, np.nan, np.inf, -np.inf]
        state['valid'][::2, 1] = False
        state['pos'][::2, 1] = np.nan
        state['mass'][::2, 1] = np.nan
    elif case == 'zero_surface':
        state['surface_density'] = 0.
    elif case == 'material':
        state.update(reference_density=[2., 1., 3.], pressure_coefficient=[.5, 1., 2.], viscosity=0.,
                     smoothing_length=.875)
    elif case == 'empty':
        state['sample_face'] = state['sample_face'][:0]
        state['barycentric'] = state['barycentric'][:0]
    elif case == 'winding':
        state['triangles'] = state['triangles'][:, ::-1]
        state['barycentric'] = state['barycentric'][:, ::-1]
    elif case == 'single':
        state['triangles'] = state['triangles'][:1]
        state['sample_face'] = state['sample_face'][:1]
        state['barycentric'] = state['barycentric'][:1]
    elif case == 'random':
        rng = np.random.default_rng(174051)
        for name in ('pos', 'node_pos', 'vel', 'node_vel'):
            state[name] += rng.uniform(-.125, .125, state[name].shape)
        state['fixed'][::3, 2] = True
        state['valid'][::5, 0] = False
        state['dt'] = np.linspace(0, .125, count, dtype=np.float32)
    elif case == 'support':
        state['smoothing_length'] = 1.25
        state['pos'][:, 0, 2] = np.linspace(1, 1.5, count, dtype=np.float32)
    kernel = _build(state) if case in ('empty', 'winding', 'single') else shared
    expected = sph_cloth_pressure(**state)
    actual = execute(kernel, state)
    _check(actual, expected, state)
    if case == 'support':
        delta = state['pos'][:, :, None] - expected.sample_pos[:, None]
        threshold = state['smoothing_length'] ** 2
        near = abs((delta * delta).sum(axis=-1) - threshold) < EPS * (1 + threshold)
        assert 0 < near.sum() <= .01 * near.size
        np.testing.assert_array_equal(actual['pair_valid'][:, 0, 0], np.arange(count) < 64)


def test_two_frames(execute, shared):
    state = scene(np.float32, 5)
    first = execute(shared, state)
    reference = sph_cloth_pressure(**state)
    _check(first, reference, state)
    state['node_pos'][:, 3] += [.125, -.25, .625]
    state['node_pos'][::2, :, 2] += 1.25
    state['fixed'][:, 2] = True
    state['pos'][1::2, 2] = [.5, .5, .75]
    expected = sph_cloth_pressure(**dict(state, vel=reference.vel, node_vel=reference.node_vel))
    state.update(vel=first['vel'], node_vel=first['node_vel'])
    second = execute(shared, state)
    assert np.any(first['pair_valid'] != second['pair_valid']) and np.any(second['node_force'])
    _check(second, sph_cloth_pressure(**state), state)
    _check(second, expected, state)
    with pytest.raises(AssertionError, match='face_area'):
        _check(dict(second, face_area=first['face_area']), expected, state)
    with pytest.raises(AssertionError, match='node_force'):
        _check(dict(second, node_force=np.zeros_like(second['node_force'])), expected, state)


ratios = []


def check(actual, expected, dtype):
    expected = np.asarray(expected, float)
    bound = 16 * np.finfo(dtype).eps * (1 + abs(expected))
    ratio = np.max(abs(np.asarray(actual, float) - expected) / bound, initial=0.)
    if dtype == np.float32:
        ratios.append(ratio)
    assert ratio <= 1, ratio


def scene(dtype, count=1):
    def batch(values, kind=dtype):
        return np.repeat(np.array([values], kind), count, axis=0)

    return dict(
        pos=batch([[.25, .25, .25], [.625, .5, -.25], [3, 1, 0]]),
        vel=batch([[.125, 0, .25], [0, -.25, 0], [0, 0, .5]]), mass=batch([1, .75, 1]),
        fluid_density=batch([2, 1.5, 2]), valid=batch([True] * 3, bool),
        node_pos=batch([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, .25]]),
        node_vel=batch([[0, .25, 0], [.5, 0, 0], [0, 0, -.25], [0, -.125, .5]]),
        node_mass=batch([1, 2, .5, .75]), fixed=batch([False] * 4, bool),
        triangles=np.array([[0, 1, 2], [1, 3, 2]]), sample_face=np.array([0, 1, 0]),
        barycentric=np.array([[.5, .25, .25], [.25, .5, .25], [.25, .125, .625]], dtype),
        surface_density=.5, smoothing_length=1., reference_density=2., pressure_coefficient=.75,
        viscosity=.125, dt=.125,
    )


def reference(data):
    state = {name: value.astype(float) if isinstance(value, np.ndarray) and value.dtype.kind == 'f' else value
             for name, value in data.items()}
    pos, vel, mass = state['pos'], state['vel'], state['mass']
    nodes, speed, fixed = state['node_pos'], state['node_vel'], state['fixed']
    speed[fixed] = 0
    faces, owners = state['triangles'], state['sample_face']
    area = np.zeros((len(pos), len(faces)))
    normal = np.zeros((*area.shape, 3))
    share = np.zeros((len(pos), len(owners)))
    points = np.zeros((*share.shape, 3))
    motion = np.zeros_like(points)
    hit = np.zeros((*mass.shape, len(owners)), bool)
    contribution = np.zeros(hit.shape)
    radial = np.zeros((*hit.shape, 3))
    shear = np.zeros_like(radial)
    reaction = np.zeros_like(points)
    load = np.zeros_like(nodes)
    density = np.zeros_like(mass)
    pressure = np.zeros_like(mass)
    bad = state['valid'] & ~((mass > 0) & np.isfinite(mass))
    radius = state['smoothing_length']
    steps = np.broadcast_to(state['dt'], (len(pos),))
    for env, mesh in enumerate(nodes):
        for face, indices in enumerate(faces):
            first, second, third = mesh[indices]
            vector = np.cross(first, second) + np.cross(second, third) + np.cross(third, first)
            length = math.hypot(*vector)
            area[env, face] = length / 2
            if length:
                normal[env, face] = vector / length
        for sample, face in enumerate(owners):
            share[env, sample] = area[env, face] / list(owners).count(face)
            for node, weight in zip(faces[face], state['barycentric'][sample], strict=True):
                points[env, sample] += weight * mesh[node]
                motion[env, sample] += weight * speed[env, node]
        for particle, position in enumerate(pos[env]):
            index = env, particle
            if not state['valid'][index] or bad[index]:
                continue
            density[index] = state['fluid_density'][index]
            pairs = []
            for sample, point in enumerate(points[env]):
                distance = math.dist(position, point)
                effective = share[env, sample] * state['surface_density']
                if distance >= radius or not effective:
                    continue
                hit[index][sample] = True
                kernel = 315 * (radius**2 - distance**2)**3 / (64 * math.pi * radius**9)
                contribution[index][sample] = effective * kernel
                density[index] += effective * kernel
                pairs.append((sample, distance, effective))
            pressure[index] = state['pressure_coefficient'] * (density[index] - state['reference_density'])
            for sample, distance, effective in pairs:
                product = mass[index] * effective / density[index]**2
                slope = 1890 * (radius**2 - distance**2)**2 / (64 * math.pi * radius**9)
                radial[index][sample] = 2 * pressure[index] * product * slope * (position - points[env, sample])
                drag = state['viscosity'] * product * 45 * (radius - distance) / (math.pi * radius**6)
                shear[index][sample] = drag * (motion[env, sample] - state['vel'][index])
                opposite = -radial[index][sample] - shear[index][sample]
                reaction[env, sample] += opposite
                for node, weight in zip(faces[owners[sample]], state['barycentric'][sample], strict=True):
                    load[env, node] += weight * opposite
    force = radial.sum(axis=2) + shear.sum(axis=2)
    updated = vel.copy()
    active = state['valid'] & ~bad
    updated[active] += (steps[:, None, None] * force)[active] / mass[active, None]
    speed[~fixed] += (steps[:, None, None] * load)[~fixed] / state['node_mass'][~fixed, None]
    return dict(face_area=area, face_normal=normal, sample_area=share, sample_pos=points, sample_vel=motion,
                pair_valid=hit, pair_density=contribution, pair_pressure_force=radial, pair_viscosity_force=shear,
                density_increment=contribution.sum(axis=2), density=density, pressure=pressure,
                pressure_force=radial.sum(axis=2), viscosity_force=shear.sum(axis=2), force=force,
                sample_reaction=reaction, node_force=load, fixed_reaction=np.where(fixed[..., None], -load, 0),
                vel=updated, node_vel=speed, bad_mass=bad)


def verify(data):
    expected = reference(data)
    dtype = data['pos'].dtype
    result = numpy_ref.sph_cloth_pressure(**data)
    assert result._fields == BINDING.writes == tuple(expected)
    for name, target in expected.items():
        actual = getattr(result, name)
        assert actual.shape == target.shape, name
        if target.dtype == bool:
            np.testing.assert_array_equal(actual, target, strict=True)
        else:
            assert actual.dtype == dtype
            check(actual, target, dtype)
    inactive = ~expected['pair_valid']
    for field in (result.pair_density, result.pair_pressure_force, result.pair_viscosity_force):
        np.testing.assert_array_equal(field[inactive], 0)
    idle = ~expected['pair_valid'].any(axis=2)
    np.testing.assert_array_equal(result.vel[idle], data['vel'][idle])
    np.testing.assert_array_equal(result.node_vel[data['fixed']], 0)
    return result


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_single_face(dtype):
    data = scene(dtype)
    assert numpy_ref.BINDING is BINDING and STAGES == ()
    assert tuple(inspect.signature(numpy_ref.sph_cloth_pressure).parameters) == BINDING.reads
    data['valid'][:, 1:] = False
    for key in ('triangles', 'sample_face', 'barycentric'):
        data[key] = data[key][:1]
    data['viscosity'] = 0
    result = verify(data)
    np.testing.assert_array_equal(result.face_normal[0, 0], [0, 0, 1])
    excess = .25 * 315 / (64 * math.pi) * (15 / 16)**3
    push = 2 * .75 * excess / (2 + excess)**2 * excess * 6 * .25 / (15 / 16)
    check(result.force[0, 0], [0, 0, push], dtype)
    check(result.node_force[0, :, 2], -push * np.array([.5, .25, .25, 0]), dtype)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_winding(dtype):
    data = scene(dtype)
    data['triangles'] = data['triangles'][:, [0, 2, 1]]
    data['barycentric'] = data['barycentric'][:, [0, 2, 1]]
    result = verify(data)
    np.testing.assert_array_equal(result.face_normal[0, 0], [0, 0, -1])
    assert result.pair_pressure_force[0, 0, 0, 2] > 0


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('case', ['collapsed', 'far', 'empty', 'zero_mass', 'invalid', 'paused', 'coincident'])
def test_limits(dtype, case):
    data = scene(dtype)
    if case == 'collapsed':
        data['node_pos'][:, 0] = [.5, .5, 0]
    elif case == 'far':
        data['pos'] += 5
    elif case == 'empty':
        data['sample_face'] = data['sample_face'][:0]
        data['barycentric'] = data['barycentric'][:0]
    elif case == 'zero_mass':
        data['surface_density'] = 0
    elif case == 'invalid':
        data['mass'][0, 0] = 0
        data['valid'][0, 1] = False
        data['pos'][0, 1] = np.nan
    elif case == 'paused':
        data['dt'] = 0
    else:
        data['pos'][0, 0, 2] = 0
    with np.errstate(all='raise'):
        result = verify(data)
    if case == 'collapsed':
        np.testing.assert_array_equal(result.face_normal[:, 0], 0)
        assert not result.pair_valid[:, :, [0, 2]].any() and result.pair_valid[:, :, 1].any()
    elif case == 'coincident':
        np.testing.assert_array_equal(result.pair_pressure_force[0, 0, 0], 0)
        assert result.pair_viscosity_force[0, 0, 0].any()
    else:
        np.testing.assert_array_equal(result.vel, data['vel'])
        np.testing.assert_array_equal(result.node_vel, data['node_vel'])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('fixed', [False, True])
def test_momentum(dtype, fixed):
    data = scene(dtype)
    data['viscosity'] = 0
    if fixed:
        data['fixed'][:, 1] = True
        data['node_mass'][:, 1] = 0
    result = verify(data)
    assert bool(result.fixed_reaction.any()) == fixed
    fluid = data['mass'][..., None] * (result.vel.astype(float) - data['vel'])
    cloth = data['node_mass'][..., None] * (result.node_vel.astype(float) - data['node_vel'])
    support = reference(data)['fixed_reaction'] * data['dt']
    impulses = np.concatenate((fluid, cloth), axis=1)
    arms = np.concatenate((data['pos'], data['node_pos']), axis=1)
    check(impulses.sum(axis=1), support.sum(axis=1), dtype)
    check(np.cross(arms, impulses).sum(axis=1), np.cross(data['node_pos'], support).sum(axis=1), dtype)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_moving_frame(dtype):
    data = scene(dtype)
    target = reference(data)
    boost = np.array([.5, -.25, .125], dtype)
    for key in ('vel', 'node_vel'):
        data[key] += boost
    for key in ('pos', 'node_pos'):
        data[key] += [1, -2, 3]
    result = verify(data)
    for key in ('vel', 'node_vel', 'sample_vel'):
        check(getattr(result, key), target[key] + boost, dtype)
    for key in ('density', 'force', 'node_force', 'pair_viscosity_force'):
        check(getattr(result, key), target[key], dtype)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_random_pose_batch(dtype):
    rng = np.random.default_rng(74051)
    count = 129
    data = scene(dtype, count)
    rotation, _ = np.linalg.qr(rng.normal(size=(count, 3, 3)))
    rotation[:, :, 2] *= np.linalg.det(rotation)[:, None]
    shift = rng.uniform(-.5, .5, (count, 1, 3))
    data['node_pos'] += rng.uniform(-.0625, .0625, data['node_pos'].shape)
    for key in ('node_pos', 'pos', 'node_vel', 'vel'):
        data[key] = (data[key] @ rotation + (shift if 'pos' in key else 0)).astype(dtype)
    data['fixed'][::3, 2] = True
    data['valid'][::5, 0] = False
    data['dt'] = np.linspace(0, .125, count, dtype=dtype)
    result = verify(data)
    assert result.pair_valid[-1].any()
    np.testing.assert_array_equal(result.vel[0], data['vel'][0])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_support(dtype):
    data = scene(dtype, 129)
    data['smoothing_length'] = 1.25
    data['pos'][:, 0, 2] = np.linspace(1, 1.5, 129, dtype=dtype)
    distance2 = data['pos'][:, 0, 2].astype(float)**2
    threshold = data['smoothing_length']**2
    near = abs(distance2 - threshold) < 16 * np.finfo(np.float32).eps * (threshold + 1)
    assert near.sum() == 1
    result = verify(data)
    np.testing.assert_array_equal(result.pair_valid[:, 0, 0], np.arange(129) < 64)
