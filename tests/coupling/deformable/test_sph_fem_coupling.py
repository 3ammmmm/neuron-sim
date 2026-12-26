"""Exercise the same moving-boundary scenes in NKI and the trn2 instruction simulator.

Independent dense shape matrix and all-pairs SPH equations.
"""

from collections import Counter
from itertools import combinations
from itertools import count as counter
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.coupling.deformable.sph_fem_coupling.reference import sph_fem_coupling as numpy_ref
from neuron_sim.coupling.deformable.sph_fem_coupling.reference import sph_fem_coupling
from tests.support import compiled as compile_support

STATE = ('pos', 'vel', 'position', 'velocity')
CASES = ('surface', 'deformation', 'degenerate', 'loads', 'disabled', 'neighbors', 'two_steps', 'tail',
         'no_samples', 'no_fluid')


def scene(case):
    nenv = {'surface': 1, 'tail': 129}.get(case, 7)
    env = np.arange(nenv, dtype=np.float32)

    def batch(values):
        return np.repeat(np.asarray(values, np.float32)[None], nenv, axis=0)

    reference = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, -1]], np.float32)
    position = batch(reference)
    position[:, 3, 0] += env / 512
    position[:, 4, 1] -= env / 256
    pos = batch([[.25, .125, .25], [.375, .25, -.125], [2, 2, 2]])
    pos[:, 1, 0] += env / 1024
    data = dict(pos=pos, vel=batch([[0, .25, 0], [.125, 0, 0], [0, .5, -.25]]),
                mass=batch([.75, 1, .5]), valid=np.ones((nenv, 3), bool), reference=reference,
                tets=np.array([[3, 1, 0, 2], [2, 4, 0, 1]]), position=position,
                velocity=batch([[0, 0, 0], [0, .25, 0], [0, 0, -.25], [.5, 0, 0], [0, -.5, .125]]),
                inv_mass=batch([1, 2, .5, .25, 1.5]), fixed=np.zeros((nenv, 5), bool),
                faces=np.array([[3, 0, 1], [1, 2, 0], [2, 1, 4], [0, 1, 3]]),
                weights=np.array([[.25, .625, .125], [.25, .25, .5], [.125, .375, .5], [.25, .625, .125]], np.float32),
                boundary_mass=batch([.5, 40, .375, .25]), smoothing_length=1., reference_density=1.,
                pressure_coefficient=.75, viscosity=.125, dt=(1 + env % 4) / 64)
    if case == 'deformation':
        position[::2, 3] = position[::2, 0]
        position[1::2, 4, 2] = .5
        data['velocity'][:, 1, 0] = env / 4
    elif case == 'degenerate':
        data['tets'] = np.array([[3, 1, 0, 2], [3, 1, 0, 4]])
        for name in ('pos', 'vel', 'mass', 'valid'):
            data[name] = data[name][:, :1]
        data['reference_density'] = 100.
        data['pressure_coefficient'] = .25
    elif case == 'loads':
        data['fixed'][::2, [1, 4]] = True
        data['element_force'] = np.arange(168, dtype=np.float32).reshape(7, 2, 4, 3) / 128
        data['element_valid'] = np.arange(14).reshape(7, 2) % 3 != 0
        data['element_force'][~data['element_valid']] = np.nan
        data.update(node_force=[0, 0, -.5], external_force=[.25, -.125, 0])
        data['dt'][1] = 0
    elif case == 'disabled':
        data['mass'][:4, 0] = [0, -1, np.nan, np.inf]
        data['valid'][2:, 1] = False
        data['mass'][2:, 1] = np.nan
        data['reference_density'] = 3.
    elif case == 'neighbors':
        pos[::2, 1] += 4
        pos[1::2, 2] = [.125, 0, .25]
        pos[-1] += 8
        data['smoothing_length'] = .875
    elif case == 'two_steps':
        data['vel'][:, 2] = [-12, -12, -12]
        data['dt'][:] = .125
    elif case == 'no_samples':
        data['faces'] = data['faces'][:0]
        data['weights'] = data['weights'][:0]
        data['boundary_mass'] = data['boundary_mass'][:, :0]
    elif case == 'no_fluid':
        for name in ('pos', 'vel', 'mass', 'valid'):
            data[name] = data[name][:, :0]
    return data


def compare(actual, expected, data):
    assert actual.keys() == expected.keys()
    worst = (0., '')
    for name, target in expected.items():
        value = actual[name]
        assert value.shape == target.shape and value.dtype == target.dtype, name
        if target.dtype == bool:
            assert_array_equal(value, target)
            continue
        assert target.dtype == np.float32
        assert_array_equal(np.isfinite(value), np.isfinite(target))
        finite = np.isfinite(target)
        assert_array_equal(value[~finite], target[~finite])
        reference = target[finite].astype(np.float64)
        bound = 16 * np.finfo(np.float32).eps * (1 + abs(reference))
        ratio = (abs(value[finite] - reference) / bound).max(initial=0.)
        worst = max(worst, (ratio, name))
        assert ratio <= 1, (name, ratio)
    for name in STATE:
        frozen = (data['fixed'] if name in STATE[2:] else ~data['valid'] | expected['bad_mass'])
        frozen = frozen | (data['dt'][:, None] == 0)
        assert_array_equal(actual[name][frozen].view(np.uint32), data[name][frozen].view(np.uint32))
    for name in ('boundary_pos', 'boundary_vel', 'reaction'):
        assert_array_equal(actual[name][~expected['boundary_valid']], 0)
    for name in ('boundary_density', 'boundary_pressure_force', 'boundary_viscosity_force', 'reaction', 'feedback'):
        assert_array_equal(actual[name][expected[name] == 0], 0)


def exercise(case, launch):
    data = scene(case)
    expected = numpy_ref(**data)
    actual = launch(data)
    compare(actual, expected, data)
    if case == 'surface':
        assert_array_equal(actual['boundary_valid'][0], [True, False, True, True])
        assert np.all(np.linalg.norm(actual['feedback'], axis=-1) > 0)
        assert actual['boundary_viscosity_force'].any() and actual['boundary_pressure_force'].any()
    elif case == 'deformation':
        assert_array_equal(actual['boundary_valid'][:, 0], np.arange(7) % 2 == 1)
    elif case == 'degenerate':
        assert_array_equal(actual['boundary_valid'][0], [True, True, False, True])
        assert np.all(actual['pressure'] < 0)
    elif case == 'loads':
        assert actual['feedback'][data['fixed']].any()
    elif case == 'neighbors':
        assert_array_equal(actual['feedback'][-1], 0)
        assert actual['boundary_density'][1, 2] > 0
    elif case == 'tail':
        assert not np.array_equal(actual['feedback'][0], actual['feedback'][-1])
    elif case == 'two_steps':
        assert_array_equal(actual['boundary_density'][:, 2], 0)
        data.update({name: expected[name] for name in STATE})
        following = launch({**data, **{name: actual[name] for name in STATE}})
        compare(following, numpy_ref(**data), data)
        assert np.all(following['boundary_density'][:, 2] > 0)
        assert not np.array_equal(actual['boundary_pos'], following['boundary_pos'])


@pytest.mark.simulator
@pytest.mark.parametrize('case', CASES)
def test_level1(case):
    from neuron_sim.coupling.deformable.sph_fem_coupling import kernel as device
    from tests.support.kernel_contract_checks import simulator_only

    def launch(data):
        with simulator_only():
            return device.sph_fem_coupling(**data)

    exercise(case, launch)


@pytest.mark.compiled
@pytest.mark.parametrize('case', CASES)
def test_level2(case, tmp_path):
    from neuron_sim.coupling.deformable.sph_fem_coupling import kernel as device

    compile_trn2 = compile_support.namespace()['compile_trn2']
    initial = scene(case)
    count = initial['pos'].shape[1]
    program = device.build(initial['reference'], initial['tets'], initial['faces'], count, initial['smoothing_length'])
    launches = counter()
    if case == 'surface':
        report = program.compile()
        assert Path(report['neff']).stat().st_size > 0

    def launch(data):
        inputs = device.prepare(**data)
        batches = []
        for args in program.batches(inputs):
            folder = tmp_path / str(next(launches))
            folder.mkdir()
            neff, outputs = compile_trn2(program.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            log = (folder / 'log-neuron-cc.txt').read_text()
            assert '--target trn2' in log and '--lnc 1' in log and 'bir_sim finished' in log
            for name, tile in zip(program.writes, outputs, strict=True):
                assert tile.shape[:2] == (128, 1)
                if name in ('boundary_valid', 'bad_mass'):
                    assert tile.dtype == np.int32 and np.isin(tile, [0, 1]).all()
                else:
                    assert tile.dtype == np.float32
            batches.append(outputs)
        assert len(batches) == (inputs.nenv + 127) // 128
        results = [np.concatenate(parts) for parts in zip(*batches, strict=True)]
        return device.unpack(results, inputs.nenv, count, len(data['faces']), len(data['reference']))

    exercise(case, launch)


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def reference_scene(dtype, nenv=1):
    def batch(values):
        return np.repeat(np.array(values, dtype=dtype)[None], nenv, axis=0)

    reference = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, -1]], dtype=dtype)
    position = batch(reference)
    position[:, 3, 0] = np.arange(nenv) / 256
    velocity = batch([[0, 0, 0], [0, .25, 0], [0, 0, -.25], [.5, 0, 0], [0, -.5, .125]])
    pos = batch([[.25, .125, .25], [.375, .25, -.125], [2, 2, 2]])
    pos[:, 0, 1] += np.arange(nenv, dtype=dtype) / 512
    return dict(pos=pos, vel=batch([[0, .25, 0], [.125, 0, 0], [0, 0, -.25]]),
                mass=batch([.75, 1, .5]), valid=np.ones((nenv, 3), bool),
                reference=reference, tets=np.array([[3, 1, 0, 2], [2, 4, 0, 1]]), position=position,
                velocity=velocity, inv_mass=batch([1, 2, .5, .25, 1.5]), fixed=np.zeros((nenv, 5), bool),
                faces=np.array([[3, 0, 1], [1, 2, 0], [2, 1, 4], [0, 2, 1], [0, 1, 3]]),
                weights=batch([[.25, .625, .125], [.25, .25, .5], [.125, .375, .5],
                               [.5, .25, .25], [.25, .625, .125]])[0],
                boundary_mass=batch([.5, 4, .375, 8, .25]), smoothing_length=1., reference_density=1.,
                pressure_coefficient=.75, viscosity=.125, dt=(1 + np.arange(nenv, dtype=dtype) % 4) / 64)


def reference_step(data):
    def real(name):
        return np.asarray(data[name], dtype=np.float64)

    nodes, speeds = real('position'), real('velocity')
    pos, vel, mass = real('pos'), real('vel'), real('mass')
    active = data['valid'] & (mass > 0) & np.isfinite(mass)
    mass = np.where(active, mass, 0)
    owners = Counter(frozenset(face) for tet in data['tets'] for face in combinations(tet, 3))
    shape = np.zeros((len(nodes), len(data['faces']), nodes.shape[1]))
    for row, face in enumerate(data['faces']):
        if owners[frozenset(face)] == 1:
            first, second, third = nodes[:, face].transpose(1, 0, 2)
            live = np.any(np.cross(second - first, third - first) != 0, axis=1)
            shape[:, row, face] = live[:, None] * data['weights'][row]
    enabled = shape.any(axis=2)
    point, speed = shape @ nodes, shape @ speeds
    sample_mass = real('boundary_mass') * enabled
    radius = data['smoothing_length']
    delta = pos[:, :, None] - np.concatenate((pos, point), axis=1)[:, None]
    distance = np.linalg.norm(delta, axis=-1)
    gap = np.maximum(radius**2 - distance**2, 0)
    coefficient = 315 / (64 * np.pi * radius**9)
    kernel = coefficient * gap**3
    count = pos.shape[1]
    increment = (kernel[:, :, count:] * sample_mass[:, None]).sum(axis=2) * active
    density = (kernel[:, :, :count] * mass[:, None]).sum(axis=2) * active + increment
    pressure = data['pressure_coefficient'] * (density - data['reference_density']) * active
    rho = np.where(active, density, 1)
    term = pressure / rho**2
    partner = np.concatenate((mass, sample_mass), axis=1)
    product = mass[:, :, None] * partner[:, None]
    scale = np.broadcast_to(term[:, :, None], gap.shape).copy()
    scale[:, :, :count] += term[:, None]
    scale[:, :, count:] *= 2
    normal = (6 * coefficient * product * scale * gap**2)[..., None] * delta
    volume = product / rho[:, :, None]
    volume[:, :, :count] /= rho[:, None]
    volume[:, :, count:] /= rho[:, :, None]
    laplacian = 45 * np.maximum(radius - distance, 0) / (np.pi * radius**6)
    relative = np.concatenate((vel, speed), axis=1)[:, None] - vel[:, :, None]
    drag = (data['viscosity'] * volume * laplacian)[..., None] * relative
    force = (normal + drag).sum(axis=2) + active[..., None] * data.get('external_force', 0)
    reaction = -(normal + drag)[:, :, count:].sum(axis=1)
    feedback = shape.swapaxes(1, 2) @ reaction
    load = feedback + data.get('node_force', 0)
    if 'element_force' in data:
        for element, tet in enumerate(data['tets']):
            load[:, tet] += data['element_force'][:, element] * data['element_valid'][:, element, None, None]
    step = real('dt')[:, None, None]
    fluid_step = step * active[..., None]
    node_step = step * ~data['fixed'][..., None]
    new_vel = vel + fluid_step * force / np.where(active, mass, 1)[..., None]
    new_speed = speeds + node_step * real('inv_mass')[..., None] * load
    return dict(boundary_valid=enabled, boundary_pos=point, boundary_vel=speed, boundary_density=increment,
                density=density, pressure=pressure, boundary_pressure_force=normal[:, :, count:].sum(axis=2),
                boundary_viscosity_force=drag[:, :, count:].sum(axis=2), reaction=reaction, feedback=feedback,
                total_force=force, total_node_force=load, bad_mass=data['valid'] & ~active,
                pos=pos + fluid_step * new_vel, vel=new_vel, position=nodes + node_step * new_speed, velocity=new_speed)


def check(data):
    expected = reference_step(data)
    actual = sph_fem_coupling(**data)
    dtype = data['pos'].dtype
    worst = 0.
    for name, target in expected.items():
        value = actual[name]
        assert value.shape == target.shape
        if target.dtype == bool:
            np.testing.assert_array_equal(value, target, strict=True)
            continue
        assert value.dtype == dtype
        ratio = abs(value - target) / (16 * np.finfo(dtype).eps * (abs(target) + 1))
        assert np.all(ratio <= 1), (name, ratio.max())
        worst = max(worst, ratio.max(initial=0))
    for name in ('position', 'velocity', 'pos', 'vel'):
        frozen = data['fixed'] if name in ('position', 'velocity') else ~data['valid'] | expected['bad_mass']
        frozen = frozen | (data['dt'][:, None] == 0)
        np.testing.assert_array_equal(actual[name][frozen], data[name][frozen], strict=True)
    return actual


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_shared_face(dtype, nenv):
    data = reference_scene(dtype, nenv)
    result = check(data)
    np.testing.assert_array_equal(result['reaction'][:, [1, 3]], 0)
    assert np.all(np.linalg.norm(result['feedback'], axis=-1) > 0)


def test_fixed_and_applied_loads(dtype):
    data = reference_scene(dtype, 7)
    data['fixed'][::2, [1, 4]] = True
    data['element_force'] = np.arange(168, dtype=dtype).reshape(7, 2, 4, 3) / 256
    data['element_valid'] = np.arange(14).reshape(7, 2) % 3 != 0
    data['external_force'] = np.array([.25, -.125, 0], dtype=dtype)
    data['node_force'] = np.array([0, 0, -.5], dtype=dtype)
    data['dt'][1] = 0
    assert np.any(check(data)['feedback'][data['fixed']])


def test_rigid_motion(dtype):
    data = reference_scene(dtype)
    rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=dtype)
    for name in ('pos', 'position'):
        data[name] = data[name] @ rotation + dtype(2)
    for name in ('vel', 'velocity'):
        data[name][:] = [.25, -.5, .125]
    result = check(data)
    np.testing.assert_array_equal(result['boundary_viscosity_force'], 0)
    assert result['boundary_pressure_force'].any()


def test_common_spin_at_coincident_sample(dtype):
    data = reference_scene(dtype)
    data['valid'][:, 1:] = False
    data['boundary_mass'][:, 2:] = 0
    data['pos'][:, 0] = [.125, 0, .25]
    omega = np.array([.5, -.25, .75], dtype=dtype)
    for name, source in (('vel', 'pos'), ('velocity', 'position')):
        data[name] = np.cross(omega, data[source]) + dtype(.125)
    result = check(data)
    assert result['boundary_density'][0, 0] > 0
    np.testing.assert_array_equal(result['reaction'], 0)


def test_support_and_signed_pressure(dtype):
    data = reference_scene(dtype, 3)
    data['valid'][:, 1:] = False
    data['boundary_mass'][:, 2:] = 0
    data['pos'][:, 0] = [[.125, -1, .25], [.125, -.75, .25], [.125, -1.25, .25]]
    data['reference_density'] = 2.
    data['viscosity'] = 0.
    result = check(data)
    np.testing.assert_array_equal(result['feedback'][[0, 2]], 0)
    assert result['boundary_pressure_force'][1, 0, 1] > 0


def test_deform_next_frame(dtype):
    data = reference_scene(dtype, 7)
    first = check(data)
    for name in ('pos', 'vel', 'position', 'velocity'):
        data[name] = first[name].copy()
    data['position'][::2, 3, 2] += 10
    data['position'][1::2, 3] = data['position'][1::2, 0]
    second = check(data)
    np.testing.assert_array_equal(second['reaction'][:, [0, 4]], 0)
    assert second['reaction'][:, 2].any()


def test_disabled_and_bad_mass(dtype):
    data = reference_scene(dtype, 7)
    data['mass'][::2, 0] = 0
    data['valid'][1:, 1] = False
    data['mass'][1, 1] = np.nan
    result = check(data)
    np.testing.assert_array_equal(result['feedback'][2::2], 0)


@pytest.mark.parametrize('empty', ['samples', 'fluid', 'outside'])
def test_no_exchange(dtype, empty):
    data = reference_scene(dtype)
    if empty == 'samples':
        data['faces'] = data['faces'][:0]
        data['weights'] = data['weights'][:0]
        data['boundary_mass'] = data['boundary_mass'][:, :0]
    elif empty == 'fluid':
        for name in ('pos', 'vel', 'mass', 'valid'):
            data[name] = data[name][:, :0]
    else:
        data['pos'] += 4
    result = check(data)
    for name in ('feedback', 'reaction', 'boundary_density', 'boundary_pressure_force', 'boundary_viscosity_force'):
        np.testing.assert_array_equal(result[name], 0)
