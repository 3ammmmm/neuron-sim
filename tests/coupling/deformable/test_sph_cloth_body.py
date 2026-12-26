"""Real NKI and compiled trn2 launches against every SPH/cloth/rigid output.

Closed-form checks of three-way exchange, including the moving moment arm.
"""

import math
from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.coupling.deformable.sph_cloth_body.reference import sph_cloth_body as reference
from neuron_sim.coupling.deformable.sph_cloth_body.reference import sph_cloth_body
from tests.support import compiled

BODY = ('xpos', 'xquat', 'body_velocity', 'omega')
STATE = ('pos', 'vel', 'node_pos', 'node_vel', *BODY)
LIMIT = 16 * np.finfo(np.float32).eps


def kernel_scene(count):
    def batch(values, dtype=np.float32):
        return np.repeat(np.array([values], dtype), count, axis=0)

    return dict(
        pos=batch([[.5, .25, .375], [.625, .75, -.25]]), vel=batch([[.25, 0, 0], [0, -.25, .125]]),
        mass=batch([2, 1]), valid=batch([True, True], bool), fluid_density=batch([2, 1.5]),
        node_pos=batch([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, .25]]),
        node_vel=batch([[0, 0, 0], [0, .5, 0], [0, 0, 0], [.25, 0, -.125]]),
        node_mass=batch([1, 2, 4, 1]), fixed=batch([False] * 4, bool),
        triangles=np.array([[0, 1, 2], [2, 1, 3]]), sample_face=np.array([0, 1, 0]),
        barycentric=np.array([[.25, .5, .25], [.25, .25, .5], [.5, .25, .25]], np.float32),
        surface_density=1.5, smoothing_length=1.125, reference_density=2., pressure_coefficient=.5, viscosity=.125,
        xpos=batch([[.25, -.5, .5]]), xquat=batch([[.5] * 4]), body_velocity=batch([[.25, 0, 0]]),
        omega=batch([[0, 0, .5]]), body_mass=batch([4]), inertia=np.diag(np.array([2, 4, 1], np.float32)),
        bindings=np.array([[0, 1, 2, 0], [2, 1, 3, 0]]), weights=batch([[.25, .25, .5], [.5, .25, .25]]),
        local_offset=batch([[1, 0, 0], [0, .25, -.5]]), stiffness=batch([2, .75]), damping=batch([.5, .25]),
        dt=np.linspace(.0125, .03125, count, dtype=np.float32), body_fixed=batch([False], bool),
        active=batch([True, True], bool),
    )


def compare(actual, expected, data):
    assert actual.keys() == expected.keys() and len(actual) == 29
    worst = (0., '')
    for key, target in expected.items():
        value = actual[key]
        assert value.shape == target.shape and value.dtype == target.dtype
        if key == 'bad_mass':
            np.testing.assert_array_equal(value, target)
            continue
        assert target.dtype == np.float32
        np.testing.assert_array_equal(np.isfinite(value), np.isfinite(target))
        finite = np.isfinite(target)
        np.testing.assert_array_equal(value[~finite], target[~finite])
        truth = target[finite].astype(np.float64)
        ratio = abs(value[finite].astype(np.float64) - truth) / (LIMIT * (1 + abs(truth)))
        worst = max(worst, (ratio.max(initial=0), key))
    assert worst[0] <= 1, worst
    disabled = ~data['valid'] | expected['bad_mass']
    frozen = data['body_fixed'] | (data['body_mass'] == 0)
    for mask, names in ((disabled, ('pos', 'vel')), (data['fixed'], ('node_pos', 'node_vel')),
                        (frozen, BODY), (~data['active'], ('target_position', 'target_velocity', 'point_force'))):
        for name in names:
            np.testing.assert_array_equal(actual[name][mask].view(np.uint32), expected[name][mask].view(np.uint32))


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def launch(request, tmp_path):
    from neuron_sim.coupling.deformable.sph_cloth_body import kernel as device
    from tests.support.kernel_contract_checks import simulator_only

    def run(leaf, data, label='initial'):
        expected = reference(**data)
        if request.param == 'nki':
            with simulator_only():
                actual = device.sph_cloth_body(leaf=leaf, **data)
        else:
            compile_trn2 = compiled.namespace()['compile_trn2']
            outputs = []
            for batch, args in enumerate(device.batches(leaf, data)):
                folder = tmp_path / f'{label}-{batch}'
                folder.mkdir()
                neff, result = compile_trn2(leaf.function, *args, simulate_compiled=True, artifacts_dir=str(folder))
                assert Path(neff).stat().st_size > 0
                log = (folder / 'log-neuron-cc.txt').read_text()
                assert '--target trn2' in log and '--lnc 1' in log and 'bir_sim finished' in log
                outputs.append(result)
            assert len(outputs) == (len(data['pos']) + 127) // 128
            actual = device.unpack(leaf, data, outputs)
        compare(actual, expected, data)
        return actual

    return run


@pytest.mark.simulator
def test_moving_eccentric(launch):
    from neuron_sim.coupling.deformable.sph_cloth_body import kernel as device

    data = kernel_scene(1)
    data['active'][:, 1] = False
    out = launch(device.build(data), data)
    np.testing.assert_array_equal(out['body_torque'], [[[-1., 0., -.125]]])
    assert out['omega'][0, 0, 0] < 0


@pytest.mark.simulator
def test_shared_edge(launch):
    from neuron_sim.coupling.deformable.sph_cloth_body import kernel as device

    data = kernel_scene(7)
    data['node_pos'][:, 3, 2] = np.linspace(-.5, .5, 7)
    out = launch(device.build(data), data)
    np.testing.assert_array_equal(out['sample_area'][:, 0], out['sample_area'][:, 2])
    assert np.all(out['sample_area'][:, 1] > out['sample_area'][:, 0])
    assert np.all(np.linalg.norm(out['fluid_node_force'][:, 1:3], axis=-1) > 0)


@pytest.mark.simulator
def test_supports(launch):
    from neuron_sim.coupling.deformable.sph_cloth_body import kernel as device

    data = kernel_scene(7)
    data['fixed'][::2, 1] = True
    data['node_mass'][::2, 1] = 0
    data['body_fixed'][1::2] = True
    data['body_mass'][0] = 0
    out = launch(device.build(data), data)
    np.testing.assert_array_equal(out['fixed_reaction'][::2, 1], -out['node_force'][::2, 1])
    assert np.all(out['body_torque'][:, 0, 0] != 0)


@pytest.mark.simulator
def test_invalid_mass_and_padding(launch):
    from neuron_sim.coupling.deformable.sph_cloth_body import kernel as device

    data = kernel_scene(7)
    data['mass'][:, 0] = [0, -2, np.inf, np.nan, -np.inf, 1, 2]
    data['valid'][::2, 1] = False
    data['fluid_density'][::2, 1] = np.nan
    data['active'][:, 1] = False
    data['bindings'][1] = -1
    data['weights'][:, 1] = np.nan
    out = launch(device.build(data), data)
    assert out['bad_mass'].sum() == 5
    np.testing.assert_array_equal(out['force'][:5, 0], 0)


@pytest.mark.simulator
def test_reuse_geometry_and_masks(launch):
    from neuron_sim.coupling.deformable.sph_cloth_body import kernel as device

    data = kernel_scene(7)
    leaf = device.build(data)
    before = launch(leaf, data)
    data['node_pos'][::2, 3, 2] += .5
    data['valid'][1::2, 0] = False
    data['active'][::2, 1] = False
    data['local_offset'][1::2, 0, 0] = -.5
    data['stiffness'][:, 0] *= .5
    after = launch(leaf, data, 'changed')
    assert np.all(before['sample_area'][::2, 1] != after['sample_area'][::2, 1])
    np.testing.assert_array_equal(after['force'][1::2, 0], 0)
    assert np.all(before['body_torque'][:, 0, 0] != after['body_torque'][:, 0, 0])


@pytest.mark.simulator
def test_two_step_feedback(launch):
    from neuron_sim.coupling.deformable.sph_cloth_body import kernel as device

    data = kernel_scene(1)
    data['active'][:, 1] = False
    data['xpos'][..., 2] = 0
    for name in ('vel', 'node_vel', 'body_velocity', 'omega'):
        data[name].fill(0)
    leaf = device.build(data)
    first = launch(leaf, data)
    np.testing.assert_array_equal(first['body_torque'], 0)
    data.update({name: first[name] for name in STATE})
    second = launch(leaf, data, 'feedback')
    assert np.linalg.norm(second['body_torque']) > 1e-5
    assert not np.array_equal(first['sample_pos'], second['sample_pos'])


@pytest.mark.simulator
def test_multiple_bodies(launch):
    from neuron_sim.coupling.deformable.sph_cloth_body import kernel as device

    data = kernel_scene(3)
    for name in (*BODY, 'body_mass', 'body_fixed'):
        data[name] = np.repeat(data[name], 2, axis=1)
    data['bindings'][0, 3] = 1
    data['body_fixed'][:, 0] = True
    data['omega'][:, 1] = [.25, -.5, .75]
    data['inertia'] = np.array([[2, .25, .125], [.25, 1, 0], [.125, 0, 3]], np.float32)
    data['xquat'][:, 1] = [.8, 0, .6, 0]
    out = launch(device.build(data), data)
    assert np.all(np.linalg.norm(out['body_force'], axis=-1) > 0)


@pytest.mark.simulator
def test_collapsed_and_outside(launch):
    from neuron_sim.coupling.deformable.sph_cloth_body import kernel as device

    data = kernel_scene(3)
    data['node_pos'][0] = 0
    data['pos'][1] += 4
    data['pos'][2, 0] = [.5, .25, 0]
    out = launch(device.build(data), data)
    np.testing.assert_array_equal(out['sample_reaction'][:2], 0)
    assert np.linalg.norm(out['viscosity_force'][2, 0]) > 0


@pytest.mark.simulator
def test_empty_exchange(launch):
    from neuron_sim.coupling.deformable.sph_cloth_body import kernel as device

    data = kernel_scene(1)
    for name in ('triangles', 'sample_face', 'barycentric', 'bindings'):
        data[name] = data[name][:0]
    for name in ('weights', 'local_offset', 'stiffness', 'damping', 'active'):
        data[name] = data[name][:, :0]
    out = launch(device.build(data), data)
    for name in ('force', 'node_force', 'body_force', 'body_torque'):
        np.testing.assert_array_equal(out[name], 0)
    assert out['pressure'][0, 1] < 0


@pytest.mark.simulator
def test_kernel_tail_isolation(launch):
    from neuron_sim.coupling.deformable.sph_cloth_body import kernel as device

    data = kernel_scene(129)
    data['pos'][:, 0, 2] = np.linspace(-.625, .625, 129)
    data['node_pos'][:, 3, 2] = np.arange(129) / 256
    data['active'][1::3, 1] = False
    data['valid'][2::4, 1] = False
    data['body_fixed'][1::2] = True
    leaf = device.build(data)
    before = launch(leaf, data)
    data['xpos'][-1, 0, 2] += .5
    data['pos'][-1] += 4
    after = launch(leaf, data, 'tail')
    for key in before:
        np.testing.assert_array_equal(before[key][:-1], after[key][:-1])
    for key in ('vel', 'node_vel', 'omega'):
        assert not np.array_equal(before[key][-1], after[key][-1])


def scene(dtype, count=1):
    def batch(values, kind=dtype):
        return np.repeat(np.array([values], kind), count, axis=0)

    return dict(
        pos=batch([[.5, .25, .5]]), vel=batch([[.25, 0, 0]]), mass=batch([2]),
        valid=batch([True], bool), fluid_density=batch([2]),
        node_pos=batch([[0, 0, 0], [1, 0, 0], [0, 1, 0]]),
        node_vel=batch([[0, 0, 0], [0, .5, 0], [0, 0, 0]]), node_mass=batch([1, 2, 4]),
        fixed=batch([False] * 3, bool), triangles=np.array([[0, 1, 2]]), sample_face=np.array([0]),
        barycentric=np.array([[.25, .5, .25]], dtype), surface_density=2., smoothing_length=1.,
        reference_density=2., pressure_coefficient=.5, viscosity=.125,
        xpos=batch([[.25, -.5, .5]]), xquat=batch([[.5] * 4]), body_velocity=batch([[.25, 0, 0]]),
        omega=batch([[0, 0, .5]]), body_mass=batch([4]), inertia=np.diag(np.array([2, 4, 1], dtype)),
        bindings=np.array([[0, 1, 2, 0]]), weights=np.array([[.25, .25, .5]], dtype),
        local_offset=np.array([[1, 0, 0]], dtype), stiffness=2., damping=.5, dt=.03125,
        body_fixed=batch([False], bool), active=batch([True], bool),
    )


def check(actual, expected):
    expected = np.asarray(expected, float)
    error = abs(actual.astype(float) - expected)
    ratio = error / (16 * np.finfo(actual.dtype).eps * (1 + abs(expected)))
    assert np.all(ratio <= 1), (actual, expected, ratio.max())


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_single_face_eccentric(dtype):
    data = scene(dtype)
    out = sph_cloth_body(**data)
    for key, value in out.items():
        assert value.dtype == (bool if key == 'bad_mass' else dtype)
    kernel = 315 / (64 * math.pi)
    density = 2 + kernel * .75**3
    pressure = (density - 2) / 2
    normal = 12 * pressure * kernel * .75**2 / density**2
    drag = .125 * 45 / math.pi / density**2 * .25
    reaction = np.array([drag, -drag, -normal])
    check(out['sample_area'], .5)
    check(out['sample_pos'], [.5, .25, 0])
    check(out['sample_vel'], [0, .25, 0])
    check(out['density'], density)
    check(out['pressure'], pressure)
    check(out['pressure_force'], [0, 0, normal])
    check(out['viscosity_force'], [-drag, drag, 0])
    check(out['sample_reaction'], reaction)
    check(out['face_force'], reaction)
    distributed = np.outer([.25, .5, .25], reaction)
    check(out['fluid_node_force'], distributed)
    attachment = np.array([-.125, -.0625, 1])
    check(out['target_position'], [.25, .5, .5])
    check(out['target_velocity'], [-.25, 0, 0])
    check(out['point_force'], attachment)
    check(out['body_force'], -attachment)
    check(out['body_torque'], [-1, 0, -.125])
    check(out['omega'], [-.03125, 0, .5 - .03125 * .125 / 4])
    check(out['node_force'], distributed + np.outer([.25, .25, .5], attachment))


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_rest(dtype):
    data = scene(dtype)
    for key in ('vel', 'node_vel', 'body_velocity', 'omega'):
        data[key].fill(0)
    data['xpos'][..., 2] = 0
    data['pos'][..., 2] = 1
    out = sph_cloth_body(**data)
    for key in STATE:
        np.testing.assert_array_equal(out[key], data[key])
    for key in ('force', 'node_force', 'body_force', 'body_torque', 'density_increment'):
        np.testing.assert_array_equal(out[key], 0)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_symmetric_anchors(dtype):
    data = scene(dtype)
    data.update(bindings=np.array([[0, 1, 2, 0]] * 2), weights=np.array([[1, 0, 0], [0, 0, 1]], dtype),
                local_offset=np.array([[-.5, 0, 0], [.5, 0, 0]], dtype), active=True, damping=0.)
    data['xpos'][0, 0] = [0, .5, .5]
    data['omega'].fill(0)
    out = sph_cloth_body(**data)
    check(out['point_force'], [[0, 0, 1], [0, 0, 1]])
    check(out['body_force'], [0, 0, -2])
    np.testing.assert_array_equal(out['body_torque'], 0)
    np.testing.assert_array_equal(out['omega'], 0)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_shared_edge_and_split_area(dtype):
    data = scene(dtype)
    data.update(triangles=np.array([[0, 1, 2], [2, 1, 3]]), sample_face=np.array([0, 1, 0]),
                barycentric=np.array([[0, .5, .5], [.5, .5, 0], [0, .5, .5]], dtype),
                node_pos=np.array([[[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]]], dtype),
                node_vel=np.zeros((1, 4, 3), dtype), fixed=False, node_mass=1., active=False,
                pressure_coefficient=0., viscosity=1.)
    data['pos'][0, 0] = [.5, .5, .5]
    out = sph_cloth_body(**data)
    density = 2 + 2 * 315 / (64 * math.pi) * .75**3
    load = .25 * 45 / math.pi / density**2
    check(out['sample_area'], [.25, .5, .25])
    check(out['sample_reaction'][0, :, 0], [load / 2, load, load / 2])
    check(out['face_force'], [[load, 0, 0], [load, 0, 0]])
    check(out['node_force'], [[0, 0, 0], [load, 0, 0], [load, 0, 0], [0, 0, 0]])
    check(out['vel'], [.25 - data['dt'] * load, 0, 0])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_partial_support(dtype):
    data = scene(dtype)
    data['fixed'][0, 1] = True
    data['body_fixed'][:] = True
    out = sph_cloth_body(**data)
    for key in BODY:
        np.testing.assert_array_equal(out[key], data[key])
    np.testing.assert_array_equal(out['node_pos'][:, 1], data['node_pos'][:, 1])
    np.testing.assert_array_equal(out['node_vel'][:, 1], 0)
    np.testing.assert_array_equal(out['sample_vel'], 0)
    np.testing.assert_array_equal(out['fixed_reaction'][:, 1], -out['node_force'][:, 1])
    np.testing.assert_array_equal(out['fixed_reaction'][:, [0, 2]], 0)
    check(out['body_force'], [.125, 0, -1])
    check(out['body_torque'], [-1, 0, -.125])
    assert out['node_vel'][0, 2, 2] != 0


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_mixed_body_ownership(dtype):
    data = scene(dtype)
    for key in (*BODY, 'body_mass'):
        data[key] = np.repeat(data[key], 2, axis=1)
    data['xpos'][0, 1, 2] = -.25
    data.update(body_fixed=np.array([[True, False]]), active=True,
                bindings=np.array([[0, 1, 2, 1], [0, 1, 2, 0], [0, 1, 2, 1]]),
                damping=0., stiffness=np.array([1, 2, 3], dtype))
    out = sph_cloth_body(**data)
    check(out['body_force'], [[0, 0, -1], [0, 0, 1]])
    check(out['body_torque'], [[-1, 0, 0], [1, 0, 0]])
    check(out['attachment_node_force'], 0)
    for key in BODY:
        np.testing.assert_array_equal(out[key][:, 0], data[key][:, 0])
    check(out['omega'][:, 1], [.03125, 0, .5])
    check(out['body_velocity'][:, 1], [.25, 0, .03125 / 4])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_delayed_fluid_feedback(dtype):
    data = scene(dtype)
    data['xpos'][..., 2] = 0
    for key in ('vel', 'node_vel', 'body_velocity', 'omega'):
        data[key].fill(0)
    first = sph_cloth_body(**data)
    np.testing.assert_array_equal(first['body_force'], 0)
    np.testing.assert_array_equal(first['body_torque'], 0)
    data.update({key: first[key] for key in STATE})
    second = sph_cloth_body(**data)
    kernel = 315 / (64 * math.pi)
    increment = kernel * .75**3
    normal = 6 * increment * kernel * .75**2 / (2 + increment)**2
    step = data['dt']
    load = normal * step * (.25 * .25 + .25 * .5 / 2 + .5 * .25 / 4) * (.5 + 2 * step)
    check(second['body_force'], [0, 0, -load])
    check(second['body_torque'], [-load, 0, 0])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_disabled_and_bad_mass(dtype):
    data = scene(dtype)
    for key in ('pos', 'vel', 'fluid_density'):
        data[key] = np.repeat(data[key], 3, axis=1)
    data.update(valid=np.array([[False, True, True]]), mass=np.array([[2, 0, np.nan]], dtype),
                bindings=np.full((1, 4), -1), active=False)
    out = sph_cloth_body(**data)
    np.testing.assert_array_equal(out['bad_mass'], [[False, True, True]])
    for key in ('pos', 'vel'):
        np.testing.assert_array_equal(out[key], data[key])
    for key in ('density', 'force', 'sample_reaction', 'node_force', 'body_force', 'point_force'):
        np.testing.assert_array_equal(out[key], 0)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_closed_momentum(dtype):
    data = scene(dtype, 7)
    data['dt'] = np.arange(1, 8, dtype=dtype) / 128
    data['pos'][:, 0, 2] = np.linspace(-.75, .75, 7, dtype=dtype)
    for key in ('pos', 'vel', 'valid', 'mass', 'fluid_density'):
        data[key] = np.repeat(data[key], 2, axis=1)
    data['pos'][:, 1, 2] = .25
    for _ in range(2):
        out = sph_cloth_body(**data)
        momentum = np.zeros((7, 3))
        for speed, mass in (('vel', 'mass'), ('node_vel', 'node_mass'), ('body_velocity', 'body_mass')):
            change = out[speed].astype(float) - data[speed].astype(float)
            momentum += (change * data[mass][..., None]).sum(axis=1)
        ratio = abs(momentum).max() / (16 * np.finfo(dtype).eps)
        assert ratio <= 1
        check(out['force'].sum(axis=1) + out['node_force'].sum(axis=1) + out['body_force'][:, 0], 0)
        data.update({key: out[key] for key in STATE})


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_two_steps_from_entry(dtype):
    data = scene(dtype)
    for _ in range(2):
        pos, vel, nodes, speeds, center, quat, linear, spin = (
            data[key][0].astype(float).squeeze() for key in STATE
        )
        out = sph_cloth_body(**data)
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, quat)
        rotation = rotation.reshape(3, 3)
        arm = rotation[:, 0]
        weights = np.array([.25, .25, .5])
        spring = 2 * (center + arm - weights @ nodes) + .5 * (linear + np.cross(spin, arm) - weights @ speeds)
        torque = np.cross(arm, -spring)
        check(out['body_torque'], torque)
        check(out['body_force'], -spring)
        sample = np.array([.25, .5, .25])
        delta = pos - sample @ nodes
        distance = np.linalg.norm(delta)
        edges = nodes[1:] - nodes[0]
        surface_mass = math.sqrt(np.linalg.det(edges @ edges.T))
        kernel = 315 / (64 * math.pi)
        density = 2 + surface_mass * kernel * (1 - distance**2)**3
        normal = 12 * (density - 2) * kernel * (1 - distance**2)**2 * delta
        drag = .25 * 45 / math.pi * (1 - distance) * (sample @ speeds - vel)
        force = surface_mass * (normal + drag) / density**2
        check(out['force'], force)
        check(out['sample_area'], surface_mass / 2)
        total = np.outer(weights, spring) - np.outer(sample, force)
        check(out['node_force'], total)
        step = data['dt']
        inertia = rotation @ np.diag([2., 4., 1.]) @ rotation.T
        spin += step * np.linalg.solve(inertia, torque - np.cross(spin, inertia @ spin))
        mujoco.mju_quatIntegrate(quat, rotation.T @ spin, step)
        check(out['omega'], spin)
        check(out['xquat'], quat)
        for position, velocity, initial, updated in (
            ('pos', 'vel', pos, vel + step * force / 2),
            ('node_pos', 'node_vel', nodes, speeds + step * total / np.array([[1], [2], [4]])),
            ('xpos', 'body_velocity', center, linear - step * spring / 4),
        ):
            check(out[velocity], updated)
            check(out[position], initial + step * updated)
        data.update({key: out[key] for key in STATE})


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_tail_isolation(dtype):
    data = scene(dtype, 129)
    data['pos'][:, 0, 2] = np.linspace(-1, 1, 129, dtype=dtype)
    data['dt'] = np.linspace(.01, .04, 129, dtype=dtype)
    data['body_fixed'][::3] = True
    data['valid'][1::4] = False
    data['active'][2::5] = False
    data['fixed'][::2, 2] = True
    data['pos'][-1, 0, 2] = .125
    saved = {key: data[key].copy() for key in STATE}
    out = sph_cloth_body(**data)
    for key in STATE:
        np.testing.assert_array_equal(data[key], saved[key])
    tail = {key: value[-1:] if isinstance(value, np.ndarray) and len(value) == 129 else value
            for key, value in data.items()}
    single = sph_cloth_body(**tail)
    data['xpos'][-1] += 1
    data['pos'][-1] += 2
    changed = sph_cloth_body(**data)
    for key, field in out.items():
        np.testing.assert_array_equal(field[-1:], single[key])
        np.testing.assert_array_equal(field[:-1], changed[key][:-1])
    for key in ('vel', 'node_vel', 'omega'):
        assert not np.array_equal(out[key][-1], changed[key][-1])
