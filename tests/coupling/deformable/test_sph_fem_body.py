"""Identical full-step checks for NKI and compiled trn2 BIR.

Closed-form checks for the three-way explicit step.
"""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.coupling.deformable.sph_fem_body.reference import sph_fem_body as reference
from neuron_sim.coupling.deformable.sph_fem_body.reference import sph_fem_body
from tests.support import compiled as compiled_support


def _compare(actual, expected, data):
    def fields(result):
        flat = dict(result)
        embedded = flat.pop('embedded')
        flat.update({f'embedded.{key}': value for key, value in embedded._asdict().items()})
        return flat

    observed, target = fields(actual), fields(expected)
    assert observed.keys() == target.keys()
    ratios = {}
    for name, wanted in target.items():
        got = observed[name]
        assert got.shape == wanted.shape and got.dtype == wanted.dtype, name
        if wanted.dtype != np.float32:
            np.testing.assert_array_equal(got, wanted, err_msg=name, strict=True)
            continue
        finite = np.isfinite(wanted)
        np.testing.assert_array_equal(got[~finite], wanted[~finite], err_msg=name)
        assert np.isfinite(got[finite]).all(), name
        values = wanted[finite].astype(np.float64)
        ratio = abs(got[finite] - values) / (16 * np.finfo(np.float32).eps * (1 + abs(values)))
        ratios[name] = ratio.max(initial=0.)
        assert ratios[name] <= 1, (name, ratios[name], ratio.argmax())
    fixed = data['body_fixed'] | (data['body_mass'] == 0)
    inactive = ~data['valid'] | target['bad_mass']
    for name in STATE:
        mask = inactive if name in STATE[:2] else data['fixed'] if name in STATE[2:4] else fixed
        np.testing.assert_array_equal(observed[name][mask].view('u4'), data[name][mask].view('u4'), err_msg=name)
    for name in ('reaction', 'point_force', 'body_force', 'body_torque', 'feedback', 'total_force',
                 'node_reaction', 'body_reaction', 'torque_reaction', 'embedded.external_force'):
        silent = np.all(target[name] == 0, axis=-1)
        np.testing.assert_array_equal(observed[name][silent], 0, err_msg=name)


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def evaluate(request, tmp_path):
    from neuron_sim.coupling.deformable.sph_fem_body import kernel as device
    from tests.support.kernel_contract_checks import simulator_only

    launches = []

    def compiled(*args):
        folder = tmp_path / str(len(launches))
        folder.mkdir()
        neff, outputs = compiler(leaf.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        log = (folder / 'log-neuron-cc.txt').read_text()
        assert '--target trn2' in log and '--lnc 1' in log and 'bir_sim finished' in log
        launches.append(neff)
        return outputs

    if request.param == 'trn2':
        compiler = compiled_support.namespace()['compile_trn2']
    leaf = None

    def run(data):
        nonlocal leaf
        expected = reference(**data)
        if leaf is None:
            leaf = device.build(data)
            assert 0 < leaf.sbuf_peak <= 212984
        if request.param == 'nki':
            with simulator_only():
                actual = device.run(leaf, data)
        else:
            before = len(launches)
            actual = device.run(leaf, data, compiled)
            assert len(launches) - before == (len(data['pos']) + 127) // 128
        _compare(actual, expected, data)
        return actual

    return run


def test_kernel_shared_nodes(evaluate):
    data = scene(np.float32, 7, shared=True)
    data['element_force'] = np.arange(7 * 24, dtype=np.float32).reshape(7, 2, 4, 3) / 512
    data['element_valid'] = np.ones((7, 2), bool)
    data['element_valid'][::2, 1] = False
    data['element_force'][::2, 1] = np.nan
    data['node_force'][:, 0, 2] = .125
    data['fixed'][::2, 0] = True
    result = evaluate(data)
    assert np.any(result['feedback'][:, 0]) and np.any(result['embedded'].external_force[:, 0])
    assert np.any(result['node_reaction'])


def test_eccentric_two_bodies(evaluate):
    data = scene(np.float32)
    for name in (*STATE[4:], 'body_mass', 'body_fixed', 'force', 'torque'):
        data[name] = data[name].repeat(2, axis=1)
    data['body_id'] = np.array([1, 0])
    data['xpos'][0, 1, 1] += .375
    data['xquat'][0, 1] = [.8, .6, 0, 0]
    data['inertia'][0, 1] = data['inertia'][1, 0] = .125
    data['torque'][0, 0, 0] = -.25
    result = evaluate(data)
    assert np.all(np.linalg.norm(result['body_torque'], axis=-1) > 0)
    np.testing.assert_array_equal(result['body_force'], -result['point_force'][:, ::-1])


def test_fixed_and_zero_mass(evaluate):
    data = scene(np.float32, 5)
    data['body_fixed'][::2] = True
    data['body_mass'][1::2] = 0
    data['inertia'][:] = 0
    data['force'][:, 0, 1] = .5
    data['torque'][:, 0, 0] = 1
    data['fixed'][:] = True
    result = evaluate(data)
    assert np.any(result['torque_reaction']) and np.any(result['node_reaction'])


def test_empty_neighborhood(evaluate):
    data = scene(np.float32, 3)
    data['pos'] += 4
    data['external_force'][:, 0, 2] = -.5
    result = evaluate(data)
    np.testing.assert_array_equal(result['boundary_density'], 0)
    np.testing.assert_array_equal(result['total_force'], data['external_force'])


def test_internal_collapsed_unbound(evaluate):
    data = scene(np.float32, 4, shared=True)
    data['faces'][0] = [1, 0, 2]
    data['position'][::2, 4] = data['position'][::2, 0]
    data['boundary_mass'][::2, 1] = np.nan
    data['candidates'][1] = [-1, 0]
    result = evaluate(data)
    np.testing.assert_array_equal(result['boundary_valid'], [[False, False], [False, True]] * 2)
    np.testing.assert_array_equal(result['embedded'].owner, [0, -1])


def test_kernel_two_steps(evaluate):
    data = scene(np.float32, 3, shared=True)
    data['dt'] *= np.array([.5, 1, 2], np.float32)
    first = evaluate(data)
    data.update({key: first[key] for key in STATE})
    second = evaluate(data)
    for name in ('boundary_pos', 'boundary_vel', 'reaction', 'point_force', 'body_torque'):
        assert np.any(first[name] != second[name]), name


def test_delayed_support(evaluate):
    data = scene(np.float32, 2)
    data['position'][:] = data['reference']
    data['xquat'][:] = [1, 0, 0, 0]
    data['local_anchor'] = data['points'] - data['xpos'][0]
    for name in ('vel', 'velocity', 'omega', 'body_velocity'):
        data[name].fill(0)
    first = evaluate(data)
    assert np.any(first['feedback'])
    np.testing.assert_array_equal(first['total_node_force'], first['feedback'])
    np.testing.assert_array_equal(first['body_force'], 0)
    np.testing.assert_array_equal(first['body_torque'], 0)
    data.update({key: first[key] for key in STATE})
    data.update(smoothing_length=.875, viscosity=.25, pressure_coefficient=.375)
    data['boundary_mass'] *= .75
    second = evaluate(data)
    assert np.any(second['body_velocity']) and np.any(second['omega'])


def test_rebind_removes_old_loads(evaluate):
    data = scene(np.float32, 3, shared=True)
    first = evaluate(data)
    data['position'] += 3
    data['velocity'] *= -2
    data['active'][:] = False
    data['local_anchor'] *= -.5
    data['xpos'] += .25
    data['omega'] *= -1
    second = evaluate(data)
    for name in ('reaction', 'feedback', 'point_force', 'body_torque', 'body_force', 'total_node_force'):
        assert np.any(first[name])
        np.testing.assert_array_equal(second[name], 0)
    stale = dict(second, feedback=first['feedback'])
    with pytest.raises(AssertionError, match='feedback'):
        _compare(stale, reference(**data), data)


def test_particle_pair_and_bad_mass(evaluate):
    data = scene(np.float32, 6)
    for name in ('pos', 'vel', 'mass', 'valid', 'external_force'):
        data[name] = data[name].repeat(2, axis=1)
    data['pos'][:, 1, 1] += .375
    data['vel'][:, 1, 2] = -.125
    data['mass'][1:4, 1] = [0, -1, np.inf]
    data['valid'][4, 0] = False
    data['pos'][4, 0] = np.nan
    data['pos'][5, 1] = data['pos'][5, 0]
    result = evaluate(data)
    assert result['bad_mass'].sum() == 3
    assert np.any(result['total_force'][0] != result['boundary_pressure_force'][0]
                  + result['boundary_viscosity_force'][0])


def test_tail_129(evaluate):
    data = scene(np.float32, 129, shared=True)
    rows = np.arange(129, dtype=np.float32)
    data['position'][:, 2, 1] += rows / 512
    data['velocity'][:, 0, 0] -= rows / 256
    data['xpos'][:, 0, 2] -= rows / 512
    data['pos'][:, 0, 0] += rows / 128
    data['stiffness'][:, 1] += rows / 128
    data['dt'] += rows / 4096
    data['body_fixed'][1::3] = True
    data['fixed'][::2, 3] = True
    data['active'][::5, 0] = False
    result = evaluate(data)
    assert np.any(result['reaction'][0, 1]) and not np.any(result['reaction'][128, 1])
    assert np.any(result['reaction'][128, 0])
    assert np.any(result['body_torque'][128] != result['body_torque'][0])


STATE = ('pos', 'vel', 'position', 'velocity', 'xpos', 'xquat', 'body_velocity', 'omega')


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def scene(dtype, count=1, shared=False):
    def batch(values):
        return np.repeat(np.array([values], dtype=dtype), count, axis=0)

    reference = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, -1]], dtype)[:4 + shared]
    position = batch(reference)
    position[:, 1, 2] += .125
    position[:, 2, 1] -= .125
    velocity = batch([[.25, 0, 0], [0, -.125, 0], [0, 0, .25], [-.25, .125, 0], [0, 0, -.125]])
    return dict(
        pos=batch([[.25, .25, .125]]), vel=batch([[.125, -.25, .25]]), mass=batch([.75]),
        valid=np.ones((count, 1), bool), reference=reference, tets=np.array([[2, 0, 3, 1], [1, 4, 2, 0]])[:1 + shared],
        position=position, velocity=velocity[:, :len(reference)],
        inv_mass=batch([.5, .25, 1, .5, .125])[:, :len(reference)],
        fixed=np.zeros(position.shape[:2], bool), faces=np.array([[3, 1, 0], [2, 0, 4 if shared else 1]]),
        weights=np.array([[.125, .375, .5], [.25, .625, .125]], dtype), boundary_mass=batch([.25, .5]),
        smoothing_length=1., reference_density=1., pressure_coefficient=.5, viscosity=.125,
        dt=batch(1 / 32), points=np.array([[.125, .25, .5], [.25, .125, -.25 if shared else .25]], dtype),
        candidates=np.array([[1, 0], [0, 1]]), body_id=np.array([0, 0]),
        local_anchor=np.array([[.125, -.25, .25], [-.125, .25, 0]], dtype),
        stiffness=batch([1, .5]), damping=batch([.25, .125]), active=np.ones((count, 2), bool),
        xpos=batch([[.375, .25, .125]]), xquat=batch([[.5, .5, .5, .5]]),
        body_velocity=batch([[-.125, .25, 0]]), omega=batch([[.25, -.125, .5]]),
        body_mass=batch([2]), inertia=np.diag(np.array([1, 2, 3], dtype)), body_fixed=np.zeros((count, 1), bool),
        force=batch([[0, 0, 0]]), torque=batch([[0, 0, 0]]), node_force=np.zeros_like(position),
        external_force=batch([[0, 0, 0]]),
    )


def check(data):
    dtype = data['pos'].dtype
    fields = {key: value.astype(float) if isinstance(value, np.ndarray) and value.dtype.kind == 'f' else value
              for key, value in data.items()}
    result = sph_fem_body(**data)
    for key in STATE:
        np.testing.assert_array_equal(data[key], fields[key])
    ratios = {}

    def compare(name, expected, actual=None):
        if actual is None:
            actual = result[name]
        assert actual.dtype == dtype and actual.shape == expected.shape, name
        ratio = abs(actual.astype(float) - expected) / (16 * np.finfo(dtype).eps * (1 + abs(expected)))
        ratios[name] = ratio.max()
        assert ratios[name] <= 1, (name, ratios[name])

    position, velocity = fields['position'], fields['velocity']
    surface = fields['weights'][:, None, :] @ np.eye(position.shape[1])[fields['faces']]
    surface = surface[:, 0]
    wall, speed = surface @ position, surface @ velocity
    compare('boundary_pos', wall)
    compare('boundary_vel', speed)
    np.testing.assert_array_equal(result['boundary_valid'], np.ones(wall.shape[:2], bool))
    np.testing.assert_array_equal(result['bad_mass'], np.zeros_like(fields['valid']))
    delta = fields['pos'] - wall
    distance = np.linalg.norm(delta, axis=-1)
    kernel = 315 / (64 * np.pi)
    base = np.maximum(1 - distance**2, 0)
    increment = kernel * (fields['boundary_mass'] * base**3).sum(axis=1, keepdims=True)
    density = fields['mass'] * kernel + increment
    pressure = fields['pressure_coefficient'] * (density - fields['reference_density'])
    compare('boundary_density', increment)
    compare('density', density)
    compare('pressure', pressure)
    volume = fields['mass'] * fields['boundary_mass'] / density**2
    normal = (12 * kernel * base**2 * pressure * volume)[..., None] * delta
    viscous = 45 / np.pi * fields['viscosity'] * volume * np.maximum(1 - distance, 0)
    drag = viscous[..., None] * (speed - fields['vel'])
    compare('boundary_pressure_force', normal.sum(axis=1, keepdims=True))
    compare('boundary_viscosity_force', drag.sum(axis=1, keepdims=True))
    reaction = -normal - drag
    feedback = surface.T @ reaction
    compare('reaction', reaction)
    compare('feedback', feedback)
    compare('surface moment', np.cross(wall, reaction).sum(1), np.cross(data['position'], result['feedback']).sum(1))
    fluid = fields['external_force'] - reaction.sum(axis=1, keepdims=True)
    compare('total_force', fluid)
    step = fields['dt'][:, None, None]
    vel = fields['vel'] + step * fluid / fields['mass'][..., None]
    compare('vel', vel)
    compare('pos', fields['pos'] + step * vel)

    embedded = result['embedded']
    owner = np.array([0, len(fields['tets']) - 1])
    np.testing.assert_array_equal(embedded.owner, owner)
    np.testing.assert_array_equal(embedded.valid, [True, True])
    nodes = fields['tets'][owner]
    affine = np.column_stack((fields['reference'], np.ones(position.shape[1])))
    weights = np.array([np.linalg.solve(affine[row].T, [*point, 1])
                        for row, point in zip(nodes, fields['points'], strict=True)])
    compare('weights', weights, embedded.weights)
    binding = np.einsum('li,liv->lv', weights, np.eye(position.shape[1])[nodes])
    compare('material position', binding @ position, embedded.position)
    compare('material velocity', binding @ velocity, embedded.velocity)
    rotation = np.empty((len(position), 3, 3))
    for matrix, quat in zip(rotation, fields['xquat'][:, 0], strict=True):
        mujoco.mju_quat2Mat(matrix.ravel(), quat)
    arm = fields['local_anchor'] @ rotation.transpose(0, 2, 1)
    anchor = fields['xpos'] + arm
    speed = fields['body_velocity'] + np.cross(fields['omega'], arm)
    compare('anchor_position', anchor)
    compare('anchor_velocity', speed)
    load = fields['stiffness'][..., None] * (anchor - binding @ position)
    load += fields['damping'][..., None] * (speed - binding @ velocity)
    load[~fields['active']] = 0
    compare('point_force', load)
    compare('support nodes', binding.T @ load, embedded.external_force)
    total = feedback + binding.T @ load + fields['node_force']
    if 'element_force' in fields:
        total[:, fields['tets'][0]] += fields['element_force'][:, 0]
    compare('total_node_force', total)
    fixed = fields['fixed']
    compare('node_reaction', np.where(fixed[..., None], -total, 0))
    updated = velocity + step * fields['inv_mass'][..., None] * total
    compare('velocity', np.where(fixed[..., None], velocity, updated))
    compare('position', np.where(fixed[..., None], position, position + step * updated))
    for key in ('position', 'velocity'):
        np.testing.assert_array_equal(result[key][fixed], data[key][fixed])

    force = -load.sum(axis=1, keepdims=True)
    torque = np.cross(load, arm).sum(axis=1, keepdims=True)
    compare('body_force', force)
    compare('body_torque', torque)
    force += fields['force']
    torque += fields['torque']
    held = fields['body_fixed'] | (fields['body_mass'] == 0)
    compare('body_reaction', np.where(held[..., None], -force, 0))
    compare('torque_reaction', np.where(held[..., None], -torque, 0))
    for key in STATE[4:]:
        np.testing.assert_array_equal(result[key][held], data[key][held])
    for env in np.flatnonzero(~held[:, 0]):
        dt = fields['dt'][env]
        rot = rotation[env]
        inertia = rot @ fields['inertia'] @ rot.T
        spin = fields['omega'][env, 0]
        spin += dt * np.linalg.solve(inertia, torque[env, 0] - np.cross(spin, inertia @ spin))
        fields['body_velocity'][env] += dt * force[env] / fields['body_mass'][env, 0]
        fields['xpos'][env] += dt * fields['body_velocity'][env]
        mujoco.mju_quatIntegrate(fields['xquat'][env, 0], rot.T @ spin, dt)
    for key in STATE[4:]:
        compare(key, fields[key])
    return result


def test_single_tet(dtype):
    data = scene(dtype)
    data['active'][0, 1] = False
    result = check(data)
    assert np.linalg.norm(result['body_torque']) > 0
    for key in ('node_reaction', 'body_reaction', 'torque_reaction'):
        np.testing.assert_array_equal(result[key], 0)


def test_reference_shared_nodes(dtype):
    data = scene(dtype, shared=True)
    data['fixed'][0, 0] = True
    data['element_force'] = np.arange(24, dtype=dtype).reshape(1, 2, 4, 3) / 64
    data['element_valid'] = np.array([[True, False]])
    data['node_force'][0, 1] = [.25, .125, 0]
    data['external_force'][0, 0, 2] = -.25
    check(data)


def test_external_support(dtype):
    data = scene(dtype)
    data['body_fixed'][:] = True
    data['force'][:] = [.25, 0, 0]
    data['torque'][:] = [0, .125, 0]
    check(data)


def test_reference_two_steps(dtype):
    data = scene(dtype, shared=True)
    first = check(data)
    data.update({key: first[key] for key in STATE})
    second = check(data)
    for key in ('reaction', 'point_force', 'body_torque'):
        assert not np.array_equal(first[key], second[key])


def test_delayed_support_load(dtype):
    data = scene(dtype)
    for key in ('vel', 'velocity', 'omega', 'body_velocity'):
        data[key].fill(0)
    data['position'][0] = data['reference']
    data['xquat'][:] = [1, 0, 0, 0]
    data['local_anchor'] = data['points'] - data['xpos'][0]
    first = check(data)
    assert np.any(first['feedback'])
    np.testing.assert_array_equal(first['body_force'], 0)
    np.testing.assert_array_equal(first['body_torque'], 0)
    np.testing.assert_array_equal(first['total_node_force'], first['feedback'])
    data.update({key: first[key] for key in STATE})
    second = check(data)
    assert np.any(second['body_velocity']) and np.any(second['omega'])


def test_leave_neighborhood(dtype):
    data = scene(dtype)
    data['vel'][:] = [2, 0, 0]
    data['dt'][:] = .5
    data['fixed'][:] = True
    first = check(data)
    assert np.any(first['reaction'])
    data.update({key: first[key] for key in STATE})
    second = check(data)
    assert np.any(second['reaction'][0, 0])
    np.testing.assert_array_equal(second['reaction'][0, 1], 0)
    data.update({key: second[key] for key in STATE})
    third = check(data)
    for key in ('reaction', 'feedback', 'boundary_density', 'total_force'):
        np.testing.assert_array_equal(third[key], 0)
    assert np.any(third['point_force'])


def test_rest(dtype):
    data = scene(dtype)
    for key in ('vel', 'velocity', 'omega', 'body_velocity'):
        data[key].fill(0)
    data['position'][0] = data['reference']
    data['xquat'][:] = [1, 0, 0, 0]
    data['local_anchor'] = data['points'] - data['xpos'][0]
    data['pos'][:] = [.5, 0, 0]
    data['faces'][:] = [0, 1, 2]
    data['weights'][:] = [[.75, .25, 0], [.25, .75, 0]]
    data['boundary_mass'][:] = .5
    data['fixed'][:] = True
    result = check(data)
    assert np.any(result['feedback'])
    for key in STATE:
        np.testing.assert_array_equal(result[key], data[key])
    for key in ('point_force', 'total_force', 'body_torque'):
        np.testing.assert_array_equal(result[key], 0)


def test_mixed_batch(dtype):
    data = scene(dtype, 129, shared=True)
    rows = np.arange(129)
    data['pos'][:, 0, 0] += rows / 64
    data['position'][:, 2, 2] += rows / 512
    data['xpos'][:, 0, 1] -= rows / 256
    data['dt'] += rows / 4096
    data['fixed'][::2, 1] = True
    data['body_fixed'][1::3] = True
    data['body_mass'][2::7] = 0
    data['active'][::5, 0] = False
    data['active'][::4, 1] = False
    check(data)


def test_internal_face_unbound_link(dtype):
    data = scene(dtype, shared=True)
    data['faces'][0] = [2, 1, 0]
    data['candidates'][1] = [0, -1]
    result = sph_fem_body(**data)
    np.testing.assert_array_equal(result['boundary_valid'], [[False, True]])
    np.testing.assert_array_equal(result['embedded'].owner, [0, -1])
    np.testing.assert_array_equal(result['reaction'][0, 0], 0)
    np.testing.assert_array_equal(result['point_force'][0, 1], 0)
    np.testing.assert_array_equal(result['body_force'][0, 0], -result['point_force'][0, 0])


def test_distinct_bodies(dtype):
    data = scene(dtype)
    for key in (*STATE[4:], 'body_mass'):
        data[key] = data[key].repeat(2, axis=1)
    data['body_id'] = np.array([1, 0])
    data['xpos'][0, 1, 0] += .25
    data['body_fixed'] = np.array([[True, False]])
    result = sph_fem_body(**data)
    expected = -result['point_force'][:, ::-1]
    np.testing.assert_array_equal(result['body_force'], expected)
    np.testing.assert_array_equal(result['body_reaction'][0, 0], -expected[0, 0])
    np.testing.assert_array_equal(result['body_reaction'][0, 1], 0)
    arm = data['local_anchor'][::-1, [2, 0, 1]]
    np.testing.assert_array_equal(result['body_torque'], np.cross(arm, expected))
    np.testing.assert_array_equal(result['body_velocity'][0, 0], data['body_velocity'][0, 0])
    np.testing.assert_array_equal(result['body_velocity'][0, 1], data['body_velocity'][0, 1] + expected[0, 1] / 64)


def test_particle_pair(dtype):
    data = scene(dtype)
    for key in ('pos', 'vel', 'mass', 'valid'):
        data[key] = data[key].repeat(2, axis=1)
    data['pos'][0] = [[3, 0, 0], [3.5, 0, 0]]
    data['vel'][0] = [[0, 0, 0], [0, 1, 0]]
    result = sph_fem_body(**data)
    kernel = 315 / (64 * np.pi)
    density = kernel * .75 * (1 + .75**3)
    pressure = .5 * (density - 1)
    strength = (.75 / density)**2
    first = strength * np.array([-6 * kernel * .75**2 * pressure, .125 * 45 / (2 * np.pi), 0])
    expected = np.array([[first, -first]])
    ratio = abs(result['total_force'].astype(float) - expected) / (16 * np.finfo(dtype).eps * (1 + abs(expected)))
    assert ratio.max() <= 1
    np.testing.assert_array_equal(result['feedback'], 0)
    np.testing.assert_array_equal(result['total_force'].sum(1), 0)
