"""Independent mass-weighted velocity-space projections and impulse balances, then the kernel.

The kernel cases cover snapshot fits, degeneracies and simultaneous commits in NKI simulation, and compile
the same cluster graph against changing particle snapshots for trn2.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.pbd.shape.pbd_cluster_damping.reference import pbd_cluster_damping
from neuron_sim.pbd.shape.pbd_cluster_damping.reference import pbd_cluster_damping as reference


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def _inputs(dtype, nenv=1):
    rng = np.random.default_rng(23)
    nodes = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1], [1, 1, 0]], dtype)
    shape = (nenv, len(nodes))
    return dict(position=np.tile(nodes, (nenv, 1, 1)), velocity=rng.normal(size=(*shape, 3)).astype(dtype),
                mass=rng.uniform(0.5, 2, shape).astype(dtype), membership=np.ones((1, len(nodes)), bool),
                fixed=np.zeros(shape, bool), valid=np.ones(shape, bool), damping=0.625)


def _check(actual, expected, terms=None):
    expected = np.asarray(expected, float)
    assert actual.shape == expected.shape
    scale = np.abs(expected) if terms is None else terms
    limit = 16 * np.finfo(actual.dtype).eps * (1 + scale)
    ratio = np.max(np.abs(actual.astype(float) - expected) / limit, initial=0)
    assert ratio <= 1


def _projection(position, velocity, mass):
    center = np.average(position, axis=0, weights=mass)
    translation = np.average(velocity, axis=0, weights=mass)
    offsets = position - center
    axes = np.cross(np.eye(3), offsets[:, None, :]).swapaxes(1, 2)
    root = np.sqrt(mass[:, None])
    design = (root[..., None] * axes).reshape(-1, 3)
    target = (root * (velocity - translation)).ravel()
    basis, upper = np.linalg.qr(design)
    spin = np.linalg.solve(upper, basis.T @ target)
    rigid = translation + axes @ spin
    moments = np.cross(offsets, mass[:, None] * velocity)
    return center, translation, moments, spin, rigid


@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('damping', [0, 0.375, 1])
def test_free_projection(dtype, nenv, damping):
    data = _inputs(dtype, nenv)
    data['damping'] = damping
    data['position'] += np.random.default_rng(42).uniform(-0.1, 0.1, data['position'].shape).astype(dtype)
    for array in data.values():
        if isinstance(array, np.ndarray):
            array.flags.writeable = False
    result = pbd_cluster_damping(**data)
    for field in result:
        assert field.dtype == dtype
    np.testing.assert_array_equal(result.reaction_impulse, 0)
    if not damping:
        np.testing.assert_array_equal(result.velocity, data['velocity'])
    for env in range(nenv):
        position, velocity, mass = (data[key][env].astype(float) for key in ('position', 'velocity', 'mass'))
        center, translation, moments, spin, rigid = _projection(position, velocity, mass)
        _check(result.center[env, 0], center)
        _check(result.center_velocity[env, 0], translation)
        _check(result.angular_momentum[env, 0], moments.sum(axis=0), np.abs(moments).sum(axis=0))
        _check(result.angular_velocity[env, 0], spin)
        after = result.velocity[env]
        _check(after, velocity - damping * (velocity - rigid))
        if dtype == np.float64:
            before = mass[:, None] * velocity
            final = mass[:, None] * after
            _check(final.sum(axis=0), before.sum(axis=0), np.abs(before).sum(axis=0))
            torque = np.cross(position, before)
            _check(np.cross(position, final).sum(axis=0), torque.sum(axis=0), np.abs(torque).sum(axis=0))
            _check(after - rigid, (1 - damping) * (velocity - rigid), np.abs(velocity) + np.abs(rigid))
            lost = np.sum(mass[:, None] * (velocity**2 - after**2))
            _check(lost, damping * (2 - damping) * np.sum(mass[:, None] * (velocity - rigid)**2))
            if damping:
                assert lost > 0


@pytest.mark.parametrize('spin', [[0, 0, 0], [1, -2, 0.5]])
def test_rigid_motion(dtype, spin):
    data = _inputs(dtype)
    data['velocity'][:] = np.cross(spin, data['position']) + [2, -1, 3]
    data['damping'] = 1
    result = pbd_cluster_damping(**data)
    _check(result.angular_velocity[0, 0], spin)
    _check(result.velocity, data['velocity'])


def test_collinear_minimum_spin(dtype):
    data = _inputs(dtype)
    axis = np.array([1, 2, -1], dtype)
    data['position'][0] = np.arange(-3, 3)[:, None] * axis
    data['mass'][:] = 1
    radius = data['position'] + axis / 2
    spin = np.array([2, 0, 2], dtype)
    rigid = np.cross(spin, radius) + 1
    data['velocity'][:] = rigid + radius
    result = pbd_cluster_damping(**data)
    _check(result.angular_velocity[0, 0], spin)
    _check(result.velocity, rigid + (1 - data['damping']) * radius)


def test_coincident(dtype):
    data = _inputs(dtype)
    data['position'][:] = [0.3, 1.7, -2.1]
    data['damping'] = 1
    result = pbd_cluster_damping(**data)
    mean = np.average(data['velocity'][0].astype(float), weights=data['mass'][0].astype(float), axis=0)
    _check(result.velocity, np.broadcast_to(mean, result.velocity.shape))
    np.testing.assert_array_equal(result.angular_velocity, 0)
    np.testing.assert_array_equal(result.angular_momentum, 0)


@pytest.mark.parametrize('clusters', [0, 1, 3])
def test_empty_singleton_and_unassigned(dtype, clusters):
    data = _inputs(dtype)
    data['membership'] = np.zeros((clusters, 6), bool)
    data['membership'][1:, 2] = True
    result = pbd_cluster_damping(**data)
    assert result.center.shape == (1, clusters, 3)
    np.testing.assert_array_equal(result.velocity, data['velocity'])
    np.testing.assert_array_equal(result.center[:, :1], 0)
    np.testing.assert_array_equal(result.angular_velocity, 0)
    if clusters > 1:
        np.testing.assert_array_equal(result.center[:, 1], data['position'][:, 2])
        np.testing.assert_array_equal(result.center_velocity[:, 1], data['velocity'][:, 2])


@pytest.mark.parametrize('anchored', [False, True])
def test_shared_impulses(dtype, anchored):
    data = _inputs(dtype, 3)
    data['membership'] = np.array([[1, 1, 0, 0, 0, 0], [0, 1, 1, 0, 0, 0], [0, 0, 1, 0, 0, 0]], bool)
    data['position'][:, :3] = [[0, 1, 0], [1, 1, 0], [2, 1, 0]]
    data['mass'][:, :3] = [1, 3, 1]
    data['velocity'][:, :3] = [[4, 0, 0], [0, 0, 0], [8, 0, 0]]
    data['fixed'][:, 1] = anchored
    if anchored:
        data['velocity'][:, 1] = 99
    data['valid'][1, 2] = False
    data['valid'][2, :3] = False
    for field in ('mass', 'velocity', 'position'):
        data[field][~data['valid']] = np.nan
    data['damping'] = 1
    with np.errstate(all='raise'):
        result = pbd_cluster_damping(**data)
    expected = data['velocity'].copy()
    expected[:, :3] = 0
    expected[0, :3, 0] = [2.5, 0 if anchored else 1.5, 5]
    expected[1, :2, 0] = [1, 0 if anchored else 1]
    reaction = np.zeros_like(expected)
    if anchored:
        reaction[:, 1, 0] = [4.5, 3, 0]
    np.testing.assert_array_equal(result.velocity, expected)
    np.testing.assert_array_equal(result.reaction_impulse, reaction)
    np.testing.assert_array_equal(result.center_velocity[:, :, 0], [[1, 2, 8], [1, 0, 0], [0, 0, 0]])
    for field in result[:4]:
        np.testing.assert_array_equal(field[2], 0)


def test_support_balance(dtype):
    data = _inputs(dtype)
    data['fixed'][0, [1, 3]] = True
    result = pbd_cluster_damping(**data)
    position, velocity, mass = (data[key][0].astype(float) for key in ('position', 'velocity', 'mass'))
    fixed = data['fixed'][0]
    velocity[fixed] = 0
    rigid = _projection(position, velocity, mass)[-1]
    delta = data['damping'] * (rigid - velocity)
    impulse = mass[:, None] * delta
    _check(result.reaction_impulse[0, fixed], impulse[fixed])
    _check(result.velocity[0, ~fixed], (velocity + delta)[~fixed])
    np.testing.assert_array_equal(result.velocity[0, fixed], 0)
    np.testing.assert_array_equal(result.reaction_impulse[0, ~fixed], 0)
    if dtype == np.float64:
        applied = mass[:, None] * (result.velocity[0] - velocity) + result.reaction_impulse[0]
        _check(applied.sum(axis=0), np.zeros(3), np.abs(impulse).sum(axis=0))
        _check(np.cross(position, applied).sum(axis=0), np.zeros(3), np.abs(np.cross(position, impulse)).sum(axis=0))


def test_all_fixed(dtype):
    data = _inputs(dtype)
    data['fixed'][:] = True
    for field in pbd_cluster_damping(**data)[1:]:
        np.testing.assert_array_equal(field, 0)


@pytest.mark.parametrize('damping', [-0.01, 1.01, np.nan, np.inf, [0.5]])
def test_bad_fraction(damping):
    data = _inputs(np.float32)
    data['damping'] = damping
    with pytest.raises(ValueError):
        pbd_cluster_damping(**data)


@pytest.mark.parametrize('mass', [0, -1, np.inf, np.nan])
def test_bad_mass(mass):
    data = _inputs(np.float64)
    data['mass'][0, 2] = mass
    with pytest.raises(ValueError):
        pbd_cluster_damping(**data)


MEMBERS = np.array([[1, 1, 1, 1, 1, 0, 0, 0], [0, 0, 0, 1, 1, 1, 1, 0],
                    [0, 0, 0, 1, 0, 0, 0, 0], [0] * 8], bool)
CASES = ('free', 'anchor', 'line', 'coincident', 'masked', 'rigid', 'off', 'fixed')


def frame(nenv, case):
    rng = np.random.default_rng(314 + nenv)
    nodes = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1],
                      [0, 1, 2], [1, 0, 2], [2, 2, 2]], np.float32)
    shape = (nenv, len(nodes))
    position = np.tile(nodes, (nenv, 1, 1))
    position += rng.uniform(-.08, .08, position.shape).astype(np.float32)
    velocity = rng.normal(size=position.shape).astype(np.float32)
    mass = rng.uniform(.5, 2, shape).astype(np.float32)
    fixed, valid = np.zeros(shape, bool), np.ones(shape, bool)
    damping = .625
    if case == 'anchor':
        position *= [1.25, .875, 1.125]
        fixed[:, [0, 3]] = True
        velocity[fixed] = np.nan
        damping = 1.
    elif case == 'line':
        position[:] = np.arange(8)[:, None] * [1, 2, -1]
        mass[:] = 1
        damping = .3
    elif case == 'coincident':
        position[:] = [.3, -1.7, 2.1]
        damping = 1.
    elif case == 'masked':
        valid[::3, 4:7] = False
        valid[1::3, :7] = False
        valid[2::3, 3] = False
        fixed[:, 1] = True
        for field in (position, velocity, mass):
            field[~valid] = np.nan
    elif case == 'rigid':
        velocity[:] = np.cross([.5, -.25, 1.], position) + [1, 2, -1]
    elif case == 'off':
        damping = 0.
        velocity[:, 0, 0] = -0.
    elif case == 'fixed':
        fixed[:] = True
    return dict(position=position, velocity=velocity, mass=mass, fixed=fixed, valid=valid,
                membership=MEMBERS, damping=damping)


def run(leaf, data, launch):
    from neuron_sim.pbd.shape.pbd_cluster_damping import kernel

    nenv = len(data['mass'])
    state = SimpleNamespace(**(data | dict(nenv=nenv, initial_velocity=data['velocity'],
                                           damping=np.full(nenv, data['damping'], np.float32))))
    chunks = [launch(index, args) for index, args in enumerate(leaf.batches(state))]
    assert len(chunks) == (nenv + 127) // 128
    return kernel.ClusterDamping(*(np.concatenate(parts)[:nenv, 0] for parts in zip(*chunks, strict=True)))


def check(data, result):
    expected = reference(**data)
    for name, actual, target in zip(expected._fields, result, expected, strict=True):
        assert actual.shape == target.shape and actual.dtype == target.dtype == np.float32
        assert np.isfinite(actual).all()
        error = abs(actual.astype(float) - target)
        ratio = error / (16 * np.finfo(np.float32).eps * (1 + abs(target.astype(float))))
        assert ratio.max() <= 1, name
    fixed, valid = data['fixed'], data['valid']
    members = valid[:, None] & data['membership']
    active = members & (members.sum(2, keepdims=True) > 1)
    unchanged = fixed | ~valid | ~active.any(1) | (data['damping'] == 0)
    np.testing.assert_array_equal(result.velocity[unchanged].view('u4'), expected.velocity[unchanged].view('u4'))
    np.testing.assert_array_equal(result.reaction_impulse[~fixed | ~valid], 0.)
    for field in result[:4]:
        np.testing.assert_array_equal(field[~members.any(2)], 0.)


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('case', CASES)
def test_snapshot(nenv, case):
    from neuron_sim.pbd.shape.pbd_cluster_damping import kernel

    data = frame(nenv, case)
    for value in data.values():
        if isinstance(value, np.ndarray):
            value.flags.writeable = False
    result = kernel.pbd_cluster_damping(**data)
    check(data, result)
    if case == 'line':
        axial = result.angular_velocity @ np.array([1, 2, -1], np.float32)
        np.testing.assert_allclose(axial, 0, atol=16 * np.finfo(np.float32).eps)
    if case == 'coincident':
        np.testing.assert_array_equal(result.angular_velocity, 0.)


@pytest.mark.simulator
def test_same_build():
    from neuron_sim.pbd.shape.pbd_cluster_damping import kernel

    leaf = kernel.build(MEMBERS)
    for case in CASES:
        data = frame(7, case)
        check(data, run(leaf, data, lambda index, args: leaf.simulate_batch(*args)))


@pytest.mark.simulator
@pytest.mark.parametrize('anchored', [True, False])
def test_shared_balance(anchored):
    from neuron_sim.pbd.shape.pbd_cluster_damping import kernel

    data = frame(1, 'free')
    data['membership'] = np.array([[1, 1, 0], [0, 1, 1], [0, 0, 1]], bool)
    data.update(position=np.array([[[0, 0, 0], [1, 0, 0], [2, 0, 0]]], np.float32),
                velocity=np.array([[[4, 0, 0], [0, 0, 0], [8, 0, 0]]], np.float32),
                mass=np.array([[1, 3, 1]], np.float32), fixed=np.array([[False, anchored, False]]),
                valid=np.ones((1, 3), bool), damping=1.)
    result = kernel.pbd_cluster_damping(**data)
    check(data, result)
    np.testing.assert_array_equal(result.velocity[0, :, 0], [2.5, 0 if anchored else 1.5, 5])
    np.testing.assert_array_equal(result.reaction_impulse[0, :, 0], [0, 4.5 if anchored else 0, 0])


@pytest.mark.simulator
@pytest.mark.parametrize('fraction', [0., .375, 1.])
def test_internal_energy(fraction):
    from neuron_sim.pbd.shape.pbd_cluster_damping import kernel

    data = frame(7, 'free')
    data.update(membership=MEMBERS[:1], damping=fraction)
    result = kernel.pbd_cluster_damping(**data)
    check(data, result)
    fit = reference(**data)
    rigid = fit.center_velocity + np.cross(fit.angular_velocity, data['position'] - fit.center)
    mass = data['mass'][:, :5, None].astype(float)

    def energy(speed):
        return (mass * (speed[:, :5].astype(float) - rigid[:, :5]) ** 2).sum((1, 2))

    target = (1 - fraction) ** 2 * energy(data['velocity'])
    assert np.all(abs(energy(result.velocity) - target) <= 16 * np.finfo(np.float32).eps * (1 + target))


@pytest.mark.simulator
@pytest.mark.parametrize('case', ['dtype', 'mass', 'damping', 'membership'])
def test_invalid_inputs(case):
    from neuron_sim.pbd.shape.pbd_cluster_damping import kernel

    data = frame(1, 'free')
    if case == 'dtype':
        data['position'] = data['position'].astype(float)
    elif case == 'mass':
        data['mass'][0, 0] = 0
    elif case == 'damping':
        data['damping'] = np.nan
    else:
        data['membership'] = MEMBERS.astype(int)
    with pytest.raises(TypeError if case == 'dtype' else ValueError):
        kernel.pbd_cluster_damping(**data)


@pytest.fixture(scope='module')
def leaf():
    from neuron_sim.pbd.shape.pbd_cluster_damping import kernel

    return kernel.build(MEMBERS)


@pytest.mark.compiled
@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('case', CASES)
def test_compiled(leaf, nenv, case, tmp_path, monkeypatch):
    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
    from tests.support.compiled import compile_trn2

    def launch(index, args):
        folder = tmp_path / str(index)
        folder.mkdir()
        neff, output = compile_trn2(leaf.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        assert len(output) == 6
        return output

    data = frame(nenv, case)
    check(data, run(leaf, data, launch))
