"""Independent generalized-coordinate systems for three-way velocity joints.

Compare both NKI execution paths with all sixteen fields.
"""

from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from neuron_sim.coupling.deformable.rigid_cloth_cable_joint import reference as numpy_ref
from neuron_sim.coupling.deformable.rigid_cloth_cable_joint.reference import run
from tests.support import compiled
from tests.support.chip_probe import resources

SPEEDS = ('velocity', 'omega', 'cloth_velocity', 'cable_velocity')
LOADS = ('body_impulse', 'angular_impulse', 'cloth_impulse', 'cable_impulse')


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def check(actual, expected):
    expected = np.asarray(expected, dtype=np.float64)
    ratio = abs(actual.astype(np.float64) - expected) / (16 * np.finfo(actual.dtype).eps * (1 + abs(expected)))
    assert np.all(ratio <= 1), ratio.max()
    return ratio.max(initial=0)


def scene(dtype, count=1):
    rng = np.random.default_rng(3806)
    quat = rng.normal(size=(count, 2, 4))
    quat /= np.linalg.norm(quat, axis=-1, keepdims=True)

    def speed(size):
        return rng.uniform(-.3, .3, (count, size, 3)).astype(dtype)

    return dict(velocity=speed(2), omega=speed(2), xquat=quat.astype(dtype),
                inv_mass=np.array([.5, .75], dtype=dtype),
                inv_inertia=np.array([[1, .1, 0], [.1, .8, -.2], [0, -.2, .9]], dtype=dtype),
                cloth_velocity=speed(5), cloth_inv_mass=np.array([1, 1.2, .8, .7, 1.1], dtype=dtype),
                cable_velocity=speed(4), cable_inv_mass=np.array([.8, 1, 1.1, .9], dtype=dtype),
                bindings=np.array([[0, 0, 1, 2, 0, 1], [1, 3, 2, 1, 1, 2], [0, 4, 0, 3, 2, 3]]),
                local_anchor=speed(3), weights=np.array([[.2, .5, .3], [.25, 0, .75], [1, 0, 0]], dtype=dtype),
                coordinate=np.array([.3, 1, 0], dtype=dtype),
                compliance=rng.uniform(.1, .45, (count, 3, 2)).astype(dtype), iterations=3)


def dense(data, env, state):
    sizes = [len(value) for value in state]
    start = np.cumsum([0, *sizes]) * 3
    initial = np.concatenate(state).ravel()
    inverse = np.zeros((initial.size, initial.size))
    eye = np.eye(3)

    def columns(group, index):
        first = start[group] + 3 * index
        return slice(first, first + 3)

    for group, name in enumerate(('inv_mass', 'inv_mass', 'cloth_inv_mass', 'cable_inv_mass')):
        for index, value in enumerate(data[name]):
            block = columns(group, index)
            if value:
                inverse[block, block] = data['inv_inertia'] if group == 1 else value * eye

    count = len(data['bindings'])
    sample = np.zeros((count, 3, 3, initial.size))
    for joint, (owner, *nodes) in enumerate(data['bindings']):
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, data['xquat'][env, owner].astype(float))
        arm = rotation.reshape(3, 3) @ data['local_anchor'][env, joint]
        sample[joint, 0, :, columns(0, owner)] = eye
        sample[joint, 0, :, columns(1, owner)] = np.cross(eye, arm).T
        for node, weight in zip(nodes[:3], data['weights'][joint], strict=True):
            sample[joint, 1, :, columns(2, node)] = weight * eye
        fraction = float(data['coordinate'][joint])
        sample[joint, 2, :, columns(3, nodes[3])] = (1 - fraction) * eye
        sample[joint, 2, :, columns(3, nodes[4])] = fraction * eye
    jac = (sample[:, 1:] - sample[:, :1]).reshape(6 * count, -1)
    system = jac @ inverse @ jac.T + np.diag(data['compliance'][env].ravel().repeat(3))
    rhs = -jac @ initial
    solution = np.zeros_like(rhs)
    blocks = [slice(6 * joint, 6 * joint + 6) for joint in range(count)]
    for _ in range(data['iterations']):
        for rows in blocks:
            solution[rows] = 0
            solution[rows] = np.linalg.solve(system[rows, rows], rhs[rows] - system[rows] @ solution)
    loads = jac.T @ solution
    final = initial + inverse @ loads
    result = dict(point_velocity=sample @ initial, response=np.stack([system[rows, rows] for rows in blocks]),
                  impulse=solution.reshape(count, 2, 3))
    for group, (speed, load) in enumerate(zip(SPEEDS, LOADS, strict=True)):
        section = slice(start[group], start[group + 1])
        result[speed] = final[section].reshape(-1, 3)
        result[load] = loads[section].reshape(-1, 3)
        result[load.replace('impulse', 'reaction')] = np.where(
            inverse.diagonal()[section] == 0, -loads[section], 0).reshape(-1, 3)
    return result


@pytest.mark.parametrize('count', [1, 7, 129])
@pytest.mark.parametrize('fixed', [False, True])
def test_shared_two_steps(dtype, count, fixed):
    data = scene(dtype, count)
    if fixed:
        for name in ('inv_mass', 'cloth_inv_mass', 'cable_inv_mass'):
            data[name][0] = 0
    reference = [data[name].astype(float) for name in SPEEDS]
    peak = 0
    for _ in range(2):
        before = {name: value.copy() for name, value in data.items() if isinstance(value, np.ndarray)}
        result = run(**data)
        assert not result.rank_deficient.any()
        for name, value in before.items():
            assert data[name].tobytes() == value.tobytes()
        for env in range(count):
            expected = dense(data, env, [value[env] for value in reference])
            for name, value in expected.items():
                actual = getattr(result, name)
                assert actual.dtype == dtype
                peak = max(peak, check(actual[env], value))
            for name, value in zip(SPEEDS, reference, strict=True):
                value[env] = expected[name]
        for name in SPEEDS:
            updated = getattr(result, name)
            if fixed:
                assert updated[:, 0].tobytes() == data[name][:, 0].tobytes()
            data[name] = updated


def single(dtype):
    data = scene(dtype)
    for name in SPEEDS:
        data[name].fill(0)
    for name in ('inv_mass', 'cloth_inv_mass', 'cable_inv_mass'):
        data[name].fill(1)
    data.update(bindings=[[0, 0, 1, 2, 0, 1]], weights=[1, 0, 0], coordinate=0,
                local_anchor=[0, 0, 0], xquat=[1, 0, 0, 0], inv_inertia=np.eye(3, dtype=dtype),
                compliance=0, iterations=1)
    return data


def test_eccentric(dtype):
    data = single(dtype)
    data['local_anchor'] = [1, 0, 0]
    data['omega'][0, 0, 2] = 5
    result = run(**data)
    np.testing.assert_array_equal(result.point_velocity[0, 0, 0], [0, 5, 0])
    check(result.impulse[0, 0], [[0, 1, 0], [0, 1, 0]])
    check(result.angular_impulse[0, 0], [0, 0, -2])
    check(result.omega[0, 0], [0, 0, 3])
    check(result.velocity[0, 0], [0, -2, 0])


def test_translation(dtype):
    data = scene(dtype, 7)
    data['omega'].fill(0)
    for name in ('velocity', 'cloth_velocity', 'cable_velocity'):
        data[name][:] = [.3, -2.9, 1.6]
    result = run(**data)
    np.testing.assert_array_equal(result.impulse, 0)
    for name in SPEEDS:
        assert getattr(result, name).tobytes() == data[name].tobytes()


def test_momentum(dtype):
    data = scene(dtype, 129)
    result = run(**data)
    changes = []
    for name, inverse in [('velocity', 'inv_mass'), ('cloth_velocity', 'cloth_inv_mass'),
                          ('cable_velocity', 'cable_inv_mass')]:
        changes.append((getattr(result, name).astype(float) - data[name]) / data[inverse][:, None])
    check(np.concatenate(changes, axis=1).sum(axis=1).astype(dtype), 0)


@pytest.mark.parametrize('mobile', ['inv_mass', 'cloth_inv_mass', 'cable_inv_mass', None])
def test_singular(dtype, mobile):
    data = single(dtype)
    for name in ('inv_mass', 'cloth_inv_mass', 'cable_inv_mass'):
        data[name].fill(int(name == mobile))
    data['velocity'][0, 0] = [2, 0, 0]
    data['cloth_velocity'][0, 0] = [-2, 0, 0]
    result = run(**data)
    assert result.rank_deficient[0, 0]
    expected = {'inv_mass': [1.5, 1.5], 'cloth_inv_mass': [4, 0], 'cable_inv_mass': [0, 2], None: [0, 0]}[mobile]
    check(result.impulse[0, 0], np.outer(expected, [1, 0, 0]))
    for name, load, inverse in zip(SPEEDS, LOADS, ('inv_mass', 'inv_mass', 'cloth_inv_mass', 'cable_inv_mass'),
                                   strict=True):
        if inverse != mobile:
            assert getattr(result, name).tobytes() == data[name].tobytes()
            np.testing.assert_array_equal(getattr(result, load.replace('impulse', 'reaction')), -getattr(result, load))
    if mobile is None:
        np.testing.assert_array_equal(result.impulse, 0)


def test_compliance_memory(dtype):
    data = single(dtype)
    data['velocity'][0, 0, 0] = 6
    data.update(compliance=[1, 4], iterations=5)
    result = run(**data)
    check(result.impulse[0, 0, :, 0], [30 / 17, 12 / 17])
    check(result.velocity[0, 0, 0], 60 / 17)


def test_redundant_bindings_mixed_rank(dtype):
    data = single(dtype)
    for name in SPEEDS:
        data[name] = np.repeat(data[name], 4, axis=0)
    data['velocity'][:, 0, 0] = 6
    data.update(bindings=data['bindings'] * 2, iterations=2,
                inv_mass=[[1], [1], [0], [0]], cloth_inv_mass=[[1], [0], [1], [0]],
                cable_inv_mass=[[1], [0], [0], [0]])
    result = run(**data)
    np.testing.assert_array_equal(result.rank_deficient, [[False] * 2] + [[True] * 2] * 3)
    check(result.impulse[:, 0, :, 0], [[2, 2], [3, 3], [6, 0], [0, 0]])
    check(result.impulse[:, 1], 0)
    check(result.velocity[:, 0, 0], [2, 0, 6, 6])
    check(result.body_reaction[:, 0, 0], [0, 0, 6, 0])


def test_moving_fixed_body_torque(dtype):
    data = single(dtype)
    data['inv_mass'][0] = 0
    data['omega'][0, 0] = [0, 0, 2]
    data.update(local_anchor=[1, 0, 0], coordinate=1, weights=[0, 1, 0])
    result = run(**data)
    np.testing.assert_array_equal(result.angular_reaction[0, 0], [0, 0, 4])
    np.testing.assert_array_equal(result.body_reaction[0, 0], [0, 4, 0])
    np.testing.assert_array_equal(result.omega, data['omega'])
    for speed in (result.cloth_velocity, result.cable_velocity):
        np.testing.assert_array_equal(speed[0, 0], 0)
        np.testing.assert_array_equal(speed[0, 1], [0, 2, 0])


@pytest.mark.parametrize('empty', [False, True])
def test_no_sweep(dtype, empty):
    data = single(dtype)
    data['velocity'][0, 0, 0] = 3
    if empty:
        data['bindings'] = np.empty((0, 6), dtype=int)
    else:
        data['iterations'] = 0
    result = run(**data)
    assert result.response.shape == (1, int(not empty), 6, 6)
    for name in SPEEDS:
        assert getattr(result, name).tobytes() == data[name].tobytes()
    for name in LOADS:
        np.testing.assert_array_equal(getattr(result, name), 0)


@pytest.mark.parametrize(('name', 'invalid'), [('weights', [.1, .2, .3]), ('coordinate', 1.1),
                                              ('bindings', [[0, 0, 1, 1, 0, 1]]), ('compliance', -1),
                                              ('iterations', -1), ('cloth_inv_mass', np.nan)])
def test_invalid(dtype, name, invalid):
    data = single(dtype)
    data[name] = invalid
    with pytest.raises(ValueError):
        run(**data)


CASES = ('coupled', 'eccentric', 'shared', 'moving_support', 'mixed_rank', 'common', 'compliant', 'tail',
         'zero', 'empty')
LIMIT = 16 * np.finfo(np.float32).eps
MASSES = ('inv_mass', 'inv_mass', 'cloth_inv_mass', 'cable_inv_mass')


def _case(case):
    if case in ('shared', 'tail', 'common'):
        data = scene(np.float32, 129 if case == 'tail' else 7)
        if case == 'common':
            for name in SPEEDS:
                data[name][:] = 0 if name == 'omega' else [.3, -2.9, 1.6]
        if case == 'tail':
            for name in set(MASSES):
                data[name] = np.tile(data[name], (129, 1))
                data[name][::2, 0] = 0
            data['iterations'] = 2
        return data
    data = single(np.float32)
    data['velocity'][0, 0, 0] = 6
    if case == 'coupled':
        data['cloth_inv_mass'][0] = 2
        data['cable_inv_mass'][0] = 4
    elif case == 'eccentric':
        data.update(local_anchor=[1, 0, 0], coordinate=.25, weights=[.5, .25, .25])
        data['omega'][0, 0, 2] = 5
    elif case == 'moving_support':
        data.update(local_anchor=[1, 0, 0], coordinate=1, weights=[0, 1, 0], inv_inertia=np.nan)
        data['inv_mass'].fill(0)
        data['omega'][0, 0] = [-0., 0, 2]
    elif case == 'mixed_rank':
        for name in SPEEDS:
            data[name] = np.repeat(data[name], 5, axis=0)
        data['cloth_velocity'][:, 0, 0] = -2
        data.update(inv_mass=[[1], [1], [0], [0], [0]], cloth_inv_mass=[[1], [0], [1], [0], [0]],
                    cable_inv_mass=[[1], [0], [0], [1], [0]], iterations=2, bindings=data['bindings'] * 2)
    elif case == 'compliant':
        data.update(compliance=[1, 4], iterations=4)
    elif case == 'zero':
        data['iterations'] = 0
    elif case == 'empty':
        data['bindings'] = np.empty((0, 6), dtype=int)
        data['cloth_inv_mass'][0] = 0
    return data


def _check(case, data, actual, reference):
    from neuron_sim.coupling.deformable.rigid_cloth_cable_joint import kernel as joint

    assert actual._fields == reference._fields == joint.BINDING.writes
    worst = (0., '', 0)
    for name in reference._fields:
        value, target = getattr(actual, name), getattr(reference, name)
        assert value.shape == target.shape and value.dtype == target.dtype, name
        if name == 'rank_deficient' or not target.size:
            np.testing.assert_array_equal(value, target, strict=True)
            continue
        assert np.isfinite(value).all(), name
        ratio = abs(value.astype(float) - target) / (LIMIT * (1 + abs(target.astype(float))))
        index = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio[index] <= 1, (name, index, value[index], target[index], ratio[index])
        worst = max(worst, (float(ratio[index]), name, int(index[0])))
    for name, mass in zip(SPEEDS, MASSES, strict=True):
        fixed = np.broadcast_to(data[mass], data[name].shape[:2]) == 0
        assert getattr(actual, name)[fixed].tobytes() == data[name][fixed].tobytes()
    if case == 'coupled':
        block = actual.response[0, 0]
        np.testing.assert_array_equal(block[:3, 3:], np.eye(3))
        impulses = actual.impulse[0, 0, :, 0]
        np.testing.assert_allclose(impulses, [12 / 7, 6 / 7], rtol=LIMIT, atol=LIMIT)
        assert not np.allclose(impulses, [6 / 3, 6 / 5])
    elif case == 'shared':
        for env in range(7):
            expected = dense(data, env, [data[name][env].astype(float) for name in SPEEDS])
            for name, target in expected.items():
                np.testing.assert_allclose(getattr(actual, name)[env], target, rtol=LIMIT, atol=LIMIT)
    elif case == 'mixed_rank':
        np.testing.assert_array_equal(actual.rank_deficient[:, 0], [False, True, True, True, True])
        np.testing.assert_allclose(actual.impulse[1, 0, :, 0], [3.5, 3.5], rtol=LIMIT, atol=LIMIT)
        for env, side in ((2, 1), (3, 0), (4, 0), (4, 1)):
            assert actual.impulse[env, :, side].tobytes() == reference.impulse[env, :, side].tobytes()
    elif case in ('common', 'zero', 'empty'):
        np.testing.assert_array_equal(actual.impulse, 0)
        for name in SPEEDS:
            assert getattr(actual, name).tobytes() == data[name].tobytes()


@pytest.mark.simulator
@pytest.mark.parametrize('case', CASES)
def test_nki(case):
    from neuron_sim.coupling.deformable.rigid_cloth_cable_joint import kernel as joint
    from neuron_sim.runtime import conv as _conv

    data = _case(case)
    reference = numpy_ref.run(**data)
    with patch.object(numpy_ref, 'run', side_effect=AssertionError('unexpected reference call')), \
            patch.object(_conv.nki, 'simulate', wraps=_conv.nki.simulate) as simulate:
        actual = joint.run(**data)
    assert simulate.call_count == (2 if case == 'tail' else 1)
    _check(case, data, actual, reference)


@pytest.mark.compiled
@pytest.mark.parametrize('case', CASES)
def test_trn2(case, tmp_path):
    from nki import _config

    from neuron_sim.coupling.deformable.rigid_cloth_cable_joint import kernel as joint
    from neuron_sim.runtime import conv as _conv

    compiler = compiled.fresh()
    data = _case(case)
    reference = numpy_ref.run(**data)
    kernel, fields = joint.prepare(**data)
    assert kernel.sbuf_peak <= _conv.CAPACITY
    chunks = []
    for batch, args in enumerate(kernel.batches(fields)):
        folder = tmp_path / str(batch)
        folder.mkdir()
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
            neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                                  simulate_compiled=True)
        stats = resources(folder)
        assert Path(neff).stat().st_size == stats['neff_bytes'] > 0
        assert 0 < stats['sbuf_bytes_per_partition'] <= _conv.CAPACITY
        chunks.append(outputs)
    values = []
    physical = dict(zip(kernel.output_names, zip(*chunks, strict=True), strict=True))
    for name, target in zip(reference._fields, reference, strict=True):
        if name not in physical:
            assert not target.size
            values.append(np.empty_like(target))
            continue
        parts = physical[name]
        value = np.concatenate(parts).reshape(-1, *target.shape[1:])[:fields.nenv]
        if target.dtype == np.bool_:
            assert value.dtype == np.int32 and np.isin(value, (0, 1)).all()
            value = value.astype(bool)
        values.append(value)
    _check(case, data, joint.JointResult(*values), reference)
