"""Independent material-coordinate, virtual-work and rigid-step checks.

Shared scenarios for the NKI and scheduled trn2 programs.
"""

import mujoco
import numpy as np
import pytest

from neuron_sim.coupling.fem_rigid.fem_rigid_attachment.reference import fem_rigid_attachment
from neuron_sim.coupling.fem_rigid.fem_rigid_attachment.reference import fem_rigid_attachment as numpy_ref


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _scene(dtype, count=1):
    rng = np.random.default_rng(903)

    def vectors(*shape):
        return rng.integers(-8, 9, (count, *shape, 3)).astype(dtype) / 16

    reference = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, -1]], dtype)
    env = np.arange(count)
    return dict(
        reference=reference, tets=np.array([[0, 1, 2, 3], [2, 4, 1, 0]]),
        points=np.array([[1, 2, 3], [3, 1, -2], [2, 4, 1], [9, 0, 0]], dtype) / 8,
        candidates=np.array([[1, 0], [0, 1], [0, -1], [0, 1]]), body_id=np.array([1, 1, 0, 0]),
        local_anchor=np.array([[1, 2, -1], [-2, 0, 1], [2, 1, 0], [0, 0, 0]], dtype) / 4,
        stiffness=np.array([2, 1, 0, 3], dtype), damping=np.array([0.5, 0, 1, 1], dtype),
        active=(env[:, None] + np.arange(4)) % 5 != 4,
        position=reference + vectors(5), velocity=vectors(5), element_force=vectors(2, 4),
        valid=np.column_stack((env % 3 != 1, env % 4 != 2)), external_force=vectors(5),
        inv_mass=np.array([1, 0.5, 2, 1.5, 1], dtype), fixed=(env[:, None] + np.arange(5)) % 4 == 0,
        xpos=vectors(2), xquat=np.tile(np.array([[1, 0, 0, 0], [1, -1, 1, 1]], dtype), (count, 1, 1))
        / np.array([1, 2], dtype)[:, None], body_velocity=vectors(2), omega=vectors(2),
        mass=np.array([2, 3], dtype), inertia=np.array([[2, 0.25, 0], [0.25, 3, 0.5], [0, 0.5, 4]], dtype),
        force=vectors(2), torque=vectors(2), body_fixed=(env[:, None] + np.arange(2)) % 3 == 0,
        dt=(1 + env % 3).astype(dtype) / 128,
    )


def _check(actual, expected):
    assert actual.shape == expected.shape
    ratio = abs(actual.astype(float) - expected) / ((abs(expected) + 1) * 16 * np.finfo(actual.dtype).eps)
    assert np.max(ratio, initial=0) <= 1


def _rotation(quat):
    matrix = np.empty(9)
    mujoco.mju_quat2Mat(matrix, quat)
    return matrix.reshape(3, 3)


def _reference(data, result):
    dtype = data['position'].dtype
    for group in (result.embedded[2:], result[1:6], result.nodal, result.rigid, result[8:]):
        assert all(field.dtype == dtype for field in group)
    fields = {key: value.astype(float) if value.dtype == dtype else value for key, value in data.items()}
    owners = np.array([0, 1, 0, -1])
    weights = np.zeros((4, 4))
    for link, owner in enumerate(owners):
        if owner >= 0:
            vertices = fields['reference'][fields['tets'][owner]]
            weights[link] = np.linalg.solve(np.vstack((vertices.T, np.ones(4))), np.r_[fields['points'][link], 1])
    np.testing.assert_array_equal(result.embedded.owner, owners)
    np.testing.assert_array_equal(result.embedded.valid, owners >= 0)
    _check(result.embedded.weights, weights)
    for env, step in enumerate(fields['dt']):
        internal = np.zeros((5, 3))
        scattered = np.zeros((5, 3))
        loads = np.zeros((2, 3))
        moments = np.zeros((2, 3))
        for elem, nodes in enumerate(fields['tets']):
            if fields['valid'][env, elem]:
                for slot, node in enumerate(nodes):
                    internal[node] += fields['element_force'][env, elem, slot]
        for link, body in enumerate(fields['body_id']):
            arm = _rotation(fields['xquat'][env, body]) @ fields['local_anchor'][link]
            anchor = fields['xpos'][env, body] + arm
            speed = fields['body_velocity'][env, body] - np.cross(arm, fields['omega'][env, body])
            _check(result.anchor_position[env, link], anchor)
            _check(result.anchor_velocity[env, link], speed)
            point = np.zeros(3)
            motion = np.zeros(3)
            nodes = fields['tets'][owners[link]]
            for node, weight in zip(nodes, weights[link], strict=True):
                point += weight * fields['position'][env, node]
                motion += weight * fields['velocity'][env, node]
            _check(result.embedded.position[env, link], point)
            _check(result.embedded.velocity[env, link], motion)
            if owners[link] < 0 or not fields['active'][env, link]:
                np.testing.assert_array_equal(result.point_force[env, link], 0)
                continue
            load = fields['stiffness'][link] * (anchor - point) + fields['damping'][link] * (speed - motion)
            _check(result.point_force[env, link], load)
            for node, weight in zip(nodes, weights[link], strict=True):
                scattered[node] += weight * load
            loads[body] -= load
            moments[body] += np.cross(load, arm)
        _check(result.embedded.external_force[env], scattered)
        _check(result.body_force[env], loads)
        _check(result.body_torque[env], moments)
        _check(result.nodal.internal_force[env], internal)
        total = internal + scattered + fields['external_force'][env]
        _check(result.nodal.total_force[env], total)
        for node, fixed in enumerate(fields['fixed'][env]):
            pos = fields['position'][env, node]
            vel = fields['velocity'][env, node]
            _check(result.node_reaction[env, node], -total[node] if fixed else np.zeros(3))
            if fixed:
                np.testing.assert_array_equal(result.nodal.position[env, node], pos)
                np.testing.assert_array_equal(result.nodal.velocity[env, node], vel)
            else:
                vel = vel + step * fields['inv_mass'][node] * total[node]
                _check(result.nodal.velocity[env, node], vel)
                _check(result.nodal.position[env, node], pos + step * vel)
        for body, mass in enumerate(fields['mass']):
            fixed = fields['body_fixed'][env, body] or mass == 0
            force = loads[body] + fields['force'][env, body]
            torque = moments[body] + fields['torque'][env, body]
            _check(result.body_reaction[env, body], -force if fixed else np.zeros(3))
            _check(result.torque_reaction[env, body], -torque if fixed else np.zeros(3))
            pos, quat, vel, spin = (fields[key][env, body] for key in ('xpos', 'xquat', 'body_velocity', 'omega'))
            rigid = result.rigid
            if fixed:
                for actual, expected in zip(rigid[3:], (vel, spin, pos, quat), strict=True):
                    np.testing.assert_array_equal(actual[env, body], expected)
                continue
            rotation = _rotation(quat)
            local = rotation.T @ spin
            inertia = fields['inertia']
            rhs = rotation.T @ torque - np.cross(local, inertia @ local)
            local += step * np.linalg.solve(inertia, rhs)
            updated = quat.copy()
            mujoco.mju_quatIntegrate(updated, local, step)
            vel = vel + step * force / mass
            _check(rigid.velocity[env, body], vel)
            _check(rigid.omega[env, body], rotation @ local)
            _check(rigid.xpos[env, body], pos + step * vel)
            _check(rigid.xquat[env, body], updated)


@pytest.mark.parametrize('count', [1, 7, 129])
def test_two_steps(dtype, count):
    data = _scene(dtype, count)
    for _frame in range(2):
        original = {key: value.copy() for key, value in data.items()}
        result = fem_rigid_attachment(**data)
        for key, value in data.items():
            np.testing.assert_array_equal(value, original[key])
        _reference(original, result)
        data.update(position=result.nodal.position, velocity=result.nodal.velocity, xpos=result.rigid.xpos,
                    xquat=result.rigid.xquat, body_velocity=result.rigid.velocity, omega=result.rigid.omega,
                    active=np.roll(data['active'], 1, axis=1), element_force=-data['element_force'])


def test_work_and_balance(dtype):
    data = _scene(dtype, 7)
    result = fem_rigid_attachment(**data)
    delta = np.random.default_rng(71).integers(-8, 9, (7, 5, 3)).astype(dtype) / 16
    mapping = np.array([[2, 1, 2, 3, 0], [2, 3, 1, 0, 2], [1, 2, 4, 1, 0], [0, 0, 0, 0, 0]], dtype) / 8
    node_force = result.embedded.external_force
    work = (result.point_force * (mapping @ delta)).sum((1, 2))
    np.testing.assert_array_equal((node_force * delta).sum((1, 2)), work)
    np.testing.assert_array_equal(node_force.sum(1) + result.body_force.sum(1), 0)
    origin = np.array([2, -1, 3], dtype)
    moment = np.cross(data['position'] - origin, node_force).sum(1)
    moment += (np.cross(data['xpos'] - origin, result.body_force) + result.body_torque).sum(1)
    gap = mapping @ data['position'] - result.anchor_position
    couple = np.cross(gap, result.point_force).sum(1)
    assert np.any(couple)
    np.testing.assert_array_equal(moment, couple)


def test_common_translation(dtype):
    data = _scene(dtype)
    data['omega'].fill(0)
    data['velocity'][:] = data['body_velocity'][:] = [1, -2, 3]
    first = fem_rigid_attachment(**data)
    for key in ('position', 'xpos'):
        data[key] += [2, 3, -1]
    data['damping'].fill(0)
    second = fem_rigid_attachment(**data)
    np.testing.assert_array_equal(first.point_force, second.point_force)
    np.testing.assert_array_equal(first.body_torque, second.body_torque)
    moment = np.cross(data['position'], second.embedded.external_force).sum(1)
    moment += (np.cross(data['xpos'], second.body_force) + second.body_torque).sum(1)
    np.testing.assert_array_equal(moment, 0)


def test_environment_mask_and_empty_links(dtype):
    data = _scene(dtype, 7)
    data['active'] = (np.arange(7) % 2 == 0)[:, None]
    mixed = fem_rigid_attachment(**data)
    assert np.all(np.any(mixed.point_force[::2], axis=(1, 2)))
    np.testing.assert_array_equal(mixed.point_force[1::2], 0)
    for key in ('points', 'candidates', 'body_id', 'local_anchor', 'stiffness', 'damping'):
        data[key] = data[key][:0]
    empty = fem_rigid_attachment(**data)
    assert empty.point_force.shape == (7, 0, 3)
    for before, after in zip((*mixed.nodal, *mixed.rigid), (*empty.nodal, *empty.rigid), strict=True):
        np.testing.assert_array_equal(before[1::2], after[1::2])


def test_pure_rotation(dtype):
    data = _scene(dtype)
    for key in ('velocity', 'body_velocity', 'stiffness', 'omega'):
        data[key].fill(0)
    data['omega'][0, 1, 2] = 4
    data['xquat'][0, 1] = [1, 0, 0, 0]
    result = fem_rigid_attachment(**data)
    np.testing.assert_array_equal(result.anchor_velocity[0, 0], [-2, 1, 0])
    np.testing.assert_array_equal(result.point_force[0, 0], [-1, 0.5, 0])
    np.testing.assert_array_equal(result.body_torque[0, 1], [-0.125, -0.25, -0.625])


@pytest.mark.parametrize('mode', ['off', 'zero', 'massless'])
def test_support_and_switches(dtype, mode):
    data = _scene(dtype, 7)
    if mode == 'off':
        data['active'].fill(False)
    elif mode == 'zero':
        data['stiffness'].fill(0)
        data['damping'].fill(0)
    else:
        data['mass'][1] = 0
    result = fem_rigid_attachment(**data)
    _reference(data, result)
    if mode != 'massless':
        for load in (result.point_force, result.embedded.external_force, result.body_force, result.body_torque):
            np.testing.assert_array_equal(load, 0)


@pytest.mark.parametrize('key', ['stiffness', 'damping'])
def test_negative_coefficient(dtype, key):
    data = _scene(dtype)
    data[key][1] = -1
    with pytest.raises(ValueError, match='nonnegative'):
        fem_rigid_attachment(**data)


CASES = [('shared', 1), ('supports', 7), ('translation', 7), ('spin', 7), ('rebind', 7),
         ('switch', 7), ('mixed', 129)]
STATIC = ('tets', 'candidates', 'body_id')
LIMIT = 16 * np.finfo(np.float32).eps


def build():
    from neuron_sim.coupling.fem_rigid.fem_rigid_attachment import kernel as attachment

    data = _scene(np.float32)
    return attachment.build(*(data[name] for name in STATIC), len(data['reference']), data['xpos'].shape[1])


def fields(result, prefix=''):
    for name, value in result._asdict().items():
        if isinstance(value, tuple):
            yield from fields(value, prefix + name + '.')
        else:
            yield prefix + name, value


def check(actual, expected, data, case, frame):
    observed = dict(fields(actual))
    targets = dict(fields(expected))
    assert observed.keys() == targets.keys() and len(targets) == 25
    for name, target in targets.items():
        value = observed[name]
        assert value.shape == target.shape and value.dtype == target.dtype, name
        if target.dtype != np.float32:
            np.testing.assert_array_equal(value, target, err_msg=name)
            continue
        assert np.isfinite(value).all() and np.isfinite(target).all(), name
        delta = abs(value.astype(float) - target)
        fraction = delta / ((abs(target.astype(float)) + 1) * LIMIT)
        if not delta.size:
            continue
        where = np.unravel_index(delta.argmax(), delta.shape)
        worst = np.unravel_index(fraction.argmax(), fraction.shape)
        report = (f'{case}/{frame} {name} max={delta.max():.10g} index={tuple(map(int, where))} '
                  f'fraction={fraction.max():.10g} worst={tuple(map(int, worst))}')
        assert fraction.max() <= 1, report
    fixed = data['fixed']
    locked = data['body_fixed'] | (data['mass'] == 0)
    for name, source in (('velocity', 'body_velocity'), ('omega', 'omega'), ('xpos', 'xpos'), ('xquat', 'xquat')):
        np.testing.assert_array_equal(getattr(actual.rigid, name)[locked].view('u4'), data[source][locked].view('u4'))
    for name in ('position', 'velocity'):
        np.testing.assert_array_equal(getattr(actual.nodal, name)[fixed].view('u4'), data[name][fixed].view('u4'))
    disabled = ~(data['active'] & expected.embedded.valid)
    for value in (actual.point_force[disabled], actual.rigid.inv_mass[locked], actual.rigid.inv_inertia[locked],
                  actual.body_reaction[~locked], actual.torque_reaction[~locked], actual.node_reaction[~fixed],
                  actual.embedded.position[:, ~expected.embedded.valid],
                  actual.embedded.velocity[:, ~expected.embedded.valid]):
        np.testing.assert_array_equal(value.view('u4'), 0)


def advance(data, result):
    data.update(position=result.nodal.position, velocity=result.nodal.velocity, xpos=result.rigid.xpos,
                xquat=result.rigid.xquat, body_velocity=result.rigid.velocity, omega=result.rigid.omega)


def exercise(leaf, launch, case, count):
    data = _scene(np.float32, count)
    if case == 'supports':
        data['mass'][1] = 0
        data['xpos'][:, 1, 0] = -0.
        data['velocity'][data['fixed']] = -0.
    elif case == 'translation':
        data['omega'].fill(0)
        data['velocity'][:] = data['body_velocity'][:] = [1, -2, 3]
        data['stiffness'].fill(0)
    elif case == 'spin':
        for name in ('velocity', 'body_velocity', 'stiffness', 'omega'):
            data[name].fill(0)
        data['omega'][:, 1, 2] = 4
        data['xquat'][:, 1] = [1, 0, 0, 0]
    elif case == 'mixed':
        env = np.arange(count, dtype=np.float32)[:, None]
        data['stiffness'] = data['stiffness'] * (1 + env % 4 / 8)
        data['damping'] = (env % 7) / 8
        data['active'][-1] = [True, False, True, False]
    reference = data.copy()
    launches = 0
    first = None

    def dispatch(*args):
        nonlocal launches, first
        launches += 1
        outputs = launch(*args)
        assert len(outputs) == len(leaf.writes)
        batches = (count + 127) // 128
        if (launches - 1) % batches == 0:
            first = [tile[0].copy() for tile in outputs]
        if count % 128 and launches % batches == 0:
            for tile, original in zip(outputs, first, strict=True):
                padding = tile[count % 128:]
                np.testing.assert_array_equal(padding, np.broadcast_to(original, padding.shape))
        return outputs

    steps = 2 if case in ('switch', 'mixed', 'rebind') else 1
    for frame in range(steps):
        if frame:
            for inputs in (data, reference):
                inputs['active'] = ~inputs['active'] if case != 'switch' else np.zeros_like(inputs['active'])
                inputs['element_force'] = -inputs['element_force']
                inputs['stiffness'] = inputs['stiffness'] * .75
                inputs['damping'] = inputs['damping'] + .25
                if case == 'rebind':
                    inputs['points'] = inputs['points'][[1, 0, 3, 2]]
                    inputs['local_anchor'] = -inputs['local_anchor']
                    inputs['active'] = np.ones_like(inputs['active'])
        expected = numpy_ref(**reference)
        actual = leaf.run(**{name: value for name, value in data.items() if name not in STATIC}, launch=dispatch)
        check(actual, expected, data, case, frame)
        if case in ('shared', 'supports', 'spin'):
            _reference(data, actual)
        if case == 'shared':
            assert np.any(actual.point_force[0, 0]) and np.any(actual.point_force[0, 1])
            np.testing.assert_array_equal(actual.body_force[:, 1], -actual.point_force[:, :2].sum(1))
            mapping = np.array([[2, 1, 2, 3, 0], [2, 3, 1, 0, 2], [1, 2, 4, 1, 0], [0, 0, 0, 0, 0]]) / 8
            delta = np.arange(15).reshape(5, 3) / 8
            np.testing.assert_array_equal((actual.embedded.external_force * delta).sum(),
                                          (actual.point_force * (mapping @ delta)).sum())
        if case == 'translation' or (case == 'switch' and frame):
            for load in (actual.point_force, actual.embedded.external_force, actual.body_force, actual.body_torque):
                np.testing.assert_array_equal(load, 0)
        if case == 'switch' and not frame:
            assert all(np.any(load) for load in (actual.point_force, actual.embedded.external_force,
                                                actual.body_force, actual.body_torque))
        if case == 'rebind' and frame:
            np.testing.assert_array_equal(actual.embedded.owner, [1, 0, -1, 0])
        advance(data, actual)
        advance(reference, expected)
    assert launches == steps * ((count + 127) // 128)


@pytest.mark.simulator
@pytest.mark.parametrize('case,count', CASES)
def test_attachment(case, count):
    leaf = build()
    exercise(leaf, leaf.simulate_batch, case, count)


@pytest.mark.simulator
def test_overwrite_loses_shared_body(monkeypatch):
    from neuron_sim.coupling.fem_rigid.fem_rigid_attachment import kernel as attachment
    from neuron_sim.runtime import conv as _conv

    monkeypatch.setattr(_conv, 'scatter_add_static', _conv.scatter_static)
    data = _scene(np.float32)
    data['candidates'] = np.array([0, 1, 0, 1])
    actual = attachment.fem_rigid_attachment(**data)
    with pytest.raises(AssertionError, match='body_force'):
        check(actual, numpy_ref(**data), data, 'overwrite', 0)


@pytest.mark.simulator
@pytest.mark.parametrize('empty', ['links', 'nodes', 'bodies', 'environments'])
def test_empty_axes(empty):
    from neuron_sim.coupling.fem_rigid.fem_rigid_attachment import kernel as attachment

    data = _scene(np.float32, 0 if empty == 'environments' else 7)
    if empty in ('links', 'bodies'):
        for name in ('points', 'candidates', 'body_id', 'local_anchor', 'stiffness', 'damping'):
            data[name] = data[name][:0]
        data['active'] = data['active'][:, :0]
    if empty == 'nodes':
        for name in ('reference', 'tets', 'inv_mass'):
            data[name] = data[name][:0]
        for name in ('position', 'velocity', 'external_force', 'fixed', 'element_force', 'valid'):
            data[name] = data[name][:, :0]
    if empty == 'bodies':
        for name in ('xpos', 'xquat', 'body_velocity', 'omega', 'body_fixed', 'force', 'torque'):
            data[name] = data[name][:, :0]
        data['mass'] = data['mass'][:0]
    check(attachment.fem_rigid_attachment(**data), numpy_ref(**data), data, empty, 0)
