"""Dense whole-system Jacobian model for ordered maximal-coordinate steps.

Both physical execution paths are compared with the reference and the dense model.
"""

import inspect

import mujoco
import numpy as np
import pytest

from neuron_sim.constraint.maximal.maximal_free_motion import reference as maximal_free_motion
from neuron_sim.constraint.maximal.maximal_joint_step import reference as step
from neuron_sim.constraint.maximal.maximal_joint_step import reference as numpy_ref
from neuron_sim.constraint.maximal.maximal_joint_step.static import BINDING, STAGES, Joint
from tests.constraint.maximal.test_maximal_mixed_joint_step import compiled as compiled

STATE = ('xpos', 'xquat', 'velocity', 'omega')
KINDS = ('ball', 'hinge', 'slider', 'fixed')


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _unit(value):
    return value / np.linalg.norm(value, axis=-1, keepdims=True)


def _scene(dtype, kinds=KINDS, nenv=7):
    rng = np.random.default_rng(901)
    count = len(kinds) + 1
    order = np.roll(np.arange(count)[::-1], -1) if count > 2 else [1, 0]
    joints = []
    for index, kind in enumerate(kinds):
        axes = ((1, .2, -.3), (1, .1, -.25)) if kind == 'hinge' else (.3, 1, -.2)
        joints.append(Joint(kind, (order[index], order[index + 1]), rng.normal(0, .08, (2, 3)), axes,
                            _unit(np.array([[1, .1, .03, 0], [1, 0, .06, -.1]])), (.05, -.02, .07),
                            _unit(np.array([1, -.04, .06, .02]))))
    shape = (nenv, count)
    data = {name: rng.normal(0, .2, (*shape, 3)).astype(dtype)
            for name in ('xpos', 'velocity', 'omega', 'force', 'torque')}
    quat = rng.uniform(-.12, .12, (*shape, 4)) + [1, .13, -.15, .08]
    inertia = np.array([[1.3, .14, -.05], [.14, 1.1, .09], [-.05, .09, 1.5]])
    data.update(xquat=_unit(quat).astype(dtype), mass=np.linspace(.8, 1.5, count, dtype=dtype),
                inertia=(inertia * np.linspace(.9, 1.3, count)[:, None, None]).astype(dtype),
                gravity=rng.normal(size=(nenv, 3)).astype(dtype), dt=np.linspace(.025, .05, nenv, dtype=dtype),
                joints=tuple(joints), beta=np.linspace(.01, .03, nenv, dtype=dtype),
                active=np.ones((nenv, len(kinds)), bool), fixed=np.zeros(shape, bool), kinematic=np.zeros(shape, bool))
    return data


def _rotation(quat):
    matrix = np.empty(9)
    mujoco.mju_quat2Mat(matrix, _unit(np.asarray(quat, float)))
    return matrix.reshape(3, 3)


def _log(matrix):
    quat = np.empty(4)
    mujoco.mju_mat2Quat(quat, matrix.flatten())
    vector = np.empty(3)
    mujoco.mju_quat2Vel(vector, quat, 1.)
    return vector


def _skew(vector):
    first, second, third = vector
    return np.array([[0, -third, second], [third, 0, -first], [-second, first, 0]])


def _rows(joint, rotation, points, point_map, spin_map):
    first, second = joint.body_id
    gap = points[1] - points[0]
    linear = point_map[1] - point_map[0]
    angular = spin_map[second] - spin_map[first]
    if joint.kind == 'ball':
        return linear, gap
    if joint.kind == 'fixed':
        frame = rotation[first] @ _rotation(joint.local_quat[0])
        offset = frame @ joint.ref_pos
        target = frame @ _rotation(joint.refquat)
        actual = rotation[second] @ _rotation(joint.local_quat[1])
        jac = np.vstack((linear + _skew(offset) @ spin_map[first], angular))
        return jac, np.r_[gap - offset, _log(actual @ target.T)]
    hinge = joint.kind == 'hinge'
    axis = _unit(np.array(joint.local_axis[0] if hinge else joint.local_axis))
    seed = np.eye(3)[1 if abs(axis[1]) < .5 else 2]
    third = _unit(np.cross(axis, seed))
    transverse = np.stack((np.cross(third, axis), third)) @ rotation[first].T
    if hinge:
        other = rotation[second] @ _unit(np.array(joint.local_axis[1]))
        return np.vstack((linear, -transverse @ _skew(other) @ angular)), np.r_[gap, transverse @ other]
    moving = linear + _skew(gap) @ spin_map[first]
    target = rotation[first] @ _rotation(joint.refquat)
    return np.vstack((transverse @ moving, angular)), np.r_[transverse @ gap, _log(rotation[second] @ target.T)]


def _reference(data, env):
    pos, quat, velocity, omega = (data[name][env].astype(float) for name in STATE)
    count = len(pos)
    dt = float(data['dt'][env])
    rotation = np.stack([_rotation(value) for value in quat])
    mass = data['mass'].astype(float)
    dynamic = ~(data['fixed'][env] | data['kinematic'][env]) & (mass > 0)
    inverse = np.zeros((6 * count, 6 * count))
    basis = np.eye(6 * count).reshape(count, 6, -1)
    spin_map = basis[:, 3:]
    for body in np.flatnonzero(dynamic):
        world = rotation[body] @ data['inertia'][body] @ rotation[body].T
        net = data['torque'][env, body] - np.cross(omega[body], world @ omega[body])
        omega[body] += dt * np.linalg.solve(world, net)
        velocity[body] += dt * (data['gravity'][env] + data['force'][env, body] / mass[body])
        start = 6 * body
        inverse[start:start+3, start:start+3] = np.eye(3) / mass[body]
        inverse[start+3:start+6, start+3:start+6] = np.linalg.inv(world)
    speed = np.column_stack((velocity, omega)).ravel()
    slots = len(data['joints'])
    anchors = np.empty((slots, 2, 3))
    rates = np.empty_like(anchors)
    impulse = np.zeros((slots, 6))
    inactive = np.ones(slots, bool)
    for slot, joint in enumerate(data['joints']):
        maps = []
        for end, body in enumerate(joint.body_id):
            arm = rotation[body] @ joint.local_anchor[end]
            anchors[slot, end] = pos[body] + arm
            maps.append(basis[body, :3] - _skew(arm) @ spin_map[body])
            rates[slot, end] = maps[-1] @ speed
        if not data['active'][env, slot] or not dynamic[list(joint.body_id)].any():
            continue
        jac, error = _rows(joint, rotation, anchors[slot], maps, spin_map)
        rhs = -jac @ speed - float(data['beta'][env]) / dt * error
        solution = np.linalg.solve(jac @ inverse @ jac.T, rhs)
        speed += inverse @ jac.T @ solution
        impulse[slot, :len(solution)] = solution
        inactive[slot] = False
    velocity, omega = np.split(speed.reshape(count, 6), 2, axis=1)
    for body in np.flatnonzero(dynamic):
        pos[body] += dt * velocity[body]
        mujoco.mju_quatIntegrate(quat[body], rotation[body].T @ omega[body], dt)
        mujoco.mju_normalize4(quat[body])
    return pos, quat, velocity, omega, anchors, rates, impulse, inactive


def _reference_check(data, reference=None):
    source = data if reference is None else reference
    expected = tuple(map(np.stack, zip(*(_reference(source, env) for env in range(len(data['xpos']))), strict=True)))
    before = {key: value.copy() for key, value in data.items() if isinstance(value, np.ndarray)}
    output = step.run(**data)
    dtype = data['xpos'].dtype
    pinned = data['fixed'] | data['kinematic'] | (data['mass'] == 0)
    for key, value in before.items():
        assert data[key].tobytes() == value.tobytes()
    for name in STATE:
        assert getattr(output, name)[pinned].tobytes() == data[name][pinned].tobytes()
    np.testing.assert_array_equal(output.no_response, expected[-1], strict=True)
    zeros = expected[-2] == 0
    assert output.impulse[zeros].tobytes() == np.zeros(zeros.sum(), dtype).tobytes()
    for name, actual, target in zip(BINDING.writes[:-1], output[:-1], expected[:-1], strict=True):
        assert actual.dtype == dtype and actual.shape == target.shape
        bound = 16 * np.finfo(dtype).eps if dtype == np.float32 else 1e-12
        ratio = np.max(abs(actual - target) / ((1 + abs(target)) * bound), initial=0.)
        assert ratio <= 1, (name, ratio)
    return output, expected


def test_binding():
    assert step.BINDING is BINDING and STAGES == ()
    assert BINDING.segment == 'maximal_joint_step'
    assert BINDING.reads == tuple(inspect.signature(step.run).parameters)
    assert BINDING.writes == step.JointStepResult._fields


@pytest.mark.parametrize('kind', KINDS)
def test_two_body(dtype, kind):
    data = _scene(dtype, (kind,))
    data['fixed'][1, 1] = True
    data['kinematic'][2, 0] = True
    data['fixed'][3] = True
    data['active'][4] = False
    _reference_check(data)


@pytest.mark.parametrize('nenv', [1, 129])
def test_mixed_chain(dtype, nenv):
    data = _scene(dtype, nenv=nenv)
    data['active'][1::3, 1::2] = False
    data['fixed'][2::4, 3] = True
    data['kinematic'][3::4, 1] = True
    _reference_check(data)


def test_reference_resume(dtype):
    data = _scene(dtype)
    data['mass'][0] = 0
    data['inertia'][0] = 0
    reference = data.copy()
    for enabled in (True, False, False, True, True):
        data['active'][::2] = enabled
        data['active'][1::2, 2] = not enabled
        result, expected = _reference_check(data, reference)
        data.update(zip(STATE, result[:4], strict=True))
        reference.update(zip(STATE, expected[:4], strict=True))


@pytest.mark.parametrize('enabled', [False, True])
def test_no_response(dtype, enabled):
    data = _scene(dtype, ('hinge',), nenv=1)
    data['active'].fill(enabled)
    data['xquat'][:] = (.5, .5, .5, .5)
    if enabled:
        data['joints'] = (data['joints'][0]._replace(local_axis=((1, 0, 0), (-1, 0, 0))),)
    for key in ('omega', 'force', 'torque', 'gravity'):
        data[key].fill(0)
    result = step.run(**data)
    assert result.no_response.all()
    assert result.impulse.tobytes() == np.zeros((1, 1, 6), dtype).tobytes()
    assert result.xquat.tobytes() == data['xquat'].tobytes()
    assert result.velocity.tobytes() == data['velocity'].tobytes()
    assert result.omega.tobytes() == data['omega'].tobytes()
    np.testing.assert_array_equal(result.xpos, data['xpos'] + data['dt'][:, None, None] * data['velocity'])


def test_no_joints(dtype):
    _reference_check(_scene(dtype, ()))


@pytest.mark.parametrize('change', [dict(body_id=(-1, 0)), dict(body_id=(1, 1)), dict(body_id=(0, 2)),
                                    dict(body_id=(1., 0.)), dict(kind='unknown')])
def test_bad_topology(change):
    data = _scene(np.float64, ('ball',))
    data['joints'] = (data['joints'][0]._replace(**change),)
    with pytest.raises(ValueError, match='body IDs|joint'):
        step.run(**data)


BOUND = 16 * np.finfo(np.float32).eps


@pytest.fixture(params=['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def execute(request, compiled):
    from neuron_sim.constraint.maximal.maximal_joint_step import kernel
    from neuron_sim.runtime import conv as _conv

    def run(data, group=1):
        topology = tuple((joint.kind, tuple(joint.body_id)) for joint in data['joints'])
        batches = []

        def launch(leaf, *args):
            assert (leaf.segment, leaf.reads, leaf.writes) == (BINDING.segment, BINDING.reads, BINDING.writes)
            assert 0 < leaf.sbuf_peak <= _conv.CAPACITY
            batches.append(leaf.shapes)
            if request.param == 'trn2':
                values = compiled((leaf.shapes, topology), leaf, args)
            else:
                values = leaf.simulate_batch(*args)
            assert values[-1].dtype == np.int32 and np.isin(values[-1], [0, 1]).all()
            return values

        before = {key: value.tobytes() for key, value in data.items() if isinstance(value, np.ndarray)}
        actual = kernel.run(**data, G=group, launch=launch)
        assert len(batches) == (len(data['xpos']) + 128 * group - 1) // (128 * group)
        assert all(data[key].tobytes() == value for key, value in before.items())
        return actual

    return run


def _compare(actual, expected, data):
    from neuron_sim.constraint.maximal.maximal_joint_step import kernel

    assert kernel.BINDING is BINDING and actual._fields == BINDING.writes
    np.testing.assert_array_equal(actual.no_response, expected[-1], strict=True)
    blocked = actual.impulse[expected[-1]]
    assert blocked.tobytes() == np.zeros_like(blocked).tobytes()
    pinned = data['fixed'] | data['kinematic'] | (data['mass'] == 0)
    for name in STATE:
        assert getattr(actual, name)[pinned].tobytes() == data[name][pinned].tobytes()
    for index, joint in enumerate(data['joints']):
        size = dict(ball=3, hinge=5, slider=5, fixed=6)[joint.kind]
        padding = actual.impulse[:, index, size:]
        assert padding.tobytes() == np.zeros_like(padding).tobytes()
    peak, worst = 0., None
    for name, value, target in zip(BINDING.writes[:-1], actual[:-1], expected[:-1], strict=True):
        assert value.dtype == np.float32 and value.shape == target.shape and np.isfinite(value).all()
        target = target.astype(float)
        ratio = abs(value - target) / (BOUND * (1 + abs(target)))
        assert np.isfinite(ratio).all()
        if ratio.max(initial=0) > peak:
            peak = float(ratio.max())
            worst = name, tuple(map(int, np.unravel_index(ratio.argmax(), ratio.shape)))
    assert peak <= 1, (peak, worst)


def _residuals(data, actual, expected):
    """Reconstruct each effective system at its ordered pre-projection velocity."""
    free = maximal_free_motion.run(*(data[name].astype(float) for name in BINDING.reads[:10]),
                                   data['fixed'], data['kinematic'])
    nenv, count = data['xpos'].shape[:2]
    basis = np.eye(6 * count).reshape(count, 6, -1)
    spins = basis[:, 3:]
    condition, peak = 0., 0.
    for env in range(nenv):
        rotation = np.stack([_rotation(quat) for quat in data['xquat'][env]])
        inverse = np.zeros((6 * count, 6 * count))
        for body in range(count):
            start = 6 * body
            inverse[start:start+3, start:start+3] = np.eye(3) * free.inv_mass[env, body]
            inverse[start+3:start+6, start+3:start+6] = free.inv_inertia[env, body]
        speed = np.column_stack((free.velocity[env], free.omega[env])).ravel()
        for index, joint in enumerate(data['joints']):
            if expected.no_response[env, index]:
                continue
            points, maps = [], []
            for body, offset in zip(joint.body_id, joint.local_anchor, strict=True):
                arm = rotation[body] @ offset
                points.append(data['xpos'][env, body] + arm)
                maps.append(basis[body, :3] - _skew(arm) @ spins[body])
            jac, error = _rows(joint, rotation, points, maps, spins)
            matrix = jac @ inverse @ jac.T
            rhs = -jac @ speed - float(data['beta'][env]) / data['dt'][env].item() * error
            solution = actual.impulse[env, index, :len(rhs)].astype(float)
            bound = BOUND * (abs(matrix) @ abs(solution) + abs(rhs) + 1)
            ratio = abs(matrix @ solution - rhs) / bound
            assert np.all(ratio <= 1), (env, index, ratio)
            peak = max(peak, float(ratio.max()))
            condition = max(condition, float(np.linalg.cond(matrix, np.inf)))
            speed += inverse @ jac.T @ np.linalg.solve(matrix, rhs)
    assert condition <= 64


def _check(data, execute, group=1):
    expected = numpy_ref.run(**data)
    actual = execute(data, group)
    _compare(actual, expected, data)
    _residuals(data, actual, expected)
    return actual


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_chain(execute, nenv):
    data = _scene(np.float32, nenv=nenv)
    data['active'][1::3, 1::2] = False
    data['fixed'][2::4, 3] = True
    data['kinematic'][3::4, 1] = True
    actual = _check(data, execute)
    dense = tuple(map(np.stack, zip(*(_reference(data, env) for env in range(nenv)), strict=True)))
    _compare(actual, dense, data)


@pytest.mark.simulator
@pytest.mark.parametrize('kind', KINDS)
def test_isolated_slot(execute, kind):
    data = _scene(np.float32)
    index = KINDS.index(kind)
    data['active'][:] = False
    data['active'][:, index] = True
    first, second = data['joints'][index].body_id
    data['fixed'][1, first] = True
    data['kinematic'][2, second] = True
    data['fixed'][3, [first, second]] = True
    data['velocity'][1, first, 0] = -0.
    data['velocity'][2, second, 1] = -0.
    data['active'][4] = False
    data['joints'][index].local_anchor[:] *= 1.7
    actual = _check(data, execute)
    np.testing.assert_array_equal(actual.no_response[:, index], [False, False, False, True, True, False, False])


@pytest.mark.simulator
@pytest.mark.parametrize('case', ['star', 'zero_mass', 'opposed', 'disabled', 'empty'])
def test_topology(execute, case):
    data = _scene(np.float32, () if case == 'empty' else KINDS)
    if case == 'star':
        data['joints'] = tuple(joint._replace(body_id=(4, index)) for index, joint in enumerate(data['joints']))
    elif case == 'zero_mass':
        data['mass'][1:3] = 0
        data['inertia'][1:3] = 0
    elif case == 'opposed':
        joints = list(data['joints'])
        joints[1] = joints[1]._replace(local_axis=((1, 0, 0), (-1, 0, 0)))
        data['joints'] = tuple(joints)
    elif case == 'disabled':
        data['active'].fill(False)
        for name in ('gravity', 'torque', 'force', 'omega'):
            data[name].fill(0)
    actual = _check(data, execute)
    if case == 'opposed':
        assert actual.no_response[:, 1].all()
    if case == 'disabled':
        assert actual.velocity.tobytes() == data['velocity'].tobytes()
        assert actual.omega.tobytes() == data['omega'].tobytes()
        np.testing.assert_array_equal(actual.xpos, data['xpos'] + data['dt'][:, None, None] * data['velocity'])


@pytest.mark.simulator
def test_broadcast_masks(execute):
    data = _scene(np.float32)
    data['active'] = np.array([True, False, True, True])
    data['fixed'] = np.array([False, False, True, False, False])
    data['kinematic'] = False
    data['mass'] = np.broadcast_to(data['mass'], (7, 5)).copy()
    data['mass'][::2, 3] = 0
    data['mass'][1::2, 4] = 0
    actual = _check(data, execute)
    np.testing.assert_array_equal(actual.no_response[:, 0], np.arange(7) % 2 == 0)
    assert actual.no_response[:, 1].all()


@pytest.mark.simulator
def test_resume(execute):
    data = _scene(np.float32)
    data['fixed'][:, 3] = True
    reference = data.copy()
    for enabled in (True, False, True):
        data['active'][::2] = enabled
        data['active'][1::2, 2] = not enabled
        expected = numpy_ref.run(**reference)
        actual = execute(data)
        _compare(actual, expected, data)
        _residuals(reference, actual, expected)
        reference.update(zip(STATE, expected[:4], strict=True))
        data.update(zip(STATE, actual[:4], strict=True))


@pytest.mark.simulator
def test_tail_isolation(execute):
    data = _scene(np.float32, nenv=129)
    before = _check(data, execute)
    data['active'][0] = False
    data['force'][0] += 12
    data['xpos'][0] += 1
    after = _check(data, execute)
    for original, changed in zip(before, after, strict=True):
        assert original[1:].tobytes() == changed[1:].tobytes()
    assert not np.array_equal(before.xpos[0], after.xpos[0])


@pytest.mark.simulator
def test_nki_grouped():
    from neuron_sim.constraint.maximal.maximal_joint_step import kernel
    from tests.support import kernel_contract_checks as _testing

    data = _scene(np.float32, nenv=129)
    with _testing.simulator_only():
        actual = kernel.run(**data, G=2)
    expected = numpy_ref.run(**data)
    _compare(actual, expected, data)
    _residuals(data, actual, expected)


@pytest.mark.simulator
@pytest.mark.parametrize('change', [dict(body_id=(-1, 0)), dict(body_id=(1, 1)), dict(body_id=(0, 5)),
                                    dict(body_id=(1., 0.)), dict(kind='unknown')])
def test_nki_bad_topology(change):
    from neuron_sim.constraint.maximal.maximal_joint_step import kernel

    data = _scene(np.float32)
    data['joints'] = (data['joints'][0]._replace(**change),)
    with pytest.raises(ValueError, match='body IDs|joint'):
        kernel.run(**data)
