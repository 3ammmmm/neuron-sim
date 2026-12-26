"""Independent world-space checks for the maximal-coordinate chain."""

import mujoco
import numpy as np
import pytest

from tests.support.cases import maximal_joint_step_reference as ref

XYZ = np.eye(3)
DTYPES = [np.float64, np.float32]


def _check(actual, expected, field, dtype=None):
    if dtype is None:
        dtype = np.asarray(actual).dtype
    bound = 16 * np.finfo(dtype).eps * (1 + np.abs(expected))
    ratio = np.max(np.abs(np.asarray(actual, dtype=float) - expected) / bound)
    assert ratio <= 1, (field, ratio, actual, expected)


def _matrix(quat):
    matrix = np.empty(9)
    mujoco.mju_quat2Mat(matrix, quat)
    return matrix.reshape(3, 3)


def _integrate(xquat, omega):
    result = xquat.copy()
    for quat, spin in zip(result, omega, strict=True):
        delta = np.array([1., 0., 0., 0.])
        mujoco.mju_quatIntegrate(delta, spin, ref.DT)
        mujoco.mju_mulQuat(quat, delta, quat.copy())
        mujoco.mju_normalize4(quat)
    return result


def _connection(index, pos, quat, rot, local, offset):
    arms = np.einsum('bij,bj->bi', rot, local)
    if index == 3:
        arms[0] += rot[0] @ offset
    anchors = pos + arms
    gap = anchors[1] - anchors[0]
    fields = {} if index == 3 else {'anchors': anchors}
    if index == 2:
        arms[0] = anchors[1] - pos[0]
    twist = np.zeros((6, 12))
    for end, sign in enumerate((-1, 1)):
        start = 6 * end
        twist[:, start:start + 6] = sign * np.eye(6)
        twist[:3, start + 3:start + 6] = sign * np.cross(XYZ, arms[end]).T

    rows = np.eye(6)
    if index == 0:
        axes = rot[:, :, 0]
        transverse = rot[0, :, 1:].T
        rows[3:5, 3:] = np.cross(axes[1], transverse)
        fields.update(axes=axes, error=np.r_[gap, transverse @ axes[1]])
        return rows[:5] @ twist, fields, axes[1:2], None
    if index == 1:
        fields['error'] = gap
        return twist[:3], fields, XYZ, None

    rotation = np.empty(3)
    mujoco.mju_subQuat(rotation, quat[1], quat[0])
    world_error = rot[0] @ rotation
    if index == 2:
        frame = rot[0].T[[1, 2, 0]]
        rows[:3, :3] = frame
        fields.update(frame=frame, displacement=frame[0] @ gap, error=np.r_[frame[1:] @ gap, world_error])
        return rows[1:] @ twist, fields, frame[:1], frame[0] @ twist[:3]
    fields['error'] = np.r_[gap, world_error]
    return twist, fields, None, None


def _reference_step(chain, state, force, torque, step, env):
    pos, quat, linear, spin = state
    rot = np.stack([_matrix(value) for value in quat])
    inertia = rot @ chain.inertia @ rot.transpose(0, 2, 1)
    inverse = np.zeros_like(inertia)
    inverse[1:] = np.linalg.inv(inertia[1:])
    inv_mass = 1 / chain.mass
    inv_mass[0] = 0
    speeds = np.column_stack((linear, spin))
    for body in range(1, len(pos)):
        momentum = inertia[body] @ spin[body]
        net = torque[body] - np.cross(spin[body], momentum)
        speeds[body, :3] += ref.DT * (force[body] / chain.mass[body] + [0, 0, -.4])
        speeds[body, 3:] += ref.DT * np.linalg.solve(inertia[body], net)
    for name, value in [('inertia', inertia), ('inv_inertia', inverse), ('inv_mass', inv_mass),
                        ('velocity', speeds[:, :3]), ('omega', speeds[:, 3:])]:
        _check(getattr(step.free, name)[env], value, 'free.' + name)

    for index, joint in enumerate(step.joints):
        pair = slice(index, index + 2)
        jac, fields, allowed, axial = _connection(index, pos[pair], quat[pair], rot[pair],
                                                  chain.anchors[index], chain.ref_pos)
        mobility = np.zeros((12, 12))
        for start, body in ((0, index), (6, index + 1)):
            mobility[start:start + 3, start:start + 3] = inv_mass[body] * XYZ
            mobility[start + 3:start + 6, start + 3:start + 6] = inverse[body]
        before = speeds[pair].flatten()
        response = jac @ mobility @ jac.T
        relative = jac @ before
        bias = ref.BETA / ref.DT * fields['error']
        impulse = np.linalg.solve(response, -relative - bias)
        after = before + mobility @ jac.T @ impulse
        speeds[pair] = after.reshape(2, 6)
        if axial is not None:
            assert joint.committed[env]
            fields.update(row_velocity=relative, axial_velocity=axial @ before, axial_velocity_after=axial @ after,
                          residual=jac @ after + bias)
        else:
            assert not joint.no_response[env]
            fields['relative_velocity'] = relative
        if index == 0:
            fields['bias'] = bias
        fields.update(response=response, impulse=impulse, velocity=speeds[pair, :3], omega=speeds[pair, 3:])
        for name, value in fields.items():
            _check(getattr(joint, name)[env], value, f'{index}.{name}')

        actual = np.column_stack((joint.velocity[env], joint.omega[env])).astype(float).ravel()
        dtype = joint.velocity.dtype
        _check(jac @ actual + bias, np.zeros_like(bias), 'projected rows', dtype)
        if allowed is not None:
            child = index + 1
            kick = chain.mass[child] * (actual[6:9] - before[6:9])
            if axial is None:
                moment = inertia[child] @ (actual[9:] - before[9:])
                kick = moment - np.cross(fields['anchors'][1] - pos[child], kick)
            _check(allowed @ kick, np.zeros(len(allowed)), 'free-direction work', dtype)

    result = ref.State(pos + ref.DT * speeds[:, :3], _integrate(quat, speeds[:, 3:]), speeds[:, :3], speeds[:, 3:])
    for name, expected in result._asdict().items():
        _check(getattr(step.state, name)[env], expected, 'committed.' + name)
    return result


def _loads(state):
    shape = (len(state.xpos), 6, *state.xpos.shape[1:])
    force = np.zeros(shape, dtype=state.xpos.dtype)
    torque = np.zeros_like(force)
    force[:, :, 0] = [4, -2, 3]
    torque[:, :, 0] = [-1, 3, 2]
    force[0, 2, -1] = [3, -4, 2]
    torque[0, 2, -1] = [-2, 1, 4]
    return force, torque


def _verify_chain(dtype, moving, nenv):
    chain, initial = ref.scene(dtype, nenv, moving)
    force, torque = _loads(initial)
    model = ref.Chain(*(value.astype(float) for value in chain))
    expected = [ref.State(*(value[env].astype(float) for value in initial)) for env in range(len(force))]
    previous = initial
    steps = list(ref.trajectory(chain, initial, force, torque))
    assert len(steps) == force.shape[1]
    for time, step in enumerate(steps):
        assert len(step.joints) == 4
        for record in (step.free, *step.joints, step.state):
            for value in record:
                assert value.dtype == (bool if value.dtype.kind == 'b' else dtype)
                assert np.isfinite(value).all()
        for name, source in previous._asdict().items():
            np.testing.assert_array_equal(getattr(step.free, name)[:, 0], source[:, 0])
            if not moving or name in ('velocity', 'omega'):
                np.testing.assert_array_equal(getattr(step.state, name)[:, 0], source[:, 0])
        for name in ('velocity', 'omega'):
            np.testing.assert_array_equal(getattr(step.joints[0], name)[:, 0], getattr(initial, name)[:, 0])
        for name in ('inv_mass', 'inv_inertia'):
            np.testing.assert_array_equal(getattr(step.free, name)[:, 0], 0)
        for env, state in enumerate(expected):
            expected[env] = _reference_step(model, state, force[env, time].astype(float),
                                             torque[env, time].astype(float), step, env)
        previous = step.state


@pytest.mark.parametrize('dtype', DTYPES)
@pytest.mark.parametrize('moving', [False, True])
def test_chain_trajectory(dtype, moving):
    _verify_chain(dtype, moving, 7)


@pytest.mark.parametrize('fault,field', [('reverse', '1.anchors'), ('stationary', '0.relative_velocity'),
                                         ('stale', '2.anchors')])
def test_detect_wrong_source(monkeypatch, fault, field):
    module = {'reverse': ref.maximal_ball_joint, 'stationary': ref.maximal_hinge, 'stale': ref.maximal_slider}[fault]
    run = module.run
    initial_pose = []

    def corrupted(xpos, xquat, local, *args):
        if fault == 'reverse':
            return run(xpos[:, ::-1], xquat[:, ::-1], local, *(value[:, ::-1] for value in args[:4]), *args[4:])
        if fault == 'stationary':
            axis, velocity, omega, *rest = args
            linear, spin = velocity.copy(), omega.copy()
            linear[:, 0] = spin[:, 0] = 0
            result = run(xpos, xquat, local, axis, linear, spin, *rest)
            result.velocity[:, 0], result.omega[:, 0] = velocity[:, 0], omega[:, 0]
            return result
        if not initial_pose:
            initial_pose.extend((xpos, xquat))
        return run(*initial_pose, local, *args)

    monkeypatch.setattr(module, 'run', corrupted)
    with pytest.raises(AssertionError, match=field):
        _verify_chain(np.float32, True, 1)


@pytest.mark.parametrize('dtype', DTYPES)
def test_load_isolation_and_propagation(dtype):
    chain, state = ref.scene(dtype)
    force, torque = _loads(state)
    loaded = list(ref.trajectory(chain, state, force, torque))
    force[0, 2, -1] = torque[0, 2, -1] = 0
    baseline = list(ref.trajectory(chain, state, force, torque))
    for time, (trial, plain) in enumerate(zip(loaded, baseline, strict=True)):
        untouched = slice(int(time >= 2), None)
        for left, right in zip((trial.free, *trial.joints, trial.state),
                               (plain.free, *plain.joints, plain.state), strict=True):
            for actual, expected in zip(left, right, strict=True):
                np.testing.assert_array_equal(actual[untouched], expected[untouched])
        for body in range(1, 5):
            changed = np.any(trial.state.velocity[0, body] != plain.state.velocity[0, body])
            assert changed == (time >= 2 + max(0, 3 - body))


@pytest.mark.parametrize('dtype', DTYPES)
@pytest.mark.parametrize('index', [0, 1, 2])
def test_allowed_motion(dtype, index):
    chain, state = ref.scene(dtype, nenv=1, moving=False)
    chain = chain._replace(inertia=np.broadcast_to(np.eye(3, dtype=dtype), chain.inertia.shape))
    state.velocity.fill(0)
    state.omega.fill(0)
    child = index + 1
    rot = _matrix(state.xquat[0, child].astype(float))
    if index == 2:
        state.velocity[0, child] = -.7 * rot[:, 1]
    else:
        spin = rot[:, 0] if index == 0 else np.array([.35, -.42, .6])
        state.omega[0, child] = spin
        state.velocity[0, child] = np.cross(rot @ chain.anchors[index, 1], spin)
    force = np.zeros_like(state.velocity)
    force[:, :, 2] = .4 * chain.mass
    result = ref.advance(chain, state, force, np.zeros_like(force)).joints[index]
    _check(result.impulse, np.zeros_like(result.impulse, dtype=float), 'free motion impulse')
    _check(result.velocity[0, 1], state.velocity[0, child].astype(float), 'free translation')
    _check(result.omega[0, 1], state.omega[0, child].astype(float), 'free rotation')
