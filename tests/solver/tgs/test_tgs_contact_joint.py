"""Full-history comparison of the same fused program at both levels.

The reference cases are a scalar replay with global spatial rows and MuJoCo quaternion operations.
"""

from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from neuron_sim.solver.tgs.tgs_contact_joint.reference import tgs_contact_joint
from neuron_sim.solver.tgs.tgs_contact_joint.reference import tgs_contact_joint as reference


def _scene(count, steps, rounds):
    def batch(value, dtype=np.float32):
        return np.repeat(np.array(value, dtype=dtype)[None], count, axis=0)

    return dict(xpos=batch([[0, 0, 0], [0, 0, .5], [.25, .5, .5]]), xquat=batch([[1, 0, 0, 0]] * 3),
                linear=batch([[0, 0, 0], [.25, -.125, -1], [-.125, .25, -.5]]), angular=batch(np.zeros((3, 3))),
                inv_mass=batch([0, 1, .5]), inv_inertia=batch([np.zeros((3, 3)), np.eye(3), np.eye(3) * .5]),
                body=batch([[0, 1]], np.int32), anchor=batch(np.zeros((1, 2, 3))), frame=batch([np.eye(3)[[2, 0, 1]]]),
                gap0=batch([0]), friction=batch([1]), valid=batch([True], bool), joint_body=batch([[1, 2]], np.int32),
                local_anchor=batch(np.zeros((1, 2, 3))), local_axis=batch([[0, 0, 1]]), target=batch([0]),
                side=batch([0], np.int32), joint_valid=batch([True], bool), timestep=np.float32(.5),
                substeps=steps, iterations=rounds, beta=batch([.5]), max_impulse=batch([2]),
                restitution=batch([0]), threshold=batch([.125]))


def _check(actual, expected, inputs):
    assert actual._fields == expected._fields
    worst = (0., '')
    for name, got, want in zip(expected._fields, actual, expected, strict=True):
        assert got.shape == want.shape and got.dtype == want.dtype, name
        if want.dtype == np.bool_:
            np.testing.assert_array_equal(got, want, err_msg=name)
            continue
        if not want.size:
            continue
        assert np.isfinite(got).all() and np.isfinite(want).all(), name
        error = np.abs(got.astype(np.float64) - want)
        bound = 16 * np.finfo(np.float32).eps * (np.abs(want.astype(np.float64)) + 1)
        ratio = error / bound
        index = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio[index] <= 1, (name, index, got[index], want[index], ratio[index])
        worst = max(worst, (float(ratio[index]), name))
    fixed = (inputs['inv_mass'] == 0) & ~np.any(inputs['inv_inertia'], axis=(-1, -2))
    for name in ('linear', 'angular'):
        np.testing.assert_array_equal(getattr(actual, name)[fixed], getattr(expected, name)[fixed])
    for name, weight in (('contact_impulse', expected.normal_response), ('joint_impulse', expected.joint_response)):
        np.testing.assert_array_equal(getattr(actual, name)[weight == 0], getattr(expected, name)[weight == 0])


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def runner(request, tmp_path, monkeypatch):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.tgs.tgs_contact_joint import kernel as device

    if request.param == 'trn2':
        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        from tests.support import compiled

    def prepare(inputs):
        kernel = device.build(inputs['xpos'].shape[1], max(1, inputs['valid'].shape[1]),
                              max(1, inputs['joint_valid'].shape[1]),
                              inputs['substeps'], inputs['iterations'])
        assert 0 < kernel.sbuf_peak <= _conv.CAPACITY

        def run(frame, stage='initial'):
            expected = reference(**frame)
            data = device.pack(**frame)
            batches = []
            for index, args in enumerate(kernel.batches(data)):
                if request.param == 'nki':
                    outputs = kernel.simulate_batch(*args)
                else:
                    folder = tmp_path / f'{stage}-{index}'
                    folder.mkdir()
                    neff, outputs = compiled.compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                                          simulate_compiled=True)
                    assert Path(neff).stat().st_size > 0
                    counts = compiled.instruction_counts(folder)
                    assert counts['COPY_PREDICATED'] > 0 and counts['TENSOR_TENSOR'] > 0
                assert len(outputs) == len(expected)
                for name, output, want in zip(expected._fields, outputs, expected, strict=True):
                    assert output.shape == (128, 1, max(1, want.shape[1]), np.prod(want.shape[2:]))
                    if name.endswith('_active'):
                        assert output.dtype == np.int32 and np.isin(output, (0, 1)).all()
                    else:
                        assert output.dtype == np.float32
                batches.append(outputs)
            assert len(batches) == (data.nenv + 127) // 128
            actual = device.unpack(data, batches)
            _check(actual, expected, frame)
            return actual

        return run

    return prepare


def test_support_to_slip(runner):
    data = _scene(1, 2, 2)
    run = runner(data)
    support = run(data)
    assert support.contact_active[0, 0, 0] and support.joint_impulse[0, 0, 0] != 0
    assert np.linalg.norm(support.contact_residual[0, 0, 0, 1:]) < 1e-6
    assert abs(support.joint_residual[0, 0, 0]) > .01
    data['linear'][0, 1] = [1.25, -.75, -.625]
    data['friction'][:] = .125
    data['anchor'][0, 0, 1] = [.125, .25, -.25]
    data['local_anchor'][0, 0, 0] = [.25, -.125, 0]
    data['joint_body'][:] = [2, 1]
    data['xquat'][0, 1] = [.8, 0, .6, 0]
    data['xpos'][0, 2] = [.5, .125, .75]
    data['inv_mass'][0, 2] = .75
    data['timestep'] = np.float32(.75)
    slip = run(data, 'slip')
    assert np.linalg.norm(slip.contact_residual[0, 0, 0, 1:]) > .5
    assert np.any(slip.arm != support.arm) and np.any(slip.joint_response != support.joint_response)


def test_empty_contacts(runner):
    data = _scene(2, 2, 1)
    for name in ('body', 'anchor', 'frame', 'gap0', 'friction', 'valid', 'restitution', 'threshold'):
        data[name] = data[name][:, :0]
    data['side'] = 0
    data['max_impulse'] = np.inf
    data['beta'] = .5
    result = runner(data)(data)
    assert result.contact_residual.shape == (2, 0, 2, 3)
    assert np.any(result.joint_impulse)


def test_eccentric_free_pair(runner):
    data = _scene(7, 3, 2)
    data['body'][:] = [2, 1]
    data['anchor'][:] = [[.125, .25, -.25], [-.25, .125, .25]]
    data['local_anchor'][:] = [[.25, -.125, 0], [.125, 0, .125]]
    data['angular'][:, 1:] = [[.125, .25, -.25], [.25, -.125, .0625]]
    data['inv_inertia'][:, 1] = [[.75, .125, 0], [.125, 1, .0625], [0, .0625, .5]]
    data['linear'][:, 1, 2] -= np.linspace(0, .5, 7, dtype=np.float32)
    data['max_impulse'][:] = .125
    data['gap0'][:] = -.03125
    result = runner(data)(data)
    for field in (result.arm, result.axis, result.normal_response, result.tangent_response, result.joint_response):
        assert np.any(field[:, :, 0] != field[:, :, -1])
    assert np.any(result.tangent_response[..., 0, 1] != 0)


def test_fixed_and_disabled(runner):
    data = _scene(5, 2, 1)
    data['inv_mass'][:2] = data['inv_inertia'][:2] = 0
    data['linear'][:, 0, 2] = .125
    data['gap0'][:] = -.125
    data['target'][:] = .25
    data['valid'][2:4] = data['joint_valid'][3:] = False
    data['body'][2:4] = data['joint_body'][3:] = [-9, 999]
    data['anchor'][2:4] = data['frame'][2:4] = data['local_axis'][3:] = data['local_anchor'][3:] = np.nan
    result = runner(data)(data)
    assert not result.contact_active[:4].any() and not result.joint_active[3:].any()
    assert result.joint_active[:2].all() and not result.joint_impulse[:2].any()
    assert np.all(result.xpos[:, 0, -1, 2] == .0625)


def test_limit_caps(runner):
    data = _scene(4, 3, 1)
    data['side'][:, 0] = [1, -1, 1, -1]
    data['target'][:, 0] = [.25, -.25, -.25, .25]
    data['max_impulse'][:] = .0625
    data['joint_body'][:] = [0, 2]
    data['local_axis'][:] = [1, 0, 0]
    data['xpos'][:, 2, 0] = 0
    result = runner(data)(data)
    np.testing.assert_array_equal(result.joint_impulse[:, 0, 0], [.0625, -.0625, 0, 0])


def test_normal_unloads_across_mass_scales(runner):
    data = _scene(9, 3, 1)
    data['joint_valid'][:] = False
    data['inv_mass'][:, 1] = np.exp2(np.arange(-4, 5, dtype=np.float32))
    data['linear'][:, 1, :2] = 0
    result = runner(data)(data)
    assert result.contact_active[:, :, 0].all()
    assert not result.contact_active[:, :, 1:].any()
    np.testing.assert_array_equal(result.contact_impulse[:, :, 1:], 0.)


def test_first_closure(runner):
    data = _scene(3, 3, 1)
    data['joint_valid'][:] = False
    data['gap0'][:, 0] = [.25, .25, 1.]
    data['threshold'][:, 0] = [.125, 2, .125]
    data['restitution'][:] = .75
    result = runner(data)(data)
    assert result.contact_target[0, 0, 1] == .75
    assert result.contact_target[1, 0, 1] < 0 and not result.contact_active[2].any()


def test_ordered_slots_tail(runner):
    data = _scene(129, 1, 2)
    for name in ('body', 'anchor', 'frame', 'gap0', 'friction', 'valid', 'restitution', 'threshold',
                 'joint_body', 'local_anchor', 'local_axis', 'target', 'side', 'joint_valid', 'beta', 'max_impulse'):
        data[name] = np.repeat(data[name], 2, axis=1)
    data['body'][:, 1] = [1, 2]
    data['frame'][:, 1] = np.eye(3)
    data['joint_body'][:, 1] = [0, 2]
    data['local_axis'][:, 1] = [0, 1, 0]
    data['target'][:, 1] = .375
    data['linear'][:, 1, 0] = np.linspace(.25, 1.5, 129, dtype=np.float32)
    data['friction'][:] = .125
    data['valid'][1::3, 1] = False
    data['joint_valid'][::4, 1] = False
    data['body'][1::2, 0] = [0, 2]
    result = runner(data)(data)
    assert np.any(result.contact_active[:, 1]) and np.any(result.joint_impulse[:, 1])
    assert not np.array_equal(result.linear[-1], result.linear[0])


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _reference_scene(dtype, size=1, steps=2, rounds=3):
    def batch(value, kind=dtype):
        return np.repeat(np.array(value, dtype=kind)[None], size, axis=0)

    return dict(
        xpos=batch([[0, 0, 0], [0, 0, .5], [0, .5, .5]]), xquat=batch([[1, 0, 0, 0]] * 3),
        linear=batch([[0, 0, 0], [.75, -.5, -1], [0, 0, 0]]), angular=batch(np.zeros((3, 3))),
        inv_mass=batch([0, 1, .5]), inv_inertia=batch([np.zeros((3, 3)), np.eye(3), .5 * np.eye(3)]),
        body=batch([[0, 1], [1, 2]], int), anchor=batch(np.zeros((2, 2, 3))),
        frame=batch([np.eye(3)[[2, 0, 1]], np.eye(3)]), gap0=batch([0, .125]), friction=batch([.25, .5]),
        valid=batch([True, False], bool), restitution=batch([0, 0]), threshold=batch([.125, .125]),
        joint_body=batch([[1, 2], [0, 2]], int), local_anchor=batch(np.zeros((2, 2, 3))),
        local_axis=batch([[0, 0, 1], [0, 1, 0]]), target=batch([0, .5]), side=batch([0, 0], int),
        joint_valid=batch([True, False], bool), beta=batch([.5, .25]), max_impulse=batch([2, 1]),
        timestep=dtype(1), substeps=steps, iterations=rounds,
    )


def _matrix(quat):
    matrix = np.empty(9)
    mujoco.mju_quat2Mat(matrix, quat)
    return matrix.reshape(3, 3)


def _replay(data, env):
    scene = SimpleNamespace(**{key: value[env].astype(float if value.dtype.kind == 'f' else value.dtype)
                               for key, value in data.items() if isinstance(value, np.ndarray)})
    duration = float(data['timestep']) / data['substeps']
    position, quat = scene.xpos.copy(), scene.xquat.copy()
    velocity = np.column_stack((scene.linear, scene.angular)).ravel()
    weight = np.zeros((velocity.size, velocity.size))
    for body, mass in enumerate(scene.inv_mass):
        start = body * 6
        weight[start:start+3, start:start+3] = mass * np.eye(3)
        weight[start+3:start+6, start+3:start+6] = scene.inv_inertia[body]
    initial = {}
    decided = set()
    history = []
    for _ in range(data['substeps']):
        rotation = np.stack([_matrix(value) for value in quat])
        count, rows = len(scene.valid), len(scene.joint_valid)
        trace = SimpleNamespace(
            arm=np.zeros((count, 2, 3)), gap=np.zeros(count), normal_response=np.zeros(count),
            tangent_response=np.zeros((count, 2, 2)), contact_target=np.zeros(count),
            contact_impulse=np.zeros((count, 3)), contact_residual=np.zeros((count, 3)),
            joint_anchor=np.zeros((rows, 2, 3)), axis=np.zeros((rows, 3)), error=np.zeros(rows),
            joint_response=np.zeros(rows), joint_active=np.zeros(rows, bool), joint_impulse=np.zeros(rows),
            joint_residual=np.zeros(rows),
        )
        joints, contacts = {}, {}
        for slot in np.flatnonzero(scene.joint_valid):
            left, right = scene.joint_body[slot]
            for end, body in enumerate((left, right)):
                trace.joint_anchor[slot, end] = position[body] + rotation[body] @ scene.local_anchor[slot, end]
            axis = rotation[left] @ scene.local_axis[slot]
            trace.axis[slot] = axis
            first, second = trace.joint_anchor[slot]
            error = axis @ (second - first) - scene.target[slot]
            trace.error[slot] = error
            jac = np.zeros_like(velocity).reshape(-1, 6)
            jac[left] = np.r_[-axis, np.cross(axis, second - position[left])]
            jac[right] = np.r_[axis, np.cross(second - position[right], axis)]
            jac = jac.ravel()
            trace.joint_response[slot] = jac @ weight @ jac
            side = scene.side[slot]
            if (side == 1 and error > 0) or (side == -1 and error < 0):
                continue
            trace.joint_active[slot] = True
            joints[slot] = (jac, -scene.beta[slot] * error / duration)
        for slot in np.flatnonzero(scene.valid):
            frame = scene.frame[slot]
            jac = np.zeros((3, velocity.size))
            points = []
            for end, body in enumerate(scene.body[slot]):
                arm = rotation[body] @ scene.anchor[slot, end]
                trace.arm[slot, end] = arm
                points.append(position[body] + arm)
                block = np.column_stack((frame, np.cross(arm, frame)))
                jac[:, 6*body:6*body+6] = block if end else -block
            difference = points[1] - points[0]
            distance = scene.gap0[slot] + frame[0] @ (difference - initial.setdefault(slot, difference))
            trace.gap[slot] = distance
            response = jac @ weight @ jac.T
            trace.normal_response[slot] = response[0, 0]
            trace.tangent_response[slot] = response[1:, 1:]
            speed = jac[0] @ velocity
            goal = -distance / duration
            if slot not in decided and response[0, 0] > 0 and speed < 0 and speed <= goal:
                decided.add(slot)
                if -speed > scene.threshold[slot] and scene.restitution[slot] > 0:
                    goal = max(goal, -speed * scene.restitution[slot])
            trace.contact_target[slot] = goal
            contacts[slot] = jac
        for _ in range(data['iterations']):
            for slot, (jac, goal) in joints.items():
                if not trace.joint_response[slot]:
                    continue
                old = trace.joint_impulse[slot]
                trial = old + (goal - jac @ velocity) / trace.joint_response[slot]
                cap, side = scene.max_impulse[slot], scene.side[slot]
                new = min(0 if side == -1 else cap, max(0 if side == 1 else -cap, trial))
                velocity += (weight @ jac) * (new - old)
                trace.joint_impulse[slot] = new
            for slot, jac in contacts.items():
                if not trace.normal_response[slot]:
                    continue
                total = trace.contact_impulse[slot]
                change = (trace.contact_target[slot] - jac[0] @ velocity) / trace.normal_response[slot]
                new = max(0, total[0] + change)
                velocity += weight @ jac[0] * (new - total[0])
                total[0] = new
                trial = total[1:] - np.linalg.solve(trace.tangent_response[slot], jac[1:] @ velocity)
                radius = scene.friction[slot] * new
                if np.linalg.norm(trial) > radius:
                    trial *= radius / np.linalg.norm(trial)
                velocity += weight @ jac[1:].T @ (trial - total[1:])
                total[1:] = trial
        for slot, (jac, goal) in joints.items():
            trace.joint_residual[slot] = jac @ velocity - goal
        for slot, jac in contacts.items():
            trace.contact_residual[slot] = jac @ velocity - [trace.contact_target[slot], 0, 0]
        trace.contact_active = trace.contact_impulse[:, 0] > 0
        trace.linear, trace.angular = np.split(velocity.copy().reshape(-1, 6), 2, axis=1)
        position += duration * trace.linear
        for body, omega in enumerate(trace.angular):
            if omega.any():
                mujoco.mju_quatIntegrate(quat[body], rotation[body].T @ omega, duration)
        trace.xpos, trace.xquat = position.copy(), quat.copy()
        history.append(vars(trace))
    return {key: np.stack([step[key] for step in history], axis=1) for key in history[0]}


def _reference_check(data):
    before = {key: value.copy() for key, value in data.items() if isinstance(value, np.ndarray)}
    result = tgs_contact_joint(**data)
    for key, value in before.items():
        np.testing.assert_array_equal(data[key], value)
    expected = [_replay(data, env) for env in range(len(data['xpos']))]
    dtype = data['xpos'].dtype
    assert set(result._fields) == expected[0].keys()
    for name, actual in result._asdict().items():
        reference = np.stack([entry[name] for entry in expected])
        assert actual.shape == reference.shape
        if reference.dtype == bool:
            assert actual.dtype == bool
            np.testing.assert_array_equal(actual, reference, err_msg=name)
            continue
        assert actual.dtype == dtype
        ratio = np.abs(actual - reference) / (16 * np.finfo(dtype).eps * (1 + np.abs(reference)))
        assert np.all(ratio <= 1), (name, ratio.max(), np.unravel_index(ratio.argmax(), ratio.shape))
    fixed = (data['inv_mass'] == 0) & ~data['linear'].any(axis=-1) & ~data['angular'].any(axis=-1)
    for name in ('linear', 'angular', 'xpos', 'xquat'):
        actual = getattr(result, name)[fixed]
        np.testing.assert_array_equal(actual, np.broadcast_to(data[name][fixed, None], actual.shape))
    for value in result[4:12]:
        np.testing.assert_array_equal(value[~data['valid']], 0)
    for value in result[12:]:
        np.testing.assert_array_equal(value[~data['joint_valid']], 0)
    return result


@pytest.mark.parametrize('steps,rounds', [(1, 1), (2, 3), (4, 5)])
def test_shared_support(dtype, steps, rounds):
    data = _reference_scene(dtype, steps=steps, rounds=rounds)
    data['linear'][0, 2, 2] = -.5
    result = _reference_check(data)
    assert result.joint_impulse[0, 0, 0] != 0
    assert result.contact_active[0, 0, 0]
    assert result.joint_residual[0, 0, 0] != 0
    loaded = result.contact_active[0, 0]
    assert np.all(np.abs(result.contact_residual[0, 0, loaded, 0]) <= 16 * np.finfo(dtype).eps)


@pytest.mark.parametrize('case', ['air', 'slide', 'stick', 'bounce', 'fixed', 'empty', 'rest'])
def test_contact(dtype, case):
    data = _reference_scene(dtype)
    data['joint_valid'][:] = False
    if case == 'air':
        data['gap0'][:] = 2
    elif case == 'stick':
        data['friction'][:] = 2
    elif case == 'bounce':
        data['restitution'][:] = .5
        data['gap0'][0, 0] = .75
    elif case == 'fixed':
        data['inv_mass'][:] = data['inv_inertia'][:] = 0
        data['linear'][:] = 0
        data['gap0'][:] = -.25
        data['joint_valid'][:] = True
        data['target'][:] = .25
    elif case == 'empty':
        for key in ('valid', 'body', 'anchor', 'frame', 'gap0', 'friction', 'restitution', 'threshold'):
            data[key] = data[key][:, :0]
    elif case == 'rest':
        data['linear'][:] = 0
    result = _reference_check(data)
    if case == 'slide':
        assert np.linalg.norm(result.contact_residual[0, 0, 0, 1:]) > .5
    elif case == 'stick':
        np.testing.assert_array_equal(result.contact_residual, 0)
    elif case == 'bounce':
        np.testing.assert_array_equal(result.contact_impulse[0, 0, :, 0], [0, 1.5])
    else:
        np.testing.assert_array_equal(result.contact_impulse, 0)
        np.testing.assert_array_equal(result.joint_impulse, 0)


@pytest.mark.parametrize('side', [-1, 1])
def test_limit_entry(dtype, side):
    data = _reference_scene(dtype, steps=4)
    data['valid'][:] = False
    data['linear'][:] = 0
    data['linear'][0, 2, 2] = -side * .5
    data['target'][0, 0] = -side * .125
    data['side'][0, 0] = side
    data['xpos'][0, 2] = data['xpos'][0, 1]
    data['inv_mass'][0, 2] = 1
    result = _reference_check(data)
    np.testing.assert_array_equal(result.joint_active[0, 0], [False, True, True, True])
    np.testing.assert_array_equal(result.joint_impulse[0, 0], [0, side * .25, 0, 0])


@pytest.mark.parametrize('side', [-1, 1])
def test_limit_release(dtype, side):
    data = _reference_scene(dtype, steps=4)
    data['valid'][:] = False
    data['linear'][:] = 0
    data['local_axis'][0, 0] = [1, 0, 0]
    data['side'][0, 0] = side
    data['target'][0, 0] = side * .125
    data['beta'][:] = 1
    data['max_impulse'][:] = .25
    result = _reference_check(data)
    np.testing.assert_array_equal(result.joint_active[0, 0], [True, True, False, False])
    np.testing.assert_array_equal(result.joint_impulse[0, 0], [side * .25, 0, 0, 0])


@pytest.mark.parametrize('size,rounds', [(1, 1), (1, 4), (129, 3)])
def test_eccentric(dtype, size, rounds):
    data = _reference_scene(dtype, size, 3, rounds)
    data['joint_valid'][:] = data['valid'][:] = True
    data['anchor'][:] = [[[.1, .1, .5], [.25, -.16, -.3]], [[.1, .2, -.1], [-.1, .05, .2]]]
    data['local_anchor'][:] = [[[.1, .25, 0], [0, -.2, .1]], [[0, .25, .5], [.2, -.25, .1]]]
    data['angular'][:, 1:] = [[.1, .35, -.25], [.25, -.2, .05]]
    data['inv_inertia'][:, 1] = [[.7, .1, 0], [.1, .9, .05], [0, .05, .6]]
    data['max_impulse'][:] = [.2, .125]
    data['linear'][:, 2, 2] = -.25
    if size > 1:
        rng = np.random.default_rng(94)
        data['linear'][:, 1:] += rng.uniform(-.1, .1, (size, 2, 3)).astype(dtype)
        data['joint_valid'][1::3, 1] = False
        data['valid'][2::4, 0] = False
        data['joint_body'][~data['joint_valid']] = -1
        data['body'][~data['valid']] = -1
        data['anchor'][~data['valid']] = np.nan
        data['local_axis'][~data['joint_valid']] = np.nan
    result = _reference_check(data)
    assert np.all(result.contact_impulse[0, 0, 0] != 0)
    for field in (result.arm, result.axis, result.normal_response, result.joint_response):
        assert not np.array_equal(field[0, 0, 0], field[0, 0, -1])
