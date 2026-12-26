"""Dense local-coordinate Jacobian replay and analytic point attachments.

Kernel replay of the attachments, including each committed row and both velocity histories.
Compile each leaf once, then replay the scheduled trn2 BIR with fresh inputs.
"""

import mujoco
import numpy as np
import pytest

from neuron_sim.coupling.pbd_rigid.pbd_rigid_attachment.reference import pbd_rigid_attachment
from neuron_sim.coupling.pbd_rigid.pbd_rigid_attachment.reference import pbd_rigid_attachment as reference
from tests.coupling.deformable.test_rigid_fem_cable_joint import _launch


def _frame(quat):
    matrix = np.empty(9)
    mujoco.mju_quat2Mat(matrix, quat)
    return matrix.reshape(3, 3)


def _scene(dtype, count=1, iterations=3):
    rng = np.random.default_rng(6006)

    def sample(*shape):
        return rng.uniform(-0.4, 0.4, (count, *shape)).astype(dtype)

    def orientation():
        quat = sample(2, 4)
        return quat / np.linalg.norm(quat, axis=-1, keepdims=True)

    basis = sample(2, 3, 3)
    return dict(timestep=dtype(0.5), iterations=iterations, position=sample(5, 3), predicted_position=sample(5, 3),
                inv_mass=1 + sample(5), valid=np.ones((count, 5), bool), xpos=sample(2, 3), xquat=orientation(),
                predicted_xpos=sample(2, 3), predicted_xquat=orientation(), body_inv_mass=1 + sample(2),
                inv_inertia=basis @ basis.swapaxes(-1, -2) + np.eye(3, dtype=dtype),
                body_valid=np.ones((count, 2), bool), bindings=np.array([[0, 1, 2], [3, 2, 1], [4, 1, 3]]),
                weights=np.tile(np.array([[.125, .25, .625], [.5, .5, 0], [.25, .5, .25]], dtype), (count, 1, 1)),
                body_id=np.array([0, 0, 1]), local_anchor=sample(3, 3),
                compliance=np.tile(np.array([.125, 0, .0625], dtype), (count, 1)),
                constraint_valid=np.ones((count, 3), bool))


def _reference(timestep, iterations, position, predicted_position, inv_mass, valid, xpos, xquat,
               predicted_xpos, predicted_xquat, body_inv_mass, inv_inertia, body_valid, bindings,
               weights, body_id, local_anchor, compliance, constraint_valid):
    dt = float(timestep)
    dynamic = valid & (inv_mass > 0)
    points = np.where(valid[..., None], position, 0).astype(float)
    points[dynamic] = predicted_position[dynamic]
    center, quat = xpos.astype(float), xquat.astype(float)
    moving = body_valid & (body_inv_mass > 0)
    spinning = body_valid & inv_inertia.any(axis=(-2, -1))
    center[moving], quat[spinning] = predicted_xpos[moving], predicted_xquat[spinning]
    trace = (len(points), iterations, len(bindings))
    material, rigid, total = np.zeros((3, *local_anchor.shape))
    response = np.zeros((*trace, 3, 3))
    change, translation, rotation = np.zeros((3, *trace, 3))
    correction = np.zeros((*trace, bindings.shape[1], 3))
    skipped = np.ones(trace, bool)
    omega = np.zeros_like(center)
    for env in range(len(points)):
        for sweep in range(iterations + 1):
            for row, nodes in enumerate(bindings):
                body = body_id[row]
                link, end = (env, row), (env, body)
                if not (constraint_valid[link] and valid[env, nodes].all() and body_valid[end]):
                    continue
                frame = _frame(quat[end])
                local = local_anchor[link].astype(float)
                bary = weights[link].astype(float)
                material[link] = bary @ points[env, nodes]
                rigid[link] = center[end] + frame @ local
                if sweep == iterations:
                    continue
                key = (env, sweep, row)
                masses = [*inv_mass[env, nodes], body_inv_mass[end], 0.0]
                inverse = np.diag(np.repeat(masses, 3))
                inverse[-3:, -3:] = inv_inertia[end]
                jac = np.kron([*bary, -1, 0], np.eye(3))
                for column, axis in enumerate(np.eye(3)):
                    jac[:, column - 3] = -frame @ np.cross(axis, local)
                response[key] = jac @ inverse @ jac.T
                alpha = float(compliance[link]) / dt**2
                system = response[key] + alpha * np.eye(3)
                if not response[key].any() or np.linalg.matrix_rank(system) < 3:
                    continue
                skipped[key] = False
                change[key] = np.linalg.solve(system, rigid[link] - material[link] - alpha * total[link])
                total[link] += change[key]
                step = (inverse @ jac.T @ change[key]).reshape(-1, 3)
                correction[key], translation[key], rotation[key] = step[:-2], step[-2], frame @ step[-1]
                points[env, nodes] += step[:-2]
                center[end] += step[-2]
                if step[-1].any():
                    mujoco.mju_quatIntegrate(quat[end], step[-1], 1.)
                    quat[end] /= np.linalg.norm(quat[end])
        for body in np.flatnonzero(spinning[env]):
            initial = xquat[env, body].astype(float)
            local = np.empty(3)
            mujoco.mju_subQuat(local, quat[env, body], initial)
            omega[env, body] = _frame(initial / np.linalg.norm(initial)) @ local / dt
    velocity = np.zeros_like(points)
    velocity[dynamic] = (points[dynamic] - position[dynamic]) / dt
    return (points, velocity, center, quat, (center - xpos) / dt, omega, material, rigid, total,
            response, change, correction, translation, rotation, skipped)


def _check(scene):
    before = {name: value.copy() for name, value in scene.items() if isinstance(value, np.ndarray)}
    with np.errstate(all='raise'):
        expected = _reference(**scene)
        result = pbd_rigid_attachment(**scene)
    for name, original in before.items():
        np.testing.assert_array_equal(scene[name], original, strict=True)
    dtype = scene['position'].dtype
    np.testing.assert_array_equal(result.no_response, expected[-1], strict=True)
    maximum = 0.
    for name, actual, target in zip(result._fields[:-1], result[:-1], expected[:-1], strict=True):
        assert actual.dtype == dtype and actual.shape == target.shape
        ratio = np.abs(actual - target) / (16 * np.finfo(dtype).eps * (1 + np.abs(target)))
        maximum = max(maximum, ratio.max(initial=0))
        assert ratio.max(initial=0) <= 1, (name, ratio.max())
    fixed = scene['valid'] & (scene['inv_mass'] == 0)
    assert result.position[fixed].tobytes() == scene['position'][fixed].tobytes()
    np.testing.assert_array_equal(result.velocity[fixed | ~scene['valid']], 0)
    np.testing.assert_array_equal(result.position[~scene['valid']], 0)
    locked = ~scene['body_valid'] | (scene['body_inv_mass'] == 0)
    still = ~scene['body_valid'] | ~scene['inv_inertia'].any(axis=(-2, -1))
    assert result.xpos[locked].tobytes() == scene['xpos'][locked].tobytes()
    assert result.xquat[still].tobytes() == scene['xquat'][still].tobytes()
    np.testing.assert_array_equal(result.body_velocity[locked], 0)
    np.testing.assert_array_equal(result.omega[still], 0)
    for field in (result.delta_multiplier, result.correction, result.translation, result.rotation):
        np.testing.assert_array_equal(field[result.no_response], 0)
    return result


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('iterations', [0, 1, 2, 5])
def test_shared_body(dtype, iterations):
    _check(_scene(dtype, 7, iterations))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('softness', [0, .25])
def test_center_line(dtype, softness):
    scene = _scene(dtype, iterations=4)
    scene['constraint_valid'][:, 1:] = False
    scene['weights'][:, 0] = [1, 0, 0]
    scene['local_anchor'].fill(0)
    scene['predicted_position'][0, 0] = [4, 0, 0]
    scene['predicted_xpos'].fill(0)
    scene['inv_mass'].fill(1)
    scene['body_inv_mass'].fill(2)
    scene['compliance'].fill(softness)
    result = _check(scene)
    impulse = -4 / (3 + 4 * softness)
    for actual, target in ((result.multiplier[0, 0, 0], impulse), (result.position[0, 0, 0], 4 + impulse),
                           (result.xpos[0, 0, 0], -2 * impulse)):
        assert abs(float(actual) - target) <= 16 * np.finfo(dtype).eps * (1 + abs(target))
    np.testing.assert_array_equal(result.xquat, scene['predicted_xquat'])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('offset', [0, 1])
def test_inertia_isolation(dtype, offset):
    scene = _scene(dtype, iterations=1)
    scene['constraint_valid'][:, 1:] = False
    scene['predicted_xquat'][:] = [1, 0, 0, 0]
    scene['predicted_xpos'].fill(0)
    scene['predicted_position'][:] = [offset + 1, 1, 0]
    scene['local_anchor'][:] = [offset, 0, 0]
    scene['inv_inertia'][:] = np.eye(3)
    first = _check(scene)
    scene['inv_inertia'][0, 0, 2, 2] = 4
    second = _check(scene)
    key = (0, 0, 0)
    difference = second.response[key].astype(float) - first.response[key]
    expected = np.diag([0, 3 * offset, 0])
    assert np.all(np.abs(difference - expected) <= 16 * np.finfo(dtype).eps * (1 + expected))
    np.testing.assert_array_equal(difference[expected == 0], 0)
    assert first.multiplier[0, 0, 0] == second.multiplier[0, 0, 0]
    if offset:
        assert abs(second.multiplier[0, 0, 1]) < abs(first.multiplier[0, 0, 1])
        assert second.rotation[key][2] > first.rotation[key][2]
    else:
        for left, right in zip(first, second, strict=True):
            np.testing.assert_array_equal(left, right)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('side', ['nodes', 'body', 'both', 'rotation_only'])
def test_fixed(dtype, side):
    scene = _scene(dtype)
    if side != 'body':
        scene['inv_mass'].fill(0)
    if side != 'nodes':
        scene['body_inv_mass'].fill(0)
        if side != 'rotation_only':
            scene['inv_inertia'].fill(0)
    result = _check(scene)
    if side == 'both':
        assert result.no_response.all()
        np.testing.assert_array_equal(result.multiplier, 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_mixed_batch(dtype):
    scene = _scene(dtype, 129)
    scene['constraint_valid'][::3, 0] = False
    scene['local_anchor'][::3, 0] = np.nan
    scene['valid'][1::4, 2] = False
    scene['weights'][1::4, :2] = np.nan
    scene['body_valid'][2::5, 1] = False
    scene['compliance'][2::5, 2] = np.nan
    scene['inv_mass'][::6] = 0
    scene['body_inv_mass'][::4, 0] = 0
    scene['inv_inertia'][::4, 0] = 0
    _check(scene)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_disabled_predictions(dtype):
    scene = _scene(dtype)
    scene['constraint_valid'].fill(False)
    scene['weights'].fill(np.nan)
    scene['bindings'].fill(0)
    result = _check(scene)
    for name in ('position', 'xpos', 'xquat'):
        assert getattr(result, name).tobytes() == scene['predicted_' + name].tobytes()
    for field in (result.material_anchor, result.rigid_anchor, result.response, result.multiplier):
        np.testing.assert_array_equal(field, 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_single_node_coincident(dtype):
    scene = _scene(dtype)
    scene['bindings'] = scene['bindings'][:, :1]
    scene['weights'] = np.ones((1, 3, 1), dtype)
    scene['predicted_position'].fill(0)
    scene['predicted_xpos'].fill(0)
    scene['local_anchor'].fill(0)
    result = _check(scene)
    assert not result.no_response.any()
    np.testing.assert_array_equal(result.multiplier, 0)
    np.testing.assert_array_equal(result.xquat, scene['predicted_xquat'])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_two_steps(dtype):
    scene = _scene(dtype, 7)
    first = _check(scene)
    dt = scene['timestep']
    next_quat = first.xquat.astype(float)
    for end in np.ndindex(next_quat.shape[:2]):
        local = _frame(next_quat[end]).T @ first.omega[end]
        mujoco.mju_quatIntegrate(next_quat[end], local, dt)
    scene.update(position=first.position, xpos=first.xpos, xquat=first.xquat,
                 predicted_position=first.position + dt * first.velocity,
                 predicted_xpos=first.xpos + dt * first.body_velocity, predicted_xquat=next_quat.astype(dtype))
    _check(scene)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_no_links_and_sign_flip(dtype):
    scene = _scene(dtype)
    for field in ('bindings', 'body_id'):
        scene[field] = scene[field][:0]
    for field in ('weights', 'local_anchor', 'compliance', 'constraint_valid'):
        scene[field] = scene[field][:, :0]
    scene['predicted_xquat'] = -scene['xquat']
    result = _check(scene)
    np.testing.assert_array_equal(result.omega, 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('field,value', [('iterations', -1), ('timestep', 0), ('bindings', [1, 1, 2]),
                                         ('body_id', 2), ('weights', 0), ('compliance', -1)])
def test_invalid_input(dtype, field, value):
    scene = _scene(dtype)
    if isinstance(scene[field], np.ndarray):
        scene[field][0] = value
    else:
        scene[field] = value
    with pytest.raises(ValueError):
        pbd_rigid_attachment(**scene)


CASES = ('center', 'eccentric', 'shared', 'zero', 'fixed', 'rotation_only', 'history', 'tail', 'disabled')


def scene_for(case):
    count = {'center': 1, 'tail': 129, 'eccentric': 2}.get(case, 7)
    iterations = {'zero': 0, 'eccentric': 1, 'shared': 5, 'history': 2}.get(case, 3)
    scene = _scene(np.float32, count, iterations)
    if case == 'center':
        scene['constraint_valid'][:, 1:] = False
        scene['weights'][:, 0] = [1, 0, 0]
        scene['local_anchor'].fill(0)
        scene['predicted_position'][0, 0] = [4, 0, 0]
        scene['predicted_xpos'].fill(0)
        scene['inv_mass'].fill(1)
        scene['body_inv_mass'].fill(2)
        scene['compliance'].fill(.25)
    elif case == 'eccentric':
        scene['constraint_valid'][:, 1:] = False
        scene['predicted_xquat'][:] = [1, 0, 0, 0]
        scene['predicted_xpos'].fill(0)
        scene['predicted_position'][:] = [2, 1, 0]
        scene['local_anchor'][:] = [1, 0, 0]
        scene['inv_inertia'][:] = np.eye(3)
        scene['inv_inertia'][1, 0, 2, 2] = 4
        scene['inv_mass'].fill(1)
        scene['body_inv_mass'].fill(1)
    elif case in ('fixed', 'rotation_only'):
        scene['inv_mass'].fill(0)
        scene['body_inv_mass'].fill(0)
        if case == 'fixed':
            scene['inv_inertia'].fill(0)
        else:
            scene['compliance'][:, 2] = .25
    elif case == 'tail':
        scene['constraint_valid'][::3, 0] = False
        scene['local_anchor'][::3, 0] = np.nan
        scene['valid'][1::4, 2] = False
        scene['weights'][1::4, :2] = np.nan
        scene['body_valid'][2::5, 1] = False
        scene['compliance'][2::5, 2] = np.nan
        scene['inv_mass'][::6] = 0
        scene['body_inv_mass'][::4, 0] = 0
        scene['inv_inertia'][::4, 0] = 0
        scene['weights'][::2, 2] = [.125, .5, .375]
        scene['compliance'][-1, 2] = .375
    elif case == 'disabled':
        scene['constraint_valid'].fill(False)
        scene['weights'].fill(np.nan)
        scene['predicted_xquat'] = -scene['xquat']
    return scene


def _measure(name, value, target):
    assert value.dtype == target.dtype == np.float32 and value.shape == target.shape
    assert np.isfinite(value).all(), name
    error = abs(value.astype(float) - target)
    ratio = error / (16 * np.finfo(np.float32).eps * (1 + abs(target.astype(float))))
    if value.size:
        index = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio.max() <= 1, (name, index, ratio.max(), value[index], target[index])
    return error, ratio


def compare(actual, expected, scene):
    from neuron_sim.coupling.pbd_rigid.pbd_rigid_attachment import kernel as attachment

    assert actual._fields == expected._fields == attachment.BINDING.writes
    np.testing.assert_array_equal(actual.no_response, expected.no_response, strict=True)
    worst = (0., '', 0)
    absolute = (0., '', 0)
    for name, value, target in zip(actual._fields[:-1], actual[:-1], expected[:-1], strict=True):
        error, ratio = _measure(name, value, target)
        if not value.size:
            continue
        index = np.unravel_index(ratio.argmax(), ratio.shape)
        worst = max(worst, (float(ratio.max()), name, int(index[0])))
        absolute = max(absolute, (float(error.max()), name, int(np.unravel_index(error.argmax(), error.shape)[0])))
    fixed = ~scene['valid'] | (scene['inv_mass'] == 0)
    locked = ~scene['body_valid'] | (scene['body_inv_mass'] == 0)
    still = ~scene['body_valid'] | ~scene['inv_inertia'].any(axis=(-2, -1))
    for name, mask in (('position', fixed), ('velocity', fixed), ('xpos', locked), ('body_velocity', locked),
                       ('xquat', still), ('omega', still)):
        assert getattr(actual, name)[mask].tobytes() == getattr(expected, name)[mask].tobytes(), name
    for name in ('correction', 'delta_multiplier', 'rotation', 'translation'):
        target = getattr(expected, name)[expected.no_response]
        assert getattr(actual, name)[actual.no_response].tobytes() == target.tobytes(), name
    inactive = ~(scene['constraint_valid'] & scene['valid'][:, scene['bindings']].all(axis=-1)
                 & scene['body_valid'][:, scene['body_id']])
    for value in (actual.material_anchor, actual.rigid_anchor, actual.multiplier):
        np.testing.assert_array_equal(value[inactive], 0)


def _next_step(scene, result):
    dt = scene['timestep']
    prediction = result.xquat.astype(float)
    for end in np.ndindex(prediction.shape[:2]):
        local = _frame(prediction[end]).T @ result.omega[end]
        mujoco.mju_quatIntegrate(prediction[end], local, dt)
    scene.update(position=result.position, xpos=result.xpos, xquat=result.xquat,
                 predicted_position=result.position + dt * result.velocity,
                 predicted_xpos=result.xpos + dt * result.body_velocity, predicted_xquat=prediction.astype(np.float32))
    scene['weights'][:, 0] = [.5, .125, .375]
    scene['compliance'][:, 1] = .25
    scene['body_inv_mass'][::2, 0] = 0
    scene['inv_inertia'][1::2, 1] = 0
    scene['constraint_valid'][::3, 2] = False


def check(case, execute):
    from neuron_sim.coupling.pbd_rigid.pbd_rigid_attachment import kernel as attachment

    scene = scene_for(case)
    spec, data = attachment.bind(**scene)
    for step in range(2 if case == 'history' else 1):
        if step:
            other, data = attachment.bind(**scene)
            assert other == spec
        expected = reference(**scene)
        actual = execute(spec, data)
        compare(actual, expected, scene)
        if case == 'center':
            np.testing.assert_array_equal(actual.multiplier[0, 0], [-1, 0, 0])
            np.testing.assert_array_equal(actual.position[0, 0], [3, 0, 0])
            np.testing.assert_array_equal(actual.xpos[0, 0], [2, 0, 0])
        elif case == 'eccentric':
            response = actual.response[:, 0, 0]
            np.testing.assert_array_equal(response[1] - response[0], np.diag([0, 3, 0]))
            assert actual.rotation[1, 0, 0, 2] > actual.rotation[0, 0, 0, 2] > 0
        elif case == 'fixed':
            assert actual.no_response.all()
            np.testing.assert_array_equal(actual.multiplier, 0)
        elif case == 'rotation_only':
            assert actual.no_response[:, :, 1].all() and not actual.no_response[:, :, 0].any()
        elif case == 'disabled':
            np.testing.assert_array_equal(actual.omega, 0)
            np.testing.assert_array_equal(actual.position, scene['predicted_position'])
        elif case == 'shared':
            assert np.any(actual.response[:, 0, 0] != actual.response[:, 1, 0])
        elif case == 'tail':
            assert np.any(actual.multiplier[128] != actual.multiplier[0])
        elif case == 'history' and not step:
            _next_step(scene, actual)


def simulate(spec, data):
    from neuron_sim.coupling.pbd_rigid.pbd_rigid_attachment import kernel as attachment
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    with _testing.simulator_only():
        result, info = _conv.run_segment(spec, data, attachment.BINDING.segment)
    expected = ['initialize', *(['sweep'] * spec.iterations if spec.bindings else []), 'recover']
    assert [step['kernel'].split('_')[-1] for step in info['steps']] == expected * ((data.nenv + 127) // 128)
    assert 0 < info['sbuf_peak'] <= _conv.CAPACITY and info['instructions']['Vector'] > 0
    return result


@pytest.mark.simulator
@pytest.mark.parametrize('case', CASES)
def test_attachment(case):
    check(case, simulate)


@pytest.mark.simulator
def test_empty_links():
    from neuron_sim.coupling.pbd_rigid.pbd_rigid_attachment import kernel as attachment

    scene = scene_for('shared')
    for name in ('bindings', 'body_id'):
        scene[name] = scene[name][:0]
    for name in ('weights', 'local_anchor', 'constraint_valid', 'compliance'):
        scene[name] = scene[name][:, :0]
    compare(simulate(*attachment.bind(**scene)), reference(**scene), scene)


@pytest.mark.simulator
@pytest.mark.parametrize('fault', ['omit_inertia', 'freeze_arm'])
def test_response_detects_fault(monkeypatch, fault):
    from neuron_sim.coupling.pbd_rigid.pbd_rigid_attachment import kernel as attachment

    scene = _scene(np.float32, 7, 2)
    scene['predicted_xquat'][:] = [1, 0, 0, 0]
    scene['constraint_valid'][:, 1:] = False
    expected = reference(**scene)
    if fault == 'omit_inertia':
        response = attachment._response

        def omit(cx, quat, inertia, arm, linear):
            matrix, _ = response(cx, quat, cx.binary('fill', inertia, 0.), arm, linear)
            return matrix, inertia

        monkeypatch.setattr(attachment, '_response', omit)
    else:
        rotate = attachment._math.emit_rotate

        def freeze(cx, vector, quat):
            if 'alpha' in cx.fields:
                return cx.binary('copy', vector)
            return rotate(cx, vector, quat)

        monkeypatch.setattr(attachment._math, 'emit_rotate', freeze)
    faulty = simulate(*attachment.bind(**scene))
    if fault == 'freeze_arm':
        _measure('response', faulty.response[:, 0], expected.response[:, 0])
    with pytest.raises(AssertionError, match='response'):
        _measure('response', faulty.response, expected.response)


@pytest.fixture(scope='module')
def programs():
    return {}


@pytest.mark.compiled
@pytest.mark.parametrize('case', CASES)
def test_compiled(case, programs, tmp_path_factory):
    from neuron_sim.coupling.pbd_rigid.pbd_rigid_attachment import kernel as attachment
    from neuron_sim.runtime import conv as _conv

    def execute(spec, data):
        launches = []

        def launch(leaf, *args):
            assert 0 < leaf.sbuf_peak <= _conv.CAPACITY
            key = (leaf.segment, leaf.shapes, spec.bindings, spec.body_id)
            folder = programs.get(key)
            compiling = folder is None
            if compiling:
                folder = tmp_path_factory.mktemp(leaf.segment)
            outputs = _launch(programs, key, leaf, args, folder)
            for name, value in zip(leaf.writes, outputs, strict=True):
                assert value.shape[:2] == (128, 1)
                if name == 'no_response':
                    assert value.dtype == np.int32 and np.isin(value, [0, 1]).all()
                else:
                    assert value.dtype == np.float32
            launches.append(leaf.segment.split('_')[-1])
            return outputs

        result = attachment.build(spec).run(data, launch)
        order = ['initialize', *['sweep'] * spec.iterations, 'recover']
        assert launches == order * ((data.nenv + 127) // 128)
        return result

    check(case, execute)
