"""Compare each committed sweep, including residuals of disabled links.

The reference is compared with scalar body-frame Jacobians and closed-form results for nonlinear sweeps.
"""

from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from neuron_sim.constraint.maximal.maximal_position_projection import reference as numpy_ref
from neuron_sim.constraint.maximal.maximal_position_projection.reference import run
from tests.support.fixtures import assert_fields

LIMIT = 16 * np.finfo(np.float32).eps
CASES = [
    ('ring', 1, 1), ('continuous', 7, 4), ('zero', 7, 0), ('fixed_left', 7, 2),
    ('fixed_right', 7, 1), ('disabled', 13, 1), ('singular', 7, 1), ('closed', 7, 1),
    ('mass_split', 9, 1), ('reverse', 5, 2), ('hub', 11, 2), ('broadcast', 17, 1),
    ('mixed_tail', 131, 2), ('nonfinite', 9, 1),
]


def _inputs(case, count):
    links = RING
    if case in ('fixed_left', 'fixed_right', 'mass_split', 'singular'):
        links = ((0, 1),)
    elif case == 'reverse':
        links = RING[::-1]
    elif case == 'hub':
        links = ((0, 1), (2, 0), (0, 3), (4, 0), (1, 4))
    scene = _scene(np.float32, count, links)
    if case.startswith('fixed'):
        side = int(case == 'fixed_right')
        scene['inv_mass'][:, side] = 0
        scene['inv_inertia'][:, side] = 0
    elif case == 'mass_split':
        scene['local_anchor'].fill(0)
        scene['inv_mass'][:] = [1, 3]
    elif case == 'singular':
        scene['inv_mass'].fill(0)
        scene['inv_inertia'][:, 0] = 0
        scene['inv_mass'][0, 1] = 2.**-24
        scene['inv_inertia'][0, 1] = np.eye(3)
        scene['xquat'][0, 1] = [1, 0, 0, 0]
        scene['local_anchor'][0, 0, 1] = [1, 0, 0]
    elif case == 'closed':
        scene['xpos'][:] = scene['xpos'][:, :1]
        scene['local_anchor'].fill(0)
    elif case == 'disabled':
        scene['valid'].fill(False)
    elif case == 'hub':
        scene['valid'][::2, 1::2] = False
    elif case == 'broadcast':
        for name in ('inv_mass', 'inv_inertia', 'local_anchor', 'valid'):
            scene[name] = scene[name][0]
    elif case == 'mixed_tail':
        scene['inv_mass'][::4, 0] = 0
        scene['inv_inertia'][::4, 0] = 0
        scene['inv_mass'][1::4] = 0
        scene['inv_inertia'][1::4] = 0
        scene['valid'][2::4] = False
        scene['valid'][3::4, 0] = False
    elif case == 'nonfinite':
        scene['velocity'][1, 0, 2] = np.nan
        scene['omega'][2, 1, 0] = -np.inf
        scene['xpos'][3, 0, 1] = np.inf
        scene['local_anchor'][4, 0, 1, 2] = np.nan
        scene['valid'][3:5] = False
        scene['xpos'][5, 1, 2] = np.nan
    return scene


def _compare(actual, expected, case, sweep):
    for name in expected._fields:
        got, ref = getattr(actual, name), getattr(expected, name)
        assert got.dtype == ref.dtype == np.float32 and got.shape == ref.shape
        for predicate in (np.isnan, np.isposinf, np.isneginf):
            np.testing.assert_array_equal(predicate(got), predicate(ref))
        if name in ('velocity', 'omega'):
            np.testing.assert_array_equal(got.view(np.uint32), ref.view(np.uint32))
        finite = np.isfinite(ref)
        ratio = np.zeros(ref.shape, np.float64)
        target = ref[finite].astype(np.float64)
        ratio[finite] = abs(got[finite] - target) / (abs(target) + 1)
        index = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio[index] <= LIMIT, (case, sweep, name, index, got[index], ref[index], ratio[index])


def _compile(leaf, args, folder):
    from tests.support import compiled as compiler

    folder.mkdir()
    neff, outputs = compiler.compile_trn2(leaf.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
    assert neff and Path(neff).stat().st_size > 0 and outputs is not None
    return outputs


@pytest.mark.parametrize('level', [pytest.param('level1', marks=pytest.mark.simulator),
                                   pytest.param('level2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case,count,iterations', CASES, ids=[case for case, _, _ in CASES])
def test_sweeps(case, count, iterations, level, tmp_path):
    from neuron_sim.constraint.maximal.maximal_position_projection import kernel
    from tests.support import kernel_contract_checks as _testing

    scene = _inputs(case, count)
    before = {name: value.copy() for name, value in scene.items()}
    trace = []

    def launch(leaf, *args):
        if level == 'level1':
            with _testing.simulator_only():
                outputs = leaf.simulate_batch(*args)
        else:
            outputs = _compile(leaf, args, tmp_path / str(len(trace)))
        trace.append(outputs)
        return outputs

    group = 2 if case == 'broadcast' else 1
    result = kernel.run(**scene, iterations=iterations, G=group, launch=launch)
    for name, value in before.items():
        np.testing.assert_array_equal(scene[name], value)
    steps = max(iterations, 1)
    assert len(trace) == steps * ((count + 128 * group - 1) // (128 * group))
    for step in range(steps):
        sweep = min(step + 1, iterations)
        with np.errstate(invalid='ignore'):
            expected = numpy_ref.run(**before, iterations=sweep)
        if step + 1 == steps:
            actual = result
        else:
            actual = kernel.PositionProjectionResult(*(
                np.concatenate(parts).reshape(-1, *parts[0].shape[2:])[:count]
                for parts in zip(*trace[step::steps], strict=True)))
        _compare(actual, expected, case, sweep)
        if case == 'nonfinite':
            bad = np.logical_or.reduce([~np.isfinite(field).all(axis=(1, 2)) for field in actual])
            np.testing.assert_array_equal(np.flatnonzero(bad), [1, 2, 3, 4, 5])
        for name in ('xpos', 'xquat'):
            field = getattr(actual, name)
            unchanged = np.all(getattr(expected, name) == before[name], axis=-1)
            np.testing.assert_array_equal(field[unchanged], before[name][unchanged])
        if case == 'mass_split':
            target = (3 * before['xpos'][:, :1] + before['xpos'][:, 1:]) / 4
            assert np.max(abs(actual.xpos - target) / (abs(target) + 1)) <= LIMIT


@pytest.mark.parametrize('level', [pytest.param('level1', marks=pytest.mark.simulator),
                                   pytest.param('level2', marks=pytest.mark.compiled)])
def test_fused_sweeps(level, tmp_path):
    from neuron_sim.constraint.maximal.maximal_position_projection import kernel
    from tests.support import kernel_contract_checks as _testing

    scene = _inputs('continuous', 7)
    fused = kernel.build(nbody=3, body_id=scene['body_id'], iterations=2)
    args, = fused.batches(SimpleNamespace(nenv=7, **scene))
    if level == 'level1':
        with _testing.simulator_only():
            outputs = fused.simulate_batch(*args)
    else:
        outputs = _compile(fused, args, tmp_path / 'fused')
    actual = kernel.PositionProjectionResult(*(field[:7, 0] for field in outputs))
    _compare(actual, numpy_ref.run(**scene, iterations=2), 'fused', 2)


@pytest.mark.simulator
def test_level1_reject_reversed_rotation(monkeypatch):
    from neuron_sim.constraint.maximal.maximal_position_projection import kernel
    from tests.support import kernel_contract_checks as _testing

    scene = _inputs('ring', 1)
    expected = numpy_ref.run(**scene, iterations=1)
    multiply = kernel._math.emit_quat_mul
    monkeypatch.setattr(kernel._math, 'emit_quat_mul', lambda cx, left, right: multiply(cx, right, left))
    with _testing.simulator_only():
        wrong = kernel.run(**scene, iterations=1)
    with pytest.raises(AssertionError):
        _compare(wrong, expected, 'reversed', 1)


RING = ((0, 1), (1, 2), (2, 0))


def _rotation(quat):
    matrix = np.empty(9)
    mujoco.mju_quat2Mat(matrix, quat)
    return matrix.reshape(3, 3)


def _scene(dtype, count=7, links=RING):
    rng = np.random.default_rng(1307)
    body_id = np.array(links, dtype=np.int32)
    batch = (count, int(body_id.max()) + 1)
    position = rng.normal(scale=0.4, size=(*batch, 3))
    quat = rng.normal(size=(*batch, 4))
    quat /= np.linalg.norm(quat, axis=-1, keepdims=True)
    frame = np.array([[_rotation(body) for body in env] for env in quat])
    targets = rng.normal(scale=0.3, size=(count, len(links), 1, 3))
    local = np.einsum('...ji,...j->...i', frame[:, body_id], targets - position[:, body_id])
    basis = rng.normal(scale=0.5, size=(*batch, 3, 3))
    fields = dict(xpos=position + rng.normal(scale=0.15, size=position.shape), xquat=quat,
                  velocity=rng.normal(size=position.shape), omega=rng.normal(size=position.shape),
                  inv_mass=rng.uniform(0.4, 2, batch), inv_inertia=basis @ basis.swapaxes(-1, -2) + 0.3 * np.eye(3),
                  local_anchor=local)
    return dict(body_id=body_id, valid=np.ones((count, len(links)), bool),
                **{name: field.astype(dtype) for name, field in fields.items()})


def _reference(scene, iterations):
    position = scene['xpos'].astype(np.float64)
    quat = scene['xquat'].astype(np.float64)
    links = scene['body_id']
    anchors = scene['local_anchor'].astype(np.float64)
    residual = np.empty((len(position), len(links), 3))
    for env in range(len(position)):
        for sweep in range(iterations + 1):
            for link, ends in enumerate(links):
                jac = np.zeros((3, 12))
                inverse = np.zeros((12, 12))
                error = np.zeros(3)
                for side, body in enumerate(ends):
                    sign = 2 * side - 1
                    offset = 6 * side
                    linear = slice(offset, offset + 3)
                    angular = slice(offset + 3, offset + 6)
                    rotation = _rotation(quat[env, body])
                    arm = anchors[env, link, side]
                    error += sign * (position[env, body] + rotation @ arm)
                    jac[:, linear] = sign * np.eye(3)
                    jac[:, angular] = sign * rotation @ np.cross(np.eye(3), arm).T
                    inverse[linear, linear] = scene['inv_mass'][env, body] * np.eye(3)
                    inverse[angular, angular] = scene['inv_inertia'][env, body]
                residual[env, link] = error
                if sweep == iterations or not scene['valid'][env, link] or not inverse.any():
                    continue
                response = inverse @ jac.T
                step = (response @ np.linalg.solve(jac @ response, -error)).reshape(2, 6)
                for body, increment in zip(ends, step, strict=True):
                    position[env, body] += increment[:3]
                    mujoco.mju_quatIntegrate(quat[env, body], increment[3:], 1.0)
    return position, quat, residual


def _close(actual, expected):
    assert_fields({'solve_m_residual': actual}, {'solve_m_residual': expected}, 'solve_m', dtype=actual.dtype)


def _check(scene, iterations):
    before = {name: value.copy() for name, value in scene.items()}
    result = run(**scene, iterations=iterations)
    for name, value in before.items():
        np.testing.assert_array_equal(scene[name], value)
    for field in result:
        assert field.dtype == scene['xpos'].dtype
    for name in ('velocity', 'omega'):
        np.testing.assert_array_equal(getattr(result, name), before[name])
    projected = result.xpos, result.xquat, result.residual
    for actual, expected in zip(projected, _reference(before, iterations), strict=True):
        _close(actual, expected)
    _close(np.linalg.norm(result.xquat, axis=-1), np.ones(result.xquat.shape[:2]))
    return result


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('count, iterations', [(1, 1), (7, 2), (7, 6), (129, 1)])
def test_nonlinear_ring(dtype, count, iterations):
    scene = _scene(dtype, count)
    initial = _reference(scene, 0)[2]
    result = _check(scene, iterations)
    assert np.all(np.linalg.norm(result.residual, axis=(1, 2)) < np.linalg.norm(initial, axis=(1, 2)))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('iterations', [1, 4])
def test_shared_hub(dtype, iterations):
    scene = _scene(dtype, links=((0, 1), (2, 0), (0, 3), (4, 0), (1, 4)))
    scene['valid'][::2, 1::2] = False
    _check(scene, iterations)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('body', [0, 1, 2])
def test_fixed_support(dtype, body):
    scene = _scene(dtype)
    scene['inv_mass'][:, body] = 0
    scene['inv_inertia'][:, body] = 0
    result = _check(scene, 4)
    np.testing.assert_array_equal(result.xpos[:, body], scene['xpos'][:, body])
    np.testing.assert_array_equal(result.xquat[:, body], scene['xquat'][:, body])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('weights', [(1, 1), (1, 3), (0, 2)])
def test_com_split(dtype, weights):
    scene = _scene(dtype, links=((0, 1),))
    scene['local_anchor'].fill(0)
    scene['inv_mass'][:] = weights
    result = _check(scene, 1)
    left, right = scene['xpos'].astype(np.float64).transpose(1, 0, 2)
    target = (weights[1] * left + weights[0] * right) / sum(weights)
    for side in range(2):
        _close(result.xpos[:, side], target)
    np.testing.assert_array_equal(result.xquat, scene['xquat'])
    _close(result.residual, np.zeros_like(result.residual))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_symmetric_angular_drift(dtype):
    scene = _scene(dtype, 1, ((0, 1),))
    scene['xpos'].fill(0)
    scene['local_anchor'][:] = [1, 0, 0]
    scene['inv_mass'].fill(1)
    scene['inv_inertia'][:] = np.eye(3)
    angle = 0.6
    scene['xquat'][:] = [[np.cos(angle / 2), 0, 0, sign * np.sin(angle / 2)] for sign in (-1, 1)]
    result = _check(scene, 1)
    cosine, sine = _rotation(scene['xquat'][0, 1].astype(np.float64))[:2, 0]
    shift = sine / (1 + cosine**2)
    half = (angle - cosine * shift) / 2
    _close(result.xpos[0], np.array([[0, shift, 0], [0, -shift, 0]]))
    _close(result.xquat[0], np.array([[np.cos(half), 0, 0, sign * np.sin(half)] for sign in (-1, 1)]))
    assert np.linalg.norm(result.residual) > 0


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('case', ['closed', 'disabled', 'fixed', 'zero_sweeps'])
def test_unchanged_pose(dtype, case):
    scene = _scene(dtype)
    if case == 'closed':
        scene['xpos'][:] = scene['xpos'][:, :1]
        scene['local_anchor'].fill(0)
        scene['velocity'].fill(0)
        scene['omega'].fill(0)
    elif case == 'disabled':
        scene['valid'].fill(False)
    elif case == 'fixed':
        scene['inv_mass'].fill(0)
        scene['inv_inertia'].fill(0)
    result = _check(scene, 0 if case == 'zero_sweeps' else 3)
    np.testing.assert_array_equal(result.xpos, scene['xpos'])
    np.testing.assert_array_equal(result.xquat, scene['xquat'])
    if case == 'closed':
        np.testing.assert_array_equal(result.residual, 0)
