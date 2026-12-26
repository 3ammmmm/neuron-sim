"""Closed-form loops and independent dense row-space replay.

Replay dynamic closure frames on NKI and on the trn2 compiled program.
"""

from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from neuron_sim.solver.pgs.pgs_loop_drift.reference import pgs_loop_drift
from neuron_sim.solver.pgs.pgs_loop_drift.reference import LoopDriftResult
from neuron_sim.solver.pgs.pgs_loop_drift.reference import pgs_loop_drift as reference
from tests.constraint.core.test_efc_jac import compile_program

CASES = [('triangle', 1, 1, 1), ('fixed', 7, 2, 1), ('shared', 129, 2, 1),
         ('frames', 129, 3, 2), ('zero', 7, 0, 1), ('locked', 7, 1, 1)]


def _scene(dtype, count=1):
    rng = np.random.default_rng(740)
    links = np.array([(0, 1), (1, 2), (2, 0), (2, 3), (3, 1)])
    shape = (count, 4)
    quat = rng.normal(size=(*shape, 4))
    quat /= np.linalg.norm(quat, axis=-1, keepdims=True)
    basis = rng.normal(scale=0.3, size=(*shape, 3, 3))
    fields = dict(xpos=rng.normal(scale=0.25, size=(*shape, 3)), xquat=quat,
                  velocity=rng.normal(size=(*shape, 3)), omega=rng.normal(size=(*shape, 3)),
                  inv_mass=rng.uniform(0.5, 2, shape), inv_inertia=basis @ basis.swapaxes(-1, -2) + np.eye(3),
                  local_anchor=rng.normal(scale=0.2, size=(count, len(links), 2, 3)))
    return dict(body_id=links, valid=np.ones((count, len(links)), bool), dt=0.25, beta=0.5, max_speed=1.25,
                **{name: field.astype(dtype) for name, field in fields.items()})


def _rotate(quat, vector):
    result = np.empty(3)
    mujoco.mju_rotVecQuat(result, vector, quat)
    return result


def _reference(scene, env, iterations):
    fields = {key: value[env].astype(np.float64) for key, value in scene.items()
              if isinstance(value, np.ndarray) and value.dtype.kind == 'f'}
    pos, quat = fields['xpos'], fields['xquat']
    links, local = scene['body_id'], fields['local_anchor']
    dt, cap = scene['dt'], scene['max_speed']

    def gaps():
        return np.array([pos[second] + _rotate(quat[second], local[index, 1])
                         - (pos[first] + _rotate(quat[first], local[index, 0]))
                         for index, (first, second) in enumerate(links)])

    error = gaps()
    inverse = np.zeros((6 * len(pos), 6 * len(pos)))
    jac = np.zeros((error.size, len(inverse)))
    for body, mass in enumerate(fields['inv_mass']):
        start = 6 * body
        inverse[start:start + 3, start:start + 3] = mass * np.eye(3)
        inverse[start + 3:start + 6, start + 3:start + 6] = fields['inv_inertia'][body]
    for link in np.flatnonzero(scene['valid'][env]):
        for side, body in enumerate(links[link]):
            block = jac[3 * link:3 * link + 3, 6 * body:6 * body + 6]
            block[:, :3] = np.eye(3)
            for axis, direction in enumerate(np.eye(3)):
                block[:, 3 + axis] = _rotate(quat[body], np.cross(direction, local[link, side]))
            block *= 2 * side - 1
    matrix = jac @ inverse @ jac.T
    target = np.clip(-scene['beta'] * error.ravel() / dt, -cap, cap)
    impulse = np.zeros(error.size)
    for _ in range(iterations):
        for row, diagonal in enumerate(matrix.diagonal()):
            if diagonal > 0:
                impulse[row] += (target[row] - matrix[row] @ impulse) / diagonal
    pseudo = (inverse @ jac.T @ impulse).reshape(-1, 6)
    pos += dt * pseudo[:, :3]
    for body, speed in enumerate(pseudo):
        angular = speed[3:].copy()
        speed[3:] = _rotate(quat[body], angular)
        if angular.any():
            mujoco.mju_quatIntegrate(quat[body], angular, dt)
    return error, impulse.reshape(error.shape), pseudo, pos, quat, gaps()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('count,iterations', [(1, 0), (1, 1), (7, 2), (7, 5), (129, 3)])
def test_shared_loops(dtype, count, iterations):
    scene = _scene(dtype, count)
    scene['valid'][1::3, 1::2] = False
    scene['valid'][2::4] = False
    scene['inv_mass'][1::2, 2] = 0
    scene['inv_inertia'][1::2, 2] = 0
    before = {key: value.copy() for key, value in scene.items() if isinstance(value, np.ndarray)}
    result = pgs_loop_drift(**scene, iterations=iterations)
    for key, value in before.items():
        np.testing.assert_array_equal(scene[key], value)
    for value in result:
        assert value.dtype == dtype
    for name in ('velocity', 'omega'):
        np.testing.assert_array_equal(getattr(result, name), scene[name])
    fixed = (scene['inv_mass'] == 0) | ~scene['valid'].any(axis=1, keepdims=True) | (iterations == 0)
    for name in ('xpos', 'xquat'):
        np.testing.assert_array_equal(getattr(result, name)[fixed], scene[name][fixed])
    np.testing.assert_array_equal(result.pseudo_velocity[fixed], 0)
    np.testing.assert_array_equal(result.impulse[~scene['valid']], 0)
    references = [_reference(scene, env, iterations) for env in range(count)]
    names = ('error', 'impulse', 'pseudo_velocity', 'xpos', 'xquat', 'residual')
    for name, values in zip(names, zip(*references, strict=True), strict=True):
        expected = np.stack(values)
        actual = getattr(result, name)
        assert actual.shape == expected.shape
        ratio = np.abs(actual - expected) / (16 * np.finfo(dtype).eps * (1 + np.abs(expected)))
        assert ratio.max() <= 1, name


def _ring(dtype):
    scene = _scene(dtype)
    scene.update(body_id=scene['body_id'][:3], local_anchor=np.zeros((3, 2, 3), dtype), valid=True,
                 dt=1, beta=1, max_speed=8, inv_mass=np.ones(4, dtype))
    scene['xpos'][:] = 0
    scene['xpos'][0, :, 0] = [0, 2, 4, 0]
    return scene


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_hand_ring_one_sweep(dtype):
    result = pgs_loop_drift(**_ring(dtype), iterations=1)
    np.testing.assert_array_equal(result.error[0, :, 0], [2, 2, -4])
    np.testing.assert_array_equal(result.impulse[0, :, 0], [-1, -1.5, 0.75])
    np.testing.assert_array_equal(result.pseudo_velocity[0, :, 0], [1.75, 0.5, -2.25, 0])
    np.testing.assert_array_equal(result.pseudo_velocity[..., 1:], 0)
    np.testing.assert_array_equal(result.xpos[0, :, 0], [1.75, 2.5, 1.75, 0])
    np.testing.assert_array_equal(result.residual[0, :, 0], [0.75, -0.75, 0])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_physical_velocity_is_not_a_seed(dtype):
    scene = _scene(dtype)
    moving = pgs_loop_drift(**scene, iterations=2)
    for name in ('velocity', 'omega'):
        np.testing.assert_array_equal(getattr(moving, name), scene[name])
        scene[name].fill(0)
    resting = pgs_loop_drift(**scene, iterations=2)
    for name in ('impulse', 'pseudo_velocity', 'xpos', 'xquat', 'residual'):
        np.testing.assert_array_equal(getattr(moving, name), getattr(resting, name))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('cap', [0, 0.5, 8])
def test_signed_cap_and_fixed_end(dtype, cap):
    scene = _ring(dtype)
    scene.update(valid=[True, False, False], max_speed=cap, dt=0.5, beta=0.25)
    scene['xpos'][0, 1] = [2, -4, 0]
    scene['inv_mass'][0] = 0
    scene['inv_inertia'][0, 0] = 0
    result = pgs_loop_drift(**scene, iterations=3)
    expected = np.array([-min(cap, 1), min(cap, 2), 0])
    np.testing.assert_array_equal(result.impulse[0, 0], expected)
    np.testing.assert_array_equal(result.xpos[0, 1], [2, -4, 0] + 0.5 * expected)
    np.testing.assert_array_equal(result.xpos[0, 0], 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_only_one_axis_responds(dtype):
    scene = _ring(dtype)
    scene['valid'] = [True, False, False]
    scene['inv_mass'].fill(0)
    scene['inv_inertia'].fill(0)
    scene['inv_inertia'][0, 1, 2, 2] = 0.5
    scene['xquat'][:] = [1, 0, 0, 0]
    scene['local_anchor'][0, 1] = [1, 0, 0]
    scene['xpos'][0, 1] = [1, 2, -3]
    with np.errstate(all='raise'):
        result = pgs_loop_drift(**scene, iterations=2)
    np.testing.assert_array_equal(result.error[0, 0], [2, 2, -3])
    np.testing.assert_array_equal(result.impulse[0, 0], [0, -4, 0])
    np.testing.assert_array_equal(result.pseudo_velocity[0, 1], [0, 0, 0, 0, 0, -2])
    np.testing.assert_array_equal(result.xpos, scene['xpos'])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('mode', ['fixed', 'disabled', 'empty'])
def test_no_response(dtype, mode):
    scene = _scene(dtype)
    if mode == 'fixed':
        scene['inv_mass'].fill(0)
        scene['inv_inertia'].fill(0)
    elif mode == 'disabled':
        scene['valid'].fill(False)
    else:
        scene['body_id'] = scene['body_id'][:0]
        scene['local_anchor'] = scene['local_anchor'][:, :0]
        scene['valid'] = False
    with np.errstate(all='raise'):
        result = pgs_loop_drift(**scene, iterations=4)
    assert result.impulse.shape == (1, len(scene['body_id']), 3)
    np.testing.assert_array_equal(result.impulse, 0)
    np.testing.assert_array_equal(result.pseudo_velocity, 0)
    np.testing.assert_array_equal(result.residual, result.error)
    for name in ('xpos', 'xquat', 'velocity', 'omega'):
        np.testing.assert_array_equal(getattr(result, name), scene[name])


def _inputs(case, count):
    scene = _scene(np.float32, count)
    scene['valid'][1::3, 1::2] = False
    scene['valid'][2::4] = False
    if case == 'triangle':
        scene.update(body_id=scene['body_id'][:3], local_anchor=np.zeros((1, 3, 2, 3), np.float32),
                     valid=np.ones((1, 3), bool), dt=1., beta=1., max_speed=10.)
        scene['xpos'].fill(0)
        scene['xpos'][0, :, 0] = [0, 2, 4, 6]
        scene['inv_mass'].fill(1)
    if case in ('fixed', 'frames'):
        scene['inv_mass'][:, 0] = 0
        scene['inv_inertia'][:, 0] = 0
        scene['inv_mass'][0, 1] = 0
        scene['inv_inertia'][0, 1] = 0
    if case == 'locked':
        scene['max_speed'] = 0.
    return scene


def _check(actual, expected, scene, case):
    fixed = (scene['inv_mass'] == 0) & ~(scene['inv_inertia'] != 0).any(axis=(-1, -2))
    inactive = ~scene['valid'] | fixed[:, scene['body_id']].all(axis=-1)
    stationary = fixed | inactive.all(axis=1, keepdims=True)
    if case in ('locked', 'zero'):
        stationary[:] = True
        inactive[:] = True
    for name in ('velocity', 'omega'):
        np.testing.assert_array_equal(getattr(actual, name).view(np.uint32), scene[name].view(np.uint32), err_msg=name)
    for name in ('xpos', 'xquat'):
        np.testing.assert_array_equal(getattr(actual, name)[stationary].view(np.uint32),
                                      scene[name][stationary].view(np.uint32))
    np.testing.assert_array_equal(actual.pseudo_velocity[stationary].view(np.uint32), 0)
    np.testing.assert_array_equal(actual.impulse[inactive].view(np.uint32), 0)
    if case == 'triangle':
        np.testing.assert_array_equal(actual.impulse[0, :, 0], [-1, -1.5, .75])
    ratios = {}
    for name, got, want in zip(expected._fields, actual, expected, strict=True):
        assert got.dtype == want.dtype == np.float32 and got.shape == want.shape
        target = want.astype(np.float64)
        ratio = abs(got - target) / ((1 + abs(target)) * (16 * np.finfo(np.float32).eps))
        ratios[name] = float(ratio.max())
        assert ratios[name] <= 1, (name, ratios[name], np.unravel_index(ratio.argmax(), ratio.shape))


def _exercise(case, count, iterations, group, folder=None):
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.solver.pgs.pgs_loop_drift import kernel as pgs_loop_drift

    scene = _inputs(case, count)
    kernel = pgs_loop_drift.build(G=group, nbody=scene['xpos'].shape[1], iterations=iterations,
                                  **{key: scene[key] for key in ('body_id', 'dt', 'beta', 'max_speed')})
    assert kernel.writes == LoopDriftResult._fields
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY and kernel.instructions['DMA'] == 16
    for frame in range(2 if case == 'frames' else 1):
        expected = reference(**scene, iterations=iterations)
        data = SimpleNamespace(nenv=count, **scene)
        batches = []
        for index, args in enumerate(kernel.batches(data)):
            if folder is None:
                with _testing.simulator_only():
                    outputs = kernel.simulate_batch(*args)
            else:
                path = folder / f'{frame}-{index}'
                path.mkdir()
                outputs, seconds, counts = compile_program(kernel, args, path)
                assert counts['TENSOR_TENSOR'] > 0
            for output, want in zip(outputs, expected, strict=True):
                assert output.shape == (128, group, *want.shape[1:])
            batches.append(outputs)
        assert len(batches) == (count + 128 * group - 1) // (128 * group)
        actual = LoopDriftResult(*(np.concatenate(parts).reshape(-1, *parts[0].shape[2:])[:count]
                                   for parts in zip(*batches, strict=True)))
        _check(actual, expected, scene, case)
        if case == 'frames' and not frame:
            scene.update(xpos=actual.xpos, xquat=actual.xquat, valid=~scene['valid'],
                         local_anchor=-scene['local_anchor'], velocity=-scene['velocity'], omega=-scene['omega'])


@pytest.mark.simulator
@pytest.mark.parametrize('case,count,iterations,group', CASES)
def test_nki(case, count, iterations, group):
    _exercise(case, count, iterations, group)


@pytest.mark.compiled
@pytest.mark.parametrize('case,count,iterations,group', CASES)
def test_compiled(tmp_path, case, count, iterations, group):
    _exercise(case, count, iterations, group, tmp_path)


@pytest.mark.simulator
def test_nki_detect_velocity_write(monkeypatch):
    from neuron_sim.solver.pgs.pgs_loop_drift import kernel as pgs_loop_drift

    original = pgs_loop_drift.emit

    def corrupt(cx, *args):
        outputs = original(cx, *args)
        cx.issue('add', outputs[5], outputs[5], outputs[2].cols(0, 3))
        return outputs

    monkeypatch.setattr(pgs_loop_drift, 'emit', corrupt)
    with pytest.raises(AssertionError, match='velocity'):
        _exercise('triangle', 1, 1, 1)
