"""Closed-form and exhaustive-face references for static preload."""

from itertools import product
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.actuation.drives.drive_preload_balance.reference import PreloadState, drive_preload_balance
from neuron_sim.actuation.drives.drive_preload_balance.reference import drive_preload_balance as reference
from tests.support import compiled


def _state(dtype, nenv, nu, nv):
    shapes = [(nenv, nu)] * 4 + [(nenv, nv)] * 2 + [(nenv,)]
    return PreloadState(*(np.arange(np.prod(shape), dtype=dtype).reshape(shape) + 10 * index
                          for index, shape in enumerate(shapes, 1)))


def _faces(moment, load, spring, lower, upper):
    candidates = []
    for bounds in product(*[(None, low, high) for low, high in zip(lower, upper, strict=True)]):
        free = np.array([value is None for value in bounds])
        force = np.array([0 if value is None else value for value in bounds], dtype=float)
        rhs = load - moment.T @ force
        root = np.sqrt(spring[free])
        scaled = np.linalg.lstsq(moment[free].T * root, rhs, rcond=None)[0]
        force[free] = root * scaled
        if np.all((force >= lower) & (force <= upper)):
            candidates.append((np.linalg.norm(load - moment.T @ force), (force**2 / spring).sum(), force))
    best = min(item[0] for item in candidates)
    tie = 16 * np.finfo(float).eps * (1 + np.linalg.norm(load))
    return min((item for item in candidates if item[0] <= best + tie), key=lambda item: item[1])[2]


def _reference_check(result, qpos, target, moment, spring, force, selected):
    position = qpos[selected].astype(float)
    load = target[selected].astype(float)
    stretch = np.divide(force, spring, out=np.zeros_like(force), where=spring > 0)
    actual = np.einsum('euv,eu->ev', moment, force)
    rotor = np.einsum('euv,ev->eu', moment, position) + stretch
    energy = (spring * stretch**2).sum(axis=1) / 2
    expected = PreloadState(rotor, np.zeros_like(force), stretch, force, actual, load - actual, energy)
    terms = np.einsum('euv,eu->ev', abs(moment), abs(force))
    scales = [abs(rotor), 0, abs(stretch), abs(force), terms, abs(load) + terms, abs(energy)]
    maximum = 0
    for field, ref, scale in zip(result, expected, scales, strict=True):
        assert field.dtype == qpos.dtype and field[selected].shape == ref.shape
        ratio = abs(field[selected].astype(float) - ref) / (16 * np.finfo(qpos.dtype).eps * (1 + scale))
        assert np.all(ratio <= 1), (ratio.max(), field[selected], ref)
        maximum = max(maximum, ratio.max(initial=0))
    np.testing.assert_array_equal(result.rotor_velocity[selected], 0)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('load, spring, upper, expected', [
    (6, [4, 4], np.inf, [3, 3]),
    (0, [4, 4], np.inf, [0, 0]),
    (-3, [4, 4], np.inf, [0, 0]),
    (8, [2, 6], np.inf, [2, 6]),
    (8, [2, 6], [9, 4], [4, 4]),
    (12, [2, 6], [3, 4], [3, 4]),
    (2, [0, 6], [3, 4], [0, 2]),
])
def test_parallel_drives(dtype, load, spring, upper, expected):
    qpos = np.array([[-0.75]], dtype)
    target = np.array([[load]], dtype)
    moment = np.ones((1, 2, 1))
    result, selected = drive_preload_balance(_state(dtype, 1, 2, 1), qpos, target, moment[0], spring, force_max=upper)
    np.testing.assert_array_equal(selected, [True])
    _reference_check(result, qpos, target, moment, np.array([spring], float), np.array([expected], float), selected)
    if load <= 0 or load == 12:
        np.testing.assert_array_equal(result.actuator_force, [expected])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('moment, target, lower, upper', [
    ([[1, 0], [0, 1], [1, 1]], [3, 2], [0, 0, 0], [4, 4, 4]),
    ([[1, 0], [0, 1], [1, 1]], [5, 1], [0, 0, 0], [2, 4, 4]),
    ([[1, -2], [-1, 2], [2, -4]], [-2, 1], [0, 0, 0], [2, 3, 4]),
    ([[2, -1], [-1, 1], [0, -2]], [-3, 4], [-2, 0, 0], [3, 1, 2]),
    ([[1, 1], [-1, 1], [1, 0]], [0, 0], [1, 0, 0], [1, 3, 2]),
    ([[0, 0], [0, 0], [0, 0]], [2, -4], [0, 0, 0], [2, 3, 4]),
])
def test_faces(dtype, moment, target, lower, upper):
    qpos = np.array([[0.25, -0.5]], dtype)
    target = np.array([target], dtype)
    moment = np.array(moment, float)
    spring = np.array([2, 5, 8], float)
    result, selected = drive_preload_balance(_state(dtype, 1, 3, 2), qpos, target, moment, spring,
                                             force_min=lower, force_max=upper)
    force = _faces(moment, target[0].astype(float), spring, lower, upper)
    _reference_check(result, qpos, target, moment[None], spring[None], force[None], selected)
    assert np.all((result.actuator_force >= lower) & (result.actuator_force <= upper))
    fixed = np.equal(lower, upper)
    np.testing.assert_array_equal(result.actuator_force[0, fixed], np.array(lower)[fixed])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('ids', [None, [128, 7, 3, 7, 0], []])
def test_indexed_reset(dtype, ids):
    rng = np.random.default_rng(57)
    state = _state(dtype, 129, 4, 2)
    state.rotor_position[1, 0] = -0.0
    selected = np.ones(129, bool) if ids is None else np.isin(np.arange(129), ids)
    qpos = rng.uniform(-1, 1, (129, 2)).astype(dtype)
    target = rng.uniform(-3, 5, (129, 2)).astype(dtype)
    moment = np.tile(np.eye(2, dtype=dtype), (129, 2, 1))
    moment[::2, 2:] *= -1
    spring = rng.uniform(1, 8, (129, 4)).astype(dtype)
    upper = rng.uniform(1, 3, (129, 4)).astype(dtype)
    target[~selected] = np.nan
    spring[~selected] = np.nan
    inputs = (*state, qpos, target, moment, spring, upper)
    before = [field.tobytes() for field in inputs]
    result, committed = drive_preload_balance(state, qpos, target, moment, spring, force_max=upper, env_ids=ids)
    assert committed.dtype == bool
    np.testing.assert_array_equal(committed, selected)
    assert before == [field.tobytes() for field in inputs]
    for new, old in zip(result, state, strict=True):
        assert new[~selected].tobytes() == old[~selected].tobytes()
    forces = [_faces(moment[row].astype(float), target[row].astype(float), spring[row].astype(float),
                     np.zeros(4), upper[row].astype(float)) for row in np.flatnonzero(selected)]
    force = np.asarray(forces).reshape(-1, 4)
    _reference_check(result, qpos, target, moment[selected].astype(float), spring[selected].astype(float), force,
                     selected)
    assert np.all((result.actuator_force[selected] >= 0) & (result.actuator_force[selected] <= upper[selected]))


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('kwargs, error', [
    ({'env_ids': [-1]}, IndexError), ({'env_ids': [1]}, IndexError), ({'env_ids': [0.5]}, TypeError),
    ({'stiffness': -1}, ValueError), ({'stiffness': 0, 'force_min': 1}, ValueError),
    ({'force_max': -1}, ValueError),
])
def test_reject(dtype, kwargs, error):
    position = np.zeros((1, 1), dtype)
    with pytest.raises(error):
        drive_preload_balance(_state(dtype, 1, 1, 1), position, position, [[1]], **({'stiffness': 1} | kwargs))


def _case(mode, count):
    rng = np.random.default_rng(157 + count)
    ids = None
    moment, load, spring, lower, upper = [[1], [1]], [8], [2, 6], 0, np.inf
    if mode == 'single':
        moment, load, spring = [[-2]], [-6], [3]
    elif mode == 'signed':
        moment, load, spring = [[2, -1], [-1, 1], [0, -2]], [-3, 4], [2, 5, 8]
        lower, upper = [-2, 0, 0], [3, 1, 2]
    elif mode == 'changing':
        upper = np.resize([[9, 4], [9, 7], [1, 8], [3, 4]], (count, 2))
    elif mode == 'unreachable':
        upper = [3, 4]
        load = np.resize([[12], [-3], [0]], (count, 1))
    elif mode == 'coupled':
        moment, spring = [[1, 0], [0, 1], [1, 1]], [2, 5, 8]
        load = np.resize([[3, 2], [5, 1], [1, 4]], (count, 2))
        upper = [2, 4, 4]
    elif mode == 'release':
        moment, load, upper = [[1, 0], [1, 1]], [1, 3], [2, .5]
    elif mode == 'dependent':
        moment, load, spring = [[1, -2], [-1, 2], [2, -4]], [-2, 1], [2, 5, 8]
        upper = [2, 3, 4]
    elif mode == 'fixed':
        moment, load, spring = [[1, 1], [-1, 1], [1, 0]], [0, 0], [2, 5, 0]
        lower, upper = [1, -2, 0], [1, 3, 2]
    elif mode in ('limits', 'partial', 'empty'):
        moment = np.tile(np.eye(2), (count, 2, 1))
        moment[::2, 2:] *= -1
        load = rng.uniform(-3, 5, (count, 2))
        spring = rng.uniform(1, 8, (count, 4))
        upper = rng.uniform(1, 3, (count, 4))
        if mode != 'limits':
            ids = [128, 7, 3, 7, 0] if mode == 'partial' else []
            ignored = ~np.isin(np.arange(count), ids)
            spring[ignored] = load[ignored] = np.nan
    nu, nv = np.shape(moment)[-2:]
    shapes = [(count, nu)] * 4 + [(count, nv)] * 2 + [(count,)]
    state = PreloadState(*(rng.normal(size=shape).astype(np.float32) for shape in shapes))
    state.rotor_position[-2::2, 0] = -0.
    if ids is not None:
        state.energy[ignored] = np.nan
    qpos = rng.uniform(-1, 1, (count, nv)).astype(np.float32)
    target = np.broadcast_to(np.asarray(load, np.float32), qpos.shape)
    moment = np.broadcast_to(np.asarray(moment, np.float32), (count, nu, nv))
    spring, lower, upper = (np.broadcast_to(np.asarray(value, np.float32), (count, nu))
                            for value in (spring, lower, upper))
    expected, mask = reference(state, qpos, target, moment, spring, force_min=lower, force_max=upper, env_ids=ids)
    selected = np.ones(count, np.int32) if ids is None else np.isin(np.arange(count), ids).astype(np.int32)
    fields = (*state, qpos, target, moment.swapaxes(1, 2), spring, lower, upper, selected)
    group = (count + 127) // 128
    indices = np.pad(np.arange(count), (0, 128 * group - count))
    args = tuple(np.ascontiguousarray(field[indices].reshape(128, group, nv if field.ndim == 3 else 1, -1))
                 for field in fields)
    return dict(nu=nu, nv=nv, G=group), args, expected, mask, moment, target, lower, upper, spring


def _compiled(kernel, args, folder):
    compiler = compiled.fresh()
    neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    return outputs


def _check(outputs, expected, mask, moment, target, lower, upper, spring):
    count = len(mask)
    np.testing.assert_array_equal(outputs[-1].reshape(-1)[:count], mask.astype(np.int32), strict=True)
    terms = (abs(moment.astype(float)) * abs(expected.actuator_force[..., None])).sum(axis=1)
    scales = {'qfrc_actuator': terms, 'unbalanced': terms + abs(target)}
    for name, output, ref in zip(expected._fields, outputs[:-1], expected, strict=True):
        actual = output.reshape(-1, *ref.shape[1:])[:count]
        assert actual.dtype == np.float32
        assert actual[~mask].tobytes() == ref[~mask].tobytes(), name
        if name == 'rotor_velocity':
            assert actual[mask].tobytes() == ref[mask].tobytes()
        if name == 'actuator_force':
            fixed = mask[:, None] & ((lower == upper) | (spring == 0))
            assert actual[fixed].tobytes() == ref[fixed].tobytes()
            assert (actual[mask] >= lower[mask]).all() and (actual[mask] <= upper[mask]).all()
        scale = scales.get(name, abs(ref.astype(float)))
        ratio = abs(actual[mask].astype(float) - ref[mask]) / (16 * np.finfo(np.float32).eps * (1 + scale[mask]))
        assert (ratio <= 1).all(), (name, ratio.max(), np.unravel_index(ratio.argmax(), ratio.shape))


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('mode,count', [('parallel', 1), ('unreachable', 7), ('coupled', 17), ('release', 1),
                                        ('dependent', 7), ('fixed', 3), ('limits', 129), ('partial', 129),
                                        ('empty', 7), ('single', 1), ('signed', 7), ('changing', 129)])
def test_preload(level, mode, count, tmp_path):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.actuation.drives.drive_preload_balance import kernel as drive_preload_balance

    dimensions, args, *expected = _case(mode, count)
    if level == 'nki':
        with _testing.simulator_only():
            kernel = drive_preload_balance.build(**dimensions)
            outputs = kernel.simulate_batch(*args)
    else:
        kernel = drive_preload_balance.build(**dimensions)
        outputs = _compiled(kernel, args, tmp_path)
    _check(outputs, *expected)
