"""Closed-form limits and an independent world rotation matrix reference.

Identical float32 pairs through NKI and the lowered trn2 program.
"""

import math
import subprocess
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.constraint.maximal.maximal_swing_twist_limits.reference import solve
from neuron_sim.constraint.maximal.maximal_swing_twist_limits.reference import solve as reference
from tests.support.chip_probe import resources
from tests.constraint.core.test_efc_jac import compile_program


def _reference_inputs(dtype, count=1):
    frames = np.zeros((count, 2, 4), dtype=dtype)
    frames[..., 0] = 1
    inertia = np.broadcast_to([np.eye(3), 2 * np.eye(3)], (count, 2, 3, 3)).astype(dtype)
    return dict(xquat=frames, local_frame=frames.copy(), omega=np.zeros((count, 2, 3), dtype=dtype),
                inv_inertia=inertia, cone=0.5, limits=(-0.5, 0.5), beta=0.25, dt=0.125)


def _reference_check(actual, expected, scale=None, rounds=1):
    expected = np.asarray(expected, dtype=float)
    if scale is None:
        scale = np.abs(expected)
    bound = 16 * np.finfo(actual.dtype).eps * rounds * (1 + scale)
    ratio = np.abs(actual.astype(float) - expected) / bound
    assert ratio.max() <= 1


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('axis,angle,row,direction', [(0, 1, 0, -1), (1, -1, 0, 1), (2, -1, 1, 1), (2, 1, 2, -1)])
@pytest.mark.parametrize('fixed', [None, 0, 1])
def test_single_axis(dtype, axis, angle, row, direction, fixed):
    data = _reference_inputs(dtype)
    data['xquat'][0, 1, [0, axis + 1]] = [math.cos(angle / 2), math.sin(angle / 2)]
    inverse = np.array([1., 2.])
    if fixed is not None:
        data['inv_inertia'][0, fixed] = 0
        inverse[fixed] = 0
    data['omega'][0, :, axis] = [0.125, -0.25]
    result = solve(**data)
    _reference_check(result.swing, [0 if axis == 2 else 1])
    _reference_check(result.twist, [angle if axis == 2 else 0])
    np.testing.assert_array_equal(result.active, [np.arange(3) == row])
    push = (1 + direction * 0.375) / inverse.sum()
    _reference_check(result.impulse, [np.eye(3)[row] * push])
    expected = data['omega'].astype(float)
    expected[0, :, axis] += direction * push * inverse * [-1, 1]
    _reference_check(result.omega, expected)
    if fixed is not None:
        np.testing.assert_array_equal(result.omega[:, fixed], data['omega'][:, fixed])


def _matrix(quat):
    scalar, first, second, third = quat.astype(np.longdouble)
    skew = np.array([[0, -third, second], [third, 0, -first], [-second, first, 0]])
    return np.eye(3) + 2 * (scalar * skew + skew @ skew) / (scalar**2 + first**2 + second**2 + third**2)


def _reference(xquat, local_frame, omega, inv_inertia, cone, limits, beta, dt, iterations):
    base, tip = [_matrix(body) @ _matrix(local) for body, local in zip(xquat, local_frame, strict=True)]
    start, end = base[:, 2], tip[:, 2]
    normal = np.cross(start, end)
    swing = np.arctan2(np.linalg.norm(normal), start @ end)
    normal /= np.linalg.norm(normal)
    tip_x = tip[:, 0]
    transported = (tip_x * np.cos(swing) - np.cross(normal, tip_x) * np.sin(swing)
                   + normal * (normal @ tip_x) * (1 - np.cos(swing)))
    twist = np.arctan2(transported @ base[:, 1], transported @ base[:, 0])
    gradient = (start + end) / (2 * np.cos(swing / 2)**2)
    axes = np.array([-normal, gradient, -gradient])
    jac = np.hstack((-axes, axes))
    inverse = np.zeros((6, 6))
    inverse[:3, :3], inverse[3:, 3:] = inv_inertia
    response = jac @ inverse @ jac.T
    depth = np.array([swing - cone, limits[0] - twist, twist - limits[1]])
    active = depth >= 0
    rhs = depth * beta / dt - jac @ omega.ravel()
    impulse = np.zeros(3)
    for _ in range(iterations):
        for row in np.flatnonzero(active):
            impulse[row] = 0
            impulse[row] = max(0, (rhs[row] - response[row] @ impulse) / response[row, row])
    terms = (inverse @ jac.T) * impulse
    updated = omega + terms.sum(axis=1).reshape(2, 3)
    scale = np.abs(omega) + np.abs(terms).sum(axis=1).reshape(2, 3)
    return swing, twist, active, impulse, updated, scale


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('count,iterations', [(1, 1), (7, 2), (129, 1), (129, 5)])
def test_uniform_frames(dtype, count, iterations):
    rng = np.random.default_rng(26)
    data = _reference_inputs(dtype, count)
    for name in ('xquat', 'local_frame'):
        quat = rng.normal(size=(count, 2, 4))
        data[name][:] = quat / np.linalg.norm(quat, axis=-1, keepdims=True)
    factor = rng.normal(scale=0.35, size=(count, 2, 3, 3))
    data['inv_inertia'][:] = np.eye(3) + factor @ factor.swapaxes(-1, -2)
    data['omega'][:] = rng.normal(scale=0.4, size=(count, 2, 3))
    data.update(cone=1., limits=(-0.75, 0.5), iterations=iterations, dt=0.5)
    snapshot = {key: value.copy() for key, value in data.items() if isinstance(value, np.ndarray)}
    expected = [_reference(**{key: value[index].astype(float) if key in snapshot else value
                              for key, value in data.items()}) for index in range(count)]
    swing, twist, active, impulse, omega, scale = map(np.array, zip(*expected, strict=True))
    result = solve(**data)
    for key, value in snapshot.items():
        np.testing.assert_array_equal(data[key], value)
    for field in (result.swing, result.twist, result.impulse, result.omega):
        assert field.dtype == dtype
    for field in (result.degenerate, result.active, result.no_response):
        assert field.dtype == bool
    np.testing.assert_array_equal(result.active, active)
    assert not result.no_response.any() and not result.degenerate.any()
    if count == 129:
        assert (active[:, 0] & active[:, 1]).any() and (active[:, 0] & active[:, 2]).any()
    _reference_check(result.swing, swing)
    _reference_check(result.twist, twist)
    _reference_check(result.impulse, impulse)
    _reference_check(result.omega, omega, scale, iterations)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('name,end', [('xquat', 0), ('xquat', 1), ('local_frame', 0), ('local_frame', 1)])
def test_sign_equivalence(dtype, name, end):
    data = _reference_inputs(dtype, 3)
    data['xquat'][:, 1] = [[0, 0, 0, 1], [0, 1, 0, 0], [0.5, -0.5, 0.5, 0.5]]
    result = solve(**data)
    _reference_check(result.twist, [math.pi, 0, math.pi / 2])
    _reference_check(result.swing, [0, math.pi, math.pi / 2])
    np.testing.assert_array_equal(result.degenerate, [False, True, False])
    np.testing.assert_array_equal(result.no_response[1], [True] * 3)
    np.testing.assert_array_equal(result.active[1], [True, False, False])
    np.testing.assert_array_equal(result.omega[1], data['omega'][1])
    data[name][:, end] *= -1
    for actual, original in zip(solve(**data), result, strict=True):
        np.testing.assert_array_equal(actual, original)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('speed,remaining', [(3, 0), (0.75, 0.25), (-1.5, 1)])
def test_release_at_lower_bound(dtype, speed, remaining):
    data = _reference_inputs(dtype)
    data['omega'][0, 1, 2] = speed
    data.update(limits=(0, 1), impulse=[1, 0.5, 2])
    result = solve(**data)
    np.testing.assert_array_equal(result.active, [[False, True, False]])
    _reference_check(result.impulse, [[0, remaining, 0]])
    _reference_check(result.omega[0, :, 2], [0.5 - remaining, speed + 2 * (remaining - 0.5)])
    data.update(limits=(-1, 1), omega=result.omega, impulse=result.impulse)
    released = solve(**data)
    assert not released.active.any() and not released.impulse.any()
    np.testing.assert_array_equal(released.omega, result.omega)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_mixed_no_response(dtype):
    data = _reference_inputs(dtype, 5)
    data['xquat'][:, 1] = [0, 0, 0, 1]
    data['inv_inertia'][1] = 0
    data['inv_inertia'][2, :, 2, 2] = 0
    data['xquat'][3, 1] = [0, 1, 0, 0]
    data['omega'][:] = np.arange(6).reshape(2, 3)
    data.update(valid=[False, True, True, True, True], dt=[0, 1, 1, 1, 1], impulse=1)
    with np.errstate(all='raise'):
        result = solve(**data)
    assert not result.active[0].any() and result.active[1:3, 2].all()
    assert result.no_response[:4].all() and not result.impulse[:4].any()
    np.testing.assert_array_equal(result.omega[:4], data['omega'][:4])
    assert result.impulse[4, 2] > 0


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('speed,row', [(3, 2), (-3, 1)])
def test_locked_twist(dtype, speed, row):
    data = _reference_inputs(dtype)
    data['omega'][0, 1, 2] = speed
    data['limits'] = (0, 0)
    result = solve(**data, iterations=1)
    np.testing.assert_array_equal(result.active, [[False, True, True]])
    _reference_check(result.impulse, [np.eye(3)[row]])
    _reference_check(result.omega[0, :, 2], [speed / 3] * 2)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('iterations,cone_push,upper_push', [(0, 0, 0), (1, 1, 3 / 4), (2, 11 / 8, 27 / 32)])
def test_coupled_sweeps(dtype, iterations, cone_push, upper_push):
    """Inward axes +X and -Y-Z give a coupled response [[1, -1/2], [-1/2, 2]]."""
    data = _reference_inputs(dtype)
    data['local_frame'][0, 1] = [0.5, -0.5, 0.5, 0.5]
    data['inv_inertia'][0, 0] = 0
    data['inv_inertia'][0, 1] = [[1, 0.5, 0], [0.5, 1, 0], [0, 0, 1]]
    result = solve(**data, iterations=iterations)
    np.testing.assert_array_equal(result.active, [[True, False, True]])
    target = math.pi - 1
    _reference_check(result.impulse, target * np.array([[cone_push, 0, upper_push]]))
    _reference_check(result.omega[0, 1], target * np.array([cone_push - upper_push / 2, cone_push / 2 - upper_push, -upper_push]))
    np.testing.assert_array_equal(result.omega[0, 0], data['omega'][0, 0])


CASES = [
    ('cone', 1, 1, 1), ('lower', 7, 1, 1), ('upper', 7, 1, 1),
    ('coupled', 129, 4, 1), ('release', 7, 3, 1), ('signed', 17, 2, 1),
    ('singular', 129, 2, 2), ('disabled', 13, 1, 1), ('locked', 129, 2, 1),
    ('warm', 19, 0, 1), ('random', 129, 4, 2), ('random', 97, 1, 1),
]
BOUND = 16 * np.finfo(np.float32).eps


def _kernel_inputs(case, count):
    rng = np.random.default_rng(126 + count)
    identity = np.zeros((count, 2, 4), np.float32)
    identity[..., 0] = 1
    data = dict(xquat=identity.copy(), local_frame=identity.copy(),
                omega=rng.uniform(-.4, .4, (count, 2, 3)).astype('f'),
                inv_inertia=np.broadcast_to([np.eye(3), 2 * np.eye(3)], (count, 2, 3, 3)).astype('f'),
                cone=rng.uniform(.3, .6, count).astype('f'), limits=np.tile([-.5, .5], (count, 1)).astype('f'),
                beta=rng.uniform(.2, .4, count).astype('f'), dt=rng.uniform(.2, .5, count).astype('f'),
                valid=np.ones(count, bool), impulse=np.zeros((count, 3), 'f'))
    tip = data['xquat'][:, 1]
    inertia = data['inv_inertia']
    if case in ('cone', 'lower', 'upper'):
        axis = 1 if case == 'cone' else 3
        angle = -.5 if case == 'lower' else .5
        tip[:, [0, axis]] = [np.cos(angle), np.sin(angle)]
        if case != 'cone':
            inertia[:, int(case == 'lower')] = 0
            data['omega'][:, :, 0] = -0.
    elif case in ('coupled', 'release', 'signed', 'warm'):
        tip[:] = [.5, .5, -.5, .5]
        tip[1::2, 2:] *= -1
        inertia[:, 1, 0, 1] = inertia[:, 1, 1, 0] = .5
        data['impulse'][:] = rng.uniform(-.2, .6, (count, 3))
        if case == 'signed':
            tip[0] = [0, 0, 0, 1]
            tip[1] = [0, 1, 0, 0]
    elif case == 'singular':
        tip[:] = [0, 1, 0, 0]
        tip[1, 0] = 4 * np.finfo('f').eps
        tip[2, 0] = 8 * np.finfo('f').eps
        tip[3::4] = [0, 0, 0, -1]
        data['impulse'][:] = 1
    elif case == 'disabled':
        tip[:] = [0, 0, 0, 1]
        data['valid'][::3] = False
        data['dt'][::3] = 0
        inertia[1::3] = 0
        inertia[2::3, :, 2, 2] = 0
        data['omega'][0, 0] = -0.
        data['impulse'][:] = .75
    elif case == 'locked':
        data['limits'][0] = 0
        data['limits'][1] = [0, 1]
        data['impulse'][1] = [1, .5, 2]
        data['omega'][1, 1, 2] = 4
        tip[2:] = [.5, .5, .5, .5]
    else:
        assert case == 'random'
        for name in ('xquat', 'local_frame'):
            quat = rng.normal(size=identity.shape)
            data[name][:] = quat / np.linalg.norm(quat, axis=-1, keepdims=True)
        factor = rng.normal(scale=.35, size=inertia.shape)
        inertia[:] = np.eye(3) + factor @ factor.swapaxes(-1, -2)
        data['limits'][:] *= rng.uniform(.3, 2, (count, 2))
    return data


def _kernel_check(data, actual, expected):
    angles = np.stack((expected.swing, expected.twist, expected.twist), axis=1)
    bounds = np.column_stack((data['cone'], data['limits']))
    near = np.abs(angles - bounds) < BOUND * (1 + np.abs(bounds))
    assert near.sum() <= .01 * near.size
    for name, value, target in zip(expected._fields, actual, expected, strict=True):
        assert value.shape == target.shape and value.dtype == target.dtype
        if target.dtype == bool:
            np.testing.assert_array_equal(value, target, err_msg=name)
            continue
        assert np.isfinite(value).all()
        error = np.abs(value.astype(float) - target)
        ratio = error / (BOUND * (1 + np.abs(target.astype(float))))
        assert ratio.max() <= 1, name
    fixed = ~data['inv_inertia'].any(axis=(2, 3)) | expected.no_response.all(axis=1)[:, None]
    np.testing.assert_array_equal(actual.omega[fixed].view('u4'), data['omega'][fixed].view('u4'))
    off = ~expected.active | expected.no_response
    np.testing.assert_array_equal(actual.impulse[off].view('u4'), 0)
    assert (actual.impulse >= 0).all()


def _compiled(kernel, args, folder, iterations):
    from nki import _config
    from neuron_sim.runtime import conv as _conv

    work = folder / 'sg00'
    if not work.exists():
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
            outputs, seconds, counts = compile_program(kernel, args, folder)
        log = (folder / 'log-neuron-cc.txt').read_text()
        assert '--target trn2' in log and '--lnc 1' in log and 'bir_sim finished' in log
        report = resources(folder)
        assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
        expected_dma = kernel.instructions['DMA'] - int(iterations == 0)
        assert report['instructions']['DMA'] == expected_dma
        assert counts['TENSOR_TENSOR'] > 0
        return outputs

    scheduled, = work.glob('bir_debug.*after-hbm_usage*.json')
    package = Path(find_spec('neuronxcc').origin).parent
    driver = package / 'starfish/bin/walrus_driver'
    tables = package / 'pwp/pwp_bin_trainium/act_info.json'
    for name, value in zip(kernel.reads, args, strict=True):
        np.save(work / f'{name}.npy', value)
    paths = [work / f'value_output_{index}-birsim.npy' for index in range(len(kernel.writes))]
    for path in paths:
        path.unlink()
    subprocess.run([driver, '-i', scheduled, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                    '--enable-check-outputs=false', f'--program-dir={folder}', f'--act-root-json={tables}'],
                   cwd=work, check=True)
    return tuple(np.load(path) for path in paths)


def _launch(kernel, data, folder, iterations):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.constraint.maximal.maximal_swing_twist_limits import kernel as limits

    count = len(data['xquat'])
    batches = []
    for args in kernel.batches(SimpleNamespace(nenv=count, **data)):
        if folder is None:
            with _testing.simulator_only():
                outputs = kernel.simulate_batch(*args)
        else:
            outputs = _compiled(kernel, args, folder, iterations)
        for output, width in zip(outputs, (1, 1, 1, 3, 3, 3, 6), strict=True):
            assert output.shape == (128, kernel.G, 1, width)
        for mask in outputs[2:5]:
            assert mask.dtype == np.int32 and np.isin(mask, [0, 1]).all()
        batches.append(outputs)
    fields = []
    for chunks, tail in zip(zip(*batches, strict=True), ((), (), (), (3,), (3,), (3,), (2, 3)), strict=True):
        field = np.concatenate(chunks).reshape(-1, *tail)[:count]
        fields.append(field.astype(bool) if field.dtype == np.int32 else field)
    return limits.SwingTwistResult(*fields)


@pytest.mark.simulator
@pytest.mark.parametrize('level', ['level1', pytest.param('level2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case,count,iterations,group', CASES)
def test_limits(level, case, count, iterations, group, tmp_path):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.constraint.maximal.maximal_swing_twist_limits import kernel as limits

    kernel = limits.build(G=group, iterations=iterations)
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY and kernel.instructions['DMA'] == 17
    data = _kernel_inputs(case, count)
    expected = reference(**data, iterations=iterations)
    folder = tmp_path if level == 'level2' else None
    actual = _launch(kernel, data, folder, iterations)
    _kernel_check(data, actual, expected)
    if case in ('coupled', 'release'):
        assert actual.active[:, 0].all() and actual.active[:, 1:].any(axis=0).all()
        assert (actual.impulse > 0).sum(axis=1).max() == 2
    if case == 'release':
        data.update(omega=actual.omega, impulse=actual.impulse)
        data['xquat'][:, 1] = [1, 0, 0, 0]
        data['inv_inertia'] *= .5
        data['limits'] *= 2
        data['cone'] += .25
        data['xquat'][-1, 1] = [.5, -.5, .5, -.5]
        data['limits'][-1] = [-.1, .2]
        data['inv_inertia'][-1, 0] = 0
        released = _launch(kernel, data, folder, iterations)
        _kernel_check(data, released, reference(**data, iterations=iterations))
        assert not released.active[:-1].any() and not released.impulse[:-1].any()
        assert released.active[-1].tolist() == [True, True, False]
        np.testing.assert_array_equal(released.omega[:-1].view('u4'), actual.omega[:-1].view('u4'))
    if case == 'signed':
        for index, name in enumerate(('xquat', 'local_frame')):
            for side in range(2):
                data[name][2 * index + side::4, side] *= -1
        flipped = _launch(kernel, data, folder, iterations)
        _kernel_check(data, flipped, reference(**data, iterations=iterations))
        for original, changed in zip(actual, flipped, strict=True):
            np.testing.assert_array_equal(original, changed)


@pytest.mark.simulator
def test_level1_reversed_angular_impulse(monkeypatch):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.constraint.maximal.maximal_swing_twist_limits import kernel as limits

    data = _kernel_inputs('cone', 1)
    expected = reference(**data, iterations=1)
    commit = limits._commit

    def reversed_commit(cx, updated, spins, delta):
        cx.issue('neg', delta, delta)
        commit(cx, updated, spins, delta)

    with _testing.simulator_only():
        _kernel_check(data, limits.solve(**data, iterations=1), expected)
    monkeypatch.setattr(limits, '_commit', reversed_commit)
    with _testing.simulator_only():
        wrong = limits.solve(**data, iterations=1)
    with pytest.raises(AssertionError, match='omega'):
        _kernel_check(data, wrong, expected)
