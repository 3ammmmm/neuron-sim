"""Independent dense point-loop solves and exact rigid transport trajectories.

Check moving supports on the NKI simulator and the compiled trn2 program.
"""

import inspect
import json
from collections import Counter
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from neuron_sim.constraint.maximal.maxcoord_moving_loop import reference as loop
from neuron_sim.constraint.maximal.maxcoord_moving_loop import reference as numpy_ref
from neuron_sim.constraint.maximal.maxcoord_moving_loop.static import BINDING
from tests.support import compiled

PRECISION = pytest.mark.parametrize('dtype', [np.float32, np.float64])


def _check(actual, expected, accumulated=None):
    peak = 0.0
    for name, reference in expected.items():
        value = getattr(actual, name)
        assert value.shape == reference.shape
        if reference.dtype == bool:
            assert value.dtype == bool
            np.testing.assert_array_equal(value, reference)
            continue
        assert value.dtype == actual.xpos.dtype
        scale = 16 * np.finfo(np.float32).eps if value.dtype == np.float32 else 1e-12
        bound = (1 + np.abs(reference)) * scale
        if value.dtype == np.float32 and accumulated and name in accumulated:
            bound = accumulated[name] * scale
        ratio = np.abs(value.astype(float) - reference) / bound
        maximum = ratio.max(initial=0)
        assert maximum <= 1, (name, maximum, np.unravel_index(ratio.argmax(), ratio.shape))
        peak = max(peak, maximum)


def _rotation(quat):
    matrix = np.empty(9)
    mujoco.mju_quat2Mat(matrix, quat.astype(float))
    return matrix.reshape(3, 3)


def _scene(dtype, count=1):
    def batch(values):
        return np.repeat(np.array(values, dtype=dtype)[None], count, axis=0)

    return dict(
        xpos=batch([[0.25, 0, 0], [0, 0.25, 0]]), xquat=batch([[1, 0, 0, 0]] * 2),
        velocity=np.zeros((count, 2, 3), dtype=dtype), omega=np.zeros((count, 2, 3), dtype=dtype),
        inv_mass=np.array([1, 0.75], dtype=dtype),
        inv_inertia=np.array([[[1, .1, 0], [.1, .8, .2], [0, .2, 1.2]], np.diag([.9, 1.2, .7])], dtype=dtype),
        support_xpos=batch([[0, 0, 0]]), support_xquat=batch([[1, 0, 0, 0]]),
        support_velocity=batch([[0, 0, 0]]), support_omega=batch([[0, 0, 0]]),
        local_anchor=np.array([[[1, 0, 0], [.75, 0, 0]], [[-.25, 0, 1], [0, -.25, 1]],
                               [[0, .75, 0], [0, 1, 0]]], dtype=dtype),
        valid=np.ones((count, 3), bool), body_id=np.array([[2, 0], [0, 1], [1, 2]]), iterations=3,
    )


def _dense(data, env):
    def combined(name):
        return np.vstack((data[name][env], data['support_' + name][env])).astype(float)

    pos, quat = combined('xpos'), combined('xquat')
    twist = np.hstack((combined('velocity'), combined('omega')))
    active = np.flatnonzero(data['valid'][env])
    total = np.zeros((3, 3))
    support = np.zeros((1, 6))
    terms = np.zeros_like(total)
    support_terms = np.zeros_like(support)
    for step in range(data['iterations'] + 1):
        rotation = np.array([_rotation(item) for item in quat])
        mobility = np.zeros((18, 18))
        for body in range(2):
            start = body * 6
            mobility[start:start + 3, start:start + 3] = data['inv_mass'][body] * np.eye(3)
            angular = slice(start + 3, start + 6)
            mobility[angular, angular] = rotation[body] @ data['inv_inertia'][body] @ rotation[body].T
        matrix = np.zeros((3 * len(active), 18))
        gap = np.zeros_like(total)
        for index, link in enumerate(active):
            for side, body in enumerate(data['body_id'][link]):
                arm = rotation[body] @ data['local_anchor'][link, side]
                first, second, third = arm
                spin = np.array([[0, third, -second], [-third, 0, first], [second, -first, 0]])
                sign = -1 if side == 0 else 1
                gap[link] += sign * (pos[body] + arm)
                block = np.hstack((np.eye(3), spin))
                matrix[3 * index:3 * index + 3, 6 * body:6 * body + 6] = sign * block
        final = step == data['iterations']
        error = matrix @ twist.ravel() if final else gap[active].ravel()
        system = matrix @ mobility @ matrix.T
        load = np.linalg.solve(system, -error)
        wrench = matrix.T @ load
        delta = (mobility @ wrench).reshape(3, 6)
        if final:
            twist += delta
            break
        total[active] += load.reshape(-1, 3)
        support += wrench[12:]
        terms[active] += np.abs(load.reshape(-1, 3))
        support_terms += np.abs(matrix[:, 12:]).T @ np.abs(load)
        pos += delta[:, :3]
        for body in range(2):
            mujoco.mju_quatIntegrate(quat[body], rotation[body].T @ delta[body, 3:], 1.)
    impulse = np.zeros_like(total)
    impulse[active] = load.reshape(-1, 3)
    residual = np.zeros_like(total)
    residual[active] = (matrix @ twist.ravel()).reshape(-1, 3)
    rounds = max(1, data['iterations'])
    accumulated = dict(correction=rounds * (1 + terms), support_correction=rounds * (1 + support_terms))
    return dict(xpos=pos[:2], xquat=quat[:2], velocity=twist[:2, :3], omega=twist[:2, 3:],
                position_residual=gap, velocity_residual=residual, correction=total, impulse=impulse,
                support_correction=support, support_impulse=wrench[None, 12:], degenerate=False,
                position_conflict=False, velocity_conflict=False), accumulated, (system, -error, matrix, mobility)


def _check_solve(data, result, refs, systems):
    scale = 16 * np.finfo(np.float32).eps * max(1, data['iterations'])
    peaks = np.zeros(3)
    near = []
    for env, (reference, equations) in enumerate(zip(refs, systems, strict=True)):
        system, rhs, matrix, mobility = equations
        active = data['valid'][env]
        load = result.impulse[env, active].astype(float).ravel()
        if not load.size:
            np.testing.assert_array_equal(result.impulse[env], 0)
            np.testing.assert_array_equal(result.support_impulse[env], 0)
            continue
        weighted = matrix[:, :12] @ np.linalg.cholesky(mobility[:12, :12])
        singular = np.linalg.svd(weighted, compute_uv=False)
        cutoff = np.finfo(np.float32).eps * max(3 * active.size, weighted.shape[1]) * singular[0]
        condition = np.linalg.cond(system, np.inf)
        coeff = system.astype(np.float32).astype(float)
        target = rhs.astype(np.float32).astype(float)
        bound = scale * (np.abs(coeff) @ np.abs(load) + np.abs(target) + 1)
        residual = np.max(np.abs(coeff @ load - target) / bound)
        assert residual <= 1, (env, 'residual', residual)
        forward = 0.
        near_singular = singular[-1] < 64 * cutoff
        if near_singular:
            near.append(env)
        for name in ('impulse', 'support_impulse', 'velocity', 'omega'):
            value = getattr(result, name)[env].astype(float)
            expected = reference[name]
            if name in ('velocity', 'omega'):
                value = value - data[name][env]
                expected = expected - data[name][env]
            assert np.isfinite(value).all()
            if not near_singular:
                ratio = np.max(np.abs(value - expected) / (scale * condition * (np.abs(expected) + 1)))
                assert ratio <= 1, (env, name, ratio)
                forward = max(forward, ratio)
        peaks = np.maximum(peaks, [condition, residual, forward])
    assert len(near) <= .02 * len(refs)


def _check_dense(data, result, rows):
    refs, scales, systems = zip(*rows, strict=True)
    expected = {name: np.stack([ref[name] for ref in refs]) for name in refs[0]}
    assert result.xpos.dtype == data['xpos'].dtype
    if result.xpos.dtype == np.float32:
        for name in ('impulse', 'support_impulse'):
            value = getattr(result, name)
            assert value.dtype == np.float32 and value.shape == expected[name].shape
            del expected[name]
        _check_solve(data, result, refs, systems)
    _check(result, expected, {name: np.stack([scale[name] for scale in scales]) for name in scales[0]})


@PRECISION
@pytest.mark.parametrize(('count', 'budget'), [(1, 0), (7, 1), (129, 3)])
def test_dense_mixed(dtype, count, budget):
    data = _scene(dtype, count)
    rng = np.random.default_rng(5901)
    data['iterations'] = budget
    for name in ('xpos', 'velocity', 'omega', 'support_xpos', 'support_velocity', 'support_omega'):
        data[name] += rng.uniform(-.18, .18, data[name].shape)
    data['support_xquat'][::2] = [.5, .5, .5, .5]
    data['valid'][1::4, 0] = False
    data['valid'][2::4, 1:] = False
    data['valid'][3::4] = False
    original = {name: value.copy() for name, value in data.items() if isinstance(value, np.ndarray)}
    rows = [_dense(data, env) for env in range(count)]
    result = loop.run(**data)
    _check_dense(data, result, rows)
    for name, value in original.items():
        np.testing.assert_array_equal(data[name], value)
    for name in ('xpos', 'xquat', 'velocity', 'omega'):
        np.testing.assert_array_equal(getattr(result, name)[3::4], data[name][3::4])
    for name in ('position_residual', 'velocity_residual', 'correction', 'impulse'):
        np.testing.assert_array_equal(getattr(result, name)[~data['valid']], 0)


@PRECISION
@pytest.mark.parametrize('disconnected', [False, True])
def test_rigid_trajectory(dtype, disconnected):
    data = _scene(dtype)
    data['valid'][0, 0] = not disconnected
    initial = data['xpos'].copy()
    for frame, (quat, translation, spin) in enumerate([
        ([1, 0, 0, 0], [1, 2, -1], [0, 0, 0]),
        ([.5, .5, .5, .5], [1, 2, -1], [.5, .5, .5]),
        ([.5, -.5, -.5, -.5], [2, 4, -2], [.5, .5, .5]),
        ([.5, -.5, -.5, -.5], [2, 4, -2], [0, 0, 0]),
    ]):
        data['support_xquat'][:] = data['xquat'][:] = quat
        data['support_xpos'][:] = translation
        data['support_velocity'][:] = [1, 2, -1] if frame in (0, 2) else 0
        data['support_omega'][:] = data['omega'][:] = spin
        offsets = initial @ _rotation(data['xquat'][0, 0]).T
        data['xpos'][:] = offsets + translation
        data['velocity'][:] = data['support_velocity'] + np.cross(spin, offsets)
        result = loop.run(**data)
        for name in ('xpos', 'xquat', 'velocity', 'omega'):
            np.testing.assert_array_equal(getattr(result, name), data[name])
        for value in result[4:]:
            np.testing.assert_array_equal(value, 0)


@PRECISION
@pytest.mark.parametrize('field', ['support_xpos', 'support_xquat', 'support_velocity', 'support_omega'])
def test_stale_support_fails(dtype, field):
    data = _scene(dtype)
    data[field][:] = [.5, .5, .5, .5] if field == 'support_xquat' else [.25, -.25, .5]
    rows = [_dense(data, 0)]
    _check_dense(data, loop.run(**data), rows)
    with pytest.raises(AssertionError):
        _check_dense(data, loop.run(**_scene(dtype)), rows)


@PRECISION
def test_redundant_and_incompatible(dtype):
    data = _scene(dtype, 4)
    for name in ('support_xpos', 'support_xquat', 'support_velocity', 'support_omega'):
        data[name] = np.repeat(data[name], 2, axis=1)
    data['body_id'] = np.array([[2, 0], [3, 0], [2, 3]])
    data['local_anchor'][:] = 0
    data['valid'][:, 2] = False
    data['support_xpos'][1, 1, 0] = 2
    data['support_velocity'][2, 1, 0] = 2
    data['valid'][3] = [False, False, True]
    data['support_velocity'][3, 1, 0] = 1
    result = loop.run(**data)
    np.testing.assert_array_equal(result.degenerate, True)
    np.testing.assert_array_equal(result.position_conflict, [False, True, False, False])
    np.testing.assert_array_equal(result.velocity_conflict, [False, False, True, True])
    for name in ('xpos', 'xquat', 'velocity', 'omega'):
        np.testing.assert_array_equal(getattr(result, name)[3], data[name][3])
    np.testing.assert_array_equal(result.impulse[3], 0)
    np.testing.assert_array_equal(result.velocity_residual[3, 2], [1, 0, 0])
    expected = {name: data[name].copy() for name in ('xpos', 'xquat', 'velocity', 'omega')}
    expected['xpos'][:3, 0, 0] = [0, 1, 0]
    expected['velocity'][2, 0, 0] = 1
    for name in ('correction', 'impulse', 'position_residual', 'velocity_residual'):
        expected[name] = np.zeros((4, 3, 3))
    expected['correction'][:3, :2, 0] = np.array([-.125, .375, -.125])[:, None]
    expected['impulse'][2, :2, 0] = .5
    expected['position_residual'][1, :2, 0] = [1, -1]
    expected['velocity_residual'][2, :2, 0] = [1, -1]
    expected['velocity_residual'][3, 2, 0] = 1
    _check(result, expected)


def test_binding():
    assert loop.BINDING is BINDING
    assert BINDING.reads == tuple(inspect.signature(loop.run).parameters)[:-2]
    assert BINDING.writes == loop.LoopResult._fields


@cache
def _build(dynamic, supports, ends, iterations):
    from neuron_sim.constraint.maximal.maxcoord_moving_loop import kernel as maxcoord_moving_loop

    return maxcoord_moving_loop.build(ndynamic=dynamic, nsupport=supports, body_id=ends, iterations=iterations)


def _compiled(kernel, args, folder):
    from nki import _config

    from neuron_sim.runtime import conv as _conv

    compile_trn2 = compiled.namespace()['compile_trn2']
    folder.mkdir()
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
        neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    log = (folder / 'log-neuron-cc.txt').read_text()
    assert '--target trn2' in log and '--lnc 1' in log and 'bir_sim finished' in log
    dump, = (folder / 'sg00').glob('bir_debug.*after-coloring_allocator_sb*.json')
    function, = json.loads(dump.read_text())['functions']
    counts = Counter(ins['engine'] for block in function['blocks'] for ins in block['instructions'])
    occupied = set()
    for allocation in function['allocations']:
        if allocation.get('Skind') == 'register':
            continue
        for location in allocation['memorylocations']:
            if location['type'] == 'SB' and not location.get('runtime_reserved'):
                assert location['allocated'] and location['dims'][0] == 128
                occupied.update(range(location['addr'], location['addr'] + location['dims'][1]))
    assert counts['DMA'] == kernel.instructions['DMA']
    assert 0 < len(occupied) <= _conv.CAPACITY
    return outputs


def _run(scene, level, folder):
    from neuron_sim.constraint.maximal.maxcoord_moving_loop import kernel as maxcoord_moving_loop
    from neuron_sim.runtime import conv as _conv
    from tests.support.kernel_contract_checks import simulator_only

    count, dynamic = scene['xpos'].shape[:2]
    supports = scene['support_xpos'].shape[1]
    ends = tuple(map(tuple, scene['body_id'].tolist()))
    inputs = {name: scene[name] for name in BINDING.reads}
    for name, tail in [('inv_mass', (dynamic,)), ('inv_inertia', (dynamic, 3, 3)),
                       ('local_anchor', (len(ends), 2, 3)), ('valid', (len(ends),))]:
        inputs[name] = np.broadcast_to(inputs[name], (count, *tail))
    data = SimpleNamespace(nenv=count, **inputs)
    kernel = _build(dynamic, supports, ends, scene['iterations'])
    assert maxcoord_moving_loop.BINDING is BINDING
    assert (kernel.reads, kernel.writes) == (BINDING.reads, BINDING.writes)
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    chunks = {name: [] for name in kernel.writes}
    for batch, args in enumerate(kernel.batches(data)):
        original = [arg.copy() for arg in args]
        if level == 'nki':
            with simulator_only():
                outputs = kernel.simulate_batch(*args)
        else:
            outputs = _compiled(kernel, args, folder / str(batch))
        for arg, saved in zip(args, original, strict=True):
            np.testing.assert_array_equal(arg.view('u4'), saved.view('u4'))
        for name, output in zip(kernel.writes, outputs, strict=True):
            if name in kernel.writes[-3:]:
                assert output.shape == (128, 1, 1, 1) and output.dtype == np.int32
                assert np.isin(output, (0, 1)).all()
                chunk = output.reshape(128).astype(bool)
            else:
                tail = (inputs[name].shape[1:] if name in inputs else
                        (supports, 6) if name.startswith('support_') else (len(ends), 3))
                assert output.shape == (128, 1, *tail) and output.dtype == np.float32
                chunk = output[:, 0]
            chunks[name].append(chunk)
    return numpy_ref.LoopResult(*(np.concatenate(parts)[:count] for parts in chunks.values()))


def _compare(scene, actual, dense=False):
    expected = numpy_ref.run(**scene)._asdict()
    scales = {}
    if dense:
        rows = [_dense(scene, env) for env in range(len(scene['xpos']))]
        scales = {name: np.stack([row[1][name] for row in rows]) for name in rows[0][1]}
        refs = [{name: value[env].astype(float) for name, value in expected.items()}
                for env in range(len(rows))]
        _check_solve(scene, actual, refs, [row[2] for row in rows])
        for name in ('impulse', 'support_impulse'):
            del expected[name]
    _check(actual, expected, scales)
    inactive = ~scene['valid']
    for name in ('position_residual', 'velocity_residual', 'correction', 'impulse'):
        np.testing.assert_array_equal(getattr(actual, name)[inactive].view('u4'), 0)
    for name in ('xpos', 'xquat', 'velocity', 'omega'):
        mask = inactive.all(axis=1)
        np.testing.assert_array_equal(getattr(actual, name)[mask].view('u4'), scene[name][mask].view('u4'))


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('level', ['nki', 'trn2'])
@pytest.mark.parametrize('count,iterations', [(1, 0), (7, 1), (129, 3)])
def test_mixed(level, count, iterations, tmp_path):
    scene = _scene(np.float32, count)
    rng = np.random.default_rng(5901)
    scene['iterations'] = iterations
    for name in ('xpos', 'velocity', 'omega', 'support_xpos', 'support_velocity', 'support_omega'):
        scene[name] += rng.uniform(-.18, .18, scene[name].shape)
    scene['support_xquat'][::2] = .5
    scene['valid'][1::4, 0] = False
    scene['valid'][2::4, 1:] = False
    scene['valid'][3::4] = False
    actual = _run(scene, level, tmp_path)
    _compare(scene, actual, dense=True)
    if iterations:
        stale = numpy_ref.run(**dict(scene, iterations=0))
        with pytest.raises(AssertionError):
            _compare(scene, actual._replace(impulse=stale.impulse), dense=True)


FRAMES = ('shift', 'rotate', 'translate', 'spin', 'stop', 'release', 'detach', 'rigid', 'locked')


@pytest.fixture(scope='module', params=['nki', 'trn2'])
def frames(request, tmp_path_factory):
    scene = _scene(np.float32, len(FRAMES))
    scene['support_xpos'][0] = [.25, -.25, .5]
    scene['support_xquat'][1] = .5
    scene['support_velocity'][2] = [.25, -.25, .5]
    scene['support_omega'][3] = [.25, -.25, .5]
    scene['support_xquat'][4:7] = [.5, -.5, -.5, -.5]
    scene['velocity'][4:7] = [.1, -.2, .3]
    scene['omega'][4:7] = [-.2, .1, .3]
    scene['valid'][5, 0] = False
    scene['valid'][6] = False
    scene['omega'][6, 0, 0] = -0.
    scene['support_xquat'][7] = scene['xquat'][7] = .5
    scene['xpos'][7] = np.roll(scene['xpos'][7], 1, axis=-1)
    scene['support_omega'][7] = scene['omega'][7] = .5
    scene['velocity'][7] = np.cross(scene['omega'][7], scene['xpos'][7])
    for name in ('inv_mass', 'inv_inertia'):
        scene[name] = np.repeat(scene[name][None], len(FRAMES), axis=0)
        scene[name][-1] = 0
    scene['support_xpos'][-1] = [.5, 0, 0]
    scene['support_velocity'][-1] = [0, 1, 0]
    return scene, _run(scene, request.param, tmp_path_factory.mktemp('frames'))


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('frame', FRAMES)
def test_current_support(frames, frame):
    scene, result = frames
    index = FRAMES.index(frame)
    selected = slice(index, index + 1)
    data = {name: value[selected] if name in BINDING.reads and name != 'local_anchor' else value
            for name, value in scene.items()}
    actual = numpy_ref.LoopResult(*(value[selected] for value in result))
    for name in ('inv_mass', 'inv_inertia'):
        data[name] = data[name][0]
    _compare(data, actual, dense=frame != 'locked')
    if frame in ('shift', 'rotate', 'translate', 'spin'):
        with pytest.raises(AssertionError):
            _compare(_scene(np.float32), actual)
    if frame in ('locked', 'rigid'):
        for name in ('xpos', 'xquat', 'velocity', 'omega'):
            np.testing.assert_array_equal(getattr(actual, name).view('u4'), data[name].view('u4'))
        np.testing.assert_array_equal(actual.impulse, 0)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('level', ['nki', 'trn2'])
def test_reuse_after_motion(level, tmp_path):
    scene = _scene(np.float32)
    scene['support_xquat'][:] = [np.cos(.125), 0, 0, np.sin(.125)]
    scene['support_xpos'][:] = [.125, .0625, -.125]
    scene['support_velocity'][:] = [.25, -.5, .125]
    scene['support_omega'][:] = [0, 0, .5]
    for frame in range(3):
        if frame == 1:
            scene['support_velocity'].fill(0)
            scene['support_omega'].fill(0)
        if frame == 2:
            scene['valid'][:, [0, 2]] = False
            scene['support_xpos'][:] = [2, -1, .5]
        folder = tmp_path / str(frame)
        folder.mkdir()
        actual = _run(scene, level, folder)
        _compare(scene, actual, dense=True)
        if frame == 2:
            np.testing.assert_array_equal(actual.support_impulse.view('u4'), 0)
            np.testing.assert_array_equal(actual.support_correction.view('u4'), 0)
        else:
            assert np.any(actual.support_impulse)
        for name in BINDING.writes[:4]:
            scene[name] = getattr(actual, name)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('level', ['nki', 'trn2'])
def test_incompatible(level, tmp_path):
    scene = _scene(np.float32, 4)
    for name in ('support_xpos', 'support_xquat', 'support_velocity', 'support_omega'):
        scene[name] = np.repeat(scene[name], 2, axis=1)
    scene['body_id'] = np.array([[2, 0], [3, 0], [2, 3]])
    scene['local_anchor'][:] = 0
    scene['valid'][:, 2] = False
    scene['support_xpos'][1, 1, 0] = 2
    scene['support_velocity'][2, 1, 0] = 2
    scene['valid'][3] = [False, False, True]
    scene['support_velocity'][3, 1, 0] = 1
    actual = _run(scene, level, tmp_path)
    _compare(scene, actual)
    np.testing.assert_array_equal(actual.degenerate, True)
    np.testing.assert_array_equal(actual.position_conflict, [False, True, False, False])
    np.testing.assert_array_equal(actual.velocity_conflict, [False, False, True, True])
