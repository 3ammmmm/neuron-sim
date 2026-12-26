"""Independent graph traversal, spatial Jacobian replay and exact island cases.

Two execution levels for dynamic TGS islands, including a cross-batch isolation pair.
"""

from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from tests.support import compiled
from neuron_sim.solver.tgs.tgs_dynamic_islands.reference import tgs_dynamic_islands
from neuron_sim.solver.tgs.tgs_dynamic_islands.reference import tgs_dynamic_islands as reference

STATES = ('xpos', 'xquat', 'linear', 'angular')
ROWS = ('arm', 'gap', 'normal_velocity', 'impulse')


def _reference_scene(dtype, edges, steps=4, nenv=1, iterations=3):
    count = len(edges)
    body = np.broadcast_to(np.asarray(edges, np.int32).reshape(count, 2), (nenv, count, 2)).copy()

    def fill(size, value):
        return np.broadcast_to(np.asarray(value, dtype), (nenv, size, *np.shape(value))).copy()

    mass = fill(9, 1)
    mass[:, [0, 8]] = 0
    return dict(xpos=fill(9, np.zeros(3)), xquat=fill(9, [1, 0, 0, 0]), linear=fill(9, np.zeros(3)),
                angular=fill(9, np.zeros(3)), inv_mass=mass, inv_inertia=mass[..., None, None] * np.eye(3, dtype=dtype),
                body=body, normal=fill(count, [1, 0, 0]), anchor=fill(count, np.zeros((2, 3))), gap0=fill(count, 0),
                valid=np.ones((nenv, count, steps), bool), timestep=dtype(steps / 4), iterations=iterations)


def _components(mobile, pairs, enabled):
    graph = {body: set() for body in np.flatnonzero(mobile)}
    for first, second in pairs[enabled]:
        if first in graph and second in graph:
            graph[first].add(second)
            graph[second].add(first)
    unseen = set(graph)
    while unseen:
        stack = [unseen.pop()]
        members = set(stack)
        while stack:
            neighbors = graph[stack.pop()] & unseen
            unseen -= neighbors
            members.update(neighbors)
            stack.extend(neighbors)
        slots = [slot for slot in np.flatnonzero(enabled) if members.intersection(pairs[slot])]
        yield sorted(members), slots


def _matrix(quat):
    matrix = np.empty(9)
    mujoco.mju_quat2Mat(matrix, quat)
    return matrix.reshape(3, 3)


def _reference(data, env):
    def read(key):
        return data[key][env].astype(np.float64)

    pairs, valid = data['body'][env], data['valid'][env]
    nrow, steps = valid.shape
    duration = float(data['timestep']) / steps
    pos, quat, linear, angular = map(read, STATES)
    mass, inertia, anchor, normals, gap0 = map(read, ('inv_mass', 'inv_inertia', 'anchor', 'normal', 'gap0'))
    nbody = len(pos)
    inverse = np.zeros((6 * nbody, 6 * nbody))
    for body in range(nbody):
        start = 6 * body
        inverse[start:start + 3, start:start + 3] = mass[body] * np.eye(3)
        inverse[start + 3:start + 6, start + 3:start + 6] = inertia[body]
    mobile = inverse.reshape(nbody, -1).any(axis=1)
    velocity = np.column_stack((linear, angular)).ravel()
    origin = pos.copy()
    initial = list(map(_matrix, quat))
    result = {name: np.empty((nbody, steps, value.shape[1]))
              for name, value in zip(STATES, (pos, quat, linear, angular), strict=True)}
    result.update(body_island=np.full((nbody, steps), -1), row_island=np.full((nrow, steps), -1),
                  arm=np.zeros((nrow, steps, 2, 3)), gap=np.zeros_like(valid, float),
                  normal_velocity=np.zeros_like(valid, float), impulse=np.zeros_like(valid, float))
    for step in range(steps):
        for members, slots in _components(mobile, pairs, valid[:, step]):
            result['body_island'][members, step] = min(members)
            result['row_island'][slots, step] = min(members)
            equations = []
            for slot in slots:
                jac = np.zeros((nbody, 6))
                gap = gap0[slot]
                for side, body in enumerate(pairs[slot]):
                    local = anchor[slot, side]
                    arm = _matrix(quat[body]) @ local
                    result['arm'][slot, step, side] = arm
                    direction = (2 * side - 1) * normals[slot]
                    gap += direction @ ((pos[body] + arm) - (origin[body] + initial[body] @ local))
                    jac[body, :3] = direction
                    jac[body, 3:] = np.cross(arm, direction)
                result['gap'][slot, step] = gap
                result['normal_velocity'][slot, step] = jac.ravel() @ velocity
                equations.append((slot, jac.ravel(), inverse @ jac.ravel(), gap))
            for _ in range(data['iterations']):
                for slot, jac, unit, gap in equations:
                    response = jac @ unit
                    if response > 0:
                        error = gap + duration * (jac @ velocity)
                        change = max(-result['impulse'][slot, step], -error / (duration * response))
                        result['impulse'][slot, step] += change
                        velocity += unit * change
            linear, angular = np.hsplit(velocity.reshape(nbody, 6), 2)
            for body in members:
                pos[body] += duration * linear[body]
                local_spin = _matrix(quat[body]).T @ angular[body]
                mujoco.mju_quatIntegrate(quat[body], local_spin, duration)
        for name, value in zip(STATES, (pos, quat, linear, angular), strict=True):
            result[name][:, step] = value
    return result


def _reference_check(data):
    dtype = data['xpos'].dtype
    before = {key: value.copy() for key, value in data.items() if isinstance(value, np.ndarray)}
    trace = tgs_dynamic_islands(**data)
    for key, original in before.items():
        np.testing.assert_array_equal(data[key], original)
    references = [_reference(data, env) for env in range(len(data['body']))]
    for name, actual in trace._asdict().items():
        expected = np.stack([reference[name] for reference in references])
        assert actual.shape == expected.shape
        if name.endswith('_island'):
            assert actual.dtype.kind == 'i'
            np.testing.assert_array_equal(actual, expected)
            continue
        assert actual.dtype == dtype and np.isfinite(actual).all()
        exact = trace.row_island < 0 if name in ROWS else trace.body_island < 0
        np.testing.assert_array_equal(actual[exact], expected[exact])
        ratio = np.abs(actual - expected) / (16 * np.finfo(dtype).eps * (1 + np.abs(expected)))
        assert ratio.max(initial=0) <= 1, (name, ratio.max(), np.unravel_index(ratio.argmax(), ratio.shape))
    return trace


EDGES = [(0, 1), (3, 0), (5, 6), (1, 2), (4, 3), (2, 3), (4, 5), (8, 0)]


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_shared_support(dtype):
    data = _reference_scene(dtype, EDGES, steps=1)
    data['valid'][:, 5:7] = False
    data['linear'][0, [1, 3], 0] = [-2, 3]
    trace = _reference_check(data)
    np.testing.assert_array_equal(trace.body_island[0, :, 0], [-1, 1, 1, 3, 3, 5, 5, 7, -1])
    np.testing.assert_array_equal(trace.row_island[0, :, 0], [1, 3, 5, 1, 3, -1, -1, -1])
    np.testing.assert_array_equal(trace.impulse[0, :2, 0], [2, 3])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_merge_split_reconnect(dtype):
    data = _reference_scene(dtype, EDGES)
    data['valid'][0, 5] = [False, True, False, True]
    data['valid'][0, 6] = [False, True, True, False]
    data['linear'][0, 2, 0] = 1
    trace = _reference_check(data)
    np.testing.assert_array_equal(trace.body_island[0, 6], [5, 1, 3, 5])
    assert trace.impulse[0, 5, 1] > 0
    assert trace.impulse[0, 5, 2] == 0


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_withdraw_and_free_flight(dtype):
    data = _reference_scene(dtype, [(1, 2)], steps=3)
    data['valid'][0, 0] = [True, False, True]
    data['linear'][0, 1, 0] = 2
    trace = _reference_check(data)
    np.testing.assert_array_equal(trace.impulse[0, 0], [1, 0, 0])
    np.testing.assert_array_equal(trace.xpos[0, 2, :, 0], [.25, .5, .75])
    np.testing.assert_array_equal(trace.body_island[0, 2], [1, 2, 1])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_slot_order(dtype):
    for edges, expected in [([(1, 2), (2, 3)], [2, 1, 1]), ([(2, 3), (1, 2)], [2, 2, 0])]:
        data = _reference_scene(dtype, edges, steps=1, iterations=1)
        data['linear'][0, 1, 0] = 4
        trace = _reference_check(data)
        np.testing.assert_array_equal(trace.linear[0, 1:4, 0, 0], expected)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_release_previous_sweep(dtype):
    data = _reference_scene(dtype, [(0, 1), (2, 1)], steps=1, iterations=2)
    data['linear'][0, [1, 2], 0] = [-1, 4]
    trace = _reference_check(data)
    np.testing.assert_array_equal(trace.impulse[0, :, 0], [0, 2.5])
    np.testing.assert_array_equal(trace.linear[0, 1:3, 0, 0], [1.5, 1.5])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_late_invalid_endpoint(dtype):
    data = _reference_scene(dtype, [(3, 9)])
    data['valid'][0, 0, :-1] = False
    with pytest.raises(ValueError, match='in-range'):
        tgs_dynamic_islands(**data)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_island_independence(dtype):
    data = _reference_scene(dtype, EDGES[:5])
    data['linear'][0, [1, 4, 5], 0] = [1, 2, 3]
    data['angular'][0, 7, 1] = 1
    baseline = _reference_check(data)
    data['linear'][0, 1, 0] = -3
    data['valid'][0, 3, 1:] = False
    changed = _reference_check(data)
    assert not np.array_equal(baseline.linear[:, 1], changed.linear[:, 1])
    for name in STATES + ('body_island',):
        np.testing.assert_array_equal(getattr(changed, name)[:, 3:], getattr(baseline, name)[:, 3:])
    for name in ROWS + ('row_island',):
        np.testing.assert_array_equal(getattr(changed, name)[:, [1, 2, 4]], getattr(baseline, name)[:, [1, 2, 4]])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('edges', [[], [(0, 8)], [(1, 2), (3, 4)]], ids=['empty', 'fixed', 'padding'])
def test_no_dynamic_rows(dtype, edges):
    data = _reference_scene(dtype, edges)
    if len(edges) == 2:
        data['valid'].fill(False)
        data['body'].fill(-17)
        for key in ('normal', 'gap0', 'anchor'):
            data[key].fill(np.nan)
    data['linear'][0, 7, 2] = -2
    data['angular'][0, 7] = [.5, -.5, .25]
    trace = _reference_check(data)
    np.testing.assert_array_equal(trace.xpos[0, 7, :, 2], [-.5, -1, -1.5, -2])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_rotation_only(dtype):
    data = _reference_scene(dtype, [(0, 1), (0, 2)], steps=1)
    data['inv_mass'].fill(0)
    data['anchor'][0, 0, 1, 1] = 1
    data['gap0'].fill(-.25)
    trace = _reference_check(data)
    np.testing.assert_array_equal(trace.impulse[0, :, 0], [1, 0])
    np.testing.assert_array_equal(trace.angular[0, 1, 0], [0, 0, -1])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('nenv, iterations', [(1, 1), (1, 5), (7, 2), (129, 3)])
def test_eccentric_graph(dtype, nenv, iterations):
    data = _reference_scene(dtype, EDGES + [(6, 1), (2, 1)], nenv=nenv, iterations=iterations)
    rng = np.random.default_rng(721)
    for key in ('xpos', 'linear', 'angular', 'anchor', 'gap0'):
        data[key][:] = rng.uniform(-.125, .125, data[key].shape)
    for key in ('normal', 'xquat'):
        vectors = rng.normal(size=data[key].shape)
        data[key][:] = vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)
    data['inv_mass'][:, 1:8] = rng.uniform(.5, 1.5, (nenv, 7))
    data['inv_inertia'][:, 1:8] = [[1, .25, 0], [.25, .75, 0], [0, 0, .5]]
    if nenv > 1:
        data['valid'][:] = rng.random(data['valid'].shape) > .35
        data['valid'][0] = False
        data['valid'][-1] = True
        data['inv_mass'][1::2, 4] = 0
        data['inv_inertia'][1::2, 4] = 0
    fixed = data['inv_mass'] == 0
    data['linear'][fixed] = data['angular'][fixed] = 0
    _reference_check(data)


CASES = ('support', 'bridge', 'reverse', 'fixed', 'empty', 'rotor', 'cycle', 'mixed', 'cross_batch')


def _kernel_scene(nenv=129, nbody=5, slots=3, steps=3):
    rng = np.random.default_rng(172)

    def samples(*shape):
        return rng.uniform(-.25, .25, (nenv, *shape)).astype(np.float32)

    quat = samples(nbody, 4)
    quat[..., 0] = 1
    quat /= np.linalg.norm(quat, axis=-1, keepdims=True)
    normal = samples(slots, 3)
    normal[..., 0] = 1
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    mass = 1 + samples(nbody)
    data = dict(xpos=samples(nbody, 3), xquat=quat, linear=samples(nbody, 3), angular=samples(nbody, 3),
                inv_mass=mass, inv_inertia=mass[..., None, None] * np.eye(3, dtype=np.float32),
                body=np.zeros((nenv, slots, 2), np.int32), anchor=samples(slots, 2, 3), normal=normal,
                gap0=samples(slots) / 2, valid=np.ones((nenv, slots, steps), bool),
                timestep=np.float32(.25 * steps), iterations=2)
    if slots:
        data['body'][:, :, 1] = 1
    return data


def _cases():
    data = _kernel_scene()
    pairs, valid = data['body'], data['valid']
    pairs[:] = [[1, 0], [3, 2], [1, 2]]
    pairs[:16] = [[0, 1], [0, 2], [2, 3]]
    valid[16:32, 2] = [False, True, False]
    pairs[32:48] = [[4, 3], [2, 1], [3, 2]]
    valid[32:48, 2] = [True, False, True]
    pairs[48:64] = [[0, 1], [2, 1], [0, 3]]
    for key in ('inv_mass', 'inv_inertia', 'linear', 'angular'):
        data[key][:16, 0] = 0
        data[key][48:64, :2] = 0
    valid[64:80] = False
    pairs[64:80] = -1
    for key in ('anchor', 'normal', 'gap0'):
        data[key][64:80] = np.nan
    data['inv_mass'][80:96, 1] = 0
    data['inv_inertia'][80:96, 2] = 0
    data['inv_mass'][80, 0] = 0
    data['anchor'][80, 0] = 0
    data['gap0'][80, 0] = -1
    pairs[96:112] = [[2, 3], [3, 1], [1, 2]]
    rng = np.random.default_rng(72)
    for env in range(112, 128):
        pairs[env] = rng.permutation(5)[pairs[env]]
        valid[env] = rng.integers(2, size=(3, 3))
    for field in data.values():
        if isinstance(field, np.ndarray):
            field[128] = field[0]
    data['linear'][128, 1, 0] -= 2
    data['gap0'][128, 0] -= 1
    return data


def _run(level, data, tmp_path_factory):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.tgs.tgs_dynamic_islands import kernel as islands
    from tests.support import kernel_contract_checks as _testing

    nenv, slots, steps = data['valid'].shape
    kernel = islands.build(nbody=data['xpos'].shape[1], nslot=slots, steps=steps, iterations=data['iterations'])
    assert kernel.sbuf_peak <= _conv.CAPACITY
    ports = SimpleNamespace(nenv=nenv, **data)
    ports.timestep = np.full(nenv, data['timestep'], np.float32)
    batches = list(kernel.batches(ports))
    assert len(batches) == (nenv + 127) // 128
    if level == 'nki':
        with _testing.simulator_only():
            outputs = [kernel.simulate_batch(*args) for args in batches]
    else:
        compiler = compiled.fresh()
        outputs = []
        for args in batches:
            folder = tmp_path_factory.mktemp('islands')
            neff, result = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                                simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            outputs.append(result)
    expected = reference(**data)
    actual = islands.DynamicIslandTrace(*(np.concatenate(parts)[:nenv].reshape(field.shape)
                                         for parts, field in zip(zip(*outputs, strict=True), expected, strict=True)))
    return data, expected, actual


def _kernel_check(data, expected, actual, env):
    fixed = (data['inv_mass'][env] == 0) & ~(data['inv_inertia'][env] != 0).any(axis=(-2, -1))
    inactive = expected.row_island[env] < 0
    np.testing.assert_array_equal(actual.row_island[env] >= 0, ~inactive)
    for name in expected._fields:
        got, want = getattr(actual, name)[env], getattr(expected, name)[env]
        assert got.dtype == want.dtype
        if name.endswith('island'):
            np.testing.assert_array_equal(got, want)
            continue
        if name in ('linear', 'angular', 'xpos', 'xquat'):
            np.testing.assert_array_equal(got[fixed].view(np.uint32), want[fixed].view(np.uint32))
        else:
            np.testing.assert_array_equal(got[inactive], 0)
        error = np.abs(got.astype(np.float64) - want) / (1 + np.abs(want.astype(np.float64)))
        ratio = error / (16 * np.finfo(np.float32).eps)
        assert ratio.max() <= 1, name


@pytest.fixture(scope='module', params=(pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)))
def traces(request, tmp_path_factory):
    return _run(request.param, _cases(), tmp_path_factory)


@pytest.mark.parametrize('case', CASES)
def test_substep_trace(traces, case):
    data, expected, actual = traces
    start = CASES.index(case) * 16
    _kernel_check(data, expected, actual, slice(start, start + 16))
    if case == 'support':
        np.testing.assert_array_equal(actual.body_island[0, :, 0], [-1, 1, 2, 2, 4])
        assert np.any(actual.xpos[0, 4, -1] != data['xpos'][0, 4])
    elif case == 'bridge':
        np.testing.assert_array_equal(actual.body_island[start, 3], [2, 0, 2])
        np.testing.assert_array_equal(actual.row_island[start, 2], [-1, 0, -1])
    elif case == 'rotor':
        np.testing.assert_array_equal(actual.row_island[start, 0], 0)
        np.testing.assert_array_equal(actual.impulse[start, 0].view(np.uint32), 0)
    elif case == 'cross_batch':
        assert actual.impulse[0, 0, 0] != actual.impulse[128, 0, 0]
        for field in (actual.linear, actual.angular, actual.xpos, actual.xquat):
            np.testing.assert_array_equal(field[0, 2:].view(np.uint32), field[128, 2:].view(np.uint32))
        for field in (actual.impulse, actual.gap, actual.arm, actual.normal_velocity):
            np.testing.assert_array_equal(field[0, 1:].view(np.uint32), field[128, 1:].view(np.uint32))


@pytest.mark.parametrize('level', (pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)))
@pytest.mark.parametrize('nenv', (1, 7))
def test_head_on(level, nenv, tmp_path_factory):
    data = _kernel_scene(nenv, 2, 1, 1)
    for name in ('angular', 'anchor', 'gap0'):
        data[name].fill(0)
    data['inv_mass'].fill(1)
    data['normal'][:] = [1, 0, 0]
    data['linear'][:] = [[2, 0, 0], [0, 0, 0]]
    data, expected, actual = _run(level, data, tmp_path_factory)
    _kernel_check(data, expected, actual, slice(None))
    np.testing.assert_array_equal(expected.impulse, 1)
    np.testing.assert_array_equal(expected.linear[..., 0], 1)


@pytest.mark.simulator
def test_nki_no_rows():
    from neuron_sim.solver.tgs.tgs_dynamic_islands import kernel as islands
    from tests.support import kernel_contract_checks as _testing

    data = _kernel_scene(7, 2, 0, 1)
    with _testing.simulator_only():
        actual = islands.tgs_dynamic_islands(**data)
    expected = reference(**data)
    for got, want in zip(actual, expected, strict=True):
        assert got.shape == want.shape
        assert np.all(np.abs(got - want) <= 16 * np.finfo(np.float32).eps * (1 + np.abs(want)))
