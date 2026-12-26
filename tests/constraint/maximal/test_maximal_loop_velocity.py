"""Execute the same frozen-pose graphs in NKI and trn2 compiler simulation.

The reference is compared with independent dense row-space solves.
"""

from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from neuron_sim.constraint.maximal.maximal_loop_velocity.reference import run
from tests.support.chip_probe import resources

RING = [(0, 1), (1, 2), (2, 0)]
CASES = [
    ('center', 1, 1, [(0, 1)]),
    ('ordered', 7, 1, RING[:2]),
    ('zero', 7, 0, RING),
    ('ring', 129, 3, RING),
    ('repeat', 7, 2, [*RING[:2], (0, 1)]),
    ('mixed', 7, 2, RING),
    ('prescribed', 1, 1, [(1, 0)]),
    ('islands', 7, 2, [(0, 1), (2, 3)]),
    ('masked', 7, 1, RING),
    ('empty', 7, 2, []),
]


def _scene(case, nenv, pairs):
    rng = np.random.default_rng(153)
    nbody = 4
    links = np.array(pairs, dtype=np.int32).reshape(-1, 2)

    def sample(*shape):
        return rng.normal(size=(nenv, *shape)).astype(np.float32)

    quat = sample(nbody, 4)
    quat /= np.linalg.norm(quat, axis=-1, keepdims=True)
    basis = sample(nbody, 3, 3)
    inertia = np.eye(3, dtype=np.float32) + .2 * basis @ basis.swapaxes(-1, -2)
    mass = rng.uniform(.4, 2, (nenv, nbody)).astype(np.float32)
    anchors = .4 * sample(len(links), 2, 3)
    velocity, omega = sample(nbody, 3), sample(nbody, 3)
    valid = np.ones((nenv, len(links)), bool)
    if case in ('center', 'ordered'):
        anchors.fill(0)
        mass.fill(1)
        velocity[:, :3] = [[2, -4, 6], [0, 0, 0], [0, 0, 0]]
    if case == 'repeat':
        anchors[:, -1] = anchors[:, 0]
    if case == 'mixed':
        fixed = (np.arange(nenv)[:, None] + np.arange(nbody)) % 3 == 0
        mass[fixed] = 0
        inertia[fixed] = 0
        velocity[fixed, 0] = -0.
    if case == 'prescribed':
        mass.fill(0)
        inertia.fill(0)
    if case == 'islands':
        valid[:, 1] = False
        omega[:, 2:, 1] = -0.
    if case == 'masked':
        valid[:] = np.arange(nenv)[:, None] & (1 << np.arange(len(links))) != 0
        anchors[~valid] = np.nan
    return dict(xpos=sample(nbody, 3), xquat=quat, velocity=velocity, omega=omega, inv_mass=mass,
                inv_inertia=inertia, body_id=links, local_anchor=anchors, valid=valid)


def _check(scene, iterations, actual, case):
    expected = run(**scene, iterations=iterations)
    untouched = np.ones_like(scene['inv_mass'], bool)
    for link, pair in enumerate(scene['body_id']):
        untouched[:, pair] &= ~scene['valid'][:, link, None]
    untouched |= (scene['inv_mass'] == 0) & ~(scene['inv_inertia'] != 0).any(axis=(-1, -2))
    if not iterations:
        untouched[:] = True
    for name, reference in expected._asdict().items():
        result = actual[name]
        assert result.dtype == np.float32 and result.shape == reference.shape
        assert np.isfinite(result).all()
        bound = 16 * np.finfo(np.float32).eps * (1 + abs(reference.astype(float)))
        ratios = abs(result.astype(float) - reference) / bound
        worst = ratios.max(initial=0)
        assert worst <= 1
        if name in ('velocity', 'omega'):
            np.testing.assert_array_equal(result[untouched].view('u4'), scene[name][untouched].view('u4'))
        else:
            np.testing.assert_array_equal(result[~scene['valid']].view('u4'), 0)
    if case in ('center', 'ordered'):
        np.testing.assert_array_equal(actual['impulse'][:, 0], scene['velocity'][:, 0] / 2)
        if case == 'ordered':
            np.testing.assert_array_equal(actual['impulse'][:, 1], scene['velocity'][:, 0] / 4)
            np.testing.assert_array_equal(actual['residual'][:, 0], -scene['velocity'][:, 0] / 4)
    if case in ('zero', 'prescribed'):
        np.testing.assert_array_equal(actual['impulse'].view('u4'), 0)
        assert np.any(actual['residual'])


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case,nenv,iterations,pairs', CASES, ids=[case[0] for case in CASES])
def test_projection(level, case, nenv, iterations, pairs, monkeypatch, tmp_path):
    from nki import _config

    from neuron_sim.constraint.maximal.maximal_loop_velocity.kernel import build
    from neuron_sim.runtime.conv import CAPACITY
    from tests.support.kernel_contract_checks import simulator_only

    scene = _scene(case, nenv, pairs)
    before = {name: value.copy() for name, value in scene.items()}
    data = SimpleNamespace(nenv=nenv, **scene)
    kernel = build(nbody=data.xpos.shape[1], body_id=data.body_id, iterations=iterations)
    assert 0 < kernel.sbuf_peak <= CAPACITY
    chunks = {name: [] for name in kernel.writes}
    for batch, args in enumerate(kernel.batches(data)):
        snapshot = [arg.copy() for arg in args]
        if level == 'nki':
            with simulator_only():
                outputs = kernel.simulate_batch(*args)
        else:
            from tests.support.compiled import compile_trn2

            folder = tmp_path / str(batch)
            folder.mkdir()
            with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
                neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
            report = resources(folder)
            assert 0 < report['sbuf_bytes_per_partition'] <= CAPACITY
        for arg, original in zip(args, snapshot, strict=True):
            np.testing.assert_array_equal(arg.view('u4'), original.view('u4'))
        for name, output in zip(kernel.output_names or kernel.writes, outputs, strict=True):
            count = data.xpos.shape[1] if name in ('velocity', 'omega') else len(pairs)
            assert output.shape == (128, 1, count, 3)
            chunks[name].append(output[:, 0])
    assert len(chunks['velocity']) == (nenv + 127) // 128
    actual = {name: np.concatenate(parts)[:nenv] if parts else np.empty((nenv, 0, 3), np.float32)
              for name, parts in chunks.items()}
    for name, original in before.items():
        np.testing.assert_array_equal(scene[name].view('u1'), original.view('u1'))
    _check(scene, iterations, actual, case)


REFERENCE_RING = np.array([[0, 1], [1, 2], [2, 0]])


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _reference_scene(dtype, nenv=7, links=REFERENCE_RING):
    rng = np.random.default_rng(5301)
    nbody = int(links.max()) + 1

    def sample(*shape):
        return rng.normal(size=(nenv, nbody, *shape))

    quat = sample(4)
    quat /= np.linalg.norm(quat, axis=-1, keepdims=True)
    basis = sample(3, 3)
    inertia = np.eye(3) + 0.2 * basis @ basis.swapaxes(-1, -2)
    return dict(xpos=sample(3).astype(dtype), xquat=quat.astype(dtype), velocity=sample(3).astype(dtype),
                omega=sample(3).astype(dtype), inv_mass=rng.uniform(0.4, 2, (nenv, nbody)).astype(dtype),
                inv_inertia=inertia.astype(dtype), body_id=links.copy(), valid=np.ones((nenv, len(links)), bool),
                local_anchor=rng.normal(scale=0.4, size=(nenv, len(links), 2, 3)).astype(dtype))


def _dense(scene, env, iterations):
    links = scene['body_id']
    speed = np.hstack((scene['velocity'][env], scene['omega'][env])).astype(float).ravel()
    inverse = np.zeros((speed.size, speed.size))
    jac = np.zeros((3 * len(links), speed.size))
    rotations = np.empty((len(speed) // 6, 3, 3))
    for body, rotation in enumerate(rotations):
        mujoco.mju_quat2Mat(rotation.ravel(), scene['xquat'][env, body].astype(float))
        start = 6 * body
        inverse[start:start+3, start:start+3] = np.eye(3) * scene['inv_mass'][env, body]
        inverse[start+3:start+6, start+3:start+6] = rotation @ scene['inv_inertia'][env, body] @ rotation.T
    for link, ends in enumerate(links):
        if not scene['valid'][env, link]:
            continue
        for end, body in enumerate(ends):
            arm = rotations[body] @ scene['local_anchor'][env, link, end]
            angular = np.array([[0, arm[2], -arm[1]], [-arm[2], 0, arm[0]], [arm[1], -arm[0], 0]])
            jac[3*link:3*link+3, 6*body:6*body+6] = (2 * end - 1) * np.hstack((np.eye(3), angular))
    response = jac @ inverse @ jac.T
    active = np.diag(response) > 0
    lower = np.tril(response[np.ix_(active, active)])
    impulse = np.zeros(len(jac))
    initial = jac @ speed
    for _ in range(iterations):
        impulse[active] -= np.linalg.solve(lower, (initial + response @ impulse)[active])
    updated = speed + inverse @ jac.T @ impulse
    return (updated.reshape(-1, 6), impulse.reshape(-1, 3), (jac @ updated).reshape(-1, 3),
            (abs(jac) @ abs(updated)).reshape(-1, 3))


def _close(actual, expected, terms=None, rounds=1):
    assert actual.shape == expected.shape
    scale = abs(expected) if terms is None else terms
    bound = 16 * np.finfo(actual.dtype).eps * max(1, rounds) * (scale + 1)
    ratio = np.max(abs(actual.astype(float) - expected) / bound, initial=0)
    assert ratio <= 1


def _reference_check(scene, iterations):
    before = {key: value.copy() for key, value in scene.items()}
    result = run(**scene, iterations=iterations)
    for key, value in before.items():
        np.testing.assert_array_equal(scene[key], value)
    for field in result:
        assert field.dtype == scene['xpos'].dtype
        assert np.isfinite(field).all()
    references = [_dense(scene, env, iterations) for env in range(len(scene['xpos']))]
    speed, impulse, residual, terms = map(np.stack, zip(*references, strict=True))
    _close(result.velocity, speed[..., :3])
    _close(result.omega, speed[..., 3:])
    _close(result.impulse, impulse)
    _close(result.residual, residual, terms, iterations)
    return result


@pytest.mark.parametrize('nenv,iterations', [(1, 0), (7, 1), (7, 2), (129, 4)])
def test_ring_frozen_pose(dtype, nenv, iterations):
    scene = _reference_scene(dtype, nenv)
    result = _reference_check(scene, iterations)
    if not iterations:
        np.testing.assert_array_equal(result.velocity, scene['velocity'])
        np.testing.assert_array_equal(result.omega, scene['omega'])
        np.testing.assert_array_equal(result.impulse, 0)


def test_repeated_rows(dtype):
    scene = _reference_scene(dtype, links=np.vstack((REFERENCE_RING, REFERENCE_RING[0], REFERENCE_RING[0, ::-1])))
    scene['local_anchor'][:, 3] = scene['local_anchor'][:, 0]
    scene['local_anchor'][:, 4] = scene['local_anchor'][:, 0, ::-1]
    scene['valid'][0, 0] = False
    result = _reference_check(scene, 3)
    assert np.any(result.impulse[0, 3])
    np.testing.assert_array_equal(result.impulse[0, 0], 0)
    np.testing.assert_array_equal(result.residual[0, 0], 0)


def test_prescribed_support(dtype):
    scene = _reference_scene(dtype)
    fixed = np.arange(3) <= np.arange(7)[:, None] % 3
    scene['inv_mass'][fixed] = 0
    scene['inv_inertia'][fixed] = 0
    result = _reference_check(scene, 4)
    for name in ('velocity', 'omega'):
        np.testing.assert_array_equal(getattr(result, name)[fixed], scene[name][fixed])
    np.testing.assert_array_equal(result.impulse[2], 0)
    assert np.any(result.residual[2])


def _closed(dtype):
    scene = _reference_scene(dtype, 1)
    scene['xquat'][:] = [1, 0, 0, 0]
    scene['xpos'][:] = [[0, 0, 0], [2, 0, 0], [0, 2, 0]]
    ends = scene['xpos'][:, REFERENCE_RING]
    scene['local_anchor'] = ends.mean(axis=2, keepdims=True) - ends
    return scene


def test_free_rigid_motion(dtype):
    scene = _closed(dtype)
    scene['omega'][:] = [1, -2, 3]
    scene['velocity'][:] = np.cross(scene['omega'], scene['xpos']) + dtype(2)
    result = _reference_check(scene, 3)
    np.testing.assert_array_equal(result.impulse, 0)
    np.testing.assert_array_equal(result.residual, 0)
    np.testing.assert_array_equal(result.velocity, scene['velocity'])
    np.testing.assert_array_equal(result.omega, scene['omega'])


def test_momentum(dtype):
    scene = _closed(dtype)
    result = _reference_check(scene, 4)

    def momentum(velocity, omega, precision):
        linear = velocity.astype(precision) / scene['inv_mass'][..., None].astype(precision)
        spin = np.linalg.solve(scene['inv_inertia'].astype(precision), omega.astype(precision)[..., None])[..., 0]
        return linear, np.cross(scene['xpos'], linear) + spin

    initial = momentum(scene['velocity'], scene['omega'], float)
    final = momentum(result.velocity, result.omega, dtype)
    for before, after in zip(initial, final, strict=True):
        _close(after.sum(axis=1), before.sum(axis=1), abs(before).sum(axis=1), 4)
    assert np.linalg.norm(result.residual) < np.linalg.norm(run(**scene, iterations=0).residual)


def test_island_and_environment_isolation(dtype):
    scene = _reference_scene(dtype, 129, np.vstack((REFERENCE_RING, REFERENCE_RING + 3, [2, 3])))
    scene['valid'][:, -1] = False
    baseline = _reference_check(scene, 2)
    scene['velocity'][-1, 5] += 10
    changed = run(**scene, iterations=2)
    for before, after in zip(baseline, changed, strict=True):
        np.testing.assert_array_equal(before[:-1], after[:-1])
        np.testing.assert_array_equal(before[-1, :3], after[-1, :3])
    assert not np.array_equal(baseline.impulse[-1, 3:6], changed.impulse[-1, 3:6])


def test_redundant_center_constraints(dtype):
    scene = _reference_scene(dtype, 1)
    scene['local_anchor'].fill(0)
    scene['inv_mass'][:] = [1, 0.5, 0.25]
    scene['velocity'][:] = [[7, 0, 0], [0, 7, 0], [0, 0, 7]]
    result = run(**scene, iterations=24)
    _close(result.velocity, np.broadcast_to([1., 2., 4.], result.velocity.shape))
    np.testing.assert_array_equal(result.omega, scene['omega'])


def test_empty_links(dtype):
    scene = _reference_scene(dtype)
    scene['body_id'] = REFERENCE_RING[:0]
    scene['local_anchor'] = np.zeros((2, 3), dtype=dtype)
    scene['valid'] = True
    result = run(**scene, iterations=2)
    assert result.impulse.shape == result.residual.shape == (7, 0, 3)
    np.testing.assert_array_equal(result.velocity, scene['velocity'])
    np.testing.assert_array_equal(result.omega, scene['omega'])
