"""Signed tetrahedron volume projections: float32 NKI projections against the reference and closed forms,
trn2 compiler-simulated batches, and closed forms and independent determinant checks of the reference.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.primitives.vector_math.reference import quat_to_mat
from neuron_sim.pbd.core.pbd_volume.reference import pbd_volume
from tests.support import compiled

TET = np.array([[0, 1, 2, 3]])
UNIT = np.vstack((np.zeros(3), np.eye(3)))
SKEW = np.array([[1, -2, 3], [4, -1, 3], [1, 2, 5], [3, -2, 8]])
MIXED = np.array([[4, 1, 3, 0], [4, 3, 1, 0], [4, 1, 3, 2]])


def _check(kernel, nodes, data, batches):
    from neuron_sim.runtime.conv import CAPACITY

    assert len(batches) == (data.nenv + 128 * kernel.G - 1) // (128 * kernel.G)
    assert 0 < kernel.sbuf_peak <= CAPACITY
    expected = pbd_volume(nodes, data.xpos, data.invmass, data.rest_volume, data.strength, data.valid)
    outputs = []
    for index, (parts, target) in enumerate(zip(zip(*batches, strict=True), expected, strict=True)):
        width = 3 if index < 4 else 1
        assert all(part.shape == (128, kernel.G, len(nodes), width) for part in parts)
        actual = np.concatenate(parts).reshape(-1, *target.shape[1:])[:data.nenv]
        outputs.append(actual)
        if index == 5:
            np.testing.assert_array_equal(actual, target.astype(np.int32), strict=True)
            continue
        assert actual.dtype == target.dtype == np.float32
        if index < 4:
            exact = (~expected[5] | (data.strength == 0) | (data.rest_volume == expected[4])
                     | (data.invmass[:, nodes[:, index]] == 0))
            np.testing.assert_array_equal(actual[exact], target[exact], strict=True)
        finite = np.isfinite(target)
        np.testing.assert_array_equal(actual[~finite], target[~finite], strict=True)
        ratio = np.zeros(target.shape, np.float64)
        reference = target[finite].astype(np.float64)
        ratio[finite] = np.abs(actual[finite] - reference) / (1 + np.abs(reference))
        location = tuple(map(int, np.unravel_index(ratio.argmax(), ratio.shape)))
        report = f'E={data.nenv} {kernel.writes[index]} ratio={ratio.max():.10g} at {location}'
        assert ratio.max() <= 16 * np.finfo(np.float32).eps, report
    return outputs


def _run(kernel, nodes, data):
    return _check(kernel, nodes, data, [kernel.simulate_batch(*args) for args in kernel.batches(data)])


@pytest.mark.simulator
@pytest.mark.parametrize('rest, strength, valid, step', [
    (0, 1, True, -1 / 6), (1 / 3, 0.5, True, 1 / 12), (1 / 6, 1, True, 0),
    (-1, 0, True, 0), (-1, 1, False, 0),
])
def test_unit(rest, strength, valid, step):
    from neuron_sim.pbd.core.pbd_volume.kernel import build

    data = SimpleNamespace(nenv=1, xpos=UNIT[None].astype(np.float32), invmass=np.ones((1, 4), np.float32),
                           rest_volume=np.array([[rest]], np.float32), strength=np.array([[strength]], np.float32),
                           valid=np.array([[valid]]))
    *moves, volume, bits = _run(build(TET, 4), TET, data)
    assert volume.item() == np.float32(1 / 6) and bits.item() == valid
    target = np.vstack((-np.ones(3), np.eye(3))) * step
    np.testing.assert_allclose(np.array(moves)[:, 0, 0], target, atol=np.finfo(np.float32).eps, rtol=0)


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [7, 129])
@pytest.mark.parametrize('points, weights, solvable', [
    (UNIT, [0] * 4, False), (np.zeros((4, 3)), [1] * 4, False),
    (np.arange(12).reshape(4, 3), [1, 2, 3, 4], False),
    (UNIT[[0, 1, 2, 2]], [1, 1, 0, 0], False),
    (UNIT[[0, 1, 2, 2]], [1] * 4, True),
    ([[0, 0, 0], [2, 0, 0], [0, 2, 0], [2, 2, 0]], [1, 0, 0, 0], True),
])
def test_degenerate(nenv, points, weights, solvable):
    from neuron_sim.pbd.core.pbd_volume.kernel import build

    data = SimpleNamespace(nenv=nenv, xpos=np.tile(np.array(points, np.float32), (nenv, 1, 1)),
                           invmass=np.tile(np.array(weights, np.float32), (nenv, 1)),
                           rest_volume=np.full((nenv, 1), -1, np.float32), strength=np.ones((nenv, 1), np.float32),
                           valid=np.ones((nenv, 1), bool))
    *moves, volume, bits = _run(build(TET, 4), TET, data)
    assert np.all(bits == solvable) and np.any(moves) == solvable
    if any(weights):
        np.testing.assert_array_equal(volume, 0)


def _rotated(nenv):
    samples = np.random.default_rng(42).normal(size=(nenv, 4))
    rotation = quat_to_mat(samples / np.linalg.norm(samples, axis=1, keepdims=True))
    xpos = np.empty((nenv, 5, 3), np.float32)
    xpos[:, MIXED[0]] = SKEW @ rotation
    xpos[:, 2] = xpos[:, 0] + rotation[:, 1]
    invmass = np.tile(np.array([2, 3, 1, 4, 1], np.float32), (nenv, 1))
    invmass[1] = 0
    invmass[np.arange(2, 6), MIXED[0]] = 0
    rest = np.tile(np.array([4, -16, -2], np.float32), (nenv, 1))
    strength = np.full_like(rest, 0.75)
    strength[3, 2] = 0
    valid = np.ones_like(rest, bool)
    valid[4, 1] = False
    return SimpleNamespace(nenv=nenv, xpos=xpos, invmass=invmass, rest_volume=rest, strength=strength, valid=valid)


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [7, 129])
@pytest.mark.parametrize('change', ['flip', 'mass', 'frame'])
def test_rotated_tail(nenv, change):
    from neuron_sim.pbd.core.pbd_volume.kernel import build

    data = _rotated(nenv)
    kernel = build(MIXED, 5)
    before = _run(kernel, MIXED, data)
    assert np.all(before[4][:, 0] > 0) and np.all(before[4][:, 1] < 0)
    if change == 'flip':
        data.xpos[-1, [1, 3]] = data.xpos[-1, [3, 1]]
    elif change == 'mass':
        data.invmass[-1, 4] = 0
    else:
        data.xpos[-1, 0] += [1, -2, 3]
    after = _run(kernel, MIXED, data)
    for old, new in zip(before, after, strict=True):
        np.testing.assert_array_equal(old[:-1], new[:-1])
    assert np.any(before[0][-1] != after[0][-1])
    if change == 'flip':
        assert after[4][-1, 0] < 0 < after[4][-1, 1]
    elif change == 'mass':
        np.testing.assert_array_equal(before[4], after[4])
        np.testing.assert_array_equal(after[0][-1], 0)


@pytest.mark.simulator
def test_nonfinite_isolation():
    from neuron_sim.pbd.core.pbd_volume.kernel import build

    data = _rotated(129)
    data.rest_volume[[0, 128], 0] = [np.nan, np.inf]
    data.rest_volume[1, 0] = np.nan
    with np.errstate(invalid='ignore'):
        outputs = _run(build(MIXED, 5, G=2), MIXED, data)
    bad = np.any(~np.isfinite(outputs[:4]), axis=(0, 2, 3))
    np.testing.assert_array_equal(np.flatnonzero(bad), [0, 128])


NODES = np.array([[4, 1, 3, 0], [4, 3, 1, 0], [4, 1, 3, 2], [4, 1, 5, 6], [7, 8, 9, 10]])
WRITES = ('move_first', 'move_second', 'move_third', 'move_fourth', 'volume', 'solvable')


def _frame(nenv, frame):
    env = np.arange(nenv)
    points = np.array([[1, 2, 6], [3, 0, 0], [4, 2, 0], [1, 2, 0], [0, 0, 0],
                       [6, 0, 0], [9, 0, 0], [0, 0, 0], [1, 0, 0], [0, 2, 0], [0, 0, 3]], np.float32)
    xpos = np.tile(points, (nenv, 1, 1))
    xpos[:, 0, 2] += env / 32 + frame / 4
    invmass = np.tile(np.array([2, 3, 1, 4, 5, 1, 2, 0, 0, 0, 0], np.float32), (nenv, 1))
    invmass[:, :7] += ((env + frame) % 5)[:, None] / 4
    invmass[env, NODES[0, (env + frame) % 4]] = 0
    rest = np.tile(np.array([2, 3, -2, 1, -1], np.float32), (nenv, 1))
    rest *= (-1) ** frame
    strength = np.full_like(rest, (frame + 1) / 4)
    valid = np.ones_like(rest, bool)
    if nenv > 1:
        invmass[:3, NODES[0]] = [1, 2, 3, 4]
        rest[1:3, 1] = (np.nan, np.inf)
        valid[2, 1] = frame != 2
        strength[3, 0] = 0
        rest[4, 0] = xpos[4, 0, 2]
        valid[5, frame % 3] = False
    valid[-1] = frame != 1
    return SimpleNamespace(nenv=nenv, xpos=xpos, invmass=invmass, rest_volume=rest, strength=strength, valid=valid)


def _compiled_run(kernel, data, compile_trn2, folder):
    batches = []
    for batch, args in enumerate(kernel.batches(data)):
        art = folder / str(batch)
        art.mkdir(parents=True)
        neff, tiles = compile_trn2(kernel.function, *args, artifacts_dir=str(art), simulate_compiled=True)
        assert neff and Path(neff).stat().st_size > 0
        stats = (art / 'sg00' / 'instruction_stats.txt').read_text()
        total = sum(int(cells[2]) for line in stats.splitlines()
                    if len(cells := line.split('│')) >= 3 and cells[2].strip().isdigit())
        assert total > 0
        assert len(tiles) == len(WRITES)
        for index, tile in enumerate(tiles):
            assert tile.shape == (128, 1, len(NODES), 3 if index < 4 else 1)
            assert tile.dtype == (np.int32 if index == 5 else np.float32)
        batches.append(tiles)
    assert len(batches) == (data.nenv + 127) // 128
    fields = [np.concatenate(parts)[:data.nenv, 0] for parts in zip(*batches, strict=True)]
    return (*fields[:4], fields[4][..., 0], fields[5][..., 0])


def _compiled_check(data, frame, outputs):
    with np.errstate(invalid='ignore'):
        expected = pbd_volume(NODES, data.xpos, data.invmass, data.rest_volume, data.strength, data.valid)
    np.testing.assert_array_equal(outputs[5], expected[5].astype(np.int32), strict=True, err_msg='solvable')
    for index, (name, actual, target) in enumerate(zip(WRITES[:5], outputs[:-1], expected[:-1], strict=True)):
        if index < 4:
            exact = (~expected[5] | (data.invmass[:, NODES[:, index]] == 0)
                     | (data.strength == 0) | (data.rest_volume == expected[4]))
            np.testing.assert_array_equal(actual[exact], target[exact], strict=True, err_msg=name)
        finite = np.isfinite(target)
        np.testing.assert_array_equal(actual[~finite], target[~finite], strict=True, err_msg=name)
        ratio = np.zeros(target.shape, np.float64)
        reference = target[finite].astype(np.float64)
        ratio[finite] = np.abs(actual[finite] - reference) / (1 + np.abs(reference))
        where = tuple(map(int, np.unravel_index(ratio.argmax(), ratio.shape)))
        report = f'E={data.nenv} frame={frame} {name} ratio={ratio.max():.12g} at {where}'
        assert ratio.max() <= 16 * np.finfo(np.float32).eps, report


@pytest.fixture(scope='module', params=[1, 7, 129])
def frames(request, tmp_path_factory):
    from neuron_sim.runtime.conv import CAPACITY
    from neuron_sim.pbd.core.pbd_volume.kernel import build

    folder = tmp_path_factory.mktemp(f'volume_{request.param}')
    history = []
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        patch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        patch.setenv('NKI_LNC1_SHARED_HBM', '0')
        compile_trn2 = compiled.namespace()['compile_trn2']
        kernel = build(NODES, 11)
        assert kernel.writes == WRITES and 0 < kernel.sbuf_peak <= CAPACITY
        for frame in range(6 if request.param > 1 else 4):
            data = _frame(request.param, min(frame, 3))
            if frame == 4:
                data.valid[-1] = False
            outputs = _compiled_run(kernel, data, compile_trn2, folder / str(frame))
            _compiled_check(data, frame, outputs)
            history.append((data, outputs))
    return history


@pytest.mark.compiled
def test_mixed_geometry(frames):
    for data, (*moves, volume, bits) in frames:
        assert np.all(volume[:, 0] > 0) and np.all(volume[:, 1] < 0)
        np.testing.assert_array_equal(volume[:, 2:4], 0)
        np.testing.assert_array_equal(volume[:, 4], 1)
        np.testing.assert_array_equal(bits[:, :3], data.valid[:, :3])
        np.testing.assert_array_equal(bits[:, 3:], 0)
        assert np.all(np.any(np.array(moves)[:, :, 2], axis=(0, 2)) == data.valid[:, 2])


@pytest.mark.compiled
def test_tail_rebinding(frames):
    for frame, (data, outputs) in enumerate(frames):
        enabled = frame not in (1, 4)
        np.testing.assert_array_equal(outputs[5][-1, :3], int(enabled))
        assert np.any(np.array(outputs[:4])[:, -1, 0]) == enabled
        if data.nenv > 1:
            assert outputs[5][0, 0] == 1
            assert outputs[4][-1, 0] != outputs[4][0, 0]
            bad = np.any(~np.isfinite(outputs[:4]), axis=(0, 2, 3))
            np.testing.assert_array_equal(np.flatnonzero(bad), [1] if frame == 2 else [1, 2])
        if frame >= 4:
            for before, after in zip(frames[3][1], outputs, strict=True):
                rows = slice(None, -1) if frame == 4 else slice(None)
                np.testing.assert_array_equal(before[rows], after[rows], strict=True)


@pytest.mark.compiled
@pytest.mark.parametrize('fault', ['swap', 'unsigned', 'stale'])
def test_reject_corruption(frames, fault):
    frame = 1 if fault == 'stale' else 0
    data, outputs = frames[frame]
    wrong = [field.copy() for field in outputs]
    if fault == 'swap':
        wrong[0], wrong[1] = wrong[1], wrong[0]
        field = 'move_first'
    elif fault == 'unsigned':
        wrong[4] = np.abs(wrong[4])
        field = 'volume'
    else:
        wrong[5][-1] = frames[0][1][5][-1]
        field = 'solvable'
    with pytest.raises(AssertionError, match=field):
        _compiled_check(data, frame, wrong)


REFERENCE_SKEW = np.array([[1, -2, 3], [7, 1, 3], [1, 4, 9], [7, -2, 15]])
PLANE = np.array([[0, 0, 0], [6, 0, 0], [0, 6, 0], [6, 6, 0]])


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def _project(endpoints, xpos, invmass, rest, strength, valid):
    for array in (endpoints, xpos, invmass, rest, strength, valid):
        array.flags.writeable = False
    with np.errstate(all='raise'):
        *delta, volume, solvable = pbd_volume(endpoints, xpos, invmass, rest, strength, valid)
    assert len(delta) == 4
    assert all(part.shape == (*valid.shape, 3) and part.dtype == xpos.dtype for part in delta)
    assert volume.shape == solvable.shape == valid.shape
    assert volume.dtype == xpos.dtype and solvable.dtype == np.bool_
    return np.stack(delta, axis=2), volume, solvable


def _single(dtype, points, weights, rest, strength=1, valid=True):
    delta, volume, solvable = _project(
        TET, np.array([points], dtype), np.array([weights], dtype),
        np.array([[rest]], dtype), np.array([[strength]], dtype), np.array([[valid]]),
    )
    return delta[0, 0], volume[0, 0], solvable[0, 0]


@pytest.mark.parametrize('rest, strength, enabled, step', [
    (36.5, 1, True, 0.5), (35.5, 1, True, -0.5), (36, 1, True, 0),
    (45, 0.25, True, 2.25), (45, 0, True, 0), (45, 1, False, 0),
])
def test_axis_aligned(dtype, rest, strength, enabled, step):
    points = 6 * UNIT
    delta, volume, solvable = _single(dtype, points, [1] * 4, rest, strength, enabled)
    assert volume == 36 and solvable == enabled
    expected = np.vstack((-np.ones(3), np.eye(3))) * (dtype(step) / dtype(216) * dtype(6))
    np.testing.assert_array_equal(delta, expected)
    if step:
        updated = points + delta
        after = np.linalg.det(updated[1:] - updated[0]) / 6
        assert abs(after - rest) < abs(volume - rest)


def _integer_volume(points):
    """The homogeneous determinant is integral for these small lattice fixtures."""
    return round(np.linalg.det(np.column_stack((np.ones(4), points)))) / 6


def _finite_difference(points):
    steps = np.eye(12).reshape(12, 4, 3)
    differences = [_integer_volume(points + step) - _integer_volume(points - step) for step in steps]
    return np.array(differences).reshape(4, 3) / 2


@pytest.mark.parametrize('points', [REFERENCE_SKEW, REFERENCE_SKEW[[2, 1, 0, 3]], PLANE],
                         ids=['skew', 'flipped', 'coplanar'])
@pytest.mark.parametrize('fixed', [None, 0, 1, 2, 3])
def test_determinant_gradient(dtype, points, fixed):
    weights = np.array([1, 2, 3, 4], dtype)
    if fixed is not None:
        weights[fixed] = 0
    target = dtype(12)
    delta, volume, solvable = _single(dtype, points, weights, target, 0.5)
    reference = _integer_volume(points)
    assert solvable and volume == reference
    gradient = _finite_difference(points).astype(dtype)
    denominator = sum(weight * (row @ row) for weight, row in zip(weights, gradient, strict=True))
    scale = dtype(0.5 * (target - reference)) / denominator
    np.testing.assert_array_equal(delta, (scale * weights[:, None]) * gradient)
    if fixed is not None:
        np.testing.assert_array_equal(delta[fixed], 0)


@pytest.mark.parametrize('points, weights, expected', [
    (UNIT, [0] * 4, 1 / 6), (np.zeros((4, 3)), [1] * 4, 0),
    (np.arange(12).reshape(4, 3), [1, 2, 3, 4], 0),
    (PLANE[[0, 1, 2, 2]], [1, 1, 0, 0], 0),
])
def test_no_response(dtype, points, weights, expected):
    delta, volume, solvable = _single(dtype, points, weights, -1)
    assert not solvable and volume == dtype(expected)
    np.testing.assert_array_equal(delta, 0)


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_rotated_unit_tetrahedra(dtype, nenv):
    samples = np.random.default_rng(42).normal(size=(nenv, 4))
    rotation = quat_to_mat(samples / np.linalg.norm(samples, axis=1, keepdims=True))
    points = (UNIT @ rotation).astype(dtype)
    delta, volume, solvable = _project(
        TET, points, np.ones((nenv, 4), dtype), np.zeros((nenv, 1), dtype),
        np.full((nenv, 1), 0.5, dtype), np.ones((nenv, 1), bool),
    )
    assert solvable.all()
    expected = np.vstack((np.ones(3), -np.eye(3))) / 12
    eps = np.finfo(dtype).eps
    np.testing.assert_allclose(volume, 1 / 6, atol=eps, rtol=0)
    np.testing.assert_allclose(delta[:, 0], expected @ rotation, atol=eps, rtol=0)


def test_mixed_environments(dtype):
    endpoints = np.array([[4, 1, 3, 0], [4, 3, 1, 0], [4, 1, 3, 2]])
    points = np.empty((7, 5, 3), dtype)
    points[:, endpoints[0]] = REFERENCE_SKEW
    points[:, 2] = REFERENCE_SKEW[2]
    points[:, 0, 2] += np.arange(7) * 3
    weights = np.tile(np.array([2, 3, 1, 4, 1], dtype), (7, 1))
    weights[2] = 0
    weights[4, 4] = 0
    rest = np.arange(21, dtype=dtype).reshape(7, 3) - 10
    rest[:, 1] = -rest[:, 0]
    strength = np.full_like(rest, 0.5)
    strength[3] = 0
    valid = np.ones_like(rest, bool)
    valid[1, 2] = False
    baseline = _project(endpoints, points, weights, rest, strength, valid)
    delta, volume, solvable = baseline
    np.testing.assert_array_equal(volume[:, 1], -volume[:, 0])
    np.testing.assert_array_equal(delta[:, 1], delta[:, 0][:, [0, 2, 1, 3]])
    for env, slot in np.ndindex(valid.shape):
        nodes = endpoints[slot]
        isolated = _single(dtype, points[env, nodes], weights[env, nodes], rest[env, slot],
                           strength[env, slot], valid[env, slot])
        for batch, single in zip((delta, volume, solvable), isolated, strict=True):
            np.testing.assert_array_equal(batch[env, slot], single)
    changed = rest.copy()
    changed[-1, 0] += 10
    updated = _project(endpoints, points, weights, changed, strength, valid)
    for before, after in zip(baseline, updated, strict=True):
        np.testing.assert_array_equal(before[:-1], after[:-1])
    assert np.any(delta[-1, 0] != updated[0][-1, 0])
