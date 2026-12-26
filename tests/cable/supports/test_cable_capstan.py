"""Closed-form prescribed wraps and inverse-designed elastic equilibria.

The kernel cases compare every frame of a resident capstan sequence with the reference.
"""

import math

import numpy as np
import pytest

from neuron_sim.cable.supports.cable_capstan.reference import run
from neuron_sim.cable.supports.cable_capstan.reference import run as reference
from tests.support.chip_probe import resources

QUARTER = [[[1, 0, 0], [0, 1, 0]]]
MU = 2 * math.log(2) / math.pi


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def check(actual, expected):
    reference = np.asarray(expected, dtype=np.float64)
    assert actual.shape == reference.shape
    error = abs(actual.astype(np.float64) - reference)
    bound = 16 * np.finfo(actual.dtype).eps * (1 + abs(reference))
    assert np.all(error <= bound), np.max(error / bound)


@pytest.mark.parametrize(('outgoing', 'winding', 'quarters'), [
    ([0, 3, -4], 1, 1), ([0, 3, -4], -1, 3), ([0, -3, 4], -1, 1),
    ([-3, 0, 4], 1, 2), ([3, 0, 4], -1, 0),
])
def test_directed_arc(dtype, outgoing, winding, quarters):
    direction = np.array([[[3, 0, 4], outgoing]], dtype=dtype)
    result = run(direction, [0, 0, 7], 0.25, winding, MU, [3, 4], 2, [2, 1])
    check(result.angle, [quarters * math.pi / 2])
    check(result.arc_length, [quarters * math.pi / 8])
    check(result.ratio_limit, [2**quarters])
    np.testing.assert_array_equal(result.valid, [True])
    np.testing.assert_array_equal(result.sliding, [False])
    check(result.force, [[[1.2, 0, 1.6], (-0.4 * np.array(outgoing)).tolist()]])


@pytest.mark.parametrize(('length', 'friction', 'transfer', 'tension'), [
    ([3, 3.5], MU, 0, [3, 4.5]),
    ([1, 1.5], MU, 0, [0, 0]),
    ([1, 2.5], MU, 0.5, [0, 0]),
    ([3.5, 1], MU, -7/6, [1, 0.5]),
    ([2, 5], MU, 1, [3, 6]),
    ([5, 2], MU, -1, [6, 3]),
    ([2, 5], 0, 1.5, [4.5, 4.5]),
])
def test_side_loads(dtype, length, friction, transfer, tension):
    result = run(np.array(QUARTER, dtype=dtype), [0, 0, 1], 1, 1, friction, length, 2, 3, -0.25)
    np.testing.assert_array_equal(result.sliding, [transfer != 0])
    check(result.transfer, [transfer])
    check(result.slip, [transfer - 0.25])
    check(result.rest_length, [[2 - transfer, 2 + transfer]])
    check(result.tension, [tension])
    left, right = tension
    check(result.force, [[[left, 0, 0], [0, -right, 0]]])
    check(result.reaction, [[left, -right, 0]])
    if not left:
        np.testing.assert_array_equal(result.tension, 0)
        np.testing.assert_array_equal(result.force, 0)
    if not transfer:
        np.testing.assert_array_equal(result.rest_length, 2)
        np.testing.assert_array_equal(result.slip, -0.25)


def test_reversal(dtype):
    rest, slip = np.array([[3, 3]], dtype=dtype), np.array([0.5], dtype=dtype)
    for length, delta, history, tension in [
        ([3, 6], 1, 1.5, [3, 6]), ([3, 5.25], 0, 1.5, [3, 3.75]),
        ([1, 2], 0, 1.5, [0, 0]), ([5, 4], -1, 0.5, [6, 3]),
    ]:
        before = rest.copy(), slip.copy()
        result = run(np.array(QUARTER, dtype=dtype), [0, 0, 1], 1, 1, MU, length, rest, 3, slip)
        np.testing.assert_array_equal(rest, before[0])
        np.testing.assert_array_equal(slip, before[1])
        np.testing.assert_array_equal(result.sliding, [delta != 0])
        check(result.transfer, [delta])
        check(result.tension, [tension])
        rest, slip = result.rest_length, result.slip
        check(rest, [[3.5 - history, 2.5 + history]])
        check(rest.sum(axis=-1), [6])
        check(slip, [history])


def test_frictionless_hold(dtype):
    rest = np.array([[2, 2]], dtype=dtype)
    for change in [0.5, 0]:
        result = run(np.array(QUARTER, dtype=dtype), [0, 0, 1], 1, 1, 0, [2, 3.5], rest, [2, 1])
        np.testing.assert_array_equal(result.sliding, [change != 0])
        np.testing.assert_array_equal(result.transfer, [change])
        np.testing.assert_array_equal(result.tension, [[1, 1]])
        np.testing.assert_array_equal(result.rest_length, [[1.5, 2.5]])
        rest = result.rest_length


@pytest.mark.parametrize(('radius', 'winding', 'friction', 'stiffness', 'length'), [
    (0, 1, MU, 1, 2), (1, 0, MU, 1, 2), (1, 1, -1, 1, 2), (1, 1, MU, 0, 2),
    (1, 1, MU, 1, np.nan), (1, 1, 0, 1, [1, 10]),
])
def test_invalid_state(dtype, radius, winding, friction, stiffness, length):
    with pytest.raises(ValueError):
        run(np.array(QUARTER, dtype=dtype), [0, 0, 1], radius, winding, friction, length, 2, stiffness)


def test_degenerate_slots(dtype):
    direction = np.tile(np.array(QUARTER, dtype=dtype), (1, 4, 1, 1))
    direction[0, 0, 0] = 0
    direction[0, 1, 1] = [2, 4, 6]
    axis = [[0, 0, 1], [1, 2, 3], [0, 0, 0], [0, 0, 1]]
    with np.errstate(all='raise'):
        result = run(direction, axis, 1, 1, MU, [2, 5], 2, 3, 0.5)
    np.testing.assert_array_equal(result.valid, [[False, False, False, True]])
    np.testing.assert_array_equal(result.sliding, [[False, False, False, True]])
    for field in (result.angle, result.arc_length, result.transfer, result.tension, result.force, result.reaction):
        np.testing.assert_array_equal(field[:, :3], 0)
    np.testing.assert_array_equal(result.rest_length[:, :3], 2)
    np.testing.assert_array_equal(result.slip[:, :3], 0.5)
    np.testing.assert_array_equal(result.ratio_limit[:, :3], 1)
    check(result.tension[:, 3], [[3, 6]])


@pytest.mark.parametrize('count', [1, 7, 129])
def test_rotated_equilibria(dtype, count):
    rng = np.random.default_rng(26026)
    basis, _ = np.linalg.qr(rng.normal(size=(count, 3, 3)))
    incoming, transverse = basis[:, 0], basis[:, 1]
    axis = np.cross(incoming, transverse)
    winding = rng.choice([-1, 1], count)
    angle = rng.uniform(0.3, 5.9, count)
    turn = (winding * angle)[:, None]
    outgoing = np.cos(turn) * incoming + np.sin(turn) * transverse
    tangent = np.stack((incoming, outgoing), axis=1)
    direction = (tangent * rng.uniform(0.2, 4, (count, 2, 1))).astype(dtype)
    friction = rng.uniform(0.1, 0.3, count).astype(dtype)
    radius = rng.uniform(0.1, 1, count).astype(dtype)
    limit = np.exp(angle * friction)
    transfer = np.resize([0.25, -0.375, 0], count)
    tension = np.ones((count, 2))
    tension[:, 0] = np.where(transfer < 0, limit, 1)
    tension[:, 1] = np.where(transfer > 0, limit, 1)
    stiffness = rng.uniform(1, 2, (count, 2)).astype(dtype)
    rest = rng.uniform(1, 2, (count, 2)).astype(dtype)
    updated = rest + np.column_stack((-transfer, transfer))
    length = (updated + tension / stiffness).astype(dtype)
    result = run(direction, axis, radius, winding, friction, length, rest, stiffness)
    for field in result:
        assert field.dtype == (np.bool_ if field is result.valid or field is result.sliding else dtype)
    np.testing.assert_array_equal(result.valid, True)
    np.testing.assert_array_equal(result.sliding, transfer != 0)
    check(result.angle, angle)
    check(result.arc_length, radius * angle)
    check(result.ratio_limit, limit)
    check(result.transfer, transfer)
    check(result.rest_length, updated)
    check(result.rest_length.sum(axis=-1), rest.astype(float).sum(axis=-1))
    check(result.tension, tension)
    force = tangent * (tension * [1, -1])[..., None]
    check(result.force, force)
    check(result.reaction, force.sum(axis=1))


def _case(case):
    count, steps, wraps = {
        'frictionless': (1, 2, 1), 'slack': (7, 1, 3), 'reverse': (1, 4, 1), 'invalid': (7, 1, 4),
        'quadrants': (7, 1, 5), 'mixed': (129, 3, 2), 'wrong_side': (7, 1, 1),
    }[case]
    shape = (count, steps, wraps)

    def tile(value, *tail):
        return np.broadcast_to(np.asarray(value, np.float32), shape + tail).copy()

    direction = tile([[1, 0, 0], [0, 1, 0]], 2, 3)
    axis = tile([0, 0, 2], 3)
    radius, winding, friction = tile(.25), tile(1), tile(2 * np.log(2) / np.pi)
    length, stiffness = tile([3, 6], 2), tile(3, 2)
    rest = np.full((count, wraps, 2), 3, np.float32)
    slip = np.full((count, wraps), .5, np.float32)
    if case == 'frictionless':
        friction.fill(0)
        stiffness[:] = [2, 1]
        length[:] = [3, 4.5]
    elif case == 'slack':
        length[:] = [[1, 2], [1, 3.5], [4.5, 2]]
    elif case == 'reverse':
        length[:, :, 0] = [[3, 6], [3, 5.25], [1, 2], [5, 4]]
        direction[:, 1, :, 1] = [-1, 0, 1]
        direction[:, 2, :, 1] = [1, -1, 0]
        winding[:, 3] = -1
        direction[:, 3, :, 1] = [0, -1, 0]
    elif case == 'invalid':
        direction[:, :, 0, 0] = 0
        axis[:, :, 1] = 0
        direction[:, :, 2, 1] = [0, 0, -1]
    elif case == 'quadrants':
        direction[..., 0, :] = [3, 0, 4]
        direction[..., 1, :] = [[0, 3, -4], [0, -3, 4], [-3, 0, 4], [3, 0, 4], [2, 1, -2]]
        winding[1::2] = -1
        length[:] = [4, 4.25]
    elif case == 'mixed':
        rng = np.random.default_rng(126)
        basis, _ = np.linalg.qr(rng.normal(size=shape + (3, 3)))
        axis[:] = basis[..., 2, :]
        direction[..., 0, :] = basis[..., 0, :]
        angle = rng.uniform(.15, 6.1, shape + (1,))
        direction[..., 1, :] = np.cos(angle) * basis[..., 0, :] + np.sin(angle) * basis[..., 1, :]
        direction *= rng.uniform(.2, 3, shape + (2, 1))
        winding[:] = rng.choice([-1, 1], shape)
        radius[:] = rng.uniform(.1, 1, shape)
        friction[:] = rng.uniform(.05, .35, shape)
        stiffness[:] = rng.uniform(.7, 2, stiffness.shape)
        length[:] = rng.uniform(2.7, 4.5, length.shape)
        rest[:] = rng.uniform(2.8, 3.2, rest.shape)
        slip[:] = rng.uniform(-1, 1, slip.shape)
    arrays = direction, axis, radius, winding, friction, length, stiffness
    if steps == 1:
        arrays = tuple(array[:, 0] for array in arrays)
    return (*arrays[:6], rest, arrays[-1], slip), steps


def _reference(inputs, steps):
    from neuron_sim.cable.supports.cable_capstan import kernel as capstan

    if steps == 1:
        return reference(*inputs)
    rest, slip = inputs[6], inputs[8]
    frames = []
    for index in range(steps):
        result = reference(*(field[:, index] for field in inputs[:6]), rest, inputs[7][:, index], slip)
        rest, slip = result.rest_length, result.slip
        frames.append(result)
    return capstan.CableCapstan(*(np.stack(parts, axis=1) for parts in zip(*frames, strict=True)))


def _compiled(inputs, steps, tmp_path, monkeypatch):
    from nki import _config

    from neuron_sim.cable.supports.cable_capstan import kernel as capstan

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    from tests.support import compiled

    data = capstan._pack(*inputs, steps=steps)
    kernel = capstan.build(inputs[6].shape[1], steps=steps)
    chunks = []
    for batch, args in enumerate(kernel.batches(data)):
        folder = tmp_path / str(batch)
        folder.mkdir()
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
            _, outputs = compiled.compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        report = resources(folder)
        counts = report['instructions']
        assert report['neff_bytes'] and 0 < report['sbuf_bytes_per_partition'] <= 212984
        assert counts['Vector'] and counts['Scalar'] and counts['DMA'] == kernel.instructions['DMA']
        chunk = []
        for name, value in zip(kernel.writes, outputs, strict=True):
            host = getattr(data, name)
            assert value.dtype == (np.int32 if host.dtype == bool else np.float32)
            if host.dtype == bool:
                assert np.isin(value, [0, 1]).all()
            rows = value.reshape(128, *host.shape[1:])
            count = min(128, data.nenv - 128 * batch)
            first = chunks[0][len(chunk)][0] if chunks else rows[0]
            np.testing.assert_array_equal(rows[count:], np.broadcast_to(first, rows[count:].shape))
            chunk.append(rows[:count].astype(host.dtype, copy=False))
        chunks.append(chunk)
    return capstan.CableCapstan(*(np.concatenate(parts) for parts in zip(*chunks, strict=True)))


def _check(actual, expected):
    peak = (0., '', ())
    for name in expected._fields:
        got, want = getattr(actual, name), getattr(expected, name)
        assert got.shape == want.shape and got.dtype == want.dtype
        if want.dtype == bool:
            np.testing.assert_array_equal(got, want, strict=True)
            continue
        assert got.dtype == np.float32
        np.testing.assert_array_equal(got[~expected.valid], want[~expected.valid])
        np.testing.assert_array_equal(got[~np.isfinite(want)], want[~np.isfinite(want)])
        ref = want.astype(np.float64)
        scale = abs(ref)
        if name == 'reaction':
            scale = abs(expected.force.astype(np.float64)).sum(axis=-2)
        ratio = np.zeros_like(ref)
        np.divide(abs(got - ref), 16 * np.finfo(np.float32).eps * (1 + scale), out=ratio, where=np.isfinite(ref))
        index = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio[index] <= 1, (name, index, got[index], want[index], ratio[index])
        peak = max(peak, (float(ratio[index]), name, tuple(map(int, index))))


@pytest.mark.simulator
@pytest.mark.parametrize('level', ['nki', pytest.param('compiled', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case', ['frictionless', 'slack', 'reverse', 'invalid', 'quadrants', 'mixed', 'wrong_side'])
def test_capstan(case, level, tmp_path, monkeypatch):
    from neuron_sim.cable.supports.cable_capstan import kernel as capstan

    inputs, steps = _case(case)
    expected = _reference(inputs, steps)
    if level == 'compiled':
        actual = _compiled(inputs, steps, tmp_path, monkeypatch)
    else:
        actual = capstan.run(*inputs, steps=steps)
    _check(actual, expected)
    if case == 'wrong_side':
        wrong = actual._replace(tension=actual.tension[..., ::-1])
        with pytest.raises(AssertionError, match='tension'):
            _check(wrong, expected)
    if case == 'reverse':
        np.testing.assert_array_equal(np.sign(actual.transfer.ravel()), [1, 0, 0, -1])
    if case == 'frictionless':
        np.testing.assert_array_equal(actual.sliding.ravel(), [True, False])
        np.testing.assert_array_equal(actual.ratio_limit, 1.)


@pytest.mark.simulator
def test_nki_material_exhaustion():
    from neuron_sim.cable.supports.cable_capstan import kernel as capstan

    direction = np.eye(3, dtype=np.float32)[None, :2]
    with pytest.raises(ValueError, match='insufficient material'):
        capstan.run(direction, [0, 0, 1], 1, 1, 0, [1, 10], 2, 1)
