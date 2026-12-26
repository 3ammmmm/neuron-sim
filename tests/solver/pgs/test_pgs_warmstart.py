"""Hand transfers and a scalar relative-basis reference for PGS warm starts, then the kernel against the reference.

The kernel cases cover runtime claims, frame changes and Coulomb limits on both simulators.
"""

import math
from pathlib import Path
from tempfile import mkdtemp
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from tests.support import fixtures as testing
from neuron_sim.solver.pgs.pgs_warmstart.reference import pgs_warmstart
from neuron_sim.solver.pgs.pgs_warmstart.reference import pgs_warmstart as reference

IDENTITY = np.eye(3)
TWIST = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]])
TILT = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]])

LIMIT = 16 * np.finfo(np.float32).eps


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


@pytest.mark.parametrize('old, new, seed, friction, expected', [
    (IDENTITY, IDENTITY, [0, 0, 0], 1, [0, 0, 0]),
    (IDENTITY, TWIST, [4, 1, 2], 1, [4, 2, -1]),
    (TWIST, IDENTITY, [4, 1, 2], 1, [4, -2, 1]),
    (TWIST, TILT, [4, 1, -2], 3, [2, 1, 4]),
    (IDENTITY, TILT, [4, -2, 1], 3, [0, 0, 0]),
    (IDENTITY, TILT, [4, 0, 1], 3, [0, 0, 0]),
    (IDENTITY, TILT, [8, 5, 6], 1, [5, 3, 4]),
    (IDENTITY, TWIST, [10, 6, -8], 0.5, [10, -4, -3]),
    (IDENTITY, IDENTITY, [10, 3, 4], 0.5, [10, 3, 4]),
    (IDENTITY, IDENTITY, [10, 3, 4], 0, [10, 0, 0]),
])
def test_reference_transfer(dtype, old, new, seed, friction, expected):
    ids = np.array([[0]])
    valid = np.array([[True]])
    source, impulse = pgs_warmstart(
        ids, valid, old.astype(dtype)[None, None], np.array([[seed]], dtype),
        ids, valid, new.astype(dtype)[None, None], np.array([[friction]], dtype),
    )
    np.testing.assert_array_equal(source, [[0]])
    np.testing.assert_array_equal(impulse, [[expected]])
    assert impulse.dtype == dtype


@pytest.mark.parametrize('old, new, expected', [
    ([3, 4, 5], [5, 3, 4], [2, 0, 1]),
    ([3, 4, 5], [6, 7, 8], [-1, -1, -1]),
    ([3, 4, 5], [4, 4, 3], [1, -1, 0]),
    ([4, 4, 3], [4, 3, 4], [0, 2, -1]),
    ([2**54, 2**54 + 1], [2**54 + 1], [1]),
    ([], [3, 4], [-1, -1]),
    ([3, 4], [], []),
])
def test_slot_claim(dtype, old, new, expected):
    old_id, new_id = np.array([old], np.int64), np.array([new], np.int64)
    seed = np.zeros((1, len(old), 3), dtype)
    seed[..., 0] = np.arange(1, len(old) + 1)
    frame = np.eye(3, dtype=dtype)
    source, impulse = pgs_warmstart(
        old_id, np.ones_like(old_id, bool), np.tile(frame, (1, len(old), 1, 1)), seed,
        new_id, np.ones_like(new_id, bool), np.tile(frame, (1, len(new), 1, 1)), np.ones_like(new_id, dtype),
    )
    np.testing.assert_array_equal(source, [expected])
    np.testing.assert_array_equal(impulse[..., 0], np.array([expected]) + 1)
    np.testing.assert_array_equal(impulse[..., 1:], 0)


def test_retire_and_reappear(dtype):
    ids = np.array([[7, 7, 8]])
    valid = np.array([[False, True, True]])
    frame = np.tile(np.eye(3, dtype=dtype), (1, 3, 1, 1))
    seed = np.array([[[9, 0, 0], [4, 2, 1], [3, 1, 0]]], dtype)
    friction = np.ones_like(ids, dtype)
    middle = np.array([[7, 7, 9]])
    source, impulse = pgs_warmstart(ids, valid, frame, seed, middle, valid, frame, friction)
    np.testing.assert_array_equal(source, [[-1, 1, -1]])
    np.testing.assert_array_equal(impulse, [[[0, 0, 0], [4, 2, 1], [0, 0, 0]]])
    source, impulse = pgs_warmstart(middle, valid, frame, impulse, ids, valid, frame, friction)
    np.testing.assert_array_equal(source, [[-1, 1, -1]])
    np.testing.assert_array_equal(impulse[0, 2], 0)


def _reference(old_id, old_valid, old_frame, seed, new_id, new_valid, new_frame, friction):
    source = np.full(new_id.shape, -1)
    result = np.zeros((*new_id.shape, 3))
    for env in range(len(old_id)):
        lookup = {}
        for index in np.flatnonzero(old_valid[env]):
            lookup.setdefault(old_id[env, index], index)
        for slot in np.flatnonzero(new_valid[env]):
            index = lookup.pop(new_id[env, slot], None)
            if index is None:
                continue
            source[env, slot] = index
            components = []
            for axis in new_frame[env, slot]:
                value = 0.0
                for weight, basis in zip(seed[env, index], old_frame[env, index], strict=True):
                    cosine = sum(float(left) * float(right) for left, right in zip(axis, basis, strict=True))
                    value += float(weight) * cosine
                components.append(value)
            normal, first, second = components
            if normal > 0:
                radius = normal * float(friction[env, slot])
                if math.hypot(first, second) > radius:
                    angle = math.atan2(second, first)
                    first, second = radius * math.cos(angle), radius * math.sin(angle)
                result[env, slot] = normal, first, second
    return source, result


def _frames(rng, valid, dtype):
    frame, _ = np.linalg.qr(rng.normal(size=(*valid.shape, 3, 3)))
    frame[..., 2, :] = np.cross(frame[..., 0, :], frame[..., 1, :])
    frame[~valid] = np.nan
    return frame.astype(dtype)


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_random_batch(dtype, nenv):
    rng = np.random.default_rng(2207)
    old_id = rng.permuted(np.tile(np.arange(11), (nenv, 1)), axis=1)
    new_id = rng.permuted(np.tile([0, 1, 2, 3, 4, 4, 5, 6, 11], (nenv, 1)), axis=1)
    old_valid = rng.random(old_id.shape) > 0.2
    new_valid = rng.random(new_id.shape) > 0.2
    old_valid[-1] = new_valid[-1] = True
    if nenv > 1:
        old_valid[0] = False
        new_valid[1] = False
    seed = rng.normal(size=(*old_id.shape, 3)).astype(dtype)
    seed[..., 0] = np.abs(seed[..., 0]) + 1
    seed[~old_valid] = np.nan
    friction = rng.uniform(0, 0.8, new_id.shape).astype(dtype)
    friction[~new_valid] = np.nan
    inputs = (old_id, old_valid, _frames(rng, old_valid, dtype), seed,
              new_id, new_valid, _frames(rng, new_valid, dtype), friction)
    snapshot = tuple(array.copy() for array in inputs)
    expected, reference = _reference(*inputs)
    source, impulse = pgs_warmstart(*inputs)
    assert np.issubdtype(source.dtype, np.signedinteger)
    assert impulse.dtype == dtype
    np.testing.assert_array_equal(source, expected)
    np.testing.assert_array_equal(impulse[expected < 0], 0)
    testing.assert_fields({'efc_force': impulse}, {'efc_force': reference}, 'solve_cg@training', dtype=dtype)
    for array, original in zip(inputs, snapshot, strict=True):
        np.testing.assert_array_equal(array, original)
    again = pgs_warmstart(*inputs)
    np.testing.assert_array_equal(again[0], source)
    np.testing.assert_array_equal(again[1], impulse)


@pytest.fixture(params=['level1', pytest.param('level2', marks=pytest.mark.compiled)])
def run(request, monkeypatch, tmp_path):
    import nki

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.pgs.pgs_warmstart import kernel as pgs_warmstart

    level = request.param
    if level == 'level2':
        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        from tests.support import compiled

        compiler = compiled.fresh()

    def check(data):
        nenv, nnew = data['new_id'].shape
        expected_source, expected = reference(**data)
        if level == 'level1':
            with patch.object(nki, 'simulate', wraps=nki.simulate) as launches:
                source, actual = pgs_warmstart.pgs_warmstart(**data)
            assert launches.call_count == (nenv + 127) // 128
        else:
            kernel = pgs_warmstart.build(nold=data['old_id'].shape[1], nnew=nnew)
            assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
            batches = []
            for args in kernel.batches(SimpleNamespace(nenv=nenv, **data)):
                folder = mkdtemp(dir=tmp_path)
                neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=folder,
                                                      simulate_compiled=True)
                assert Path(neff).stat().st_size > 0
                assert outputs[0].dtype == np.int32 and outputs[0].shape == (128, 1, nnew, 1)
                assert outputs[1].shape == (128, 1, nnew, 3)
                batches.append(outputs)
            assert len(batches) == (nenv + 127) // 128
            indices, actual = (np.concatenate(parts)[:nenv, 0] for parts in zip(*batches, strict=True))
            source = indices[..., 0]
        np.testing.assert_array_equal(source, expected_source)
        assert actual.dtype == expected.dtype == np.float32 and actual.shape == expected.shape
        for predicate in (np.isnan, np.isposinf, np.isneginf):
            np.testing.assert_array_equal(predicate(actual), predicate(expected))
        np.testing.assert_array_equal(actual[expected_source < 0], 0.)
        np.testing.assert_array_equal(actual[expected[..., 0] == 0], 0.)
        np.testing.assert_array_equal(actual[..., 1:][data['friction'] == 0], 0.)
        finite = np.isfinite(expected)
        ratio = np.zeros_like(expected, dtype=np.float64)
        target = expected[finite].astype(np.float64)
        ratio[finite] = np.abs(actual[finite] - target) / (np.abs(target) + 1.)
        worst = tuple(map(int, np.unravel_index(ratio.argmax(), ratio.shape)))
        summary = f'{level} ratio={ratio[worst]:.10g} fraction={ratio[worst] / LIMIT:.10g} env,slot,axis={worst}'
        assert ratio[worst] <= LIMIT, summary
        return source, actual

    return check


def _data(nenv, old, new):
    old_id = np.tile(np.array(old, np.int64), (nenv, 1))
    new_id = np.tile(np.array(new, np.int64), (nenv, 1))
    basis = np.eye(3, dtype=np.float32)
    return dict(old_id=old_id, old_valid=np.ones_like(old_id, bool), old_frame=np.tile(basis, (nenv, len(old), 1, 1)),
                old_impulse=np.tile(np.array([10, 6, -8], np.float32), (nenv, len(old), 1)), new_id=new_id,
                new_valid=np.ones_like(new_id, bool), new_frame=np.tile(basis, (nenv, len(new), 1, 1)),
                friction=np.full(new_id.shape, .5, np.float32))


@pytest.mark.simulator
@pytest.mark.parametrize('old,new,winners', [
    ([1, 2, 3], [3, 1, 2], [2, 0, 1]),
    ([1, 2, 3], [4, 5, 6], [-1, -1, -1]),
    ([7, 7, 8, 7], [7, 8, 7, 7, 8], [0, 2, -1, -1, -1]),
    ([0, -1, 2**31, -2**63], [-2**63, 2**31, -1, 0], [3, 2, 1, 0]),
    ([2**54, 2**54 + 1, 1], [1, 2**54 + 1], [2, 1]),
])
def test_claim(run, old, new, winners):
    data = _data(1, old, new)
    data['old_impulse'][0, :, 0] = np.arange(1, len(old) + 1)
    source, impulse = run(data)
    np.testing.assert_array_equal(source, [winners])
    np.testing.assert_array_equal(impulse[0, :, 0], np.array(winners) + 1)


@pytest.mark.simulator
@pytest.mark.parametrize('old,new,seed,mu,expected', [
    (0, 1, [10, 6, -8], .5, [10, -4, -3]),
    (1, 0, [4, 1, 2], 1, [4, -2, 1]),
    (1, 2, [4, 1, -2], 3, [2, 1, 4]),
    (0, 2, [8, 5, 6], 1, [5, 3, 4]),
    (0, 2, [4, -2, 1], 3, [0, 0, 0]),
    (0, 2, [4, 0, 1], 3, [0, 0, 0]),
    (0, 0, [10, 3, 4], .5, [10, 3, 4]),
    (0, 0, [10, 3, 4], 0, [10, 0, 0]),
    (0, 1, [0, 0, 0], 1, [0, 0, 0]),
])
def test_kernel_transfer(run, old, new, seed, mu, expected):
    frames = (np.eye(3), [[1, 0, 0], [0, 0, 1], [0, -1, 0]], [[0, 1, 0], [0, 0, 1], [1, 0, 0]])
    data = _data(1, [0], [0])
    data['old_frame'][:] = frames[old]
    data['new_frame'][:] = frames[new]
    data['old_impulse'][:] = seed
    data['friction'][:] = mu
    _, impulse = run(data)
    np.testing.assert_allclose(impulse[0, 0], expected, rtol=LIMIT, atol=LIMIT)


@pytest.mark.simulator
def test_bad_environment_isolation(run):
    data = _data(7, [1, 2], [2, 1])
    data['new_frame'][3, 0, 0, 0] = np.inf
    data['old_impulse'][5, 0, 0] = np.nan
    _, impulse = run(data)
    np.testing.assert_array_equal(np.flatnonzero(~np.isfinite(impulse).all(axis=(1, 2))), [3, 5])


@pytest.mark.simulator
def test_retire_and_reuse(run):
    data = _data(7, [7, 7, 8], [7, 7, 9])
    data['old_valid'][:, 0] = data['new_valid'][:, 0] = False
    data['old_impulse'][:, 0] = np.inf
    data['new_frame'][:, 0] = np.nan
    data['friction'][:, 0] = np.nan
    source, impulse = run(data)
    np.testing.assert_array_equal(source, np.tile([-1, 1, -1], (7, 1)))
    data['old_id'], data['new_id'] = data['new_id'], data['old_id']
    data['old_impulse'] = impulse
    source, impulse = run(data)
    np.testing.assert_array_equal(source[:, 2], -1)
    np.testing.assert_array_equal(impulse[:, 2], 0)


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('seed', [122, 1402, 3122])
def test_mixed(run, nenv, seed):
    rng = np.random.default_rng(seed)
    data = _data(nenv, [0, 1, 2, 3], [1, 2, 1, 3, 4])
    for prefix in ('old', 'new'):
        ids = data[prefix + '_id']
        ids[:] = rng.permuted(ids, axis=1)
        valid = data[prefix + '_valid']
        valid[:] = rng.random(ids.shape) > .2
        valid[-1] = True
        frame = data[prefix + '_frame']
        frame[:] = np.linalg.qr(rng.normal(size=frame.shape))[0]
        frame[..., 2, :] = np.cross(frame[..., 0, :], frame[..., 1, :])
        frame[~valid] = np.nan
    data['old_impulse'][:] = rng.normal(size=data['old_impulse'].shape)
    data['old_impulse'][..., 0] = rng.uniform(.25, 4., data['old_id'].shape)
    data['friction'][:] = rng.uniform(0, 2, data['new_id'].shape)
    if nenv > 1:
        data['new_id'][0] += 100
        data['old_valid'][1] = False
        data['old_impulse'][2] = np.nan
        data['old_valid'][2] = data['new_valid'][2] = True
    source, _ = run(data)
    assert (source[-1] >= 0).sum() == 3
