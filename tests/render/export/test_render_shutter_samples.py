"""Compare each physical simulator path with the reference, including retained frame order.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.render.export.render_pose_sample.reference import PoseFrame
from neuron_sim.render.export.render_shutter_samples.reference import render_shutter_samples
from tests.support import compiled as compiled_support
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def compare(name, actual, expected, dtype):
    assert actual.dtype == dtype and actual.shape == expected.shape and actual.flags.c_contiguous
    bound = 16 * np.finfo(dtype).eps * (1 + np.abs(expected))
    ratio = np.max(np.abs(actual.astype(float) - expected) / bound)
    assert ratio <= 1


def trajectory(env, elapsed):
    axes = np.array([[1., 2., -2.], [0., 0., 3.]]) / 3
    origin = np.array([[1., -2., 0.], [-1., .5, 2.]]) + env[..., None, None] / 128
    velocity = np.array([[.5, 1., -.25], [-.75, .5, 1.]])
    pos = origin + elapsed[..., None, None] * velocity
    angle = [.25, -1.] + elapsed[..., None] * np.array([1.25, -.875])
    half = angle[..., None] / 2
    quat = np.concatenate((np.cos(half), np.sin(half) * axes), axis=-1)
    skew = np.cross(np.eye(3), axes[:, None, :])
    turn = angle[..., None, None]
    world = np.broadcast_to(np.eye(4), (*angle.shape, 4, 4)).copy()
    world[..., :3, :3] += np.sin(turn) * skew + (1 - np.cos(turn)) * (skew @ skew)
    world[..., :3, 3] = pos
    return pos, quat, world


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_constant_velocity_and_spin(dtype, nenv):
    env = np.arange(nenv)
    start = 10 + env / 8
    duration = 1 + (env % 3) / 2
    ids = np.broadcast_to([321, 17], (nenv, 2)).copy()
    pos, quat, _ = trajectory(env, np.zeros(nenv))
    previous = PoseFrame(start, ids[:, ::-1], pos[:, ::-1].astype(dtype), quat[:, ::-1].astype(dtype))
    pos, quat, _ = trajectory(env, duration)
    quat[::2, 0] *= -1
    current = PoseFrame(start + duration, ids, pos.astype(dtype), quat.astype(dtype))
    opened = start[:, None] + [-.5, .125, .5]
    closed = start[:, None] + [.5, .875, 2.5]
    fractions = np.array([0., .125, .5, .75, 1.])
    result = render_shutter_samples(current, previous, opened, closed, fractions)
    clocks = np.stack([(1 - part) * opened + part * closed for part in fractions], axis=-1)
    elapsed = np.minimum(np.maximum(clocks - start[:, None, None], 0), duration[:, None, None])
    pos, quat, world = trajectory(env[:, None, None], elapsed)
    np.testing.assert_array_equal(result.time, clocks, strict=True)
    np.testing.assert_array_equal(result.instance_id, ids, strict=True)
    np.testing.assert_array_equal(result.valid, np.ones(pos.shape[:-1], bool), strict=True)
    np.testing.assert_array_equal(result.history_valid, np.ones(ids.shape, bool), strict=True)
    compare('xpos', result.xpos, pos, dtype)
    sign = np.where(np.sum(result.xquat * quat, axis=-1, keepdims=True) < 0, -1, 1)
    compare('xquat', result.xquat, quat * sign, dtype)
    compare('world', result.world, world, dtype)


def frame(dtype, time, ids, positions):
    ids = np.atleast_2d(np.asarray(ids, np.int64))
    pos = np.zeros((*ids.shape, 3), dtype)
    pos[..., 0] = positions
    quat = np.zeros((*ids.shape, 4), dtype)
    quat[..., 0] = 1
    quat[ids < 0] = np.nan
    pos[ids < 0] = np.nan
    return PoseFrame(time, ids, pos, quat)


def test_reorder_birth_removal(dtype):
    old = frame(dtype, 2, [7, 4, 3, -1], [3, 42, -1, 0])
    new = frame(dtype, 4, [3, 9, 7], [1, 15, 7])
    for order in ([0, 1, 2], [2, 0, 1]):
        current = PoseFrame(new.time, *(field[:, order] for field in new[1:]))
        result = render_shutter_samples(current, old, 1, 5, [0, .5, 1])
        expected = np.array([[-1, 15, 3], [0, 15, 5], [1, 15, 7]], dtype)[:, order]
        np.testing.assert_array_equal(result.instance_id, new.instance_id[:, order])
        np.testing.assert_array_equal(result.history_valid, np.array([[True, False, True]])[:, order])
        np.testing.assert_array_equal(result.xpos[0, 0, :, :, 0], expected, strict=True)
        np.testing.assert_array_equal(result.world[0, 0, :, :, 0, 3], expected, strict=True)
        assert result.valid.all()


def test_bad_slots_isolated(dtype):
    ids = np.tile([4, -1, 6, 1, 2, -1], (129, 1))
    old = frame(dtype, 0, ids, np.arange(129)[:, None])
    new = frame(dtype, 1, ids, np.arange(129)[:, None] + 4)
    new.xpos[128, 2, 1] = np.inf
    new.xquat[0, 3] = 0
    old.xquat[64, 4] = np.nan
    with np.errstate(all='raise'):
        result = render_shutter_samples(new, old, [0, .5], [.5, 1], [0., 1.])
    valid = ids >= 0
    valid[128, 2] = valid[0, 3] = False
    history = valid.copy()
    history[64, 4] = False
    mask = np.broadcast_to(valid[:, None, None], (129, 2, 2, 6))
    np.testing.assert_array_equal(result.valid, mask, strict=True)
    np.testing.assert_array_equal(result.history_valid, history, strict=True)
    for field in (result.xpos, result.xquat, result.world):
        assert np.isfinite(field).all()
        np.testing.assert_array_equal(field[~mask], 0)
    expected = np.arange(129)[:, None, None, None] + np.array([[0, 2], [2, 4]])[..., None]
    expected = np.broadcast_to(expected, mask.shape).copy()
    expected[64, :, :, 4] = 68
    np.testing.assert_array_equal(result.xpos[..., 0][mask], expected[mask])


def test_zero_exposure_reset_and_clock_break(dtype):
    ids = np.full((4, 1), 5)
    old = frame(dtype, [0, 0, 1, 2], ids, 2)
    new = frame(dtype, 1, ids, 6)
    result = render_shutter_samples(new, old, [.25, .75], [.25, .75], [0, .5, 1], [False, True, False, False])
    expected = np.array([[3, 5], [6, 6], [6, 6], [6, 6]], dtype)
    np.testing.assert_array_equal(result.xpos[..., 0, 0], np.repeat(expected[..., None], 3, axis=-1))
    np.testing.assert_array_equal(result.history_valid[:, 0], [True, False, False, False])
    assert result.valid.all()


@pytest.mark.parametrize('sign', [-1, 1])
def test_half_turn_and_antipodes(dtype, sign):
    old = frame(dtype, 0, [2, 3], 0)
    new = frame(dtype, 1, [2, 3], 0)
    new.xquat[0] = [[0, 0, sign, 0], [-1, 0, 0, 0]]
    result = render_shutter_samples(new, old, 0, 1, [0, .5, 1])
    compare('half_turn', result.world[0, 0, 1, 0],
            np.array([[0., 0, 1, 0], [0, 1, 0, 0], [-1, 0, 0, 0], [0, 0, 0, 1]]), dtype)
    np.testing.assert_array_equal(result.world[0, 0, :, 1], np.tile(np.eye(4), (3, 1, 1)))


def test_empty_frames(dtype):
    empty = frame(dtype, 0, [], [])
    full = frame(dtype, 1, [4], 8)
    born = render_shutter_samples(full, empty, 0, 1, [.25, .75])
    assert born.valid.all() and not born.history_valid.any()
    np.testing.assert_array_equal(born.xpos[..., 0], 8)
    gone = render_shutter_samples(empty._replace(time=2), full, 1, 2, [.25, .75])
    assert gone.world.shape == (1, 1, 2, 0, 4, 4) and not gone.valid.size


@pytest.mark.parametrize(('opened', 'closed', 'fractions'), [
    ([0, 2], [1, 1], [.5]), (0, np.inf, [0]), (0, 1, [np.nan]), (0, 1, []), (0, 1, [-.1, 1]),
])
def test_invalid_exposure(opened, closed, fractions):
    current = frame(np.float64, 1, [1], 1)
    with pytest.raises(ValueError):
        render_shutter_samples(current, current, opened, closed, fractions)


def test_ambiguous_history():
    with pytest.raises(ValueError, match='duplicate'):
        render_shutter_samples(frame(np.float32, 1, [1], 4), frame(np.float32, 0, [1, 1], 0), 0, 1, [.5])


def _cases(case):
    nenv = {'zero': 1, 'tail': 129, 'empty': 1}.get(case, 7)
    rng = np.random.default_rng(183)
    env = np.arange(nenv)
    start = env / 16
    stop = start + 1 + (env % 3) / 2
    opened = start[:, None] + [-.25, .375]
    closed = start[:, None] + [.75, 2.125]
    fractions = [0., .625, .25, 1.]
    reset = False

    def frame(time, ids):
        keys = np.tile(np.array(ids, np.int64), (nenv, 1))
        return PoseFrame(time, keys, rng.normal(size=(*keys.shape, 3)).astype(np.float32),
                         rng.normal(size=(*keys.shape, 4)).astype(np.float32))

    old = frame(start, [16777216, 8, 16777217, 42, 6])
    new = frame(stop, [16777217, 16777216, 9, 8])
    if case == 'zero':
        opened = closed = .375
    elif case == 'fractional':
        new = frame(stop, [42])
        fractions = [.1, 1 / 3, .9, .1, .7]
        opened, closed = start[:, None] + .03125, [1., 1.125, 1.25]
    elif case == 'sign':
        new.xquat[:, 0] = -old.xquat[:, 2]
        old.xquat[:, 0] = [-1, 0, 0, 0]
        new.xquat[:, 1] = [0, 1, -1, 0]
        old.xquat[:, 1] = [0, 0, 0, -1]
        new.xquat[:, 3] = [0, -1, 0, 0]
        opened, closed = start[:, None], stop[:, None]
    elif case == 'break':
        reset = env % 3 == 0
        stop[1::3] = start[1::3]
        stop[2::3] = start[2::3] - 1
    elif case == 'bad':
        new.instance_id[0, 0] = -1
        new.xpos[1, 2, 0] = np.inf
        new.xquat[2, 1] = 0
        old.xquat[3, 0, 2] = np.nan
        old.xpos[4, 2, 1] = -np.inf
        new.xquat[5, 3, 1] = np.nan
        old.xquat[6, 1] = 0
    elif case == 'tail':
        new.instance_id[128] = [6, 8, 42, -1]
        new.xpos[128, 0] = [3, 5, 7]
        old.instance_id[1::2] = old.instance_id[1::2, ::-1]
    elif case == 'empty':
        old = frame(start, [])
    elif case == 'dynamic':
        yield new, old, opened, closed, fractions, reset
        new = PoseFrame(stop, *(value[:, [3, 1, 0, 2]] for value in new[1:]))
        old = PoseFrame(start, *(value[:, ::-1] for value in old[1:]))
        opened, closed = opened + .125, closed - .25
        fractions = [.875, 0., .375, .5]
    elif case == 'gone':
        new = frame(stop, [])
    else:
        raise AssertionError(case)
    yield new, old, opened, closed, fractions, reset


def _check(actual, args):
    expected = render_shutter_samples(*args)
    assert actual._fields == expected._fields
    for name in expected._fields:
        value, reference = getattr(actual, name), getattr(expected, name)
        assert value.shape == reference.shape and value.dtype == reference.dtype
        if reference.dtype.kind != 'f':
            np.testing.assert_array_equal(value, reference, strict=True, err_msg=name)
            continue
        error = np.abs(value.astype(np.float64) - reference)
        bound = 16 * np.finfo(np.float32).eps * (np.abs(reference.astype(np.float64)) + 1)
        ratio = np.max(error / bound, initial=0.)
        assert ratio <= 1, (name, np.unravel_index(np.argmax(error / bound), value.shape))
    np.testing.assert_array_equal(actual.world[..., :3, 3], actual.xpos)
    np.testing.assert_array_equal(actual.world[..., 3, :], expected.world[..., 3, :])
    np.testing.assert_array_equal(actual.world[~expected.valid], 0.)
    np.testing.assert_array_equal(actual.xquat[~expected.valid], 0.)
    held = ~expected.history_valid[:, None, None, :] | (expected.time[..., None] >= args[0].time[:, None, None, None])
    fixed = held | (expected.time[..., None] <= args[1].time[:, None, None, None])
    np.testing.assert_array_equal(actual.xpos[fixed], expected.xpos[fixed])
    endpoints = np.isin(args[4], [0., 1.])
    np.testing.assert_array_equal(actual.time[..., endpoints], expected.time[..., endpoints])


@pytest.mark.parametrize('backend', [pytest.param('nki', marks=pytest.mark.simulator),
                                     pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case', ['dynamic', 'zero', 'sign', 'break', 'bad', 'tail', 'empty', 'gone', 'fractional'])
def test_shutter(case, backend, tmp_path_factory):
    from nki import _config
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.render.export.render_shutter_samples import kernel as shutter
    spec = None
    for args in _cases(case):
        shape, data = shutter.bind(*args)
        if spec is None:
            spec = shape
            kernel = shutter.build(spec)
        assert shape == spec and shutter.build(spec) is kernel
        assert 0 < kernel.sbuf_peak <= _conv.CAPACITY

        def compiled(*inputs, kernel=kernel):
            folder = tmp_path_factory.mktemp('shutter')
            compile_trn2 = compiled_support.namespace()['compile_trn2']
            with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
                neff, outputs = compile_trn2(kernel.function, *inputs, artifacts_dir=str(folder),
                                             simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
            report = resources(folder)
            assert 0 < report['sbuf_bytes_per_partition'] <= kernel.sbuf_peak
            assert report['instructions']['DMA'] <= kernel.instructions['DMA']
            return outputs

        if backend == 'nki':
            actual, info = _conv.run_segment(spec, data, shutter.BINDING.segment)
            assert info['executed'] == 'simulator'
            assert info['instructions']['DMA'] == 19 * ((data.nenv + 127) // 128)
        else:
            actual = kernel.execute(data, compiled)
        _check(actual, args)
