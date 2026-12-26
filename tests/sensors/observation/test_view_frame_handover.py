"""Independent homogeneous-matrix replay of synchronized pose observations.

Replay independent device and float32 histories through changing observations.
"""

import subprocess
from importlib.util import find_spec
from pathlib import Path

import mujoco
import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.sensors.observation.view_frame_handover.reference import view_frame_handover
from neuron_sim.sensors.observation.view_frame_handover.reference import view_frame_handover as reference
from tests.support import compiled as compiled_support
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _matrix(pose):
    result = np.eye(4)
    rotation = np.empty(9)
    quat = pose[3:].astype(np.float64)
    mujoco.mju_normalize4(quat)
    mujoco.mju_quat2Mat(rotation, quat)
    result[:3, :3] = rotation.reshape(3, 3)
    result[:3, 3] = pose[:3]
    return result


def _check(actual, expected):
    matrix = _matrix(actual)
    bound = 16 * np.finfo(actual.dtype).eps
    ratio = np.max(np.abs(matrix - expected) / (1 + np.abs(expected))) / bound
    norm_ratio = abs(np.linalg.norm(actual[3:].astype(np.float64)) - 1) / (2 * bound)
    assert max(ratio, norm_ratio) <= 1
    return max(ratio, norm_ratio)


def _poses(dtype, size, step):
    env = np.arange(size)[:, None] + 1
    slot = np.arange(4)[None, :] + 1
    phase = env * .13 + slot * .71 + step * slot * .09
    pos = np.stack([np.sin(phase), np.cos(phase), np.sin(phase * .7)], axis=-1) * .4
    quat = np.stack([np.cos(phase), np.sin(phase), np.cos(phase * .6), np.sin(phase * .3)], axis=-1)
    quat /= np.linalg.norm(quat, axis=-1, keepdims=True)
    poses = np.concatenate([pos, quat], axis=-1).astype(dtype)
    return poses[:, :3], poses[:, 3]


@pytest.mark.parametrize('size', [1, 7, 129])
@pytest.mark.parametrize('masks', [
    [7, 7, 7, 7, 7, 7, 7],
    [1, 3, 3, 2, 6, 4, 5],
    [0, 7, 0, 0, 4, 4, 0, 2],
    [1, 1, 2, 4, 0, 4, 4],
], ids=['switch', 'last_common', 'outage', 'no_overlap'])
def test_trajectory(dtype, size, masks):
    history = [[] for _ in range(size)]
    transform = np.tile(np.eye(4), (size, 1, 1))
    view, relative = transform.copy(), transform.copy()
    previous = np.full(size, -1)
    state = None
    peak = 0
    for step, mask in enumerate(masks):
        frames, target = _poses(dtype, size, step)
        order = (np.arange(size)[:, None] + np.arange(3) + step) % 3
        valid = (mask & (1 << ((np.arange(3) + np.arange(size)[:, None]) % 3))) != 0
        frames[~valid] = np.nan
        reset = [128, 2] if size == 129 and step == 3 else []
        for field in (frames, target, valid, order, *(state or ())):
            field.flags.writeable = False
        result = view_frame_handover(frames, target, valid, order, state=state, reset_ids=reset)
        assert result.relative.dtype == result.compensation.dtype == dtype
        assert result.relative.shape == result.compensation.shape == (size, 7)
        assert_array_equal(result.valid, valid.any(axis=1))
        for env in range(size):
            if env in reset:
                previous[env] = -1
                history[env].clear()
                transform[env] = view[env] = relative[env] = np.eye(4)
            sample = {index: _matrix(frames[env, index]) for index in np.flatnonzero(valid[env])}
            chosen = next((index for index in order[env] if index in sample), -1)
            assert result.source[env] == chosen
            old = previous[env]
            history[env].append(sample)
            if chosen != -1:
                if old != -1 and chosen != old:
                    for pair in reversed(history[env]):
                        if old in pair and chosen in pair:
                            transform[env] = transform[env] @ np.linalg.inv(pair[old]) @ pair[chosen]
                            break
                    else:
                        transform[env] = view[env] @ sample[chosen]
                    history[env] = [sample]
                view[env] = transform[env] @ np.linalg.inv(sample[chosen])
                relative[env] = view[env] @ _matrix(target[env])
                previous[env] = chosen
            elif state is not None and env not in reset:
                for actual, held in zip(result.state, state, strict=True):
                    assert_array_equal(actual[env], held[env])
            if old == -1:
                assert_array_equal(result.compensation[env], [0, 0, 0, 1, 0, 0, 0])
            elif old == chosen:
                assert_array_equal(result.compensation[env], state.compensation[env])
            peak = max(peak, _check(result.compensation[env], transform[env]),
                       _check(result.relative[env], relative[env]))
        state = result.state


def test_switch_preserves_motion(dtype):
    frames = np.zeros((1, 3, 7), dtype)
    frames[..., 3] = 1
    target = frames[:, 0].copy()
    valid = np.ones((1, 3), bool)
    initial = view_frame_handover(frames, target, valid, [0, 1, 2])
    frames[0, :, 0] = [2, 10, 30]
    target[0, 0] = 5
    switched = view_frame_handover(frames, target, valid, [1, 2, 0], state=initial.state)
    assert_array_equal(switched.compensation[0], [8, 0, 0, 1, 0, 0, 0])
    assert_array_equal(switched.relative[0], [3, 0, 0, 1, 0, 0, 0])
    frames[0, 1, 0] += 1
    frames[0, 1, 3] = -1
    moved = view_frame_handover(frames, target, valid, [1, 2, 0], state=switched.state)
    assert_array_equal(moved.relative[0], [2, 0, 0, 1, 0, 0, 0])


def test_last_common_sample_expires_on_switch(dtype):
    frames = np.zeros((1, 3, 7), dtype)
    frames[..., 3] = 1
    target = frames[:, 0].copy()
    state = None
    for positions, compensation, relative in [
        ([2, 10, 20], 0, -2),
        ([4, 13, 25], 0, -4),
        ([6, np.nan, np.nan], 0, -6),
        ([np.nan, 17, np.nan], 9, -8),
        ([np.nan, np.nan, 31], 23, -8),
    ]:
        frames[0, :, 0] = positions
        valid = np.isfinite(frames[..., 0])
        result = view_frame_handover(frames, target, valid, [0, 1, 2], state=state)
        assert result.compensation[0, 0] == compensation
        assert result.relative[0, 0] == relative
        state = result.state


def test_reset_during_outage(dtype):
    frames, target = _poses(dtype, 3, 0)
    valid = np.ones((3, 3), bool)
    start = view_frame_handover(frames, target, valid, [2, 1, 0])
    switched = view_frame_handover(frames, target, valid, [1, 2, 0], state=start.state)
    lost = view_frame_handover(frames, target, ~valid, [0, 1, 2], state=switched.state, reset_ids=[2, 0])
    assert_array_equal(lost.source, [-1, -1, -1])
    assert_array_equal(lost.state.anchor, [-1, 1, -1])
    assert_array_equal(lost.relative[[2, 0]], np.tile([0, 0, 0, 1, 0, 0, 0], (2, 1)))
    assert_array_equal(lost.relative[1], switched.relative[1])
    resumed = view_frame_handover(frames, target, valid, [0, 1, 2], state=lost.state)
    fresh = view_frame_handover(frames, target, valid, [0, 1, 2])
    for actual, expected in zip(resumed.state, fresh.state, strict=True):
        assert_array_equal(actual[[0, 2]], expected[[0, 2]])


def test_empty_batch(dtype):
    frames, target = _poses(dtype, 0, 0)
    result = view_frame_handover(frames, target, np.empty((0, 3), bool), [1, 2, 0])
    assert result.source.shape == (0,)
    assert result.relative.shape == (0, 7)


def test_bad_indices(dtype):
    frames, target = _poses(dtype, 2, 0)
    valid = np.ones((2, 3), bool)
    for order in ([0, 0, 2], [0, 1, 3], [-1, 0, 1]):
        with pytest.raises(ValueError, match='priority'):
            view_frame_handover(frames, target, valid, order)
    for ids in ([-1], [2]):
        with pytest.raises(IndexError, match='reset_ids'):
            view_frame_handover(frames, target, valid, [0, 1, 2], reset_ids=ids)


def _compiled(program, folder):
    from nki import _config

    from neuron_sim.runtime import conv as _conv

    compiler = compiled_support.namespace()
    work = folder / 'sg00'
    package = Path(find_spec('neuronxcc').origin).parent
    driver = package / 'starfish/bin/walrus_driver'
    tables = package / 'pwp/pwp_bin_trainium/act_info.json'
    outputs = [work / f'value_output_{index}-birsim.npy' for index in range(len(program.writes))]
    graph = None

    def launch(*batch):
        nonlocal graph
        if graph is None:
            with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
                neff, result = compiler['compile_trn2'](program.function, *batch, artifacts_dir=str(folder),
                                                        simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
            report = resources(folder)
            assert 0 < report['sbuf_bytes_per_partition'] <= program.sbuf_peak <= _conv.CAPACITY
            assert report['instructions']['DMA'] == program.instructions['DMA']
            graph, = work.glob('bir_debug.*after-hbm_usage*.json')
            return result
        for name, value in zip(program.reads, batch, strict=True):
            np.save(work / f'{name}.npy', value)
        for path in outputs:
            path.unlink()
        subprocess.run([driver, '-i', graph, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                        '--enable-check-outputs=false', f'--program-dir={folder}', f'--act-root-json={tables}'],
                       cwd=work, check=True)
        return tuple(np.load(path) for path in outputs)

    return launch


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def run(request, tmp_path_factory):
    from neuron_sim.sensors.observation.view_frame_handover import kernel as device
    from tests.support import kernel_contract_checks as _testing

    program = device.build(3)
    compiled = request.param == 'trn2'
    launch = _compiled(program, tmp_path_factory.mktemp('handover')) if compiled else program.simulate_batch

    def checked(*batch):
        outputs = launch(*batch)
        for name, value in zip(program.writes, outputs, strict=True):
            if name in ('valid', 'known'):
                assert value.dtype == np.int32 and np.isin(value, [0, 1]).all()
            elif name in ('source', 'anchor'):
                assert value.dtype == np.int32
            else:
                assert value.dtype == np.float32
        return outputs

    program.simulate_batch = checked

    def advance(*args, **kwargs):
        if compiled:
            return device.view_frame_handover(*args, kernel=program, **kwargs)
        with _testing.simulator_only():
            return device.view_frame_handover(*args, kernel=program, **kwargs)

    return advance


def _compare(actual, expected):
    from neuron_sim.sensors.observation.view_frame_handover import kernel as device

    peak = (0., '', 0)
    for name in device.BINDING.writes:
        value = getattr(actual if name in ('source', 'valid') else actual.state, name)
        target = getattr(expected if name in ('source', 'valid') else expected.state, name)
        assert value.shape == target.shape and value.dtype == target.dtype
        if value.dtype != np.float32:
            np.testing.assert_array_equal(value, target)
        else:
            bound = 16 * np.finfo(np.float32).eps * (1 + abs(target.astype(float)))
            error = abs(value.astype(float) - target) / bound
            index = np.unravel_index(error.argmax(), error.shape)
            assert error[index] <= 1, (name, index, value[index], target[index], error[index])
            peak = max(peak, (float(error[index]), name, int(index[0])))
    np.testing.assert_array_equal(actual.relative, actual.state.relative)
    np.testing.assert_array_equal(actual.compensation, actual.state.compensation)
    return peak


@pytest.mark.parametrize('size', [1, 7, 129])
@pytest.mark.parametrize('scenario,masks', [
    ('switch', [7, 7, 7, 7, 7, 7]),
    ('cached', [3, 1, 1, 2, 6, 4]),
    ('disjoint', [1, 2, 4, 1, 1]),
    ('outage', [0, 7, 0, 0, 4, 4, 0, 2]),
    ('reset', [7, 6, 0, 4, 3]),
    ('reset_active', [1, 7, 6, 2, 1]),
    ('hemisphere', [1, 1, 1, 1]),
    ('stale_bridge', [7, 3, 2, 4, 6, 1]),
    ('mixed', [7, 5, 2, 3, 6]),
])
def test_history(run, size, scenario, masks):
    rows = np.arange(size)[:, None]
    slots = np.arange(3)
    actual = expected = None
    peak = (0., '', 0)
    for step, mask in enumerate(masks):
        frames, target = _poses(np.float32, size, step)
        visible = (mask & (1 << ((slots - rows) % 3))) != 0
        order = (slots + rows + step) % 3
        if scenario == 'mixed':
            visible[(rows[:, 0] + step) % 3 == 1] = False
            target[~visible.any(axis=1)] = np.nan
        if scenario == 'hemisphere':
            target[:, 3:] *= (-1) ** step
            order = slots[::-1]
        frames[~visible] = np.nan
        reset = [0, size - 1] if scenario.startswith('reset') and step == 2 else []
        previous = actual.state if actual else None
        for array in (frames, target, visible, order, *(previous or ())):
            array.flags.writeable = False
        args = frames, target, visible, order
        expected = reference(*args, state=expected.state if expected else None, reset_ids=reset)
        actual = run(*args, state=previous, reset_ids=reset)
        peak = max(peak, _compare(actual, expected))
        held = ~expected.valid
        held[reset] = False
        if previous:
            for new, old in zip(actual.state, previous, strict=True):
                assert new[held].tobytes() == old[held].tobytes()
        if reset and mask == 0:
            for new, old in zip(actual.state, expected.state, strict=True):
                assert new[reset].tobytes() == old[reset].tobytes()
