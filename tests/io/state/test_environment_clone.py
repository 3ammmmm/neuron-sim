"""Exercise identical snapshot and rejection cases on both execution backends.

Check every destination against frozen, independent row snapshots.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.io.state.environment_clone.reference import environment_clone as numpy_ref
from neuron_sim.io.state.environment_clone.reference import environment_clone
from neuron_sim.types import make_data_class
from tests.support import compiled as _compiled

KERNEL_FIELDS = ('qpos', 'qvel', 'ring', 'valid', 'cursor', 'time', 'act', 'ctrl')
KernelBatch = make_data_class(KERNEL_FIELDS)
KERNEL_INHERIT = ('qpos', 'ring', 'valid', 'act')
KERNEL_RESET = ('qvel', 'cursor', 'time')


def _kernel_batch(size, offset=0):
    rows = np.arange(size, dtype=np.int32) + offset
    time = rows.astype(np.float32) / 8
    pose = time[:, None] + np.arange(4, dtype=np.float32)
    pose[0] = [-0., np.nan, np.inf, -np.inf]
    ring = rows[:, None, None] * 13 + np.arange(6, dtype=np.int32).reshape(2, 3) - 2**30
    return KernelBatch(size, np.float32, pose, -pose[:, :3], ring, rows % 2 == 0, 2**30 + rows, time,
                       np.empty((size, 0), np.float32), np.broadcast_to(time[:, None], (size, 2)))


def _kernel_streams(size):
    rows = np.arange(size, dtype=np.uint32)
    return dict(env_ids=0xffffffff - rows * 3, generation=rows + 0xefffffff,
                counts=rows.astype(np.uint64) + 0xfedcba9876543210)


def _kernel_equal(actual, expected, name):
    assert (actual.shape, actual.dtype) == (expected.shape, expected.dtype), name
    assert actual.tobytes() == expected.tobytes(), name


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def check(request, tmp_path):
    from neuron_sim.io.state.environment_clone import kernel
    from tests.support.kernel_contract_checks import simulator_only

    launches = []

    def compiled(program, *args):
        helper = _compiled.namespace()
        folder = tmp_path / str(len(launches))
        folder.mkdir()
        neff, outputs = helper['compile_trn2'](program.function, *args, artifacts_dir=str(folder),
                                              simulate_compiled=True)
        assert Path(neff).stat().st_size and 0 < program.sbuf_peak <= 212984
        launches.append(program.segment)
        return outputs

    def run(data, src, dst, *, streams=None, template=None, inherit=KERNEL_INHERIT, reset=KERNEL_RESET, error=None):
        if streams is None:
            streams = _kernel_streams(data.nenv)
        if template is None and reset:
            template = _kernel_batch(data.nenv, 301)
        options = dict(**streams, inherit=inherit, reset=reset, template=template)
        inputs = [getattr(batch, key) for batch in (data, template) if batch is not None for key in KERNEL_FIELDS]
        inputs.extend(streams.values())
        before = [value.copy() for value in inputs]
        for value in inputs:
            value.flags.writeable = False

        def execute(launch):
            if error:
                with pytest.raises(error):
                    kernel.environment_clone(data, src, dst, **options, launch=launch)
                return None
            return kernel.environment_clone(data, src, dst, **options, launch=launch)

        previous = len(launches)
        if error:
            with pytest.raises(error):
                numpy_ref(data, src, dst, **options)
        else:
            expected = numpy_ref(data, src, dst, **options)
        if request.param == 'nki':
            with simulator_only():
                actual = execute(None)
        else:
            actual = execute(compiled)
            assert launches[previous:] == ['environment_clone']
        if not error:
            assert actual._fields == expected._fields
            assert (type(actual.data), actual.data.nenv, actual.data.dtype) == (KernelBatch, data.nenv, data.dtype)
            for left, right, names in ((actual.data, expected.data, KERNEL_FIELDS), (actual, expected, actual._fields[1:])):
                for name in names:
                    value = getattr(left, name)
                    _kernel_equal(value, getattr(right, name), name)
                    assert value.flags.writeable and not any(np.shares_memory(value, src) for src in inputs)
        for value, saved in zip(inputs, before, strict=True):
            _kernel_equal(value, saved, 'input')
        return actual

    return run


def test_single_self_carry(check):
    result = check(_kernel_batch(1), [0], [0])
    assert result.generation[0] == 0xf0000000 and result.counts[0] == 0


def test_snapshot_cycle(check):
    data = _kernel_batch(129)
    result = check(data, [0, 128, 127], [128, 127, 0])
    _kernel_equal(result.data.ring[127], data.ring[128], 'old source, not the previous write')


def test_fanout_shared_template(check):
    check(_kernel_batch(7), [0, 0, 0, 4], [2, 3, 4, 1], template=_kernel_batch(1, 93))


def test_full_permutation(check):
    rows = np.arange(133)
    check(_kernel_batch(133), np.roll(rows, 1), rows, inherit=KERNEL_FIELDS, reset=())


def test_empty_mapping(check):
    check(_kernel_batch(7), [], [])


def test_metadata_only(check):
    streams = _kernel_streams(7)
    streams['generation'][6] = 0xffffffff
    check(_kernel_batch(7), [6], [2], streams=streams, inherit=(), reset=())


def test_reset_only(check):
    check(_kernel_batch(7), [5, 6], [0, 3], inherit=(), reset=KERNEL_FIELDS)


def test_conflicting_last_target(check):
    check(_kernel_batch(129), np.arange(130) % 129, [128, *range(128), 128], error=ValueError)


def test_late_overflow_rejects_whole_batch(check):
    streams = _kernel_streams(129)
    streams['generation'][128] = 0xffffffff
    check(_kernel_batch(129), [7, 5, 1], [0, 2, 128], streams=streams, error=OverflowError)


def test_successive_clones(check):
    first = check(_kernel_batch(7), [4, 2], [2, 0])
    streams = {key: getattr(first, key) for key in ('env_ids', 'generation', 'counts')}
    second = check(first.data, [0, 2], [2, 5], streams=streams)
    _kernel_equal(second.data.ring[5], first.data.ring[2], 'new snapshot')
    assert second.generation[2] == first.generation[2] + 1


FIELDS = ("qpos", "qvel", "time", "ring", "cursor", "valid", "ctrl", "act")
Batch = make_data_class(FIELDS)
INHERIT = ("qpos", "ring", "valid", "act")
RESET = ("qvel", "time", "cursor")


def _batch(size, dtype=np.float32, offset=0):
    rows = np.arange(size, dtype=np.int32) + offset
    time = rows.astype(dtype) / 8
    qpos = time[:, None] + np.arange(4, dtype=dtype)
    if size:
        qpos[0] = [-0.0, np.nan, np.inf, -np.inf]
    return Batch(size, dtype, qpos, -qpos[:, :3], time, qpos.reshape(size, 2, 2), rows,
                 rows % 2 == 0, time[:, None] + 17, np.empty((size, 0), dtype))


def _streams(size):
    rows = np.arange(size, dtype=np.uint32)
    return dict(env_ids=901 + rows[::-1] * 3, generation=rows * 7 + 2,
                counts=rows.astype(np.uint64) + 2**48)


def _snapshot(batch):
    frozen = {name: getattr(batch, name).copy() for name in FIELDS}
    for value in frozen.values():
        value.flags.writeable = False
    return frozen


def _equal(actual, expected):
    assert (actual.shape, actual.dtype) == (expected.shape, expected.dtype)
    assert actual.tobytes() == expected.tobytes()


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("size,src,dst", [
    pytest.param(7, [0, 2, 3], [2, 3, 5], id="chain"),
    pytest.param(7, [1, 6], [6, 1], id="swap"),
    pytest.param(7, [4, 0, 2], [0, 2, 4], id="cycle"),
    pytest.param(7, [2, 2, 2], [6, 0, 3], id="fanout"),
    pytest.param(129, [128, 0, 127, 128], [0, 127, 128, 17], id="tail"),
    pytest.param(1, [0], [0], id="self"),
    pytest.param(7, [], [], id="noop"),
    pytest.param(0, [], [], id="empty"),
])
def test_snapshot(dtype, size, src, dst):
    data = _batch(size, dtype)
    template = _batch(size, dtype, 501)
    old, initial = _snapshot(data), _snapshot(template)
    streams = _streams(size)
    before = {name: value.copy() for name, value in streams.items()}
    expected = {name: value.copy() for name, value in old.items()}
    for target, source in zip(dst, src, strict=True):
        for name in INHERIT:
            expected[name][target] = old[name][source]
        for name in RESET:
            expected[name][target] = initial[name][target]
    result = environment_clone(data, src, dst, **streams, inherit=INHERIT, reset=RESET, template=template)
    assert (type(result.data), result.data.nenv, result.data.dtype) == (Batch, size, dtype)
    for name in FIELDS:
        actual = getattr(result.data, name)
        _equal(actual, expected[name])
        _equal(getattr(data, name), old[name])
        _equal(getattr(template, name), initial[name])
        assert actual.flags.writeable
        assert not np.shares_memory(actual, getattr(data, name))
        assert not np.shares_memory(actual, getattr(template, name))
    for name, value in streams.items():
        _equal(value, before[name])
        assert not np.shares_memory(value, getattr(result, name))
    _equal(result.written, np.array([row in dst for row in range(size)], bool))
    _equal(result.env_ids, before["env_ids"])
    _equal(result.generation, np.array([int(value) + (row in dst)
                                        for row, value in enumerate(before["generation"])], np.uint32))
    _equal(result.counts, np.array([0 if row in dst else value
                                    for row, value in enumerate(before["counts"])], np.uint64))


def test_repeated_fanout_uses_fresh_stream_addresses():
    streams = _streams(7)
    data = _batch(7)
    seen = set(zip(streams["env_ids"], streams["generation"], strict=True))
    for step in range(1, 4):
        result = environment_clone(data, [1, 1], [5, 3], **streams, inherit=FIELDS)
        for row in (5, 3):
            address = (result.env_ids[row], result.generation[row])
            assert address == (901 + (6 - row) * 3, row * 7 + 2 + step)
            assert address not in seen and result.counts[row] == 0
            seen.add(address)
            for name in FIELDS:
                _equal(getattr(result.data, name)[row], getattr(data, name)[1])
        result.data.ring[5] = -9
        _equal(result.data.ring[3], data.ring[1])
        data = result.data
        streams = {name: getattr(result, name) for name in streams}


def test_shared_template_and_read_only_history():
    data = _batch(7)
    data = data.replace(ctrl=np.broadcast_to(data.ctrl[:1], data.ctrl.shape))
    template = _batch(1, offset=77)
    result = environment_clone(data, [2, 1], [6, 0], **_streams(7), reset=FIELDS, template=template)
    for name in FIELDS:
        actual = getattr(result.data, name)
        assert actual.flags.writeable
        for row in range(7):
            expected = getattr(template, name)[0] if row in (0, 6) else getattr(data, name)[row]
            _equal(actual[row], expected)


@pytest.mark.parametrize("src,dst,error", [
    ([1, 2], [3, 3], ValueError), ([2, 2], [3, 3], ValueError), ([0], [2, 3], ValueError),
    ([0, -1], [2, 3], IndexError), ([1, 2], [3, 7], IndexError), ([[0]], [1], ValueError),
    ([0, True], [2, 3], ValueError), ([1], [2.0], ValueError),
])
def test_bad_mapping_is_atomic(src, dst, error):
    data = _batch(7)
    old = _snapshot(data)
    streams = _streams(7)
    with pytest.raises(error):
        environment_clone(data, src, dst, **streams, inherit=FIELDS)
    for name in FIELDS:
        _equal(getattr(data, name), old[name])
    for name, value in _streams(7).items():
        _equal(streams[name], value)


@pytest.mark.parametrize("changes", [
    dict(template=_batch(2)), dict(template=_batch(7, np.float64)),
    dict(template=_batch(7).replace(ctrl=np.zeros((7, 2), np.float32))),
    dict(template=_batch(7).replace(cursor=np.zeros(7, np.uint32))),
    dict(template=make_data_class(("time",))(7, np.float32, np.zeros(7, np.float32))),
    dict(template=None), dict(reset=("unknown",)), dict(reset=("qpos",)), dict(inherit=("ctrl", "ctrl")),
    dict(env_ids=np.array([8, 9, 2, 3, 4, 5, 8])), dict(counts=np.zeros((7, 1), np.uint64)),
    dict(generation=[0, 1, 2, 3, 4, 5, -1]), dict(env_ids=[0, 1, 2, 3, 4, 5, 2**32]),
])
def test_incompatible_request_preserves_batch(changes):
    data = _batch(7)
    old = _snapshot(data)
    options = dict(**_streams(7), inherit=("qpos",), reset=("time",), template=_batch(7, offset=41))
    options.update(changes)
    before = {name: np.array(options[name]) for name in _streams(7)}
    with pytest.raises(ValueError):
        environment_clone(data, [1, 2], [4, 6], **options)
    for name in FIELDS:
        _equal(getattr(data, name), old[name])
    for name, value in before.items():
        _equal(np.asarray(options[name]), value)


def test_generation_limit_only_rejects_selected_rows():
    streams = _streams(7)
    streams["generation"][6] = 2**32 - 1
    data = _batch(7)
    old = _snapshot(data)
    with pytest.raises(OverflowError):
        environment_clone(data, [0, 1], [2, 6], **streams, inherit=FIELDS)
    for name in FIELDS:
        _equal(getattr(data, name), old[name])
    result = environment_clone(data, [6], [2], **streams)
    assert result.generation[2] == 17 and result.generation[6] == 2**32 - 1
    for name in FIELDS:
        _equal(getattr(result.data, name), old[name])
