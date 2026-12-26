"""Compare ring reads with chronological searches in independent write logs.

Check runtime history reads against the reference on both simulation levels.
"""

import subprocess
from bisect import bisect_left, bisect_right
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.sensors.observation.observation_time_view.reference import observation_time_view
from neuron_sim.sensors.observation.observation_time_view.reference import observation_time_view as reference
from tests.support import compiled
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _history(dtype, nenv, capacity, channels):
    shape = (nenv, capacity, channels)
    return dict(
        ring=np.full(shape, np.nan, dtype),
        time=np.full(shape, np.nan, dtype),
        sample_id=np.full(shape, -1, np.int64),
        episode_id=np.zeros(shape, np.int32),
        valid=np.zeros(shape, bool),
        cursor=np.zeros((nenv, channels), np.uint16),
        current_episode=np.zeros(nenv, np.int64),
        query_time=np.zeros(nenv, dtype),
        linear=np.arange(channels) % 2 == 0,
    )


@pytest.mark.parametrize(
    "query,left,right,age,stale,values",
    [
        (0, -1, 2, np.inf, False, [-9, -9]),
        (1, 2, 2, 0, False, [3, 3]),
        (2, 2, 0, 1, False, [5, 3]),
        (3, 2, 0, 2, False, [7, 3]),
        (4, 2, 0, 3, True, [-9, -9]),
        (5, 0, 0, 0, False, [11, 11]),
        (6, 0, -1, 1, False, [-9, 11]),
        (8, 0, -1, 3, True, [-9, -9]),
    ],
)
def test_wrapped_neighbors(dtype, query, left, right, age, stale, values):
    data = _history(dtype, 1, 5, 2)
    data["time"][0] = np.array([5, 2, 1, 5, 3])[:, None]
    data["ring"][0] = np.array([11, 99, 3, 55, 88])[:, None]
    ids = [17, 18, 80, 90, 12]
    data["sample_id"][0] = np.array(ids)[:, None]
    data["cursor"][:] = 2
    data["valid"][:] = True
    data["valid"][:, 1] = False
    data["episode_id"][:, 4] = -1
    data["query_time"][:] = query
    result = observation_time_view(**data, max_age=2, fill_value=-9)
    assert_array_equal(result.view, [values])
    assert_array_equal(result.valid, np.array([values]) != -9)
    assert_array_equal(result.age, age)
    assert_array_equal(result.stale, stale)
    assert_array_equal(result.left_index, left)
    assert_array_equal(result.right_index, right)
    assert_array_equal(result.left_id, ids[left] if left >= 0 else -1)
    assert_array_equal(result.right_id, ids[right] if right >= 0 else -1)


def test_fractional_clock_boundary(dtype):
    data = _history(dtype, 1, 2, 3)
    data["valid"][:] = True
    data["sample_id"][:] = [[[20, 22, 24], [21, 23, 25]]]
    data["time"][:] = [[[10.125, 10.25, 10.125], [10.625, 10.5, 10.625]]]
    data["ring"][:] = [[[2, 6, 8], [14, 22, 40]]]
    data["query_time"][:] = 10.375
    limits = np.array([0.25, 0.125, np.nextafter(dtype(0.25), dtype(0))], dtype)
    result = observation_time_view(**data, max_age=limits)
    assert_array_equal(result.age, [[0.25, 0.125, 0.25]])
    assert_array_equal(result.view, [[8, 6, 0]])
    assert_array_equal(result.stale, [[False, False, True]])
    assert_array_equal(result.valid, [[True, True, False]])


def test_reset_before_new_samples(dtype):
    data = _history(dtype, 2, 2, 2)
    data["valid"][:] = True
    data["sample_id"][:] = [[[41], [42]]]
    data["time"][:] = [[[0], [2]]]
    data["ring"][:] = [[[4], [8]]]
    data["query_time"][:] = 1
    data["current_episode"][0] += 1
    empty = observation_time_view(**data, max_age=0)
    assert_array_equal(empty.left_id, [[-1, -1], [41, 41]])
    assert_array_equal(empty.right_id, [[-1, -1], [42, 42]])
    assert_array_equal(empty.stale, [[False, False], [True, True]])
    data["episode_id"][0, 0] = 1
    data["ring"][0, 0] = 20
    data["cursor"][0] = 1
    result = observation_time_view(**data)
    assert_array_equal(result.right_index, [[-1, -1], [1, 1]])
    assert_array_equal(result.view, [[0, 20], [6, 4]])
    assert_array_equal(result.valid, [[False, True], [True, True]])


def _reference(log, capacity, episode, query, linear, limit):
    samples = {}
    for number, (generation, stamp, value, identity, good) in enumerate(log):
        if number < len(log) - capacity or generation != episode or not good:
            continue
        if np.isfinite(stamp) and np.isfinite(value):
            samples[stamp] = (identity, number % capacity, value)
    times = sorted(samples)
    start = bisect_right(times, query) - 1
    end = bisect_left(times, query)
    missing = (-1, -1, None)
    left_id, left_slot, before = samples[times[start]] if start >= 0 else missing
    right_id, right_slot, after = samples[times[end]] if end < len(times) else missing
    age = query - times[start] if start >= 0 else np.inf
    stale = start >= 0 and age > limit
    value = -7
    usable = False
    if before is not None and not stale:
        if not linear or age == 0:
            value = before
            usable = True
        elif after is not None:
            value = before + (after - before) * age / (times[end] - times[start])
            usable = True
    return value, left_id, right_id, left_slot, right_slot, age, usable, stale


@pytest.mark.parametrize("nenv", [1, 7, 129])
@pytest.mark.parametrize("capacity", [1, 3, 8])
def test_independent_streams(dtype, nenv, capacity, record_property):
    rng = np.random.default_rng(652 + capacity + nenv)
    channels = 4
    data = _history(dtype, nenv, capacity, channels)
    logs = [[[] for channel in range(channels)] for env in range(nenv)]
    limits = np.array([np.inf, 0, 2, 4], dtype)
    peak = 0.0
    for step in range(4 * capacity + 5):
        data["current_episode"] += (np.arange(nenv) + step) % 13 == 9
        data["query_time"][:] = rng.integers(-4, 20, nenv) / 2
        expected = []
        for env, streams in enumerate(logs):
            episode = data["current_episode"][env]
            for channel, log in enumerate(streams):
                if rng.random() < 0.8:
                    slot = len(log) % capacity
                    stamp = float(rng.integers(-1, 10))
                    value = float(dtype(rng.uniform(-3, 3)))
                    good = rng.random() > 0.15
                    if rng.random() < 0.05:
                        value = np.nan
                    if rng.random() < 0.05:
                        stamp = np.inf
                    identity = 2**34 + len(log) * 1000 + env * channels + channel
                    log.append((episode, stamp, value, identity, good))
                    for key, item in zip(("episode_id", "time", "ring", "sample_id", "valid"), log[-1], strict=True):
                        data[key][env, slot, channel] = item
                    data["cursor"][env, channel] = len(log) % capacity
                expected.append(
                    _reference(
                        log,
                        capacity,
                        episode,
                        float(data["query_time"][env]),
                        data["linear"][channel],
                        float(limits[channel]),
                    )
                )
        saved = {name: array.copy() for name, array in data.items()}
        with np.errstate(all="raise"):
            result = observation_time_view(**data, max_age=limits, fill_value=-7)
        for name, array in saved.items():
            assert_array_equal(data[name], array)
        for actual, column, kind in zip(result, zip(*expected, strict=True), "fiiiifbb", strict=True):
            assert actual.shape == (nenv, channels)
            assert actual.dtype.kind == kind
            if kind == "f":
                assert actual.dtype == dtype
            target = np.array(column).reshape(actual.shape)
            if actual is not result.view:
                assert_array_equal(actual, target)
                continue
            mix = result.valid & data["linear"] & (result.left_index != result.right_index)
            assert_array_equal(actual[~mix], target[~mix])
            ratio = abs(actual - target) / (16 * np.finfo(dtype).eps * (abs(target) + 1))
            assert np.all(ratio <= 1)
            peak = max(peak, ratio.max())
    record_property("max_error_ratio", float(peak))


def test_no_channels(dtype):
    result = observation_time_view(**_history(dtype, 7, 2, 0))
    assert all(field.shape == (7, 0) for field in result)


@pytest.mark.parametrize(
    "name,bad",
    [
        ("cursor", np.array([[2, 0]])),
        ("max_age", -1),
        ("max_age", np.nan),
        ("linear", [True]),
        ("current_episode", np.array([0.0])),
        ("valid", np.ones((1, 2, 2), bool)),
    ],
)
def test_bad_history(name, bad):
    data = _history(np.float32, 1, 2, 2)
    data[name] = bad
    with pytest.raises(ValueError):
        observation_time_view(**data)


def _compile(program, initial, folder):
    from nki import _config
    from neuron_sim.runtime import conv as _conv
    compiler = compiled.namespace()
    with _config.neuron_cc_flags("--internal-print-after=coloring_allocator_sb,hbm_usage"):
        neff, first = compiler["compile_trn2"](program.function, *initial, artifacts_dir=str(folder),
                                               simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    log = (folder / "log-neuron-cc.txt").read_text()
    assert "--target trn2" in log and "--lnc 1" in log and "bir_sim finished" in log
    stats = resources(folder)
    assert 0 < stats["sbuf_bytes_per_partition"] <= program.sbuf_peak <= _conv.CAPACITY
    assert stats["instructions"]["DMA"] == program.instructions["DMA"]
    work = folder / "sg00"
    graph, = work.glob("bir_debug.*after-hbm_usage*.json")
    package = Path(find_spec("neuronxcc").origin).parent
    driver = package / "starfish/bin/walrus_driver"
    paths = [work / f"value_output_{index}-birsim.npy" for index in range(len(program.writes))]

    def replay(batch):
        for name, value in zip(program.reads, batch, strict=True):
            np.save(work / f"{name}.npy", value)
        for path in paths:
            path.unlink()
        subprocess.run([driver, "-i", graph, "--pass=bir_sim", "--enable-birsim=true", "--mem-mode=physical",
                        "--enable-check-outputs=false", f"--program-dir={folder}",
                        f"--act-root-json={package / 'pwp/pwp_bin_trainium/act_info.json'}"],
                       cwd=work, check=True, timeout=60, capture_output=True)
        return tuple(np.load(path) for path in paths)

    for actual, expected in zip(replay(initial), first, strict=True):
        assert_array_equal(actual, expected, strict=True)
    return replay


@pytest.fixture(scope="module", params=["nki", "trn2"])
def execute(request, tmp_path_factory):
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.sensors.observation.observation_time_view import kernel as device
    models = {}
    compiled = {}

    def run(frame):
        layout, data = device.prepare(**frame)
        model = models.setdefault(layout, layout)
        if request.param == "nki":
            with _testing.simulator_only():
                result, info = _conv.run_segment(model, data, device.BINDING.segment)
            assert info["executed"] == "simulator"
            return device.unpack(result)
        if model not in compiled:
            program = device.build(model)
            folder = tmp_path_factory.mktemp("view")
            compiled[model] = program, _compile(program, next(program.batches(data)), folder)
        program, replay = compiled[model]
        batches = [replay(batch) for batch in program.batches(data)]
        assert len(batches) == (data.nenv + 127) // 128
        changes = {}
        for name, parts in zip(program.writes, zip(*batches, strict=True), strict=True):
            host = getattr(data, name)
            for output in parts:
                assert output.shape == (128, 1, model.channels, 4 if name.endswith("_id") else 1)
                assert output.dtype == (np.float32 if host.dtype == np.float32 else np.int32)
                if host.dtype == bool:
                    assert np.isin(output, [0, 1]).all()
                if name.endswith("_id"):
                    assert ((output >= 0) & (output <= 65535)).all()
            changes[name] = np.concatenate(parts)[:data.nenv].reshape(host.shape).astype(host.dtype)
        return device.unpack(data.replace(**changes))

    return run


def _check(execute, frame):
    expected = reference(**frame)
    actual = execute(frame)
    assert actual._fields == expected._fields
    for name in expected._fields:
        if name != "view":
            assert_array_equal(getattr(actual, name), getattr(expected, name), strict=True)
    assert actual.view.dtype == expected.view.dtype == np.float32
    mix = expected.valid & frame["linear"] & (expected.left_index != expected.right_index)
    assert_array_equal(actual.view[~mix].view(np.uint32), expected.view[~mix].view(np.uint32))
    target = expected.view[mix].astype(np.float64)
    error = abs(actual.view[mix] - target)
    ratio = error / (16 * np.finfo(np.float32).eps * (abs(target) + 1))
    assert np.all(ratio <= 1)
    return actual


def _frame(nenv, capacity=5):
    shape = nenv, capacity, 4
    env, slot, channel = np.indices(shape)
    generation = np.arange(nenv, dtype=np.int64) - 2**52
    return dict(ring=(3 * slot + channel - env % 9).astype(np.float32),
                time=(slot * (channel + 1)).astype(np.float32),
                sample_id=2**60 + env * 1024 + (capacity - slot) * 65537 + channel,
                episode_id=np.broadcast_to(generation[:, None, None], shape).copy(),
                valid=np.ones(shape, bool), cursor=np.zeros((nenv, 4), np.uint16),
                current_episode=generation, query_time=np.zeros(nenv, np.float32),
                linear=np.array([True, False, True, False]), max_age=np.inf, fill_value=-17.5)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize("query", [-1, 0, .125, 1, 2.5, 3, 4, 5, 6, 12, 17])
def test_channel_clocks(execute, query):
    frame = _frame(1)
    frame["query_time"][:] = query
    frame["max_age"] = np.array([1, 0, 2, np.inf], np.float32)
    _check(execute, frame)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize("nenv", [1, 7, 129])
def test_runtime_wrap(execute, nenv):
    frame = _frame(nenv)
    frame["time"][:] = np.array([5, 2, 1, 5, 3])[:, None]
    frame["valid"][:, 1] = False
    frame["episode_id"][:, 4] += 1
    frame["sample_id"][:, 0, 0] = 2**63 - 1
    for query, cursor in [(5, 2), (5, 0), (2.25, 0), (2.25, 1)]:
        frame["query_time"][:] = query
        frame["cursor"][:] = (np.arange(nenv)[:, None] + np.arange(4) + cursor) % 5
        actual = _check(execute, frame)
        assert actual.right_index[0, 0] == (3 if cursor == 0 else 0)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize("bit", [0, 16, 32, 48])
def test_generation_switch(execute, bit):
    frame = _frame(7)
    frame["query_time"][:] = 1.5
    frame["current_episode"][::2] ^= 1 << bit
    reset = _check(execute, frame)
    assert not reset.valid[::2].any()
    assert reset.valid[1::2].all()
    frame["episode_id"][::2, 0] = frame["current_episode"][::2, None]
    frame["cursor"][::2] = 1
    partial = _check(execute, frame)
    assert_array_equal(partial.valid[0], [False, True, False, True])


@pytest.mark.simulator
@pytest.mark.compiled
def test_nonfinite_and_missing(execute):
    frame = _frame(7)
    frame["query_time"][:] = 2
    frame["valid"][0] = False
    frame["sample_id"][0] = -1
    frame["ring"][1:, 2, 0] = np.nan
    frame["time"][1:, 1, 1] = np.inf
    frame["ring"][1:, 0, 2] = -np.inf
    frame["time"][1:, :, 3] = np.nan
    frame["max_age"] = 1
    _check(execute, frame)


@pytest.mark.simulator
@pytest.mark.compiled
def test_strict_expiry(execute):
    frame = _frame(1)
    frame["query_time"][:] = .25
    frame["max_age"] = np.array([.25, .25, np.nextafter(np.float32(.25), np.float32(0)), 0], np.float32)
    assert_array_equal(_check(execute, frame).stale, [[False, False, True, True]])


@pytest.mark.simulator
@pytest.mark.compiled
def test_runtime_policy(execute):
    frame = _frame(7)
    frame["query_time"][:] = [.5, 1.25, 3.75, 5, 9, 14, 20]
    frame["ring"][:, 0] = -0.
    _check(execute, frame)
    frame["linear"] = ~frame["linear"]
    frame["fill_value"] = 31.25
    frame["max_age"] = 2
    _check(execute, frame)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize("capacity", [1, 5, 11])
def test_mixed_batches(execute, capacity):
    frame = _frame(129, capacity)
    rng = np.random.default_rng(705 + capacity)
    shape = frame["ring"].shape
    frame["ring"][:] = rng.uniform(-3, 3, shape)
    frame["time"][:] = rng.integers(-5, 12, shape) / 4
    frame["valid"][:] = rng.random(shape) > .2
    frame["episode_id"] += rng.random(shape) < .15
    frame["cursor"][:] = rng.integers(capacity, size=(129, 4))
    frame["query_time"][:] = rng.integers(-14, 25, 129) / 8
    frame["max_age"] = np.array([np.inf, 0, 1, .5], np.float32)
    _check(execute, frame)
