"""Independent chronological histories for batched delayed actions, then independent state streams compared across NKI and compiled trn2 launches.
"""

from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.actuation.core.action_delay_batch.reference import action_delay_batch
from neuron_sim.actuation.core.action_delay_batch.reference import action_delay_batch as numpy_ref
from tests.support import compiled as compiled_support


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


@pytest.mark.parametrize("nenv,nu", [(1, 1), (7, 3), (129, 8), (5, 0)])
@pytest.mark.parametrize("capacity", [1, 2, 5])
def test_chronological_history(dtype, nenv, nu, capacity):
    rng = np.random.default_rng(42)
    shape = (nenv, nu)
    queue = np.zeros((nenv, capacity, nu), dtype=dtype)
    cursor = np.zeros(nenv, dtype=np.int32)
    delay = np.arange(nenv) % capacity
    delay[-1] = capacity - 1
    disabled = rng.random(shape) < 0.2
    disabled[:, :1] = False
    bounds = np.column_stack((-np.arange(nu) - 2, np.arange(nu) + 3)).astype(dtype)
    histories = [[] for _ in range(nenv)]
    for step in range(4 * capacity + 3):
        reset_ids = []
        if step == capacity + 1:
            reset_ids = list(range(nenv - 1, -1, -2))
        if step == 2 * capacity:
            reset_ids = [0, 0]
        for env in reset_ids:
            histories[env].clear()
        ctrl = rng.normal(size=shape).astype(dtype)
        gain = rng.uniform(-2, 2, shape).astype(dtype)
        bias = rng.normal(size=shape).astype(dtype)
        expected = np.zeros_like(ctrl)
        expected_queue = np.zeros_like(queue)
        expected_cursor = []
        for env, past in enumerate(histories):
            past.append(ctrl[env].copy())
            expected_cursor.append(len(past) % capacity)
            for index, frame in enumerate(past):
                expected_queue[env, index % capacity] = frame
            for actuator in range(nu):
                if disabled[env, actuator]:
                    continue
                source = len(past) - 1 - delay[env]
                raw = past[source][actuator] if source >= 0 else dtype(0)
                value = raw * gain[env, actuator] + bias[env, actuator]
                lower, upper = bounds[actuator]
                expected[env, actuator] = min(upper, max(lower, value))

        inputs = ctrl, queue, cursor, delay, gain, bias, bounds, disabled
        for array in inputs:
            array.flags.writeable = False
        actual, queue, cursor, bad = action_delay_batch(
            *inputs[:7], disabled=disabled, reset_ids=reset_ids,
        )
        assert_array_equal(actual, expected, strict=True)
        assert_array_equal(queue, expected_queue, strict=True)
        assert_array_equal(cursor, expected_cursor)
        assert_array_equal(bad, np.zeros(nenv, bool), strict=True)


def test_sequence_with_distinct_initial_cursors(dtype):
    ctrl = np.arange(1, 25, dtype=dtype).reshape(3, 8, 1)
    queue = -np.arange(1, 10, dtype=dtype).reshape(3, 3, 1)
    cursor = np.array([0, 2, 1], np.uint32)
    delay = np.array([2, 1, 0], np.uint32)
    actual, history, write, bad = action_delay_batch(
        ctrl, queue, cursor, delay, np.ones((3, 1)), np.zeros((3, 1)), [[-30, 30]],
    )
    assert_array_equal(actual[..., 0], [
        [-2, -3, 1, 2, 3, 4, 5, 6],
        [-5, 9, 10, 11, 12, 13, 14, 15],
        [17, 18, 19, 20, 21, 22, 23, 24],
    ])
    assert_array_equal(history[..., 0], [[7, 8, 6], [16, 14, 15], [22, 23, 24]])
    assert_array_equal(write, [2, 1, 0])
    assert_array_equal(bad, np.zeros((3, 8), bool), strict=True)
    assert actual.dtype == history.dtype == dtype


def test_reset_before_write_and_zero_history(dtype):
    ctrl = np.array([[4], [5], [6]], dtype)
    actual, queue, cursor, bad = action_delay_batch(
        ctrl, np.full((3, 3, 1), 9, dtype), np.array([2, 1, 2]), np.array([2, 2, 0]),
        np.ones_like(ctrl), np.ones_like(ctrl), [[-20, 20]], reset_ids=[2, 0],
    )
    assert_array_equal(actual[:, 0], [1, 10, 7])
    assert_array_equal(queue[..., 0], [[4, 0, 0], [9, 5, 9], [6, 0, 0]])
    assert_array_equal(cursor, [1, 2, 1])
    assert not bad.any()


def test_clip_only_after_affine_then_disable(dtype):
    ctrl = np.array([[8, -6, 2, -3, 9]], dtype)
    actual, queue, _, bad = action_delay_batch(
        ctrl, np.zeros((1, 2, 5), dtype), np.array([0]), np.array([0]),
        [[0.25, -0.5, 3, 2, 1]], [[-1, -2, -1, 1, 0]],
        [[-2, 2], [-2, 2], [-2, 3], [-4, 4], [1, 5]], disabled=[False] * 4 + [True],
    )
    assert_array_equal(actual, [[1, 1, 3, -4, 0]])
    assert_array_equal(queue[:, 0], ctrl)
    assert not bad.any()


def test_bad_only_when_read_and_after_limits(dtype):
    ctrl = np.array([[[np.nan, 3], [2, 4], [3, 5]], [[np.inf, 1e10], [1, -2e10], [2, 3]]], dtype)
    actual, _, _, bad = action_delay_batch(
        ctrl, np.zeros((2, 2, 2), dtype), np.zeros(2, int), np.array([1, 0]),
        np.ones((2, 2)), np.zeros((2, 2)), [[-4, 4], [-np.inf, np.inf]],
    )
    assert_array_equal(bad, [[False, True, False], [False, True, False]])
    assert_array_equal(actual, np.array([[[0, 0], [0, 0], [2, 4]], [[4, 1e10], [0, 0], [2, 3]]], dtype))


@pytest.mark.parametrize("field,value,error", [
    ("delay", [-1], ValueError), ("delay", [3], ValueError), ("delay", [0.5], ValueError),
    ("cursor", [3], ValueError), ("cursor", [-1], ValueError), ("cursor", [0, 1], ValueError),
    ("reset_ids", [-1], IndexError), ("reset_ids", [1], IndexError), ("reset_ids", [True], ValueError),
    ("disabled", [0], ValueError), ("ctrlrange", [[2, 1]], ValueError), ("gain", [1], ValueError),
])
def test_invalid_inputs(field, value, error):
    args = dict(ctrl=np.ones((1, 1)), queue=np.zeros((1, 3, 1)), cursor=np.array([0]), delay=np.array([1]),
                gain=[[1]], bias=[[0]], ctrlrange=[[-1, 1]])
    args[field] = np.asarray(value)
    with pytest.raises(error):
        action_delay_batch(**args)


@pytest.fixture(params=("level1", pytest.param("level2", marks=pytest.mark.compiled)))
def launch(request, tmp_path):
    compiled = request.param == "level2"
    if compiled:
        compile_trn2 = compiled_support.namespace()["compile_trn2"]
    calls = []

    def run(leaf, *args):
        assert 0 < leaf.sbuf_peak <= 212984
        assert leaf.G == 1 and args[0].shape[:2] == (128, 1)
        if compiled:
            folder = tmp_path / str(len(calls))
            folder.mkdir()
            neff, output = compile_trn2(leaf.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            log = (folder / "log-neuron-cc.txt").read_text()
            assert "--target trn2" in log and "--lnc 1" in log and "bir_sim finished" in log
        else:
            output = leaf.simulate_batch(*args)
        calls.append(leaf.segment)
        assert output[2].dtype == output[3].dtype == np.int32
        assert np.isin(output[3], [0, 1]).all()
        return output

    yield run
    assert calls and set(calls) == {"action_delay_batch"}


def compare(actual, expected):
    for name, got, ref in zip(("effective", "queue", "cursor", "bad"), actual, expected, strict=True):
        assert got.shape == ref.shape and got.dtype == ref.dtype
        if name != "effective":
            assert_array_equal(got, ref, strict=True)
        elif got.size:
            assert np.isfinite(got).all()
            assert_array_equal(got[ref == 0], 0.)
            ratio = np.abs(got.astype(np.float64) - ref) / (np.abs(ref.astype(np.float64)) + 1)
            index = np.unravel_index(ratio.argmax(), ratio.shape)
            assert ratio[index] <= 16 * np.finfo(np.float32).eps, (index, got[index], ref[index])


@pytest.mark.simulator
@pytest.mark.parametrize("nenv,capacity,nu,steps", [
    (1, 1, 1, 3), (1, 3, 2, 7), (7, 2, 5, 5), (7, 5, 1, 1), (128, 4, 3, 2),
    (129, 3, 4, 4), (7, 3, 0, 2), (7, 3, 2, 0),
])
def test_ring(launch, nenv, capacity, nu, steps):
    from neuron_sim.actuation.core.action_delay_batch import kernel

    rng = np.random.default_rng(117 + capacity)
    shape = (nenv, nu)
    ctrl = rng.normal(size=(nenv, steps, nu)).astype(np.float32)
    queue = rng.normal(size=(nenv, capacity, nu)).astype(np.float32)
    cursor = np.arange(nenv, dtype=np.uint32) % capacity
    delay = (capacity - 1 - np.arange(nenv) % capacity).astype(np.int32)
    gain = rng.uniform(-3, 3, shape).astype(np.float32)
    bias = rng.normal(size=shape).astype(np.float32)
    bounds = np.tile(np.array([[-1.25, 2.5]], np.float32), (nu, 1))
    disabled = rng.random(shape) < .2
    resets = [nenv - 1, 0, 2, 0] if nenv > 2 else []
    inputs = (ctrl, queue, cursor, delay, gain, bias, bounds)
    for array in (*inputs, disabled):
        array.flags.writeable = False
    options = dict(disabled=disabled, reset_ids=resets)
    compare(kernel.action_delay_batch(*inputs, **options, launch=launch), numpy_ref(*inputs, **options))


@pytest.mark.simulator
@pytest.mark.parametrize("nenv", [7, 129])
def test_rebind_and_reset(launch, nenv):
    from neuron_sim.actuation.core.action_delay_batch import kernel

    rows = np.arange(nenv)
    state = (-np.arange(1, 1 + nenv * 6, dtype=np.float32).reshape(nenv, 3, 2), (rows + 1) % 3)
    reference = state
    for step, resets in enumerate(([], [nenv - 1, 1, 0, 1], [2], [])):
        ctrl = np.column_stack((rows + 10 * step, -rows - step)).astype(np.float32)
        params = ((rows + step) % 3, np.full_like(ctrl, step - 1.5), ctrl / 4 + 1, [[-500, 500], [2, 4]])
        options = dict(reset_ids=resets, disabled=[False, step == 1])
        actual = kernel.action_delay_batch(ctrl, *state, *params, **options, launch=launch)
        expected = numpy_ref(ctrl, *reference, *params, **options)
        compare(actual, expected)
        state, reference = actual[1:3], expected[1:3]


@pytest.mark.simulator
@pytest.mark.parametrize("source", ["ctrl", "history", "gain", "bias"])
def test_bad_isolation(launch, source):
    from neuron_sim.actuation.core.action_delay_batch import kernel

    ctrl = np.ones((7, 2, 3), np.float32)
    queue = np.ones((7, 2, 3), np.float32)
    gain = np.ones((7, 3), np.float32)
    bias = np.zeros_like(gain)
    disabled = np.zeros_like(gain, bool)
    disabled[1, 0] = True
    values = {"ctrl": ctrl[:, 0], "history": queue[:, 1], "gain": gain, "bias": bias}[source]
    values[:, 0] = [np.nan, np.nan, np.inf, -np.inf, 2, 3, 4]
    values[4:, 1] = [1e10, np.nextafter(np.float32(1e10), np.float32(np.inf)), -np.inf]
    delay = np.full(7, int(source == "history"), np.int32)
    if source == "ctrl":
        delay[0] = 1
    inputs = (ctrl, queue, np.zeros(7, int), delay, gain, bias, [[-3, 3], [-np.inf, np.inf], [2, 2]])
    actual = kernel.action_delay_batch(*inputs, disabled=disabled, launch=launch)
    compare(actual, numpy_ref(*inputs, disabled=disabled))
    assert_array_equal(actual[3][:, 0], [source != "ctrl", False, False, False, False, True, True])
    assert_array_equal(actual[0][~actual[3], 2], 2.)
