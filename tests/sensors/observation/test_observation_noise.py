"""Check both frame outputs with independent device and reference histories."""

import subprocess
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.sensors.observation.observation_noise.reference import observation_noise
from neuron_sim.sensors.observation.observation_noise.reference import observation_noise as reference
from tests.support import compiled as compiled_support
from tests.support.chip_probe import resources

CASES = pytest.mark.parametrize("mode", ("shared", "local", "hold", "reset", "zero", "carry"))
SIZES = pytest.mark.parametrize("nenv", (1, 7, 129))


def frames(nenv, mode):
    rng = np.random.default_rng(113 + nenv)
    shape = (nenv, 5)
    for step in range(3):
        observation, noise, drift = rng.standard_normal((3, *shape), dtype=np.float32)
        scale = np.array([0, 0.3, 1, 2, 0.01], np.float32)
        drift_scale = np.array([0.2, 0, 0.05, 1, 0.07], np.float32)
        retention = np.array([1, 0.8, 0, 0.25, 0.95], np.float32)
        bounds = np.array([[-8, 3], [-1, 0], [-2, 7], [2, 2], [-0.01, 0.02]], np.float32)
        mask = rng.random(shape) > 0.3
        mask[-1] = [True, True, False, True, True]
        reset = (step == 1) & (np.arange(nenv) % 3 == 0)
        if mode == "shared":
            mask = np.array([True, step != 1, False, True, True])
        elif mode == "hold":
            mask.fill(step != 1)
        elif mode == "reset":
            reset.fill(step == 1)
        elif mode == "zero":
            scale.fill(0)
            drift_scale.fill(0)
        elif mode == "carry":
            reset.fill(False)
            mask.fill(True)
            drift_scale.fill(1 if step == 0 else 0)
            retention.fill(0.5)
            bounds[:] = [-0.1, 0.1] if step == 0 else [-100, 100]
            if step:
                observation.fill(0)
                noise.fill(0)
        yield observation, noise, drift, scale, drift_scale, retention, bounds, mask, reset


def check_sequence(run, nenv, mode):
    bias = np.random.default_rng(513).standard_normal((nenv, 5), dtype=np.float32)
    if mode == "carry":
        bias.fill(0)
    history = bias.copy()
    for step, (observation, *params) in enumerate(frames(nenv, mode), start=1):
        inputs = observation, bias, *params
        for field in inputs:
            field.flags.writeable = False
        expected, history = reference(observation, history, *params)
        reading, bias = run(*inputs)
        np.testing.assert_array_equal(bias, history, strict=True, err_msg=f"bias frame {step}")
        np.testing.assert_array_equal(reading, expected, strict=True, err_msg=f"reading frame {step}")


@pytest.mark.simulator
@SIZES
@CASES
def test_kernel_three_frames(nenv, mode):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.sensors.observation.observation_noise import kernel as device
    kernel = device.build(5)

    def run(*inputs):
        with _testing.simulator_only():
            result = kernel.simulate(device.bind(*inputs))
        return result.observation, result.bias

    check_sequence(run, nenv, mode)


@pytest.mark.simulator
def test_clip_only_final_reading():
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.sensors.observation.observation_noise import kernel as device
    observation = np.array([[10, -10, 0, 0]], np.float32)
    bias = np.array([[-6, 6, 8, -8]], np.float32)
    noise = np.array([[-3, 3, -9, 9]], np.float32)
    with _testing.simulator_only():
        reading, state = device.observation_noise(observation, bias, noise, noise, [1] * 4, [0] * 4, [1] * 4,
                                                  [[-2, 2]] * 4, [True] * 4, [False])
    np.testing.assert_array_equal(reading, np.array([[1, -1, -1, 1]], np.float32), strict=True)
    np.testing.assert_array_equal(state, bias, strict=True)


@pytest.fixture(scope="module")
def compiled(tmp_path_factory):
    from nki import _config
    from neuron_sim.sensors.observation.observation_noise import kernel as device
    kernel = device.build(5)
    folder = tmp_path_factory.mktemp("observation_noise")
    compiler = compiled_support.namespace()
    observation, *params = next(frames(128, "local"))
    inputs = observation, np.zeros_like(observation), *params
    args, = kernel.batches(device.bind(*inputs))
    with _config.neuron_cc_flags("--internal-print-after=coloring_allocator_sb,hbm_usage"):
        neff, outputs = compiler["compile_trn2"](kernel.function, *args, artifacts_dir=str(folder),
                                                 simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    log = (folder / "log-neuron-cc.txt").read_text()
    assert "--target trn2" in log and "--lnc 1" in log and "bir_sim finished" in log
    for actual, expected in zip(outputs, reference(*inputs), strict=True):
        np.testing.assert_array_equal(actual, expected[:, None, None, :], strict=True)
    resources(folder)
    compiler["instruction_counts"](folder)

    work = folder / "sg00"
    program, = work.glob("bir_debug.*after-hbm_usage*.json")
    package = Path(find_spec("neuronxcc").origin).parent
    driver = package / "starfish/bin/walrus_driver"
    tables = package / "pwp/pwp_bin_trainium/act_info.json"
    command = [driver, "-i", program, "--pass=bir_sim", "--enable-birsim=true", "--mem-mode=physical",
               "--enable-check-outputs=false", f"--program-dir={folder}", f"--act-root-json={tables}"]
    paths = [work / f"value_output_{index}-birsim.npy" for index in range(2)]

    def run(*inputs):
        data = device.bind(*inputs)
        chunks = [], []
        for batch, ports in enumerate(kernel.batches(data)):
            for name, port in zip(kernel.reads, ports, strict=True):
                np.save(work / f"{name}.npy", port)
            for path in paths:
                path.unlink()
            subprocess.run(command, cwd=work, check=True)
            count = min(128, data.nenv - batch * 128)
            for path, parts in zip(paths, chunks, strict=True):
                output = np.load(path)
                assert output.shape == (128, 1, 1, 5) and output.dtype == np.float32
                parts.append(output[:count, 0, 0])
        return tuple(np.concatenate(parts) for parts in chunks)

    return run


@pytest.mark.compiled
@SIZES
@CASES
def test_compiled_three_frames(compiled, nenv, mode):
    check_sequence(compiled, nenv, mode)


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def reference_reference(observation, history, noise, drift, scale, step, retention, bounds, mask, reset):
    reading = np.empty_like(observation)
    state = np.empty_like(history)
    for env, row in enumerate(observation):
        for channel, value in enumerate(row):
            previous = history.dtype.type(0) if reset[env] else history[env, channel]
            if not mask[env, channel]:
                reading[env, channel] = value
                state[env, channel] = previous
                continue
            offset = previous * retention[channel] + drift[env, channel] * step[channel]
            state[env, channel] = offset
            raw = value + offset + noise[env, channel] * scale[channel]
            lower, upper = bounds[channel]
            reading[env, channel] = min(upper, max(lower, raw))
    return reading, state


@pytest.mark.parametrize("nenv", [1, 7, 129])
@pytest.mark.parametrize("shared_mask", [False, True])
def test_reference_three_frames(dtype, nenv, shared_mask):
    rng = np.random.default_rng(137)
    shape = (nenv, 5)
    scale = np.array([0, 0.3, 1, 2, 0.01], dtype)
    step = np.array([0.2, 0, 0.05, 1, 0.07], dtype)
    retention = np.array([1, 0.8, 0, 0.25, 0.95], dtype)
    bounds = np.array([[-8, 3], [-1, 0], [-2, 7], [2, 2], [-0.01, 0.02]], dtype)
    bias = rng.normal(size=shape).astype(dtype)
    history = bias.copy()
    for frame in range(3):
        observation, noise, drift = rng.normal(size=(3, *shape)).astype(dtype)
        mask = np.array([True, True, False, True, True]) if shared_mask else rng.random(shape) > 0.3
        reset = (frame == 1) & (np.arange(nenv) % 3 == 0)
        params = scale, step, retention, bounds
        expected, history = reference_reference(observation, history, noise, drift, *params,
                                                np.broadcast_to(mask, shape), reset)
        inputs = observation, bias, noise, drift, *params, mask, reset
        for array in inputs:
            array.flags.writeable = False
        reading, bias = observation_noise(*inputs)
        assert_array_equal(reading, expected, strict=True)
        assert_array_equal(bias, history, strict=True)


def test_clip_after_noise_only(dtype):
    observation = np.array([[10, -10, 0, 0]], dtype)
    bias = np.array([[-6, 6, 8, -8]], dtype)
    noise = np.array([[-3, 3, -9, 9]], dtype)
    ones = np.ones(4, dtype)
    reading, state = observation_noise(observation, bias, noise, noise, ones, ones * 0, ones,
                                       [[-2, 2]] * 4, [True] * 4, [False])
    assert_array_equal(reading, np.array([[1, -1, -1, 1]], dtype), strict=True)
    assert_array_equal(state, bias, strict=True)


def test_reset_then_drift_and_mask(dtype):
    observation = np.full((2, 2), 12, dtype)
    bias = np.array([[5, 7], [9, 11]], dtype)
    samples = np.ones_like(bias)
    reading, state = observation_noise(observation, bias, samples, samples, [1, 2], [3, 4], [0.5, 1],
                                       [[-20, 20], [-2, 2]], [True, False], [False, True])
    assert_array_equal(state, np.array([[5.5, 7], [3, 0]], dtype), strict=True)
    assert_array_equal(reading, np.array([[18.5, 12], [16, 12]], dtype), strict=True)


def test_zero_noise(dtype):
    observation = np.array([[0.125, -2], [-0.25, 3]], dtype)
    zeros = np.zeros_like(observation)
    reading, state = observation_noise(observation, zeros, observation, observation, [0, 0], [0, 0],
                                       [1, 1], [[-1, 1], [-4, 4]], [True, True], [True, False])
    assert_array_equal(reading, observation, strict=True)
    assert_array_equal(state, zeros, strict=True)


def test_tail_permutation_and_isolation(dtype):
    rng = np.random.default_rng(42)
    observation, bias, noise, drift = rng.normal(size=(4, 129, 3)).astype(dtype)
    mask = rng.random(bias.shape) > 0.25
    mask[-1] = True
    reset = np.arange(129) % 5 == 0
    params = tuple(np.array(value, dtype) for value in ([1, 2, 3], [0.2, 1, 0], [1, 0.5, 1], [[-10, 10]] * 3))
    expected = reference_reference(observation, bias, noise, drift, *params, mask, reset)
    order = np.r_[128, rng.permutation(128)]
    actual = observation_noise(observation[order], bias[order], noise[order], drift[order], *params,
                               mask[order], reset[order])
    for result, target in zip(actual, expected, strict=True):
        assert_array_equal(result, target[order], strict=True)
    bias[-1] += 100
    changed = observation_noise(observation, bias, noise, drift, *params, mask, reset)
    for result, target in zip(changed, expected, strict=True):
        assert_array_equal(result[:-1], target[:-1], strict=True)
        assert np.any(result[-1] != target[-1])
