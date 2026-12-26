"""Closed-form arcs and double precision MuJoCo rotation references.

Float32 reference comparisons for simulated and compiled orientation views.
"""

import subprocess
from functools import cache
from importlib.util import find_spec
from pathlib import Path

import mujoco
import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.sensors.observation.orientation_history_view.reference import orientation_history_view
from neuron_sim.sensors.observation.orientation_history_view.reference import orientation_history_view as reference
from neuron_sim.types import Model, Option
from tests.support import compiled
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _reference_check(actual, expected, dtype):
    expected = np.asarray(expected, np.float64)
    assert actual.shape == expected.shape
    ratio = np.abs(actual.astype(np.float64) - expected) / ((1 + np.abs(expected)) * 16 * np.finfo(dtype).eps)
    assert np.all(ratio <= 1), ratio.max()


def _matrix(quat):
    matrix = np.empty(9)
    mujoco.mju_quat2Mat(matrix, quat.astype(np.float64))
    return matrix.reshape(3, 3)


@pytest.mark.parametrize("angle", [1e-10, -0.0002, 1.25, np.pi - 1e-4, np.pi + 1e-4, 5.5])
@pytest.mark.parametrize("sign", [1, -1])
def test_constant_rate(dtype, angle, sign):
    fraction = np.array([0, 0.125, 0.5, 0.75, 1], dtype)
    duration = np.full_like(fraction, 0.5)
    arc = angle if angle < np.pi else angle - 2 * np.pi

    def pose(angles):
        cosine, sine = np.cos(angles / 2), np.sin(angles / 2)
        return np.stack([cosine - sine, cosine + sine, cosine + sine, cosine - sine], axis=-1) / 2

    start = np.full((5, 4), -2, dtype)
    end = np.tile(sign * pose(angle), (5, 1)).astype(dtype)
    result = orientation_history_view(start, end, fraction, duration)
    assert_array_equal(result.valid, np.ones(5, bool), strict=True)
    _reference_check(result.quat, -pose(fraction.astype(np.float64) * arc), dtype)
    _reference_check(result.delta_quat, np.tile([np.cos(arc / 2), 0, np.sin(arc / 2), 0], (5, 1)), dtype)
    _reference_check(result.angvel_world, np.tile([0, 2 * arc, 0], (5, 1)), dtype)
    _reference_check(result.angvel_local, np.tile([2 * arc, 0, 0], (5, 1)), dtype)
    assert np.all(np.sum(result.quat[1:] * result.quat[:-1], axis=1) > 0)


@pytest.mark.parametrize("count", [1, 7, 129])
def test_uniform_rotations(dtype, count):
    rng = np.random.default_rng(7007)
    samples = rng.normal(size=(2, count, 4))
    start, end = (samples / np.linalg.norm(samples, axis=-1, keepdims=True)).astype(dtype)
    fraction = rng.random(count).astype(dtype)
    dt = rng.uniform(0.5, 3, count).astype(dtype)
    for arg in (start, end, fraction, dt):
        arg.flags.writeable = False
    result = orientation_history_view(start, end, fraction, dt)
    assert_array_equal(result.valid, np.ones(count, bool), strict=True)
    for field in (result.quat, result.delta_quat):
        _reference_check(np.linalg.norm(field, axis=1), np.ones(count), dtype)
    assert np.all((start * result.quat).sum(axis=1) >= 0)
    assert np.all(result.delta_quat[:, 0] >= 0)
    for index in range(count):
        first, last = start[index].astype(np.float64), end[index].astype(np.float64)
        mujoco.mju_normalize4(first)
        mujoco.mju_normalize4(last)
        rotation = np.empty(3)
        mujoco.mju_subQuat(rotation, last, first)
        initial = _matrix(first)
        mujoco.mju_quatIntegrate(first, rotation, float(fraction[index]))
        _reference_check(result.angvel_local[index], rotation / dt[index], dtype)
        _reference_check(result.angvel_world[index], initial @ rotation / dt[index], dtype)
        _reference_check(_matrix(result.quat[index]), _matrix(first), dtype)
        _reference_check(_matrix(result.delta_quat[index]), _matrix(last) @ initial.T, dtype)


def test_signed_endpoints(dtype):
    start = np.tile(np.array([-1, 0, 0, 0], dtype), (2, 1))
    end = np.full((2, 4), 0.5, dtype)
    result = orientation_history_view(start, end, np.array([0, 1], dtype), np.ones(2, dtype))
    assert_array_equal(result.quat, np.stack([start[0], -end[1]]), strict=True)
    for field in result[:-1]:
        assert field.dtype == dtype


@pytest.mark.parametrize("sign", [-1, 1])
def test_exact_half_turn(dtype, sign):
    start = np.array([[1, 0, 0, 0]], dtype)
    end = np.array([[0, 0, 0, sign]], dtype)
    result = orientation_history_view(start, end, np.array([0.5], dtype), np.ones(1, dtype))
    _reference_check(result.quat, [[np.sqrt(0.5), 0, 0, np.sqrt(0.5)]], dtype)
    _reference_check(result.angvel_world, [[0, 0, np.pi]], dtype)
    assert_array_equal(result.delta_quat, [[0, 0, 0, 1]])


@pytest.mark.parametrize("scale", [1, -2, -0.5])
def test_stationary(dtype, scale):
    start = np.array([[1, -4, 2, 3], [0, 1, 0, 0]], dtype)
    start[0] *= np.finfo(dtype).tiny
    start[1] *= np.finfo(dtype).max / 4
    result = orientation_history_view(start, scale * start, np.array([0.3, 1], dtype), np.full(2, 1e-12, dtype))
    assert_array_equal(result.valid, [True, True])
    assert_array_equal(result.angvel_local, np.zeros((2, 3), dtype), strict=True)
    assert_array_equal(result.angvel_world, np.zeros((2, 3), dtype), strict=True)
    assert_array_equal(result.delta_quat, np.tile([1, 0, 0, 0], (2, 1)))
    _reference_check(result.quat, [np.array([1, -4, 2, 3]) / np.sqrt(30), [0, 1, 0, 0]], dtype)


def test_tiny_resolvable_rate(dtype):
    start = np.array([[1, 0, 0, 0]], dtype)
    end = np.array([[1, 0, -1e-20, 0]], dtype)
    result = orientation_history_view(start, end, np.array([0.25], dtype), np.array([1e-20], dtype))
    _reference_check(result.angvel_world, [[0, -2, 0]], dtype)
    assert result.quat[0, 2] == end[0, 2] / 4


@pytest.mark.parametrize("empty", [False, True])
def test_isolate_invalid_intervals(dtype, empty):
    start = np.tile(np.array([1, 0, 0, 0], dtype), (3, 5, 1))
    end = np.roll(start, 1, axis=-1)
    dt = np.ones((3, 5), dtype)
    fraction = np.full_like(dt, 0.5)
    valid = np.full(dt.shape, not empty, bool)
    valid[0, 0] = False
    valid.flags.writeable = False
    start[0, 1], end[0, 2] = 0, 0
    start[0, 3, 1], end[0, 4, 2] = np.nan, np.inf
    dt[1] = [0, -1, np.nan, np.inf, np.finfo(dtype).smallest_subnormal]
    fraction[2] = [-1, 1.1, np.nan, np.inf, 0.5]
    with np.errstate(all="raise"):
        result = orientation_history_view(start, end, fraction, dt, valid=valid)
    expected = np.zeros_like(valid)
    expected[2, 4] = not empty
    assert_array_equal(result.valid, expected, strict=True)
    for field in result[:-1]:
        assert_array_equal(field[~expected], np.zeros_like(field[~expected]), strict=True)
    if not empty:
        _reference_check(result.quat[2, 4], [np.sqrt(0.5), np.sqrt(0.5), 0, 0], dtype)
        _reference_check(result.angvel_local[2, 4], [np.pi, 0, 0], dtype)


@pytest.mark.parametrize("field", ["quat0", "quat1", "fraction", "dt", "valid"])
def test_bad_contract(field):
    args = dict(quat0=np.ones((2, 4)), quat1=np.ones((2, 4)), fraction=np.ones(2), dt=np.ones(2),
                valid=np.ones(2, bool))
    args[field] = args[field].astype(np.float32) if field in ("valid", "dt") else args[field][:1]
    with pytest.raises(ValueError):
        orientation_history_view(**args)


BOUND = 16 * np.finfo(np.float32).eps


@cache
def _program(rows=1):
    from neuron_sim.sensors.observation.orientation_history_view import kernel
    return kernel.build(rows=rows)


def _compile(program, inputs, folder):
    from nki import _config
    compiler = compiled.namespace()
    with _config.neuron_cc_flags("--internal-print-after=coloring_allocator_sb,hbm_usage"):
        path, outputs = compiler["compile_trn2"](program.function, *inputs, artifacts_dir=str(folder),
                                                simulate_compiled=True)
    stats = resources(folder)
    assert Path(path).stat().st_size > 0
    assert 0 < stats["sbuf_bytes_per_partition"] <= program.sbuf_peak <= 212984
    log = (folder / "log-neuron-cc.txt").read_text()
    assert "--target trn2" in log and "--lnc 1" in log and "bir_sim finished" in log
    work = folder / "sg00"
    graph, = work.glob("bir_debug.*after-hbm_usage*.json")
    package = Path(find_spec("neuronxcc").origin).parent
    command = [package / "starfish/bin/walrus_driver", "-i", graph, "--pass=bir_sim", "--enable-birsim=true",
               "--mem-mode=physical", "--enable-check-outputs=false", f"--program-dir={folder}",
               f"--act-root-json={package}/pwp/pwp_bin_trainium/act_info.json"]
    paths = [work / f"value_output_{index}-birsim.npy" for index in range(len(program.writes))]

    def replay(batch):
        for name, value in zip(program.reads, batch, strict=True):
            np.save(work / f"{name}.npy", value)
        for output in paths:
            output.unlink()
        subprocess.run(command, cwd=work, check=True)
        return tuple(np.load(output) for output in paths)

    return outputs, replay


@pytest.fixture(scope="module", params=["nki", "trn2"])
def launch(request, tmp_path_factory):
    from tests.support.kernel_contract_checks import simulator_only
    if request.param == "nki":
        def simulate(program, data):
            with simulator_only():
                return program.simulate(data)

        return simulate

    replays = {}

    def compiled(program, data):
        batches = []
        for inputs in program.batches(data):
            if program.function not in replays:
                outputs, replays[program.function] = _compile(program, inputs, tmp_path_factory.mktemp("view"))
            else:
                outputs = replays[program.function](inputs)
            assert outputs[-1].dtype == np.int32
            assert np.isin(outputs[-1], [0, 1]).all()
            batches.append(outputs)
        fields = {}
        for name, parts in zip(program.writes, zip(*batches, strict=True), strict=True):
            target = getattr(data, name)
            values = np.concatenate(parts).reshape(-1, *target.shape[1:])
            if name != "valid":
                assert values.dtype == np.float32
            fields[name] = values[:data.nenv].astype(target.dtype, copy=False)
        return data.replace(**fields)

    return compiled


def _random(count, seed=107):
    rng = np.random.default_rng(seed)
    start, end = rng.normal(size=(2, count, 4)).astype(np.float32)
    return (start, end, rng.random(count, dtype=np.float32), rng.uniform(.5, 3, count).astype(np.float32),
            np.ones(count, bool))


def _bits(actual, expected):
    np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32), strict=True)


def _kernel_check(launch, program, inputs):
    from neuron_sim.sensors.observation.orientation_history_view import kernel
    start, end, fraction, dt, mask = inputs
    expected = reference(start, end, fraction, dt, valid=mask)
    data = kernel.bind(start, end, fraction, dt, valid=mask)
    actual = launch(program, data)
    np.testing.assert_array_equal(actual.valid, expected.valid, strict=True)
    for name, target in zip(program.writes[:-1], expected[:-1], strict=True):
        result = getattr(actual, name)
        assert result.dtype == target.dtype == np.float32
        assert target.shape == result.shape
        _bits(result[~actual.valid], target[~actual.valid])
        if name == "quat":
            fixed = np.isin(fraction, (0., 1.))
            _bits(result[fixed], target[fixed])
        error = np.abs(result.astype(np.float64) - target)
        ratio = error / (BOUND * (1 + np.abs(target.astype(np.float64))))
        assert np.all(ratio <= 1), (name, ratio.max())
    return actual


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize("count", [1, 7, 129, 257])
def test_random(launch, count):
    inputs = _random(count)
    for value in inputs:
        value.flags.writeable = False
    _kernel_check(launch, _program(), inputs)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize("angle", [1.e-10, -.0002, .0008, 1.25, np.pi - 1.e-4, np.pi + 1.e-4, 5.5])
def test_signed_arc(launch, angle):
    start, end, fraction, dt, mask = _random(7)
    start[:] = [-.5, -.5, -.5, -.5]
    cosine, sine = np.cos(angle / 2), np.sin(angle / 2)
    end[:] = [cosine - sine, cosine + sine, cosine + sine, cosine - sine]
    end[::2] *= -1
    dt[:] = .5
    _kernel_check(launch, _program(), (start, end, fraction, dt, mask))


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize("axis", [1, 2, 3])
def test_half_turn(launch, axis):
    inputs = _random(129, 710 + axis)
    start, end = inputs[:2]
    start[0] = [1, 0, 0, 0]
    end[0] = 0
    end[0, axis] = -1
    actual = _kernel_check(launch, _program(), inputs)
    assert actual.delta_quat[0, axis] > 0
    threshold = np.count_nonzero(np.abs(reference(*inputs[:4]).delta_quat[:, 0]) < BOUND)
    assert threshold == 1 and threshold <= .01 * len(start)


@pytest.mark.simulator
@pytest.mark.compiled
def test_fixed_endpoints(launch):
    inputs = _random(7)
    start, end, fraction = inputs[:3]
    start[:] = [-1, 0, 0, 0]
    end[:] = .5
    fraction[:] = np.arange(7) % 2
    _kernel_check(launch, _program(), inputs)


@pytest.mark.simulator
@pytest.mark.compiled
def test_stationary_extremes(launch):
    inputs = _random(7)
    start, end, _, dt, _ = inputs
    start[0] = np.array([1, -4, 2, 3]) * np.finfo(np.float32).tiny
    start[1] = [0, np.finfo(np.float32).max / 4, 0, 0]
    end[:] = -2 * start
    dt[:] = 1.e-12
    result = _kernel_check(launch, _program(), inputs)
    for rate in (result.angvel_world, result.angvel_local):
        assert not rate.any()


@pytest.mark.simulator
@pytest.mark.compiled
def test_tiny_rate(launch):
    inputs = _random(1)
    start, end, _, dt, _ = inputs
    start[:] = [1, 0, 0, 0]
    end[:] = [1, 0, -1.e-20, 0]
    dt[:] = 1.e-20
    _kernel_check(launch, _program(), inputs)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize("empty", [False, True])
def test_invalid(launch, empty):
    inputs = _random(21)
    start, end, fraction, dt, mask = inputs
    mask[0] = False
    start[1], end[2] = 0, 0
    start[3, 0], end[4, 2] = np.nan, -np.inf
    dt[5:10] = [0, -1, np.nan, np.inf, np.finfo(np.float32).smallest_subnormal]
    fraction[10:14] = [-.1, 1.1, np.nan, np.inf]
    if empty:
        mask[:] = False
    result = _kernel_check(launch, _program(7), tuple(value.reshape(3, 7, *value.shape[1:]) for value in inputs))
    assert result.valid.sum() == (0 if empty else 7)


@pytest.mark.simulator
@pytest.mark.compiled
def test_dynamic_fraction(launch):
    inputs = _random(7)
    program = _program()
    first = _kernel_check(launch, program, inputs)
    inputs[2][:] = 1 - inputs[2]
    second = _kernel_check(launch, program, inputs)
    assert not np.array_equal(first.quat, second.quat)
    for name in program.writes[1:-1]:
        _bits(getattr(first, name), getattr(second, name))


def _isolation(launch, program):
    from neuron_sim.sensors.observation.orientation_history_view import kernel
    inputs = _random(129)
    first = launch(program, kernel.bind(*inputs[:4], valid=inputs[4]))
    inputs[0][0] = np.nan
    second = launch(program, kernel.bind(*inputs[:4], valid=inputs[4]))
    assert not second.valid[0]
    np.testing.assert_array_equal(first.valid[1:], second.valid[1:])
    for name in program.writes[:-1]:
        _bits(getattr(first, name)[1:], getattr(second, name)[1:])


@pytest.mark.simulator
@pytest.mark.compiled
def test_environment_isolation(launch):
    _isolation(launch, _program())


@pytest.mark.simulator
@pytest.mark.compiled
def test_invalid_mutation(launch, monkeypatch):
    from neuron_sim.sensors.observation.orientation_history_view import kernel
    original = kernel.emit

    def ignore_mask(cx):
        mask = cx.fields["mask"]
        cx.issue("fill", mask, mask, 1.)
        original(cx)

    monkeypatch.setattr(kernel, "emit", ignore_mask)
    inputs = _random(7)
    inputs[-1][3] = False
    with pytest.raises(AssertionError, match="Arrays are not equal"):
        _kernel_check(launch, kernel.build(), inputs)


@pytest.mark.simulator
@pytest.mark.compiled
def test_isolation_mutation(launch, monkeypatch):
    from neuron_sim.runtime import conv as _conv
    original = _conv.Kernel.batches

    def wrong_tail(program, data):
        for index, batch in enumerate(original(program, data)):
            if index:
                batch[0][0] = batch[0][-1]
            yield batch

    monkeypatch.setattr(_conv.Kernel, "batches", wrong_tail)
    with pytest.raises(AssertionError, match="Arrays are not equal"):
        _isolation(launch, _program())


@pytest.mark.simulator
def test_nki_public_and_dispatch():
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.sensors.observation.orientation_history_view import kernel
    from tests.support.kernel_contract_checks import simulator_only
    inputs = _random(129)[:4]
    model = Model(Option(), {}, {}, {}, np.float32)
    with simulator_only():
        public = kernel.orientation_history_view(*inputs)
        data, info = _conv.run_segment(model, kernel.bind(*inputs), kernel.BINDING.segment)
    assert info["executed"] == "simulator" and info["instructions"]["DMA"] == 20
    for name, value in zip(kernel.BINDING.writes, public, strict=True):
        np.testing.assert_array_equal(getattr(data, name), value, strict=True)
    assert public.valid.all()


@pytest.mark.simulator
@pytest.mark.parametrize("field", range(5))
def test_nki_bad_contract(field):
    from neuron_sim.sensors.observation.orientation_history_view import kernel
    inputs = list(_random(7))
    inputs[field] = inputs[field].astype(np.float64) if field in (3, 4) else inputs[field][:1]
    with pytest.raises(ValueError):
        kernel.orientation_history_view(*inputs[:4], valid=inputs[4])
