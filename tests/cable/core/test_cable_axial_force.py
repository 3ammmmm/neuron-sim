"""Closed-form checks for directed cable springs, then the float32 kernel against the reference.

The kernel cases cover closed forms, rotation covariance and physical launches.
The compiled cases cover compiled endpoint forces and runtime rebinding of directed cable edges.
"""

import json
from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.cable.core.cable_axial_force.reference import run
from neuron_sim.cable.core.cable_axial_force.reference import run as reference
from tests.support.mujoco_reference import metrics

SEGMENTS = json.loads((metrics.assets_dir() / 'tolerances.json').read_text())['segments']


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


@pytest.fixture(params=[1, 7, 129])
def nenv(request):
    return request.param


def reference_check_scaled(actual, expected, rule):
    assert actual.shape == expected.shape
    error = np.abs(actual - expected) / (np.abs(expected) + rule['floor'])
    assert error.max() <= rule[actual.dtype.name]


@pytest.mark.parametrize('rest, stiffness, extension, force', [
    pytest.param(2, 3, 1, [1, -2, 2], id='stretch'),
    pytest.param(5, 3, -2, [-2, 4, -4], id='compression'),
    pytest.param(3, 3, 0, [0, 0, 0], id='relaxed'),
    pytest.param(1, 0, 2, [0, 0, 0], id='zero-stiffness'),
])
def test_hand_edge(dtype, rest, stiffness, extension, force):
    start = np.array([[2, 3, -4]], dtype=dtype)
    end = np.array([[3, 1, -2]], dtype=dtype)
    for left, right, expected in ((start, end, np.array(force)), (end, start, -np.array(force))):
        result = run(left, right, rest, stiffness, True)
        np.testing.assert_array_equal(result.force_start, expected[None].astype(dtype), strict=True)
        np.testing.assert_array_equal(result.force_end, -expected[None].astype(dtype), strict=True)
        np.testing.assert_array_equal(result.extension, np.array([extension], dtype=dtype), strict=True)
        np.testing.assert_array_equal(result.edge_valid, np.array([True]), strict=True)


@pytest.mark.parametrize('rest', [1, 5])
def test_energy_direction(dtype, rest):
    start = np.array([[0, 0, 0]], dtype=dtype)
    end = np.array([[0, -3, 0]], dtype=dtype)
    result = run(start, end, rest, 2, True)

    def energy(step):
        left = start + step * result.force_start
        right = end + step * result.force_end
        return (np.linalg.norm(right - left) - rest) ** 2

    assert energy(1 / 16) < energy(0) < energy(-1 / 16)


def test_mixed_edges(dtype, nenv):
    start = np.zeros((nenv, 4, 3), dtype=dtype)
    end = start.copy()
    end[:, :, 0] = [4, 0, 5, 2]
    valid = np.broadcast_to([True, True, False, True], (nenv, 4)).copy()
    valid[-1, 2:] = [True, False]
    end[-1, 0, 0] = 7
    with np.errstate(all='raise'):
        result = run(start, end, [2, 3, 1, 4], [3, 2, 1, 2], valid)
    expected = np.zeros_like(start)
    expected[:, :, 0] = [6, 0, 0, -4]
    expected[-1, :, 0] = [15, 0, 4, 0]
    extension = np.tile(np.array([2, -3, 0, -2], dtype=dtype), (nenv, 1))
    extension[-1] = [5, -3, 4, 0]
    flags = np.tile([True, False, False, True], (nenv, 1))
    flags[-1] = [True, False, True, False]
    np.testing.assert_array_equal(result.force_start, expected, strict=True)
    np.testing.assert_array_equal(result.force_end, -expected, strict=True)
    np.testing.assert_array_equal(result.extension, extension, strict=True)
    np.testing.assert_array_equal(result.edge_valid, flags, strict=True)


@pytest.mark.parametrize('rest, extension, force', [(1, 2, [1, -2, 2]), (7, -4, [-2, 4, -4])])
def test_reference_rotations(dtype, nenv, rest, extension, force):
    rng = np.random.default_rng(2002)
    frames = np.empty((nenv, 3, 3))
    for frame in frames:
        quat = rng.standard_normal(4)
        mujoco.mju_quat2Mat(frame.ravel(), quat / np.linalg.norm(quat))
    end = (frames @ [1, -2, 2]).astype(dtype)
    result = run(np.zeros_like(end), end, rest, 1.5, True)
    assert result.force_start.dtype == result.force_end.dtype == result.extension.dtype == dtype
    np.testing.assert_array_equal(result.edge_valid, np.ones(nenv, dtype=bool), strict=True)
    np.testing.assert_array_equal(result.force_end, -result.force_start, strict=True)
    reference_check_scaled(result.force_start, frames @ force, SEGMENTS['passive']['*']['qfrc_spring'])
    reference_check_scaled(result.extension, np.full(nenv, extension, dtype=float),
                           SEGMENTS['tendon']['*']['ten_length'])


@pytest.mark.parametrize('rest, stiffness', [(0, 1), (-1, 1), (np.nan, 1), (1, -1), (1, np.inf)])
def test_reference_parameter_domain(dtype, rest, stiffness):
    start = np.zeros((1, 3), dtype=dtype)
    with pytest.raises(ValueError):
        run(start, start + 1, rest, stiffness, True)


RULES = json.loads((metrics.assets_dir() / 'tolerances.json').read_text())['segments']
FORCE = RULES['passive']['*']['qfrc_spring']
LENGTH = RULES['tendon']['*']['ten_length']


def kernel_check_scaled(actual, expected, rule):
    assert actual.shape == expected.shape and actual.dtype == np.float32
    assert np.isfinite(actual).all()
    error = np.abs(actual - expected) / (np.abs(expected) + rule['floor'])
    assert error.max() <= rule['kernel']


def exact(inputs, force, extension, flags):
    from neuron_sim.cable.core.cable_axial_force import kernel as cable

    result = cable.run(*inputs)
    expected = (force, -force, extension, flags)
    for got, want, numpy_ref in zip(result, expected, reference(*inputs), strict=True):
        np.testing.assert_array_equal(got, want, strict=True)
        np.testing.assert_array_equal(got, numpy_ref, strict=True)


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('rest, stiffness, stretch, factor', [
    (2, 3, 1, 1), (5, 3, -2, -2), (3, 3, 0, 0), (1, 0, 2, 0), (2, 6, 1, 2),
])
def test_diagonal_response(nenv, rest, stiffness, stretch, factor):
    start = np.arange(nenv * 3, dtype=np.float32).reshape(nenv, 3)
    delta = np.broadcast_to(np.array([1, -2, 2], np.float32), start.shape)
    end = start + delta
    for left, right, sign in ((start, end, 1), (end, start, -1)):
        exact((left, right, rest, stiffness, True), delta * (sign * factor),
              np.full(nenv, stretch, np.float32), np.ones(nenv, bool))


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_adjacent_edges_and_tail(nenv, monkeypatch):
    import nki

    launches = []
    simulate = nki.simulate

    def record(kernel):
        launches.append(kernel)
        return simulate(kernel)

    monkeypatch.setattr(nki, 'simulate', record)
    nodes = np.tile(np.array([[0, 0, 0], [4, 0, 0], [4, -3, 0], [4, -3, 0], [4, -3, 2]], np.float32), (nenv, 1, 1))
    nodes[-1, 0, 0] = -4
    valid = np.tile([True, True, True, False], (nenv, 1))
    valid[-1, 1::2] = [False, True]
    stiffness = np.arange(1, nenv + 1, dtype=np.float32)[:, None]
    force = np.zeros((nenv, 4, 3), np.float32)
    force[:, 0, 0] = 2
    force[:, 1, 1] = 1
    force[-1] = [[6, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, -3]]
    extension = np.tile(np.array([2, -1, -3, 0], np.float32), (nenv, 1))
    extension[-1] = [6, 0, -3, -3]
    flags = valid.copy()
    flags[:, 2] = False
    exact((nodes[:, :-1], nodes[:, 1:], [2, 4, 3, 5], stiffness, valid), force * stiffness[..., None], extension, flags)
    assert len(launches) == (nenv + 127) // 128
    assert all(kernel is launches[0] for kernel in launches)


@pytest.mark.simulator
def test_axial_relaxed_and_stretched():
    end = np.array([[[7, 0, 0], [0, 0, -7]]], np.float32)
    force = np.array([[[15, 0, 0], [0, 0, 0]]], np.float32)
    exact((np.zeros_like(end), end, [2, 7], 3, True), force,
          np.array([[5, 0]], np.float32), np.ones((1, 2), bool))


@pytest.mark.simulator
def test_masked_nonfinite_and_multiple_edge_axes():
    end = np.array([[[[np.inf, np.nan, 0], [3, 4, 0]], [[0, 0, 0], [0, 0, -5]]]], np.float32)
    force = np.array([[[[0, 0, 0], [6, 8, 0]], [[0, 0, 0], [0, 0, -10]]]], np.float32)
    exact((np.zeros_like(end), end, 3, 5, [[False, True], [True, True]]), force,
          np.array([[[0, 2], [-3, 2]]], np.float32), np.array([[[False, True], [False, True]]]))


@pytest.mark.simulator
@pytest.mark.parametrize('rest, stiffness', [(0, 1), (-1, 1), (np.nan, 1), (1, -1), (1, np.inf)])
def test_kernel_parameter_domain(rest, stiffness):
    from neuron_sim.cable.core.cable_axial_force import kernel as cable

    start = np.zeros((1, 3), np.float32)
    with pytest.raises(ValueError):
        cable.run(start, start + 1, rest, stiffness, True)


def rotated(nenv):
    rng = np.random.default_rng(1032)
    frames = np.empty((nenv, 3, 3))
    for frame in frames:
        quat = rng.standard_normal(4)
        mujoco.mju_quat2Mat(frame.ravel(), quat / np.linalg.norm(quat))
    direction = frames @ [1, -2, 2]
    end = np.repeat(direction[:, None, :].astype(np.float32), 4, axis=1)
    end[:, 2] = 0
    shape = end.shape[:-1]
    rest = np.broadcast_to(np.array([1, 7, 2, 4], np.float32), shape)
    valid = np.broadcast_to([True, True, True, False], shape)
    return (np.zeros_like(end), end, rest, np.full(shape, 1.5, np.float32), valid), direction


def check_rotation(result, inputs, direction):
    numpy_ref = reference(*inputs)
    for actual, expected, rule in zip(result[:3], numpy_ref[:3], (FORCE, FORCE, LENGTH), strict=True):
        kernel_check_scaled(actual, expected, rule)
    np.testing.assert_array_equal(result.edge_valid, numpy_ref.edge_valid, strict=True)
    np.testing.assert_array_equal(result.force_end, -result.force_start, strict=True)
    expected = direction[:, None, :] * np.array([1, -2, 0, 0])[None, :, None]
    kernel_check_scaled(result.force_start, expected, FORCE)
    kernel_check_scaled(result.extension, np.broadcast_to([2, -4, -2, 0], inputs[2].shape), LENGTH)
    projection = np.sum(result.force_start * direction[:, None, :], axis=-1)
    assert (projection[:, 0] > 0).all() and (projection[:, 1] < 0).all()
    np.testing.assert_array_equal(result.force_start[:, 2:], 0)


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_kernel_rotations(nenv):
    from neuron_sim.cable.core.cable_axial_force import kernel as cable

    inputs, direction = rotated(nenv)
    check_rotation(cable.run(*inputs), inputs, direction)


@pytest.mark.compiled
def test_compiled(tmp_path):
    from neuron_sim.cable.core.cable_axial_force import kernel as cable
    from tests.support import compiled

    inputs, direction = rotated(128)
    kernel = cable.build(4)
    physical = tuple(np.ascontiguousarray(value, dtype).reshape(shape)
                     for value, dtype, shape in zip(inputs, kernel.dtypes, kernel.shapes, strict=True))
    compiler = compiled.fresh()
    neff, outputs = compiler.compile_trn2(kernel.function, *physical, artifacts_dir=str(tmp_path),
                                         simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    left, right, extension, flags = outputs
    assert flags.dtype == np.int32
    np.testing.assert_array_equal(flags[:, 0, :, 0], inputs[4] & [True, True, False, False])
    result = cable.AxialForce(left[:, 0], right[:, 0], extension[:, 0, :, 0], flags[:, 0, :, 0].astype(bool))
    check_rotation(result, inputs, direction)


def _frames(nenv, case):
    scale = np.arange(1, nenv + 1, dtype=np.float32)[:, None]
    if case == 'reverse':
        start = np.arange(nenv * 3, dtype=np.float32).reshape(nenv, 1, 3)
        delta = np.broadcast_to(np.array([1, -2, 2], np.float32), start.shape)
        end = start + delta
        for left, right, sign in ((start, end, 1), (end, start, -1), (start, end, 1)):
            inputs = left, right, np.full_like(scale, 2), 3 * scale, np.ones_like(scale, bool)
            yield inputs, sign * delta * scale[..., None], np.ones_like(scale)
        return

    env = scale[:, 0] - 1
    for changed in (False, True, False):
        nodes = np.tile(np.array([[0, 0, 0], [4, 0, 0], [4, -3, 0], [4, -3, 2],
                                  [-1, -3, 2], [-1, 3, 2]], np.float32), (nenv, 1, 1))
        rest = np.tile(np.array([2, 3, 5, 1, 7], np.float32), (nenv, 1))
        stiffness = scale * np.array([2, 3, 4, 5, 6], np.float32)
        valid = np.ones_like(rest, bool)
        extension = np.tile(np.array([2, 0, -3, 4, -1], np.float32), (nenv, 1))
        force = np.zeros_like(nodes[:, :-1])
        nodes[:, 0, 0] = -env
        rest[:, 4] += env
        extension[:, 0] += env
        extension[:, 4] -= env
        force[:, 0, 0] = 4 + 2 * env
        force[:, 2, 2] = -12
        force[:, 3, 0] = -20
        force[:, 4, 1] = -6 * (1 + env)
        if changed and case == 'material':
            rest[:, 1] = 2
            stiffness[:, 2] = 9 * scale[:, 0]
            extension[:, 1] = 1
            force[:, 1:3] = [[0, -3, 0], [0, 0, -27]]
        if changed and case == 'inactive':
            nodes[:, 0, 0] -= 4
            nodes[:, 5] = nodes[:, 4]
            stiffness[:, 2] = 0
            valid[::3, 3] = False
            extension[:, 0] += 4
            extension[::3, 3] = 0
            extension[:, 4] = -7 - env
            force[:, 0, 0] += 8
            force[:, 2] = 0
            force[::3, 3] = 0
            force[:, 4] = 0
        inputs = nodes[:, :-1], nodes[:, 1:], rest, stiffness, valid
        yield inputs, force * scale[..., None], extension


def _compiled(kernel, inputs, folder):
    from neuron_sim.cable.core.cable_axial_force import kernel as cable
    from tests.support import compiled

    start, end, rest, stiffness, valid = inputs
    nenv, nedge = valid.shape
    data = cable._CableData(nenv, start.dtype, *inputs, np.empty_like(start), np.empty_like(end),
                            np.empty_like(rest), np.empty_like(valid))
    physical = start, end, rest[..., None], stiffness[..., None], valid.astype(np.int32)[..., None]
    chunks = []
    for offset, args in zip(range(0, nenv, 128), kernel.batches(data), strict=True):
        count = min(128, nenv - offset)
        rows = np.pad(np.arange(offset, offset + count), (0, 128 - count))
        for arg, field in zip(args, physical, strict=True):
            np.testing.assert_array_equal(arg, field[rows, None], strict=True)
        artifacts = folder / str(offset)
        artifacts.mkdir(parents=True)
        neff, outputs = compiled.compile_trn2(kernel.function, *args, artifacts_dir=str(artifacts),
                                              simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        left, right, extension, flags = outputs
        assert left.shape == right.shape == (128, 1, nedge, 3)
        assert extension.shape == flags.shape == (128, 1, nedge, 1)
        chunks.append((left[:count, 0], right[:count, 0], extension[:count, 0, :, 0], flags[:count, 0, :, 0]))
    return cable.AxialForce(*(np.concatenate(parts) for parts in zip(*chunks, strict=True)))


@pytest.mark.compiled
@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('case', ['reverse', 'material', 'inactive'])
def test_compiled_rebind(case, nenv, tmp_path, monkeypatch):
    from neuron_sim.cable.core.cable_axial_force import kernel as cable

    kernel = cable.build(1 if case == 'reverse' else 5)
    for frame, (inputs, force, extension) in enumerate(_frames(nenv, case)):
        start, end, _, _, valid = inputs
        flags = valid & np.any(start != end, axis=-1)
        expected = force, -force, extension, flags.astype(np.int32)
        numpy_ref = reference(*inputs)
        actual = _compiled(kernel, inputs, tmp_path / str(frame))
        for got, closed, ref in zip(actual, expected, numpy_ref, strict=True):
            np.testing.assert_array_equal(got, closed, strict=True)
            np.testing.assert_array_equal(got, ref.astype(closed.dtype), strict=True)
        np.testing.assert_array_equal(actual.force_end, -actual.force_start, strict=True)
        projection = np.sum(actual.force_start * (end - start), axis=-1)
        active = np.any(force != 0, axis=-1)
        np.testing.assert_array_equal(np.sign(projection[active]), np.sign(extension[active]))
