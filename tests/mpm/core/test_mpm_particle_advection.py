"""Exact component displacements and trajectories for MPM particle advection.

The kernel cases check exact float32 trajectories and runtime bindings for particle advection.
The compiled cases check two-frame MPM trajectories using trn2 compiler simulation outputs.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.mpm.core.mpm_grid_to_particle.reference import mpm_grid_to_particle
from neuron_sim.mpm.core.mpm_particle_advection.reference import mpm_particle_advection


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


@pytest.fixture(params=[1, 7, 129])
def nenv(request):
    return request.param


def test_components_and_inactive_slots(dtype):
    position = np.array([[[1, 2, 3], [7, 8, 9], [-5, 2, 1], [0, 0, 0], [4, -3, 2]]], dtype=dtype)
    velocity = np.array([[[0, 0, 0], [8, -4, 2], [4, -12, 1], [-4, 12, -1], [np.inf, np.nan, 0]]], dtype=dtype)
    valid = np.array([[True, False, True, True, False]])
    expected = np.array([[[1, 2, 3], [7, 8, 9], [-4, -1, 1.25], [-1, 3, -0.25], [4, -3, 2]]], dtype=dtype)
    position.flags.writeable = False
    actual = mpm_particle_advection(position, velocity, dtype(0.25), valid)
    np.testing.assert_array_equal(actual, expected, strict=True)


def test_all_inactive(dtype, nenv):
    position = np.arange(nenv * 6, dtype=dtype).reshape(nenv, 2, 3)
    with np.errstate(all='raise'):
        actual = mpm_particle_advection(position, np.full_like(position, np.inf), 0, np.zeros((nenv, 2), bool))
    np.testing.assert_array_equal(actual, position, strict=True)
    assert not np.shares_memory(actual, position)


def test_constant_velocity_trajectory(dtype, nenv):
    env = np.arange(nenv, dtype=dtype)
    dt = ((env + 1) % 5) / dtype(8)
    position = np.broadcast_to(np.array([[3, -1, 0], [-2, 4, 1]], dtype=dtype), (nenv, 2, 3))
    velocity = np.broadcast_to(np.array([[2, 0, -8], [0, -4, 6]], dtype=dtype), position.shape)
    valid = np.ones((nenv, 2), bool)
    actual = position
    for frame in (1, 2):
        actual = mpm_particle_advection(actual, velocity, dt, valid)
        elapsed = frame * dt
        expected = position.copy()
        expected[:, 0, 0] = 3 + 2 * elapsed
        expected[:, 0, 2] = -8 * elapsed
        expected[:, 1, 1] = 4 - 4 * elapsed
        expected[:, 1, 2] = 1 + 6 * elapsed
        np.testing.assert_array_equal(actual, expected, strict=True)


def test_current_frame_recovery(dtype):
    valid = np.array([[True]])
    position = np.array([[[1, 2, -3]]], dtype=dtype)
    old_velocity = np.array([[[4, -2, 8]]], dtype=dtype)
    first = mpm_particle_advection(position, old_velocity, dtype(0.5), valid)
    np.testing.assert_array_equal(first, np.array([[[3, 1, 1]]], dtype=dtype), strict=True)

    grid = np.array([[[-4, 8, 0], [4, 0, 4]]], dtype=dtype)
    weight = np.array([[[0.75, 0.25]]], dtype=dtype)
    recovered = mpm_grid_to_particle(grid, np.array([[[0, 1]]]), weight, valid, np.ones_like(weight, bool))
    np.testing.assert_array_equal(recovered, np.array([[[-2, 6, 1]]], dtype=dtype), strict=True)
    second = mpm_particle_advection(first, recovered, dtype(0.25), valid)
    np.testing.assert_array_equal(second, np.array([[[2.5, 2.5, 1.25]]], dtype=dtype), strict=True)


def test_last_environment_only(dtype, nenv):
    position = np.arange(nenv * 6, dtype=dtype).reshape(nenv, 2, 3)
    velocity = np.zeros_like(position)
    valid = np.ones((nenv, 2), bool)
    valid[-1, 0] = False
    expected = position.copy()
    baseline = mpm_particle_advection(position, velocity, dtype(0.125), valid)
    np.testing.assert_array_equal(baseline, expected, strict=True)

    velocity[-1] = [[8, -16, 32], [-2, 4, 1]]
    expected[-1, 1] += [-0.25, 0.5, 0.125]
    actual = mpm_particle_advection(position, velocity, dtype(0.125), valid)
    np.testing.assert_array_equal(actual, expected, strict=True)


def kernel_advance(kernel, position, velocity, dt, valid):
    from neuron_sim.runtime.conv import CAPACITY

    nenv = len(position)
    inputs = SimpleNamespace(nenv=nenv, position=position, velocity_new=velocity,
                             dt=np.broadcast_to(dt, (nenv,)), particle_valid=valid)
    expected = mpm_particle_advection(position, velocity, dt, valid)
    launches = []
    with np.errstate(all="raise"):
        for args in kernel.batches(inputs):
            mask = args[-1].copy()
            output = kernel.simulate_batch(*args)
            np.testing.assert_array_equal(args[-1], mask, strict=True)
            assert output.shape == (128, kernel.G, *position.shape[1:])
            launches.append(output)
    batch = 128 * kernel.G
    assert len(launches) == (nenv + batch - 1) // batch
    assert kernel.instructions["DMA"] == 5 and kernel.instructions["Vector"] > 0
    assert 0 < kernel.sbuf_peak <= CAPACITY
    physical = np.concatenate(launches).reshape(-1, *position.shape[1:])
    actual, padding = physical[:nenv], physical[nenv:]
    np.testing.assert_array_equal(padding, np.broadcast_to(expected[0], padding.shape), strict=True)
    np.testing.assert_array_equal(actual, expected, strict=True)
    np.testing.assert_array_equal(actual[~valid], position[~valid], strict=True)
    return actual


@pytest.mark.simulator
@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("group", [1, 2])
def test_trajectory(nenv, group):
    from neuron_sim.mpm.core.mpm_particle_advection.kernel import build

    kernel = build(G=group, nparticle=3)
    env = np.arange(nenv, dtype=np.float32)
    start = np.arange(nenv * 9, dtype=np.float32).reshape(nenv, 3, 3)
    velocity = np.broadcast_to(np.array([[2, -4, 8], [-2, 4, -8], [0, 0, 0]], np.float32), start.shape)
    step = ((env + 1) % 5) / 8
    valid = np.ones((nenv, 3), bool)
    current = start
    for frame in (1, 2):
        current = kernel_advance(kernel, current, velocity, step, valid)
        elapsed = frame * step
        delta = np.stack((2 * elapsed, -4 * elapsed, 8 * elapsed), axis=-1)
        expected = start.copy()
        expected[:, 0] += delta
        expected[:, 1] -= delta
        np.testing.assert_array_equal(current, expected, strict=True)


@pytest.mark.simulator
@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_current_recovery(nenv):
    from neuron_sim.mpm.core.mpm_particle_advection.kernel import build

    kernel = build(nparticle=1)
    valid = np.ones((nenv, 1), bool)
    start = np.zeros((nenv, 1, 3), np.float32)
    first = kernel_advance(kernel, start, np.full_like(start, [8, -4, 2]), .5, valid)
    np.testing.assert_array_equal(first, np.full_like(start, [4, -2, 1]), strict=True)
    grid = np.broadcast_to(np.array([[-4, 8, 0], [4, 0, 4]], np.float32), (nenv, 2, 3))
    nodes = np.broadcast_to([0, 1], (nenv, 1, 2))
    weight = np.broadcast_to(np.array([.75, .25], np.float32), nodes.shape)
    recovered = mpm_grid_to_particle(grid, nodes, weight, valid, np.ones(nodes.shape, bool))
    second = kernel_advance(kernel, first, recovered, .25, valid)
    np.testing.assert_array_equal(second, np.full_like(start, [3.5, -.5, 1.25]), strict=True)


@pytest.mark.simulator
@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_step_and_validity(nenv):
    from neuron_sim.mpm.core.mpm_particle_advection.kernel import build

    kernel = build(nparticle=2)
    start = np.zeros((nenv, 2, 3), np.float32)
    velocity = np.full_like(start, [[4, -8, 2], [-2, 1, 6]])
    valid = np.broadcast_to([True, False], (nenv, 2))
    for step in (0., .25, .5):
        actual = kernel_advance(kernel, start, velocity, step, valid)
        expected = np.full_like(start, [[4 * step, -8 * step, 2 * step], [0, 0, 0]])
        np.testing.assert_array_equal(actual, expected, strict=True)
    switched = kernel_advance(kernel, start, velocity, .5, ~valid)
    np.testing.assert_array_equal(switched, np.full_like(start, [[0, 0, 0], [-1, .5, 3]]), strict=True)


@pytest.mark.simulator
@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_invalid_velocity(nenv):
    from neuron_sim.mpm.core.mpm_particle_advection.kernel import build

    kernel = build(nparticle=2)
    start = np.arange(nenv * 6, dtype=np.float32).reshape(nenv, 2, 3)
    velocity = np.full_like(start, [np.inf, -np.inf, np.nan])
    valid = np.zeros((nenv, 2), bool)
    kernel_advance(kernel, start, velocity, 0., valid)
    valid[::2, 1] = True
    velocity[valid] = [1, -2, 4]
    actual = kernel_advance(kernel, start, velocity, .5, valid)
    expected = start.copy()
    expected[::2, 1] += [.5, -1, 2]
    np.testing.assert_array_equal(actual, expected, strict=True)


@pytest.mark.simulator
@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("count", [1, 5])
def test_last_particle_only(nenv, count):
    from neuron_sim.mpm.core.mpm_particle_advection.kernel import build

    kernel = build(nparticle=count)
    start = np.arange(nenv * count * 3, dtype=np.float32).reshape(nenv, count, 3)
    velocity = np.zeros_like(start)
    valid = np.ones((nenv, count), bool)
    before = kernel_advance(kernel, start, velocity, .125, valid)
    velocity[-1, -1] = [-4, 2, 16]
    after = kernel_advance(kernel, start, velocity, .125, valid)
    delta = np.zeros_like(start)
    delta[-1, -1] = [-.5, .25, 2]
    np.testing.assert_array_equal(after - before, delta, strict=True)


@pytest.fixture
def compiled_advance(tmp_path, monkeypatch):
    monkeypatch.setenv("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    monkeypatch.setenv("NEURON_LOGICAL_NC_CONFIG", "1")
    from neuron_sim.runtime.conv import CAPACITY
    from tests.support.compiled import compile_trn2

    def run(kernel, frame, position, velocity, dt, valid):
        assert 0 < kernel.sbuf_peak <= CAPACITY
        nenv = len(position)
        data = SimpleNamespace(nenv=nenv, position=position, velocity_new=velocity,
                               dt=np.broadcast_to(dt, (nenv,)), particle_valid=valid)
        expected = mpm_particle_advection(position, velocity, dt, valid)
        batches = []
        for batch, args in enumerate(kernel.batches(data)):
            folder = tmp_path / f"{frame}-{batch}"
            folder.mkdir()
            mask = args[-1].copy()
            neff, output = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            np.testing.assert_array_equal(args[-1], mask, strict=True)
            assert output.shape == (128, 1, *position.shape[1:])
            assert output.dtype == np.float32 and np.isfinite(output).all()
            batches.append(output[:, 0])
        assert len(batches) == (nenv + 127) // 128
        physical = np.concatenate(batches)
        actual, padding = physical[:nenv], physical[nenv:]
        np.testing.assert_array_equal(actual, expected, strict=True)
        np.testing.assert_array_equal(actual[~valid], position[~valid], strict=True)
        np.testing.assert_array_equal(padding, np.broadcast_to(expected[0], padding.shape), strict=True)
        return actual

    return run


@pytest.mark.compiled
@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("nenv", [1, 7, 129])
def test_dynamic_frames(compiled_advance, nenv):
    from neuron_sim.mpm.core.mpm_particle_advection.kernel import build

    kernel = build(nparticle=4)
    start = np.arange(nenv * 12, dtype=np.float32).reshape(nenv, 4, 3) - 17
    env = np.arange(nenv)
    state = (env[:, None] + np.arange(4)) % 4
    first_valid = state < 2
    second_valid = state % 2 == 0
    first_step = (env % 5 + 1).astype(np.float32) / 8
    second_step = (env % 5).astype(np.float32) / 8
    second_step = .5 - second_step
    first_velocity = np.full_like(start, [8, -4, 2])
    second_velocity = np.full_like(start, [-2, 6, 4])
    first_velocity[~first_valid] = [np.nan, np.inf, -np.inf]
    second_velocity[~second_valid] = [np.inf, -np.inf, np.nan]

    first = compiled_advance(kernel, 1, start, first_velocity, first_step, first_valid)
    second = compiled_advance(kernel, 2, first, second_velocity, second_step, second_valid)
    elapsed1 = first_step[:, None] * first_valid
    elapsed2 = second_step[:, None] * second_valid
    delta = np.stack((8 * elapsed1 - 2 * elapsed2, -4 * elapsed1 + 6 * elapsed2,
                      2 * elapsed1 + 4 * elapsed2), axis=-1)
    np.testing.assert_array_equal(second, start + delta, strict=True)


@pytest.mark.compiled
@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("nenv", [1, 7, 129])
def test_cancellation(compiled_advance, nenv):
    from neuron_sim.mpm.core.mpm_particle_advection.kernel import build

    kernel = build(nparticle=1)
    start = np.arange(nenv * 3, dtype=np.float32).reshape(nenv, 1, 3)
    velocity = np.full_like(start, [4, -8, 2])
    valid = np.ones((nenv, 1), bool)
    first = compiled_advance(kernel, 1, start, velocity, .25, valid)
    np.testing.assert_array_equal(first, start + np.array([1, -2, .5], np.float32), strict=True)
    second = compiled_advance(kernel, 2, first, -velocity, .25, valid)
    np.testing.assert_array_equal(second, start, strict=True)


@pytest.mark.compiled
@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("nenv", [7, 129])
@pytest.mark.parametrize("field", ["dt", "velocity_new"])
def test_last_environment(compiled_advance, nenv, field):
    from neuron_sim.mpm.core.mpm_particle_advection.kernel import build

    kernel = build(nparticle=5)
    start = np.arange(nenv * 15, dtype=np.float32).reshape(nenv, 5, 3)
    valid = np.ones((nenv, 5), bool)
    velocity = np.full_like(start, [4, -2, 8])
    step = np.full(nenv, .25, np.float32)
    first = compiled_advance(kernel, 1, start, velocity, step, valid)
    expected = start + np.array([2, -1, 4], np.float32)
    if field == "dt":
        step[-1] = .75
        expected[-1] += [2, -1, 4]
    else:
        velocity[-1, -1] = [-4, 2, 16]
        expected[-1, -1] += [-2, 1, 2]
    second = compiled_advance(kernel, 2, first, velocity, step, valid)
    np.testing.assert_array_equal(second, expected, strict=True)
