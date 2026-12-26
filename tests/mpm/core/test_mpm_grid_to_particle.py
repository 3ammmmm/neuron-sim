"""Exact sums and analytic velocity fields for explicit MPM interpolation.

The kernel cases check exact reference fields and independent particle sums on the NKI simulator.
The compiled cases check the kernel's compiled gathers against the reference and explicit local sums.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.mpm.core.mpm_grid_to_particle.reference import mpm_grid_to_particle
from neuron_sim.mpm.core.mpm_grid_update.reference import mpm_grid_update


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


@pytest.fixture(params=[1, 7, 129])
def nenv(request):
    return request.param


def test_single_shared_and_repeated_nodes(dtype):
    grid = np.array([[[4, -8, 2], [-2, 6, 8], [8, 4, -4]]], dtype=dtype)
    index = np.array([[[2, 0, 1], [1, 0, 2], [0, 1, 0]]])
    weight = np.array([[[1, 0, 0], [0.25, 0.75, 0], [0.5, 0.5, 0.25]]], dtype=dtype)
    actual = mpm_grid_to_particle(grid, index, weight, np.ones((1, 3), bool), np.ones_like(index, bool))
    expected = np.array([[[8, 4, -4], [2.5, -4.5, 3.5], [2, -3, 5.5]]], dtype=dtype)
    np.testing.assert_array_equal(actual, expected, strict=True)


def test_reference_mask_before_gather(dtype):
    grid = np.array([[[2, -6, 4], [np.nan, np.inf, -np.inf]]], dtype=dtype)
    index = np.array([[[99, 0, 1, -8], [99, 1, 0, 0], [1, 99, 0, 0]]])
    weight = np.array([[[5, 0.5, 0, np.nan], [1, 1, 1, 1], [0, 0, 0, 0]]], dtype=dtype)
    neighbors = np.ones_like(index, bool)
    neighbors[0, 0] = [False, True, True, False]
    with np.errstate(all='raise'):
        actual = mpm_grid_to_particle(grid, index, weight, np.array([[True, False, True]]), neighbors)
    expected = np.array([[[1, -3, 2], [0, 0, 0], [0, 0, 0]]], dtype=dtype)
    np.testing.assert_array_equal(actual, expected, strict=True)


def test_no_nodes_with_only_padding(dtype):
    grid = np.empty((1, 0, 3), dtype=dtype)
    index = np.full((1, 2, 1), -1)
    actual = mpm_grid_to_particle(grid, index, np.ones_like(index, dtype), np.array([[True, False]]),
                                  np.array([[[False], [True]]]))
    np.testing.assert_array_equal(actual, np.zeros((1, 2, 3), dtype=dtype), strict=True)


@pytest.mark.parametrize('node', [-1, 2])
def test_active_index_must_be_in_grid(dtype, node):
    grid = np.zeros((1, 2, 3), dtype=dtype)
    with pytest.raises(IndexError):
        mpm_grid_to_particle(grid, np.array([[[node]]]), np.ones((1, 1, 1), dtype),
                             np.ones((1, 1), bool), np.ones((1, 1, 1), bool))


@pytest.mark.parametrize('linear', [False, True], ids=['constant', 'linear'])
def test_analytic_field(dtype, nenv, linear):
    def field(points):
        offset = np.arange(nenv, dtype=dtype)[:, None, None] + np.array([3, -2, 5], dtype=dtype)
        gradient = np.array([[2, -3, 1], [4, 1, -2], [-1, 2, 3]], dtype=dtype)
        return offset + points @ gradient * linear

    nodes = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=dtype)
    points = np.array([[0.125, 0.25, 0.5], [0.5, 0, 0.25]], dtype=dtype)
    index = np.broadcast_to([3, 0, 2, 1], (nenv, 2, 4))
    weights = np.array([[0.5, 0.125, 0.25, 0.125], [0.25, 0.25, 0, 0.5]], dtype=dtype)
    actual = mpm_grid_to_particle(field(nodes), index, np.broadcast_to(weights, index.shape),
                                  np.ones((nenv, 2), bool), np.ones_like(index, bool))
    np.testing.assert_array_equal(actual, field(points), strict=True)


def test_grid_update_empty_node(dtype, nenv):
    mass = np.broadcast_to(np.array([2, 0], dtype=dtype), (nenv, 2))
    momentum = np.full((nenv, 2, 3), 8, dtype=dtype)
    force = np.full_like(momentum, 4)
    grid = mpm_grid_update(mass, momentum, force, np.array([0, -2, -8], dtype=dtype), dtype(0.5))
    index = np.broadcast_to([[0, 1], [1, 1]], (nenv, 2, 2))
    weight = np.broadcast_to(np.array([0.25, 0.75], dtype=dtype), index.shape)
    actual = mpm_grid_to_particle(grid, index, weight, np.ones((nenv, 2), bool), np.ones_like(index, bool))
    expected = np.zeros((nenv, 2, 3), dtype=dtype)
    expected[:, 0] = [1.25, 1, 0.25]
    np.testing.assert_array_equal(actual, expected, strict=True)


def test_independent_particle_sums(dtype, nenv):
    rng = np.random.default_rng(307)
    grid = rng.integers(-64, 65, (nenv, 11, 3)).astype(dtype) / dtype(4)
    index = rng.integers(0, 11, (nenv, 6, 5))
    weight = rng.integers(0, 9, index.shape).astype(dtype) / dtype(8)
    particles = rng.random((nenv, 6)) > 0.2
    neighbors = rng.random(index.shape) > 0.3
    expected = np.zeros((nenv, 6, 3), dtype=dtype)
    for env, particle in np.ndindex(particles.shape):
        if not particles[env, particle]:
            continue
        for slot in range(index.shape[2]):
            if neighbors[env, particle, slot]:
                node = index[env, particle, slot]
                expected[env, particle] += grid[env, node] * weight[env, particle, slot]

    actual = mpm_grid_to_particle(grid, index, weight, particles, neighbors)
    np.testing.assert_array_equal(actual, expected, strict=True)


def check(grid, index, weight, particles, neighbors, kernel=None):
    from neuron_sim.runtime.conv import CAPACITY
    from tests.support.kernel_contract_checks import simulator_only
    from neuron_sim.mpm.core.mpm_grid_to_particle.kernel import build

    nenv, count, width = index.shape
    if kernel is None:
        kernel = build(nnode=grid.shape[1], nparticle=count, nneighbor=width)
    data = SimpleNamespace(nenv=nenv, grid_velocity=grid, node_index=index, weight=weight,
                           particle_valid=particles, neighbor_valid=neighbors)
    expected = np.zeros((nenv, count, 3), np.float32)
    for env, particle in np.ndindex(particles.shape):
        if not particles[env, particle]:
            continue
        for slot in range(width):
            key = env, particle, slot
            if neighbors[key] and weight[key] != 0:
                expected[env, particle] += weight[key] * grid[env, index[key]]
    numpy_ref = mpm_grid_to_particle(grid, index, weight, particles, neighbors)
    np.testing.assert_array_equal(numpy_ref, expected, strict=True)
    batches = []
    with np.errstate(all="raise"):
        for args in kernel.batches(data):
            with simulator_only():
                result = kernel.simulate_batch(*args)
            assert result.shape == (128, kernel.G, count, 3)
            batches.append(result)
    size = 128 * kernel.G
    assert len(batches) == (nenv + size - 1) // size
    assert 0 < kernel.sbuf_peak <= CAPACITY
    assert kernel.instructions["Vector"] > 0
    if grid.shape[1] and width:
        assert kernel.instructions["DMA"] == 6
        assert kernel.instructions["GpSimd"] == 3 * kernel.G
    actual = np.concatenate(batches).reshape(-1, count, 3)
    np.testing.assert_array_equal(actual[:nenv], numpy_ref, strict=True)
    np.testing.assert_array_equal(actual[nenv:], np.broadcast_to(expected[0], actual[nenv:].shape), strict=True)
    return actual[:nenv]


@pytest.mark.simulator
@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("nenv", [1, 7, 129])
@pytest.mark.parametrize("linear", [False, True], ids=["constant", "linear"])
def test_field(nenv, linear):
    def field(points):
        offset = np.arange(nenv, dtype=np.float32)[:, None, None] + np.array([3, -2, 5], np.float32)
        gradient = np.array([[2, -3, 1], [4, 1, -2], [-1, 2, 3]], np.float32)
        return offset + points @ gradient * linear

    nodes = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], np.float32)
    points = np.array([[.125, .25, .5], [.5, 0, .25]], np.float32)
    index = np.broadcast_to([3, 0, 2, 1], (nenv, 2, 4))
    weight = np.array([[.5, .125, .25, .125], [.25, .25, 0, .5]], np.float32)
    actual = check(field(nodes), index, np.broadcast_to(weight, index.shape),
                   np.ones((nenv, 2), bool), np.ones_like(index, bool))
    np.testing.assert_array_equal(actual, field(points), strict=True)


@pytest.mark.simulator
@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_repeated_and_nonunit():
    grid = np.array([[[4, -8, 2], [-2, 6, 8], [8, 4, -4]]], np.float32)
    index = np.array([[[2, 0, 1], [1, 0, 2], [0, 1, 0]]])
    weight = np.array([[[1, 0, 0], [.25, .75, 0], [.5, .5, .25]]], np.float32)
    actual = check(grid, index, weight, np.ones((1, 3), bool), np.ones_like(index, bool))
    expected = np.array([[[8, 4, -4], [2.5, -4.5, 3.5], [2, -3, 5.5]]], np.float32)
    np.testing.assert_array_equal(actual, expected, strict=True)


@pytest.mark.simulator
@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_kernel_mask_before_gather():
    grid = np.array([[[np.nan, np.inf, -np.inf], [2, -6, 4]]], np.float32)
    index = np.array([[[99, 1, 0, -8], [99, 1, 0, 0], [0, 99, -5, 0], [0, 1, 1, 1]]])
    weight = np.array([[[5, .5, 0, np.nan], [1, np.nan, 1, 1], [0, -0., 0, 0], [1, 1, 1, 1]]], np.float32)
    neighbors = np.ones_like(index, bool)
    neighbors[0, 0] = [False, True, True, False]
    neighbors[0, 3] = False
    actual = check(grid, index, weight, np.array([[True, False, True, True]]), neighbors)
    expected = np.array([[[1, -3, 2], [0, 0, 0], [0, 0, 0], [0, 0, 0]]], np.float32)
    np.testing.assert_array_equal(actual, expected, strict=True)


@pytest.mark.simulator
@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("nodes, width", [(0, 1), (3, 0)])
def test_empty_stencil(nodes, width):
    index = np.full((1, 2, width), -1)
    check(np.zeros((1, nodes, 3), np.float32), index, np.ones_like(index, np.float32),
          np.array([[True, False]]), np.zeros_like(index, bool))


@pytest.mark.simulator
@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("nenv", [1, 7, 129])
def test_grid_update(nenv):
    mass = np.broadcast_to(np.array([2, 0], np.float32), (nenv, 2))
    momentum = np.full((nenv, 2, 3), 8, np.float32)
    grid = mpm_grid_update(mass, momentum, np.full_like(momentum, 4), np.array([0, -2, -8], np.float32),
                           np.float32(.5))
    index = np.broadcast_to([[0, 1], [1, 1]], (nenv, 2, 2))
    weight = np.broadcast_to(np.array([.25, .75], np.float32), index.shape)
    actual = check(grid, index, weight, np.ones((nenv, 2), bool), np.ones_like(index, bool))
    expected = np.zeros((nenv, 2, 3), np.float32)
    expected[:, 0] = [1.25, 1, .25]
    np.testing.assert_array_equal(actual, expected, strict=True)


@pytest.mark.simulator
@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("nenv, group", [(1, 1), (7, 1), (129, 1), (129, 2)])
def test_runtime_locality(nenv, group):
    from neuron_sim.mpm.core.mpm_grid_to_particle.kernel import build

    kernel = build(G=group, nnode=11, nparticle=6, nneighbor=5)
    rng = np.random.default_rng(307)
    for low in (0, -8):
        grid = rng.integers(-64, 65, (nenv, 11, 3)).astype(np.float32) / 4
        index = rng.integers(0, 11, (nenv, 6, 5))
        weight = rng.integers(low, 9, index.shape).astype(np.float32) / 8
        particles = rng.random((nenv, 6)) > .2
        neighbors = rng.random(index.shape) > .3
        fields = grid, index, weight, particles, neighbors
        baseline = check(*fields, kernel)
        order = rng.permutation(nenv)
        shuffled = check(*(field[order] for field in fields), kernel)
        np.testing.assert_array_equal(shuffled, baseline[order], strict=True)


def mixed(nenv):
    env = np.arange(nenv, dtype=np.int32)
    code = (8 * env[:, None] + np.arange(7) + 1).astype(np.float32)
    grid = np.stack((code, 3 - 2 * code, (code % 8) ** 2 + 7), axis=-1)
    grid[:, 5] = 0
    index = np.tile(np.array([[0, 1, 0, 2], [3, 5, 4, 6], [5, 5, 5, 5],
                              [2, 1, 3, 4], [1, 0, 3, 2], [6, 2, 1, 0]], np.int32), (nenv, 1, 1))
    index[:, 0] = (index[:, 0] + env[:, None]) % 5
    weight = np.tile(np.array([[.5, .25, .75, -.25], [.25, .75, .5, 2], [1, .5, .25, .25],
                               [1, 2, 3, 4], [1, 1, 1, 1], [0, -0., 0, 0]], np.float32), (nenv, 1, 1))
    weight[:, 0, 0] += (env % 3) * .125
    particles = np.ones((nenv, 6), bool)
    particles[:, 3] = False
    neighbors = np.ones_like(index, bool)
    neighbors[:, 1, 2] = env % 2 == 0
    neighbors[:, 1, 3] = False
    neighbors[:, 4] = False
    return SimpleNamespace(nenv=nenv, grid_velocity=grid, node_index=index, weight=weight,
                           particle_valid=particles, neighbor_valid=neighbors)


def reference(data):
    expected = np.zeros((*data.particle_valid.shape, 3), np.float32)
    for env, particle in np.argwhere(data.particle_valid):
        for slot in np.flatnonzero(data.neighbor_valid[env, particle]):
            weight = data.weight[env, particle, slot]
            if weight != 0:
                node = data.node_index[env, particle, slot]
                expected[env, particle] += weight * data.grid_velocity[env, node]
    numpy_ref = mpm_grid_to_particle(data.grid_velocity, data.node_index, data.weight,
                                     data.particle_valid, data.neighbor_valid)
    np.testing.assert_array_equal(numpy_ref, expected, strict=True)
    return numpy_ref


@pytest.fixture(scope="module")
def kernel():
    from neuron_sim.runtime.conv import CAPACITY
    from neuron_sim.mpm.core.mpm_grid_to_particle.kernel import build

    result = build(G=1, nnode=7, nparticle=6, nneighbor=4)
    assert 0 < result.sbuf_peak <= CAPACITY
    assert result.instructions["GpSimd"] == 3
    assert result.instructions["DMA"] == 6
    return result


@pytest.fixture
def run(kernel, tmp_path, monkeypatch):
    monkeypatch.setenv("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    monkeypatch.setenv("NEURON_LOGICAL_NC_CONFIG", "1")
    from tests.support.compiled import compile_trn2, instruction_counts

    def check(data, frame):
        expected = reference(data)
        batches = []
        for batch, args in enumerate(kernel.batches(data)):
            folder = tmp_path / f"{frame}-{batch}"
            folder.mkdir()
            neff, result = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            assert instruction_counts(folder)["GATHER"] == 3
            assert result.shape == (128, 1, 6, 3)
            assert np.isfinite(result).all()
            batches.append(result[:, 0])
        assert len(batches) == (data.nenv + 127) // 128
        physical = np.concatenate(batches)
        actual, padding = physical[:data.nenv], physical[data.nenv:]
        np.testing.assert_array_equal(actual, expected, strict=True)
        np.testing.assert_array_equal(padding, np.broadcast_to(expected[0], padding.shape), strict=True)
        return actual

    return check


@pytest.mark.compiled
@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("field, env, affected", [
    ("node_index", 128, [0]), ("weight", 3, [0]), ("neighbor_valid", 3, [1]),
    ("particle_valid", 3, [3]), ("grid_velocity", 3, [1, 2]),
])
def test_runtime_binding(run, field, env, affected):
    data = mixed(129 if env == 128 else 7)
    before = run(data, "before")
    if field == "node_index":
        data.node_index[env, 0, 2] = 0
    elif field == "weight":
        data.weight[env, 0, 1] = -.5
    elif field == "neighbor_valid":
        data.neighbor_valid[env, 1, 2] = True
    elif field == "particle_valid":
        data.particle_valid[env, 3] = True
    else:
        data.grid_velocity[env, 5] = [4, -8, 2]
    after = run(data, "after")
    changed = np.zeros_like(data.particle_valid)
    changed[env, affected] = True
    np.testing.assert_array_equal(np.any(before != after, axis=-1), changed, strict=True)


@pytest.mark.compiled
@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("nenv", [1, 7, 129])
def test_inactive_isolation(run, nenv):
    data = mixed(nenv)
    before = run(data, "clean")
    data.grid_velocity[:, 6] = [np.nan, np.inf, -np.inf]
    data.node_index[1::2, 1, 2] = 99
    data.weight[:, 1, 3] = np.nan
    data.node_index[:, 3] = [-9, 77, 6, 1]
    data.weight[:, 3, 3] = np.nan
    data.node_index[:, 4] = [6, 99, -1, 0]
    data.node_index[:, 5] = [6, -3, 99, 0]
    after = run(data, "poison")
    np.testing.assert_array_equal(after, before, strict=True)
    np.testing.assert_array_equal(after[:, 2:], np.zeros_like(after[:, 2:]), strict=True)
