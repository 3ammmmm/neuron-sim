"""Directed cable nodal loads, masks and physical batch boundaries in the NKI simulator and as a trn2 program.

The compiled cases run directed cable loads across frames in trn2 compiler-side simulation.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.cable.core.cable_nodal_force import run as reference
from tests.support import compiled


def check(result, expected):
    actual, counts = result
    target, numbers = expected
    assert actual.shape == target.shape and actual.dtype == np.float32
    np.testing.assert_array_equal(counts, numbers, strict=True)
    np.testing.assert_array_equal(actual[numbers == 0], 0)
    finite = np.isfinite(target)
    np.testing.assert_array_equal(actual[~finite], target[~finite], strict=True)
    error = np.zeros(target.shape, np.float64)
    values = target[finite].astype(np.float64)
    error[finite] = np.abs(actual[finite] - values) / (np.abs(values) + 1)
    if error.size:
        worst = np.unravel_index(error.argmax(), error.shape)
        assert error[worst] <= 16 * np.finfo(np.float32).eps, (worst, error[worst])


def compare(*args):
    from neuron_sim.cable.core import cable_node_force as cable

    result = cable.run(*args)
    check(result, reference(*args))
    return result


@pytest.mark.simulator
@pytest.mark.parametrize('reverse', [False, True])
def test_directed_edge(reverse):
    edges = np.array([[3, 0] if reverse else [0, 3]])
    start = np.array([[[1, -2, 4]]], np.float32)
    end = np.array([[[7, 6, -5]]], np.float32)
    force, count = compare(edges, start, end, True, 4)
    np.testing.assert_array_equal(force[0, [0, 3]], [[7, 6, -5], [1, -2, 4]] if reverse else [[1, -2, 4], [7, 6, -5]])
    np.testing.assert_array_equal(count, [[1, 0, 0, 1]])


@pytest.mark.simulator
def test_corner_fixed_ends():
    edges = np.array([[0, 1], [1, 2]])
    start = np.array([[[3, 0, 0], [0, 0, -2]]], np.float32)
    force, count = compare(edges, start, -start, True, 3)
    np.testing.assert_array_equal(force, [[[3, 0, 0], [-3, 0, -2], [0, 0, 2]]])
    np.testing.assert_array_equal(count, [[1, 2, 1]])


@pytest.mark.simulator
@pytest.mark.parametrize('reverse', [False, True])
def test_chain_cancellation(reverse):
    edges = np.column_stack((np.arange(17), np.arange(1, 18)))
    start = np.broadcast_to(np.array([2, -3, 9], np.float32), (7, 17, 3))
    force, count = compare(edges[:, ::-1] if reverse else edges, start, -start, True, 18)
    np.testing.assert_array_equal(force[:, 1:-1], 0)
    np.testing.assert_array_equal(count[:, 1:-1], 2)
    np.testing.assert_array_equal(force[:, 0], start[:, 0] * (-1 if reverse else 1))


@pytest.mark.simulator
def test_repeated_node_and_self_loop_order():
    edges = np.array([[2, 5], [5, 5], [5, 2], [2, 5]])
    start = np.array([[[0, 0, 0], [-2**26, 2, 0], [0, 0, 0], [0, 1, 2]]], np.float32)
    end = np.array([[[2**26, 0, 3], [1, 0, 0], [2, 3, 4], [0, 0, 0]]], np.float32)
    force, count = compare(edges, start, end, True, 7)
    np.testing.assert_array_equal(force[0, 5], [1, 2, 3])
    np.testing.assert_array_equal(count[0, [2, 5]], [3, 5])


@pytest.mark.simulator
@pytest.mark.parametrize('nnode', [0, 4])
def test_no_edges(nnode):
    empty = np.empty((7, 0, 3), np.float32)
    compare(np.empty((0, 2), np.int32), empty, empty, False, nnode)


@pytest.mark.simulator
def test_all_disabled():
    loads = np.full((7, 3, 3), np.nan, np.float32)
    compare(np.array([[2, 0], [2, 1], [1, 3]]), loads, loads, False, 4)


@pytest.mark.simulator
@pytest.mark.parametrize('active', [False, True])
def test_nonfinite_locality(active):
    edges = np.array([[0, 1], [1, 2], [2, 3]])
    start = np.ones((129, 3, 3), np.float32)
    end = -start.copy()
    start[128, 1] = [np.nan, np.inf, -np.inf]
    end[128, 1] = [-np.inf, np.nan, 4]
    force, _ = compare(edges, start, end, [True, active, True], 5)
    np.testing.assert_array_equal(np.flatnonzero(~np.isfinite(force).all(axis=(1, 2))), [128] if active else [])


def physical(kernel, edges, start, end, valid, nnode):
    data = SimpleNamespace(nenv=len(start), force_start=start, force_end=end, edge_valid=valid)
    width = 128 * kernel.G
    forces, counts = [], []
    for batch, args in enumerate(kernel.batches(data)):
        size = min(width, data.nenv - batch * width)
        force, count = kernel.simulate_batch(*args)
        assert force.shape == (128, kernel.G, nnode, 3) and force.dtype == np.float32
        assert count.shape == (128, kernel.G, nnode, 1) and count.dtype == np.int32
        forces.append(force.reshape(width, nnode, 3)[:size])
        counts.append(count.reshape(width, nnode)[:size])
        if size < width:
            poisoned = tuple(arg.copy() for arg in args)
            for arg in poisoned[:2]:
                arg.reshape(width, -1)[size:] = np.nan
            poisoned[2].reshape(width, -1)[size:] = 1
            other_force, other_count = kernel.simulate_batch(*poisoned)
            np.testing.assert_array_equal(other_force.reshape(width, nnode, 3)[:size], forces[-1])
            np.testing.assert_array_equal(other_count.reshape(width, nnode)[:size], counts[-1])
    result = np.concatenate(forces), np.concatenate(counts)
    check(result, reference(edges, start, end, valid, nnode))
    return result


@pytest.mark.simulator
@pytest.mark.parametrize('nenv, group', [(1, 1), (7, 1), (129, 1), (129, 2)])
def test_middle_edge_second_frame(nenv, group, monkeypatch):
    import nki

    from neuron_sim.cable.core import cable_node_force as cable

    edges = np.array([[4, 2], [6, 1], [2, 6], [1, 0], [0, 5]])
    kernel = cable.build(edges, 8, G=group)
    launches = []
    simulate = nki.simulate

    def record(function):
        launches.append(function)
        return simulate(function)

    monkeypatch.setattr(nki, 'simulate', record)
    rng = np.random.default_rng(104)
    start, end = rng.standard_normal((2, nenv, len(edges), 3)).astype(np.float32)
    valid = rng.random((nenv, len(edges))) > .3
    valid[-1] = [True, True, False, True, True]
    before, first = physical(kernel, edges, start, end, valid, 8)
    start[-1, 2], end[-1, 2] = [3, -5, 1], [-4, 7, 9]
    valid[-1, 2] = True
    after, second = physical(kernel, edges, start, end, valid, 8)
    assert len(launches) == 2 * ((nenv + 128 * group - 1) // (128 * group) + 1)
    assert all(function is kernel.function for function in launches)
    np.testing.assert_array_equal(after[:-1], before[:-1])
    np.testing.assert_array_equal(second[:-1], first[:-1])
    far = [0, 1, 3, 4, 5, 7]
    np.testing.assert_array_equal(after[-1, far], before[-1, far])
    np.testing.assert_array_equal(second[-1, far], first[-1, far])
    np.testing.assert_array_equal(second[-1, [2, 6]] - first[-1, [2, 6]], [1, 1])
    np.testing.assert_array_equal(after[-1, [2, 6]], before[-1, [2, 6]] + [start[-1, 2], end[-1, 2]])


@pytest.fixture
def compiler(monkeypatch):
    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    return compiled.fresh()


def _check(force, count, expected):
    target, numbers = expected
    np.testing.assert_array_equal(count, numbers, strict=True)
    np.testing.assert_array_equal(force[numbers == 0], 0)
    finite = np.isfinite(target)
    np.testing.assert_array_equal(np.isfinite(force), finite)
    np.testing.assert_array_equal(force[~finite], target[~finite], strict=True)
    ratio = np.zeros(target.shape, np.float64)
    values = target[finite].astype(np.float64)
    ratio[finite] = np.abs(force[finite] - values) / (np.abs(values) + 1)
    worst = np.unravel_index(ratio.argmax(), ratio.shape)
    assert ratio[worst] <= 16 * np.finfo(np.float32).eps, (worst, ratio[worst])


def _frame(compiler, folder, kernel, edges, nnode, data):
    expected = reference(edges, data.force_start, data.force_end, data.edge_valid, nnode)
    batches = []
    for index, args in enumerate(kernel.batches(data)):
        artifacts = folder / str(index)
        artifacts.mkdir(parents=True)
        neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(artifacts),
                                              simulate_compiled=True)
        size = Path(neff).stat().st_size
        stats = compiler.instruction_counts(artifacts)
        assert size > 0 and stats.get('TENSOR_TENSOR', 0) > 0
        force, count = outputs
        assert force.shape == (128, 1, nnode, 3) and force.dtype == np.float32
        assert count.shape == (128, 1, nnode, 1) and count.dtype == np.int32
        batches.append((force[:, 0], count[:, 0, :, 0]))
    assert len(batches) == (data.nenv + 127) // 128
    force, count = (np.concatenate(parts)[:data.nenv] for parts in zip(*batches, strict=True))
    _check(force, count, expected)
    return force, count


@pytest.mark.compiled
@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('nodes', [(3, 0), (0, 1, 2, 3), (3, 2, 1, 0)], ids=['single', 'forward', 'reverse'])
def test_compiled_frames(compiler, tmp_path, nenv, nodes):
    from neuron_sim.cable.core import cable_node_force
    from neuron_sim.runtime import conv as _conv

    edges = np.column_stack((nodes[:-1], nodes[1:]))
    kernel = cable_node_force.build(edges, 5, G=1)
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    scale = np.arange(1, nenv + 1, dtype=np.float32)[:, None, None]
    start = scale * np.array([[1, -2, 4], [-3, 5, 7], [8, 6, -9]], np.float32)[:len(edges)]
    end = scale * np.array([[11, 3, -5], [-8, -6, 9], [2, -7, 13]], np.float32)[:len(edges)]
    valid = np.ones((nenv, len(edges)), bool)
    data = SimpleNamespace(nenv=nenv, force_start=start, force_end=end, edge_valid=valid)
    middle = len(edges) // 2
    sides = edges[middle]
    far = np.setdiff1d(np.arange(5), sides)
    first = _frame(compiler, tmp_path / 'initial', kernel, edges, 5, data)
    original = np.stack((start[-1, middle], end[-1, middle]))
    valid[-1, middle] = False
    off = _frame(compiler, tmp_path / 'withdrawn', kernel, edges, 5, data)
    start[-1, middle], end[-1, middle] = [17, -11, 3], [-4, 19, 8]
    valid[-1, middle] = True
    restored = _frame(compiler, tmp_path / 'restored', kernel, edges, 5, data)

    for frame in (first, off, restored):
        force, count = frame
        np.testing.assert_array_equal(force[:, 4], 0)
        np.testing.assert_array_equal(count[:, 4], 0)
        for current, baseline in zip(frame, first, strict=True):
            np.testing.assert_array_equal(current[:-1], baseline[:-1])
            np.testing.assert_array_equal(current[-1, far], baseline[-1, far])
        if middle:
            np.testing.assert_array_equal(force[:, nodes[0]], start[:, 0])
            np.testing.assert_array_equal(force[:, nodes[-1]], end[:, -1])
    if middle:
        np.testing.assert_array_equal(first[0][:, nodes[2]], 0)
        np.testing.assert_array_equal(first[1][:, nodes[2]], 2)
        np.testing.assert_array_equal(off[0][-1, sides], [end[-1, 0], start[-1, 2]])
    for (force, count), loads in ((first, original), (restored, [start[-1, middle], end[-1, middle]])):
        np.testing.assert_array_equal(force[-1, sides], off[0][-1, sides] + loads)
        np.testing.assert_array_equal(count[-1, sides], off[1][-1, sides] + 1)


@pytest.mark.compiled
@pytest.mark.parametrize('active', [False, True])
def test_compiled_nonfinite(compiler, tmp_path, active):
    from neuron_sim.cable.core import cable_node_force

    edges = np.array([[0, 1], [1, 2], [2, 3]])
    kernel = cable_node_force.build(edges, 5, G=1)
    start = np.ones((7, 3, 3), np.float32)
    end = -start.copy()
    start[-1, 1], end[-1, 1] = [np.nan, np.inf, -np.inf], [-np.inf, np.nan, 4]
    valid = np.ones((7, 3), bool)
    valid[-1, 1] = active
    data = SimpleNamespace(nenv=7, force_start=start, force_end=end, edge_valid=valid)
    force, _ = _frame(compiler, tmp_path / 'nonfinite', kernel, edges, 5, data)
    np.testing.assert_array_equal(np.flatnonzero(~np.isfinite(force).all(axis=(1, 2))), [6] if active else [])
