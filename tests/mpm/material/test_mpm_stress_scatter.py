"""Independent energy and virtual-work checks on exactly representable fixtures.

The kernel cases check float32 material response, slot isolation and shared-node accumulation.
The compiled cases run lowered trn2 programs, not frontend simulation, on the same physical batches.
"""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.mpm.core.mpm_layout import Layout
from neuron_sim.mpm.material.mpm_stress_scatter.reference import mpm_stress_scatter


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def _derivative(matrix, direction, lame, shear):
    """Five-point differentiation is exact for this directional quartic."""
    def energy(step):
        columns = (matrix + step * direction).T
        normal = [(axis.dot(axis) - 1) / 2 for axis in columns]
        mixed = sum(columns[first].dot(columns[second]) ** 2 for first, second in ((0, 1), (1, 2), (2, 0)))
        return lame * sum(normal) ** 2 / 2 + shear * (sum(value**2 for value in normal) + mixed / 2)

    return (energy(-0.5) - energy(0.5) + 8 * (energy(0.25) - energy(-0.25))) / 3


def _inputs(dtype, matrices, nenv=1):
    shape = (nenv, len(matrices))
    gradient = np.broadcast_to(np.array(matrices, dtype=dtype), (*shape, 3, 3)).copy()
    volume = np.full(shape, 0.25, dtype=dtype)
    lame = np.full(shape, 3, dtype=dtype)
    shear = np.full(shape, 2, dtype=dtype)
    nodes = np.broadcast_to(np.array([4, 0, 2], np.int32), (*shape, 3)).copy()
    directions = np.array([[1, -2, 0.5], [0, 1, -1], [-1, 1, 0.5]], dtype=dtype)
    weights = np.broadcast_to(directions, (*shape, 3, 3)).copy()
    return gradient, volume, lame, shear, nodes, weights, np.ones(shape, bool), np.ones(nodes.shape, bool), 6


def reference_check(inputs):
    gradient, volume, lame, shear, nodes, weights, enabled, neighbors, nnode = inputs
    piola = np.zeros(gradient.shape)
    tau = np.zeros(gradient.shape)
    force = np.zeros(weights.shape)
    grid = np.zeros((len(enabled), nnode, 3))
    valid = np.zeros_like(enabled)
    basis = np.eye(3)
    for env, particle in np.ndindex(enabled.shape):
        key = (env, particle)
        matrix = gradient[key].astype(np.float64)
        if not enabled[key] or not np.isfinite(matrix).all() or np.linalg.det(matrix) <= 0:
            continue
        valid[key] = True
        params = float(lame[key]), float(shear[key])
        for row, axis in enumerate(basis):
            for col, other in enumerate(basis):
                piola[key][row, col] = _derivative(matrix, np.outer(axis, other), *params)
                tau[key][row, col] = _derivative(matrix, np.outer(axis, other) @ matrix, *params)
        for slot, node in enumerate(nodes[key]):
            if not neighbors[key][slot]:
                continue
            for component, axis in enumerate(basis):
                variation = np.outer(axis, weights[key][slot]) @ matrix
                value = -float(volume[key]) * _derivative(matrix, variation, *params)
                force[key][slot, component] = value
                grid[env, node, component] += value

    with np.errstate(all='raise'):
        actual = mpm_stress_scatter(*inputs)
    for result, expected in zip(actual, (piola, tau, force, grid, valid), strict=True):
        assert result.dtype == (np.dtype(bool) if expected is valid else gradient.dtype)
        np.testing.assert_array_equal(result, expected)
    return actual


SHEAR = [[1, 0.5, 0], [0, 1, 0], [0, 0, 1]]
MIXED = [[1.5, 0.25, 0], [0, 1, -0.5], [0.5, 0, 0.75]]


@pytest.mark.parametrize('matrix', [
    pytest.param(np.eye(3), id='rest'),
    pytest.param([[0, -1, 0], [1, 0, 0], [0, 0, 1]], id='rotation'),
    pytest.param(np.diag([1, 1, 1.5]), id='stretch'),
    pytest.param(np.diag([0.75, 0.75, 0.75]), id='compression'),
    pytest.param(SHEAR, id='shear'),
    pytest.param(MIXED, id='mixed'),
])
def test_energy_and_virtual_work(dtype, matrix):
    _, _, _, grid, _ = reference_check(_inputs(dtype, [matrix]))
    np.testing.assert_array_equal(grid.sum(axis=1), 0)


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_shared_and_repeated_nodes(dtype, nenv):
    inputs = _inputs(dtype, [SHEAR, MIXED], nenv)
    gradient, volume, lame, shear, nodes = inputs[:5]
    volume[:, 1] = 1.5
    lame[:, 0] = 5
    shear[:, 1] = 1
    nodes[:, 1] = [0, 4, 4]
    gradient[-1, 0, 1, 2] = -0.25
    reference_check(inputs)


@pytest.mark.parametrize('bad', [0, -1, np.nan, np.inf])
def test_invalid_ratio_is_local(dtype, bad):
    inputs = _inputs(dtype, [SHEAR, MIXED], 7)
    gradient, volume, lame, shear, nodes, weights = inputs[:6]
    gradient[-1, 0, 0, 0] = bad
    volume[-1, 0] = lame[-1, 0] = shear[-1, 0] = np.nan
    nodes[-1, 0] = -1
    weights[-1, 0] = np.nan
    reference_check(inputs)


def test_masks_and_no_neighbors(dtype):
    inputs = _inputs(dtype, [MIXED, SHEAR, MIXED])
    _, _, _, _, nodes, weights, enabled, neighbors, _ = inputs
    enabled[0, 0] = False
    neighbors[0, 1] = False
    neighbors[0, 2, 1] = False
    inactive = ~enabled[..., None] | ~neighbors
    nodes[inactive] = 99
    weights[inactive] = np.nan
    reference_check(inputs)


def test_overflowed_ratio_and_empty_scatter(dtype):
    inputs = _inputs(dtype, [np.diag([np.finfo(dtype).max, 2, 1])])
    with np.errstate(all='raise'):
        outputs = mpm_stress_scatter(*inputs)
    for result in outputs:
        np.testing.assert_array_equal(result, 0)


def test_shared_material_scalars(dtype):
    inputs = _inputs(dtype, [MIXED, SHEAR])
    expected = reference_check(inputs)
    actual = mpm_stress_scatter(inputs[0], 0.25, 3, 2, *inputs[4:])
    for result, reference in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(result, reference, strict=True)


@pytest.mark.parametrize('node', [-1, 6])
def test_index_only_required_for_active_gradient(dtype, node):
    inputs = _inputs(dtype, [SHEAR])
    inputs[4][0, 0, 0] = node
    with pytest.raises(IndexError, match='outside grid'):
        mpm_stress_scatter(*inputs)
    inputs[5][0, 0, 0] = 0
    assert not mpm_stress_scatter(*inputs)[2][0, 0, 0].any()


MATRICES = {
    'rest': np.eye(3), 'rotation': [[0, -1, 0], [1, 0, 0], [0, 0, 1]],
    'stretch': np.diag([1, 1, 1.5]), 'compression': np.diag([.75, .75, .75]),
    'shear': [[1, .5, 0], [0, 1, 0], [0, 0, 1]], 'mixed': MIXED,
}
CASES = [*MATRICES, 'disabled', 'singular', 'inverted', 'nan', 'infinite', 'overflow',
         'no_neighbors', 'zero_gradient', 'masked_slot', 'shared', 'stress_overflow']
FRAMES = ['reference_volume', 'lame_lambda', 'shear_modulus', 'node_index']
READS = ('deformation_gradient', 'reference_volume', 'lame_lambda', 'shear_modulus',
         'node_index', 'weight_gradient', 'particle_valid', 'neighbor_valid')


def inputs(nenv, case):
    layout = Layout(nenv, 3, (2, 2, 2), 3, np.float32)
    shape = (nenv, layout.nparticle)
    matrix = np.array([MATRICES.get(case, MIXED), MATRICES['shear'], MIXED], np.float32)
    gradient = np.broadcast_to(matrix, (*shape, 3, 3)).copy()
    volume = np.full(shape, .25, np.float32)
    volume[:, 1] = 1.5
    lame = np.full(shape, 3, np.float32)
    shear = np.full(shape, 2, np.float32)
    nodes = np.broadcast_to(np.array([[7, 1, 0], [1, 7, 7], [4, 7, 1]], np.int32), (*shape, 3)).copy()
    directions = np.array([[1, -2, .5], [0, 1, -1], [-1, 1, .5]], np.float32)
    weights = np.broadcast_to(directions, (*shape, 3, 3)).copy()
    particles = np.ones(shape, bool)
    neighbors = np.ones(nodes.shape, bool)
    lame[:, 1] += np.arange(nenv) % 7
    nodes[:, 2, 0] = np.arange(nenv) % layout.nnode
    if case in ('disabled', 'singular', 'inverted', 'nan', 'infinite', 'overflow'):
        particles[-1, 0] = case != 'disabled'
        bad = {'disabled': 1., 'singular': 0., 'inverted': -1., 'nan': np.nan,
               'infinite': np.inf, 'overflow': np.finfo(np.float32).max}
        gradient[-1, 0] = np.diag([bad[case], 2, 1])
        volume[-1, 0] = lame[-1, 0] = shear[-1, 0] = np.nan
        nodes[-1, 0] = -1
        weights[-1, 0] = np.nan
    elif case in ('no_neighbors', 'masked_slot'):
        neighbors[-1, 0, :3 if case == 'no_neighbors' else 1] = False
        nodes[~neighbors] = np.iinfo(np.int32).min
        weights[~neighbors] = np.inf
    elif case in ('zero_gradient', 'stress_overflow'):
        if case == 'stress_overflow':
            gradient[-1, 0] = np.diag([1e12, 1, 1])
        weights[-1, 0, 0] = [-0., 0., 0.]
        nodes[-1, 0, 0] = np.iinfo(np.int32).max
    elif case == 'shared':
        layout = replace(layout, grid_shape=(2, 3, 2), nneighbor=2)
        nodes, weights, neighbors = nodes[:, :, :2], weights[:, :, :2], neighbors[:, :, :2]
        nodes[:] = layout.nnode - 1
    elif case == 'random':
        rng = np.random.default_rng(108)
        gradient[:] = np.eye(3) + rng.normal(0, .12, gradient.shape)
        for field in (volume, lame, shear):
            field[:] = rng.uniform(.1, 1, shape)
        weights[:] = rng.uniform(-1, 1, weights.shape)
        nodes[:] = rng.integers(layout.nnode, size=nodes.shape)
        neighbors[:] = rng.random(nodes.shape) > .2
        particles[:] = rng.random(shape) > .1
    args = (gradient, volume, lame, shear, nodes, weights, particles, neighbors)
    return layout, SimpleNamespace(nenv=nenv, **dict(zip(READS, args, strict=True)))


def compare(kernel, layout, data, launch, *, exact=True):
    from neuron_sim.runtime.conv import CAPACITY

    assert kernel.reads == READS
    assert 0 < kernel.sbuf_peak <= CAPACITY and kernel.instructions['DMA'] == 13
    args = tuple(getattr(data, name) for name in READS)
    with np.errstate(over='ignore', invalid='ignore'):
        expected = mpm_stress_scatter(*args, layout.nnode)
    batches = []
    for batch, packed in enumerate(kernel.batches(data)):
        indices = batch * 128 * kernel.G + np.arange(128 * kernel.G)
        indices[indices >= data.nenv] = 0
        for source, tile in zip(args, packed, strict=True):
            dtype = np.float32 if source.dtype == np.float32 else np.int32
            np.testing.assert_array_equal(tile, source[indices].astype(dtype).reshape(tile.shape), strict=True)
        outputs = launch(kernel, packed)
        for output, target in zip(outputs, expected, strict=True):
            assert output.shape[:2] == (128, kernel.G)
            assert output.dtype == (np.int32 if target.dtype == bool else np.float32)
        batches.append(outputs)
    assert len(batches) == (data.nenv + 128 * kernel.G - 1) // (128 * kernel.G)
    actual = []
    valid = expected[-1]
    inactive = ~valid[..., None] | ~data.neighbor_valid | ~np.any(data.weight_gradient != 0, axis=-1)
    empty = np.ones((data.nenv, layout.nnode), bool)
    env, particle, slot = np.nonzero(~inactive)
    empty[env, data.node_index[env, particle, slot]] = False
    masks = (~valid, ~valid, inactive, empty, None)
    for name, chunks, target, mask in zip(kernel.writes, zip(*batches, strict=True), expected, masks, strict=True):
        physical = np.concatenate(chunks).reshape(-1, *target.shape[1:])
        value = physical[:data.nenv]
        actual.append(value)
        padding = physical[data.nenv:]
        np.testing.assert_array_equal(padding, np.broadcast_to(value[0], padding.shape), strict=True)
        if mask is None:
            np.testing.assert_array_equal(value, target.astype(np.int32), strict=True)
            np.testing.assert_array_equal(np.any(data.particle_valid & ~value.astype(bool), axis=1),
                                          np.any(data.particle_valid & ~valid, axis=1))
            continue
        np.testing.assert_array_equal(value[mask], target[mask], strict=True)
        if exact:
            np.testing.assert_array_equal(value, target, strict=True)
        finite = np.isfinite(target)
        np.testing.assert_array_equal(np.isfinite(value), finite)
        np.testing.assert_array_equal(value[~finite], target[~finite], strict=True)
        difference = np.zeros_like(target, dtype=np.float64)
        difference[finite] = np.abs(value[finite].astype(np.float64) - target[finite])
        ratio = difference / (1 + np.abs(np.where(finite, target, 0).astype(np.float64)))
        worst = np.unravel_index(ratio.argmax(), ratio.shape)
        summary = f'{name} ratio={ratio.max():.10g} env={worst[0]} index={worst[1:]} max_abs={difference.max():.10g}'
        assert ratio.max() <= 16 * np.finfo(np.float32).eps, summary
    return actual


def simulate(kernel, packed):
    from tests.support.kernel_contract_checks import simulator_only

    with simulator_only():
        return kernel.simulate_batch(*packed)


def check_case(case, launch):
    from neuron_sim.mpm.material.mpm_stress_scatter.kernel import build

    layout, data = inputs(1 if case in MATRICES else 7, case)
    piola, tau, forces, grid, valid = compare(build(layout), layout, data, launch)
    if case in MATRICES:
        np.testing.assert_array_equal(tau, piola @ data.deformation_gradient.swapaxes(-1, -2))
        np.testing.assert_array_equal(grid.sum(axis=1), 0)
    if case == 'no_neighbors':
        assert valid[-1, 0] and piola[-1, 0].any() and not forces[-1, 0].any()
    if case == 'shared':
        assert grid[:, -1].any() and not grid[:, :-1].any()
        np.testing.assert_array_equal(grid[:, -1], forces.sum(axis=(1, 2)))


def check_frames(field, launch):
    from neuron_sim.mpm.material.mpm_stress_scatter.kernel import build

    layout, data = inputs(129, 'mixed')
    kernel = build(layout)
    before = compare(kernel, layout, data, launch)
    if field == 'node_index':
        data.node_index[-1, 0, 0] = 2
    else:
        getattr(data, field)[-1, 0] *= 2
    after = compare(kernel, layout, data, launch)
    for old, new in zip(before, after, strict=True):
        np.testing.assert_array_equal(old[:-1], new[:-1], strict=True)
    assert not np.array_equal(before[3][-1], after[3][-1])
    assert np.array_equal(before[0], after[0]) == (field in ('reference_volume', 'node_index'))


@pytest.mark.simulator
@pytest.mark.parametrize('case', CASES)
def test_response(case):
    check_case(case, simulate)


@pytest.mark.simulator
@pytest.mark.parametrize('field', FRAMES)
def test_frames(field):
    check_frames(field, simulate)


@pytest.mark.simulator
@pytest.mark.parametrize('group', [1, 2])
def test_float32(group):
    from neuron_sim.mpm.material.mpm_stress_scatter.kernel import build

    layout, data = inputs(257, 'random')
    compare(build(layout, G=group), layout, data, simulate, exact=False)


@pytest.mark.simulator
@pytest.mark.parametrize('count,width', [(0, 3), (2, 0), (2, 1), (3, 3)])
def test_exchange_and_broadcast(count, width):
    from neuron_sim.mpm.material.mpm_stress_scatter.kernel import run

    layout, data = inputs(7, 'mixed')
    layout = replace(layout, nparticle=count, nneighbor=width, grid_shape=(2, 3, 2))
    args = (data.deformation_gradient[:, :count], .25, data.lame_lambda[:, :1], 2,
            data.node_index[:, :count, :width], data.weight_gradient[:, :count, :width],
            data.particle_valid[:, :count], data.neighbor_valid[:, :count, :width])
    actual = run(layout, *args)
    for value, target in zip(actual, mpm_stress_scatter(*args, layout.nnode), strict=True):
        np.testing.assert_array_equal(value, target, strict=True)


@pytest.mark.simulator
@pytest.mark.parametrize('node', [-1, 8])
def test_active_index(node):
    from neuron_sim.mpm.material.mpm_stress_scatter.kernel import run

    layout, data = inputs(1, 'mixed')
    data.node_index[0, 0, 0] = node
    args = tuple(getattr(data, name) for name in READS)
    with pytest.raises(IndexError, match='outside grid'):
        run(layout, *args)
    data.weight_gradient[0, 0, 0] = 0
    assert not run(layout, *args)[2][0, 0, 0].any()


@pytest.mark.simulator
@pytest.mark.parametrize('case', CASES)
def test_rolled_nodes(case):
    """The node reduction as one runtime loop gives the same bits as one instruction group per node."""
    from neuron_sim.mpm.material.mpm_stress_scatter.kernel import build

    layout, data = inputs(1 if case in MATRICES else 7, case)
    unrolled, rolled = build(layout), build(layout, roll=True)
    # Same work per node, plus the loop's node counter: one fill, then one increment per node.
    assert rolled.instructions['Vector'] == unrolled.instructions['Vector'] + layout.nnode + 1
    expected = compare(unrolled, layout, data, simulate)
    actual = compare(rolled, layout, data, simulate)
    for name, value, target in zip(rolled.writes, actual, expected, strict=True):
        assert value.dtype == target.dtype and value.shape == target.shape, name
        np.testing.assert_array_equal(np.ascontiguousarray(value).view(np.uint8),
                                      np.ascontiguousarray(target).view(np.uint8), err_msg=name)


@pytest.fixture
def compiled(monkeypatch, tmp_path_factory):
    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    from tests.support.compiled import compile_trn2

    def launch(kernel, packed):
        folder = tmp_path_factory.mktemp('stress')
        neff, outputs = compile_trn2(kernel.function, *packed, artifacts_dir=str(folder), simulate_compiled=True)
        size = Path(neff).stat().st_size
        assert size > 0 and (folder / 'sg00/instruction_stats.txt').stat().st_size > 0
        return outputs

    return launch


@pytest.mark.compiled
@pytest.mark.parametrize('case', CASES)
def test_compiled_response(case, compiled):
    check_case(case, compiled)


@pytest.mark.compiled
@pytest.mark.parametrize('field', FRAMES)
def test_compiled_frames(field, compiled):
    check_frames(field, compiled)


@pytest.mark.compiled
@pytest.mark.parametrize('group', [1, 2])
def test_compiled_float32(group, compiled):
    from neuron_sim.mpm.material.mpm_stress_scatter.kernel import build

    layout, data = inputs(257, 'random')
    compare(build(layout, G=group), layout, data, compiled, exact=False)


@pytest.mark.compiled
@pytest.mark.parametrize('case', ['shared', 'nan', 'mixed'])
def test_compiled_rolled_nodes(case, compiled):
    """The rolled node loop (``nl.fori_loop`` with a dynamic destination row) compiles for trn2 and gives the
    bits of the unrolled program."""
    from neuron_sim.mpm.material.mpm_stress_scatter.kernel import build

    layout, data = inputs(1 if case in MATRICES else 7, case)
    expected = compare(build(layout), layout, data, compiled)
    actual = compare(build(layout, roll=True), layout, data, compiled)
    names = ('piola', 'tau', 'slot_force', 'grid_force', 'material_valid')
    for name, value, target in zip(names, actual, expected, strict=True):
        np.testing.assert_array_equal(np.ascontiguousarray(value).view(np.uint8),
                                      np.ascontiguousarray(target).view(np.uint8), err_msg=name)
