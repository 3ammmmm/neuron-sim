"""The wide FEM layout: mesh ordering, chunk map, corner gather and scatter schedules, and its host model.

Tests without a marker use NumPy alone: every tetrahedron corner is read once and added once, the host model of
the whole wide layout equals today's reference element and node sums on the 1,536-tetrahedron beam and on a
voxel block of 3,072 tetrahedra, and P < 128 keeps environments apart. Simulator tests run the exchange ops with
the layout's schedules in the NKI simulator against the host model.
"""

from functools import cache

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from neuron_sim.deformables.samplers import tetrahedralize
from neuron_sim.deformables.shapes import Box
from neuron_sim.fem.core import fem_wide_layout as wide
from neuron_sim.fem.core.fem_mass_load.reference import fem_mass_load
from neuron_sim.fem.core.fem_nodal_step.reference import fem_nodal_step
from neuron_sim.runtime import layout
from neuron_sim.runtime.exchange_ops import static

BLOCK = 128
MESHES = ('beam', 'block')


@cache
def mesh(name):
    """``(points, tets)``: the beam of examples/fem/beam.py at ``--resolution 0.025`` (1,536 tetrahedra, 425
    nodes), or a 0.4 m voxel cube at 0.05 m (3,072 tetrahedra, 729 nodes)."""
    shape, spacing = {'beam': (Box((0.4, 0.1, 0.1)), 0.025), 'block': (Box((0.4, 0.4, 0.4)), 0.05)}[name]
    body = tetrahedralize(shape, spacing)
    return body.points, body.tets


@cache
def wide_layout(name, partitions=BLOCK, order='auto'):
    """The layout most tests use: ``'auto'`` reorders, so they also check that values come back in mesh order."""
    points, tets = mesh(name)
    return wide.build(tets, len(points), partitions, order)


def shuffled(name, seed=0):
    """The mesh with its nodes and elements renumbered at random: ``(tets, nnode)``."""
    points, tets = mesh(name)
    rng = np.random.default_rng(seed)
    rank = rng.permutation(len(points))
    return rank[tets[rng.permutation(len(tets))]], len(points)


def node_sums(tets, nnode, corners):
    """Today's assembly: ``np.add.at`` of ``corners`` ``(nenv, T, 4, width)`` over ``tets``, in mesh order."""
    out = np.zeros((corners.shape[0], nnode, corners.shape[-1]), corners.dtype)
    for env in range(len(corners)):
        np.add.at(out[env], tets, corners[env])
    return out


def test_mesh_sizes():
    assert (len(mesh('beam')[1]), len(mesh('beam')[0])) == (1536, 425)
    assert (len(mesh('block')[1]), len(mesh('block')[0])) == (3072, 729)


# Ordering and chunk map


@pytest.mark.parametrize('name', MESHES)
@pytest.mark.parametrize('order', wide.ORDERS)
def test_orders_are_permutations(name, order):
    points, tets = mesh(name)
    lay = wide.build(tets, len(points), order=order)
    assert_array_equal(np.sort(lay.tet_order), np.arange(len(tets)))
    assert_array_equal(np.sort(lay.node_order), np.arange(len(points)))
    assert_array_equal(lay.tet_order[lay.tet_rank], np.arange(len(tets)))
    assert_array_equal(lay.node_order[lay.node_rank], np.arange(len(points)))
    assert_array_equal(lay.tets, lay.node_rank[tets[lay.tet_order]])
    assert_array_equal(lay.corners, static.index_table(lay.tets, BLOCK))
    assert not lay.corners.flags.writeable
    if order == 'none':
        assert_array_equal(lay.tet_order, np.arange(len(tets)))
        assert_array_equal(lay.node_order, np.arange(len(points)))


def test_node_ordering_is_reverse_cuthill_mckee_on_a_chain():
    """A chain of tetrahedra sharing faces, numbered at random: the order walks the chain from one end."""
    chain = np.array([[k, k + 1, k + 2, k + 3] for k in range(20)])
    rank = np.random.default_rng(3).permutation(23)
    order = wide.node_ordering(rank[chain], 23)
    walk = np.argsort(rank)[order]                         # chain positions in wide order
    assert np.abs(np.diff(walk)).max() <= 3
    assert {walk[0], walk[-1]} <= {0, 1, 2, 20, 21, 22}


def test_unused_nodes_get_a_place():
    tets = np.array([[0, 2, 3, 5], [2, 3, 5, 6]])
    lay = wide.build(tets, 9, order='rcm')
    assert_array_equal(np.sort(lay.node_order), np.arange(9))
    wide.check(lay)


@pytest.mark.parametrize('partitions', [128, 32, 2])
def test_chunk_map_is_the_runtime_wide_tile(partitions):
    """Wide element k of launch position e sits at partition e*P + k % P, row k // P: the runtime's wide
    field, and the index table stored as a wide field padded with NONE is the packed tile."""
    lay = wide_layout('beam', partitions)
    placement = layout.Placement(partitions, 'wide', static.NONE)
    stored = placement.spread(lay.corners[None])                          # (P, rows, 4)
    packed = static.pack(lay.corners, partitions, fill=static.NONE)       # (128, rows, 4)
    assert_array_equal(packed[:partitions], stored)
    assert (packed[partitions:] == static.NONE).all()
    env = lay.envs - 1
    elements, nodes = wide.chunk_map(lay, env)
    k = lay.tet_rank
    assert_array_equal(elements, np.stack((env * partitions + k % partitions, k // partitions), axis=1))
    k = lay.node_rank
    assert_array_equal(nodes, np.stack((env * partitions + k % partitions, k // partitions), axis=1))
    assert elements[:, 1].max() == lay.tet_rows - 1 and nodes[:, 1].max() == lay.node_rows - 1


@pytest.mark.parametrize('partitions', [128, 32])
def test_default_keeps_mesh_order_and_index_tile_is_the_stored_field(partitions):
    """build() keeps the mesh order unless asked, so it pairs with fields the runtime stores in mesh order; the
    index tile is the corner table stored as a wide field of every environment of a launch, padded with NONE."""
    points, tets = mesh('beam')
    lay = wide.build(tets, len(points), partitions)
    assert_array_equal(lay.tet_order, np.arange(len(tets)))
    assert_array_equal(lay.node_order, np.arange(len(points)))
    assert_array_equal(lay.tets, tets)
    assert wide.check(lay) is lay
    stored = layout.Placement(partitions, 'wide', static.NONE).spread(
        np.broadcast_to(lay.corners, (lay.envs, *lay.corners.shape)))
    tile = wide.index_tile(lay)
    assert tile.dtype == np.float32 and tile.shape == (BLOCK, lay.tet_rows, 4)
    assert_array_equal(tile, stored.reshape(BLOCK, lay.tet_rows, 4))
    one = wide.index_tile(lay, 1)
    assert_array_equal(one[:partitions], tile[:partitions])
    assert (one[partitions:] == static.NONE).all()
    with pytest.raises(ValueError, match='envs'):
        wide.index_tile(lay, lay.envs + 1)


def test_wide_and_mesh_order_round_trip():
    lay = wide_layout('block')
    rng = np.random.default_rng(4)
    values = rng.standard_normal((2, lay.ntet, 4, 3))
    assert_array_equal(wide.from_wide(lay, wide.to_wide(lay, values, 'element'), 'element'), values)
    nodes = rng.standard_normal((3, lay.nnode, 2))
    assert_array_equal(wide.to_wide(lay, nodes, 'node')[:, lay.node_rank], nodes)
    with pytest.raises(ValueError, match='kind'):
        wide.to_wide(lay, nodes, 'corner')
    with pytest.raises(ValueError, match='node values'):
        wide.to_wide(lay, nodes[:, 1:], 'node')


def test_launches_pad_with_environment_zero():
    assert wide.launches(3) == ((0,), (1,), (2,))
    assert wide.launches(5, 32) == ((0, 1, 2, 3), (4, 0, 0, 0))
    assert wide.launches(4, 32) == ((0, 1, 2, 3),)
    assert len(wide.launches(9, 16)) == layout.batch_count(9, 1, 16)


# Schedules


@pytest.mark.parametrize('name', MESHES)
@pytest.mark.parametrize('partitions', [128, 32])
def test_every_corner_is_covered_exactly_once(name, partitions):
    """Replaying the one-hot matrices of the four gathers and of the scatter: each corner of each environment of
    a launch is read once and added once, into its own environment; padding items reach nothing."""
    lay = wide_layout(name, partitions)
    seen = wide.coverage(lay)
    assert seen.gather.shape == seen.scatter.shape == (BLOCK // partitions, lay.ntet, 4)
    assert (seen.gather == 1).all() and (seen.scatter == 1).all()
    assert seen.padding == 0 and seen.foreign == 0
    assert wide.check(lay) is lay


def test_schedules_are_the_smallest():
    """Each schedule entry holds exactly the blocks some corner meets, as the brute-force pairs say."""
    lay = wide_layout('block')
    P = lay.partitions
    element_block = np.arange(lay.ntet) // P
    node_block = lay.corners.astype(np.int64) // BLOCK
    for j in range(4):
        pairs = set(zip(element_block.tolist(), node_block[:, j].tolist(), strict=True))
        assert lay.gather[j] == tuple(tuple(sorted(s for t, s in pairs if t == row)) for row in range(lay.tet_rows))
    pairs = {(int(t), int(s)) for j in range(4) for t, s in zip(element_block, node_block[:, j], strict=True)}
    assert lay.scatter == tuple(tuple(sorted(t for t, s in pairs if s == row)) for row in range(lay.node_rows))


def test_check_refuses_a_missing_block():
    lay = wide_layout('beam')
    first = lay.gather[0]
    broken = lay._replace(gather=((first[0][1:],) + first[1:],) + lay.gather[1:])
    with pytest.raises(ValueError, match='gathered 0 times'):
        wide.check(broken)
    broken = lay._replace(scatter=((),) + lay.scatter[1:])
    with pytest.raises(ValueError, match='scattered 0 times'):
        wide.check(broken)


@pytest.mark.parametrize('name', MESHES)
def test_ordering_shrinks_the_schedules_of_a_shuffled_mesh(name):
    """Numbered at random, every block pair meets. Ordered, the exchange is smaller than the dense one, and RCM
    on the shuffled mesh costs within 25 % of RCM on the mesher's numbering: the same graph, so only the tie
    breaks differ. (Bounded against RCM itself rather than a fixed share of the dense count, which no run has
    measured yet.)"""
    def cost(counts):
        return 2 * counts.gather + counts.scatter

    tets, nnode = shuffled(name)
    raw = wide.exchange_counts(wide.build(tets, nnode, order='none'))
    ordered = wide.exchange_counts(wide.build(tets, nnode, order='auto'))
    assert raw.gather == raw.dense_gather and raw.scatter == raw.dense_scatter
    assert ordered.gather < ordered.dense_gather and ordered.scatter < ordered.dense_scatter
    assert cost(ordered) <= 1.25 * cost(wide.exchange_counts(wide_layout(name, order='rcm')))


@pytest.mark.parametrize('name', MESHES)
def test_auto_keeps_the_cheaper_order(name):
    def cost(order):
        counts = wide.exchange_counts(wide_layout(name, order=order))
        return 2 * counts.gather + counts.scatter

    assert cost('auto') == min(cost('nodes'), cost('rcm'))


# Host model against today's reference


@pytest.mark.parametrize('name', MESHES)
@pytest.mark.parametrize('partitions', [128, 32])
def test_gather_equals_the_corner_values(name, partitions):
    """Exact: every corner reads its node's value (assert_array_equal: signed zeros aside), and the element sums
    over the corners are today's."""
    points, tets = mesh(name)
    lay = wide_layout(name, partitions)
    nenv = 5 if partitions < BLOCK else 2                 # 5 environments: a second launch padded with copies
    rng = np.random.default_rng(5)
    nodes = rng.standard_normal((nenv, len(points), 3)).astype(np.float32)
    corners = wide.gather(lay, nodes)
    assert corners.dtype == np.float32 and corners.shape == (nenv, len(tets), 4, 3)
    assert_array_equal(corners, nodes[:, tets])
    assert_array_equal(corners.sum(axis=2), nodes[:, tets].sum(axis=2))


def test_gather_splits_wide_columns():
    points, tets = mesh('beam')
    nodes = np.random.default_rng(6).standard_normal((1, len(points), 600)).astype(np.float32)
    assert_array_equal(wide.gather(wide_layout('beam'), nodes), nodes[:, tets])


@pytest.mark.parametrize('name', MESHES)
@pytest.mark.parametrize('partitions', [128, 32])
def test_scatter_of_small_integers_is_exact(name, partitions):
    """Sums of small integers are exact in any order, so the wide scatter equals np.add.at bit for bit."""
    points, tets = mesh(name)
    nenv = 5 if partitions < BLOCK else 2
    values = np.random.default_rng(7).integers(-8, 9, (nenv, len(tets), 4, 3)).astype(np.float32)
    got = wide.scatter(wide_layout(name, partitions), values)
    assert got.dtype == np.float32
    assert_array_equal(got, node_sums(tets, len(points), values))


@pytest.mark.parametrize('name', MESHES)
def test_host_model_equals_the_mass_and_load_reference(name):
    """fem_mass_load on the wide layout: element loads from gathered corners are today's bit for bit; nodal
    masses and loads summed by the scatter agree to float32 rounding."""
    points, tets = mesh(name)
    lay = wide_layout(name)
    rng = np.random.default_rng(8)
    nenv = 2
    reference = points.astype(np.float32)
    acceleration = rng.standard_normal((nenv, len(points), 3)).astype(np.float32)
    density = rng.uniform(500., 1500., (nenv, len(tets))).astype(np.float32)
    valid = rng.random((nenv, len(tets))) < 0.9
    fixed = np.zeros((nenv, len(points)), bool)
    want = fem_mass_load(reference, tets, density, acceleration, valid, fixed)

    local = wide.gather(lay, acceleration)
    weighted = (local.sum(axis=2, keepdims=True) + local) / 5
    element_load = (want.element_mass[..., None, None] / 4) * weighted
    assert_array_equal(element_load, want.element_load)

    quarter = np.broadcast_to((want.element_mass / 4)[..., None, None], (nenv, len(tets), 4, 1))
    nodal_mass = wide.scatter(lay, quarter)[..., 0]
    assert_allclose(nodal_mass, want.nodal_mass, rtol=1e-5, atol=1e-6 * np.abs(want.nodal_mass).max())
    nodal_load = wide.scatter(lay, want.element_load)
    assert_allclose(nodal_load, want.nodal_load, rtol=1e-5, atol=1e-6 * np.abs(want.nodal_load).max())


@pytest.mark.parametrize('name', MESHES)
@pytest.mark.parametrize('partitions', [128, 32])
def test_host_model_equals_the_nodal_step_reference(name, partitions):
    """The internal force of fem_nodal_step, summed by the wide scatter, agrees to float32 rounding."""
    points, tets = mesh(name)
    lay = wide_layout(name, partitions)
    rng = np.random.default_rng(9)
    nenv = 3
    force = rng.standard_normal((nenv, len(tets), 4, 3)).astype(np.float32)
    valid = rng.random((nenv, len(tets))) < 0.9
    zeros = np.zeros((nenv, len(points), 3), np.float32)
    want = fem_nodal_step(tets, force, valid, zeros, np.float32(1.), False, zeros, zeros, np.float32(0.))
    got = wide.scatter(lay, np.where(valid[..., None, None], force, np.float32(0.)))
    scale = np.abs(want.internal_force).max()
    assert_allclose(got, want.internal_force, rtol=1e-5, atol=1e-6 * scale)


def test_padding_copies_and_environments_stay_apart():
    """32 partitions: five environments in two launches, the second padded with copies of environment 0; each
    environment's sums are its own."""
    points, tets = mesh('beam')
    lay = wide_layout('beam', 32)
    values = (np.arange(5, dtype=np.float32)[:, None, None, None] + 1) * np.ones((5, len(tets), 4, 1), np.float32)
    got = wide.scatter(lay, values)
    valence = node_sums(tets, len(points), np.ones((1, len(tets), 4, 1), np.float32))[0]
    for env in range(5):
        assert_array_equal(got[env], (env + 1) * valence)


def test_refusals():
    tets = mesh('beam')[1]
    with pytest.raises(ValueError, match='divide'):
        wide.build(tets, partitions=3)
    with pytest.raises(ValueError, match='order'):
        wide.build(tets, order='random')
    with pytest.raises(ValueError, match='integer'):
        wide.build(tets.astype(np.float32))
    with pytest.raises(ValueError, match='no tetrahedra'):
        wide.build(np.zeros((0, 4), np.int64))
    with pytest.raises(IndexError, match='out of bounds'):
        wide.build(tets, nnode=10)
    lay = wide_layout('beam')
    with pytest.raises(ValueError, match='finite'):
        wide.gather(lay, np.full((1, lay.nnode, 3), np.nan, np.float32))
    with pytest.raises(ValueError, match='corners must be float'):
        wide.scatter(lay, np.zeros((1, lay.ntet, 3, 3), np.float32))
    with pytest.raises(ValueError, match='nenv'):
        wide.launches(0)


# The exchange ops in the NKI simulator with the layout's schedules


def _context(partitions):
    pytest.importorskip('nki')
    from neuron_sim.runtime import conv

    return conv.Context(1, partitions=partitions)


def _launch(lay, rng):
    """One full launch: per position, node values; their physical node tile and the packed corner table."""
    P = lay.partitions
    nodes = rng.standard_normal((lay.envs, lay.nnode, 3)).astype(np.float32)
    node_tile = np.zeros((BLOCK, 1, lay.node_rows, 3), np.float32)
    table = np.full((BLOCK, 1, lay.tet_rows, 4), static.NONE, np.float32)
    for env in range(lay.envs):
        static.pack(wide.to_wide(lay, nodes, 'node')[env], P, env, out=node_tile[:, 0])
        static.pack(lay.corners, P, env, out=table[:, 0])
    return nodes, node_tile, table


@pytest.mark.simulator
@pytest.mark.parametrize('partitions', [128, 32])
def test_corner_gather_simulator(partitions):
    """The four corner gathers of the 1,536-tetrahedron beam with the layout's schedules: equal to the host model
    and today's corner values (signed zeros aside), every environment of the launch."""
    from neuron_sim.runtime.exchange_ops import kernel as exchange
    from tests.runtime.test_exchange_ops import simulate

    lay = wide_layout('beam', partitions)
    tets = mesh('beam')[1]
    nodes, node_tile, table = _launch(lay, np.random.default_rng(20))
    assert_array_equal(table[:, 0], wide.index_tile(lay))
    cx = _context(partitions)
    nodes_t, index_t, corner_x = cx.temp(lay.node_rows, 3), cx.temp(lay.tet_rows, 4), cx.temp(lay.tet_rows, 12)
    for j in range(4):
        exchange.emit_gather(cx, corner_x.cols(3 * j, 3), nodes_t, index_t.cols(j), lay.gather[j])
    got, = simulate(cx, [(nodes_t, node_tile), (index_t, table)], [corner_x])
    want = wide.gather(lay, nodes)
    for env in range(lay.envs):
        corners = static.unpack(got[:, 0], lay.ntet, partitions, env).reshape(lay.ntet, 4, 3)
        assert_array_equal(wide.from_wide(lay, corners[None], 'element')[0], want[env])
        assert_array_equal(want[env], nodes[env][tets])


@pytest.mark.simulator
@pytest.mark.parametrize('integers', [True, False])
def test_corner_scatter_simulator(integers):
    """The scatter of the four corner terms of the 1,536-tetrahedron beam with the layout's schedule: exact for
    small integers, and the host model to float32 rounding for random values."""
    from neuron_sim.runtime.exchange_ops import kernel as exchange
    from tests.runtime.test_exchange_ops import simulate

    lay = wide_layout('beam')
    points, tets = mesh('beam')
    rng = np.random.default_rng(21)
    if integers:
        values = rng.integers(-8, 9, (1, lay.ntet, 4, 3)).astype(np.float32)
    else:
        values = rng.standard_normal((1, lay.ntet, 4, 3)).astype(np.float32)
    items = static.pack(wide.to_wide(lay, values, 'element')[0].reshape(lay.ntet, 12))[:, None]
    table = static.pack(lay.corners, fill=static.NONE)[:, None]
    cx = _context(BLOCK)
    items_t, index_t, node_f = cx.temp(lay.tet_rows, 12), cx.temp(lay.tet_rows, 4), cx.temp(lay.node_rows, 3)
    exchange.emit_scatter(cx, node_f, [(items_t.cols(3 * j, 3), index_t.cols(j)) for j in range(4)], lay.scatter)
    got, = simulate(cx, [(items_t, items), (index_t, table)], [node_f])
    sums = wide.from_wide(lay, static.unpack(got[:, 0], lay.nnode)[None], 'node')[0]
    if integers:
        assert_array_equal(sums, node_sums(tets, len(points), values)[0])
    else:
        assert_allclose(sums, wide.scatter(lay, values)[0], rtol=1e-5, atol=1e-5)
