"""The host side of the streamed FEM stages (``fem_stream_layout``): groups, windows, loop segments, host models.

NumPy only. The plans of the voxel block (3,072 tetrahedra, 729 nodes: 24 element rows and 6 node rows at 128
partitions) and the 1,536-tetrahedron beam, with small blocks so that every pass has several groups, an
overlapping last group and more than one segment, are checked against the step-7 layout they walk
(``fem_wide_layout``): every group's window holds every row its items meet, and the host models, which run the
device's group order with ``exchange_ops.reference``, equal the wide host models (gathers exactly, sums exactly
up to the sign of a zero) and the mesh itself (``nodes[:, tets]``, ``np.add.at``).
"""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.fem.core import fem_stream_layout as stream_layout
from neuron_sim.fem.core import fem_wide_layout
from tests.fem.core.test_fem_wide_stages import _mesh

BLOCKS = [
    stream_layout.Blocks(2, 1, 5, 1),       # 12 element groups, 6 node groups, 5 row groups (the last overlaps)
    stream_layout.Blocks(5, 4, 7, 2),       # overlapping last groups in every pass
    stream_layout.Blocks(1, 1, 1, 2),       # one row per group
    stream_layout.DEFAULT_BLOCKS,
]


def _layout(kind):
    mesh = _mesh(kind)
    return mesh, fem_wide_layout.build(mesh.tets, mesh.nnode, 128, order='none')


def _passes(plan):
    return {name: getattr(plan, name) for name in ('elements', 'material', 'nodes', 'advance')}


@pytest.mark.parametrize('kind', ['block', 'beam'])
@pytest.mark.parametrize('blocks', BLOCKS)
def test_groups_cover_every_row_and_segments_are_affine(kind, blocks):
    _, layout = _layout(kind)
    plan = stream_layout.plan(layout, blocks)
    assert stream_layout.check(plan) is plan
    assert plan.blocks == blocks and plan.layout is layout
    rows = {'elements': layout.tet_rows, 'material': layout.tet_rows, 'nodes': layout.node_rows,
            'advance': layout.node_rows}
    asked = {'elements': blocks.elements, 'material': blocks.rows, 'nodes': blocks.nodes, 'advance': blocks.rows}
    for name, stream in _passes(plan).items():
        assert stream.rows == rows[name] and stream.block == min(asked[name], rows[name]), name
        assert stream.starts[-1] == stream.rows - stream.block, name             # the last group ends at the last row
        assert list(stream.starts[:-1]) == [g * stream.block for g in range(stream.groups - 1)], name
        covered = np.zeros(stream.rows, int)
        for start in stream.starts:
            covered[start:start + stream.block] += 1
        assert covered.min() == 1 and covered.max() <= 2, name
        assert sum(segment.count for segment in stream.segments) == stream.groups, name
        first = 0
        for segment in stream.segments:
            assert segment.first == first and segment.count >= 1, name
            for k in range(segment.count):
                group = segment.first + k
                assert stream.starts[group] == segment.target + k * stream.block, name
                if stream.kind != 'rows':
                    assert stream.lows[group] == segment.low + k * segment.stride, name
            first += segment.count
    for name in ('material', 'advance'):
        stream = getattr(plan, name)
        assert stream.kind == 'rows' and stream.window == stream.source_rows == 0 and stream.schedules == ()
        assert stream.bases == ()
    assert plan.elements.bases == plan.elements.lows and plan.nodes.bases == plan.nodes.starts
    for segment in plan.elements.segments:
        assert plan.elements.base_stride(segment) == segment.stride
    for segment in plan.nodes.segments:
        assert plan.nodes.base_stride(segment) == plan.nodes.block


@pytest.mark.parametrize('blocks', BLOCKS[:2])
def test_windows_hold_every_row_a_group_meets(blocks):
    """In mesh order at 128 partitions, element ``k`` sits in row ``k // 128`` and node ``n`` in row ``n // 128``:
    an element group's window holds the rows of every node of its elements, a node group's window holds the rows
    of every element that has one of its nodes as a corner."""
    mesh, layout = _layout('block')
    plan = stream_layout.plan(layout, blocks)
    tets = np.asarray(mesh.tets)
    element_rows, node_rows = np.arange(mesh.ntet) // 128, tets // 128
    elements, nodes = plan.elements, plan.nodes
    assert 0 < elements.window <= layout.node_rows and 0 < nodes.window <= layout.tet_rows
    for start, low in zip(elements.starts, elements.lows, strict=True):
        assert 0 <= low <= layout.node_rows - elements.window
        mine = (element_rows >= start) & (element_rows < start + elements.block)
        assert node_rows[mine].min() >= low and node_rows[mine].max() < low + elements.window
    for start, low in zip(nodes.starts, nodes.lows, strict=True):
        assert 0 <= low <= layout.tet_rows - nodes.window
        meets = ((node_rows >= start) & (node_rows < start + nodes.block)).any(axis=1)
        assert element_rows[meets].min() >= low and element_rows[meets].max() < low + nodes.window
    # the union schedules hold every block a group meets, relative to its window, and only rows of the window
    for stream, schedules in ((elements, layout.gather), (nodes, (layout.scatter,))):
        for schedule, union in zip(schedules, stream.schedules, strict=True):
            assert len(union) == stream.block
            assert all(0 <= source < stream.window for entry in union for source in entry)
            for start, low in zip(stream.starts, stream.lows, strict=True):
                for row in range(stream.block):
                    assert {source - low for source in schedule[start + row]} <= set(union[row])


@pytest.mark.parametrize('kind', ['block', 'beam'])
@pytest.mark.parametrize('blocks', BLOCKS[:3])
def test_host_gather_is_the_wide_gather(kind, blocks):
    """The four corner gathers group by group equal the wide host model and ``nodes[:, tets]``."""
    mesh, layout = _layout(kind)
    plan = stream_layout.plan(layout, blocks)
    rng = np.random.default_rng(3)
    nodes = rng.normal(size=(2, mesh.nnode, 3)).astype(np.float32)
    got = stream_layout.gather(plan, nodes)
    assert got.shape == (2, mesh.ntet, 4, 3) and got.dtype == np.float32
    assert_array_equal(got, fem_wide_layout.gather(layout, nodes))
    assert_array_equal(got, nodes[:, mesh.tets])
    wide = rng.normal(size=(1, mesh.nnode, 12)).astype(np.float32)             # a wider field, one environment
    assert_array_equal(stream_layout.gather(plan, wide), wide[:, mesh.tets])


@pytest.mark.parametrize('kind', ['block', 'beam'])
@pytest.mark.parametrize('blocks', BLOCKS[:3])
def test_host_scatter_is_the_wide_scatter(kind, blocks):
    """The corner sums group by group in node order equal the wide host model (the union's extra blocks add
    exact zeros; ``assert_array_equal`` takes ``-0.0 == 0.0``) and ``np.add.at`` to float32 rounding."""
    mesh, layout = _layout(kind)
    plan = stream_layout.plan(layout, blocks)
    rng = np.random.default_rng(5)
    corners = rng.normal(size=(2, mesh.ntet, 4, 3)).astype(np.float32)
    corners[1, ::7] = 0.                                                        # elements that add nothing
    got = stream_layout.scatter(plan, corners)
    assert got.shape == (2, mesh.nnode, 3) and got.dtype == np.float32
    assert_array_equal(got, fem_wide_layout.scatter(layout, corners))
    expected = np.zeros((2, mesh.nnode, 3))
    for env in range(2):
        np.add.at(expected[env], mesh.tets, corners[env].astype(np.float64))
    eps = np.finfo(np.float32).eps
    bound = 16 * eps * (1 + np.abs(expected)) + 8 * eps * np.abs(corners).max()
    assert np.all(np.abs(got - expected) <= bound)
    ones = np.ones((1, mesh.ntet, 4, 1), np.float32)                            # integer sums are exact
    valence = np.bincount(np.asarray(mesh.tets).reshape(-1), minlength=mesh.nnode).astype(np.float32)
    assert_array_equal(stream_layout.scatter(plan, ones)[0, :, 0], valence)


def test_exchange_counts_against_the_wide_stages():
    """The streamed gathers and sums visit at least the wide stages' blocks (the union schedules, and the
    overlapping last group, add some); the group counts are the passes' of the five stages in order."""
    _, layout = _layout('block')
    plan = stream_layout.plan(layout, stream_layout.Blocks(2, 1, 5, 1))
    counts = stream_layout.exchange_counts(plan)
    wide = fem_wide_layout.exchange_counts(layout)
    assert (counts.wide_gather, counts.wide_scatter) == (wide.gather, wide.scatter)
    assert counts.gather >= wide.gather and counts.scatter >= wide.scatter
    stages = (plan.elements, plan.material, plan.elements, plan.nodes, plan.advance)
    assert counts.groups == tuple(stage.groups for stage in stages) == (12, 5, 12, 6, 2)
    assert counts.segments == tuple(len(stage.segments) for stage in stages)
    assert counts.gather == plan.elements.groups * sum(len(e) for s in plan.elements.schedules for e in s)
    assert counts.scatter == plan.nodes.groups * 4 * sum(len(e) for e in plan.nodes.schedules[0])


def test_plan_needs_mesh_order_at_128_partitions():
    mesh, layout = _layout('block')
    with pytest.raises(ValueError, match='128 partitions'):
        stream_layout.plan(fem_wide_layout.build(mesh.tets, mesh.nnode, 32, order='none'))
    ordered = fem_wide_layout.build(mesh.tets, mesh.nnode, 128, order='rcm')
    if not (np.array_equal(ordered.node_order, np.arange(mesh.nnode))
            and np.array_equal(ordered.tet_order, np.arange(mesh.ntet))):
        with pytest.raises(ValueError, match='mesh order'):
            stream_layout.plan(ordered)
    for blocks in ((0, 1, 1, 1), (1, 1, 1, 3), (1, -2, 1, 1), (2.0, 1, 5, 1), (True, 1, 1, 1), (1, 1, 1, 1, -1),
                   (1, 1, 1, 1, 0, 0), True, 4):
        with pytest.raises(ValueError, match='blocks'):
            stream_layout.plan(layout, blocks)
    assert stream_layout.plan(layout, (np.int64(2), 1, 5, 1)).blocks == stream_layout.Blocks(2, 1, 5, 1)
    assert stream_layout.plan(layout, (2, 1, 5, 1, 0)).blocks.slack == 0


def test_host_models_refuse_bad_fields():
    mesh, layout = _layout('block')
    plan = stream_layout.plan(layout)
    with pytest.raises(ValueError, match='nodes must be float'):
        stream_layout.gather(plan, np.zeros((1, mesh.nnode + 1, 3), np.float32))
    with pytest.raises(ValueError, match='finite'):
        stream_layout.gather(plan, np.full((1, mesh.nnode, 3), np.nan, np.float32))
    with pytest.raises(ValueError, match='corners must be float'):
        stream_layout.scatter(plan, np.zeros((1, mesh.ntet, 3, 3), np.float32))


def _narrowest(stream, schedules):
    """The fewest source rows that hold every row each group of ``stream`` meets."""
    spans = []
    for start in stream.starts:
        met = [source for schedule in schedules for row in range(stream.block) for source in schedule[start + row]]
        if met:
            spans.append(max(met) - min(met) + 1)
    return max(spans, default=1)


@pytest.mark.parametrize('kind', ['block', 'beam'])
@pytest.mark.parametrize('limit', [None, 0])
def test_slack_bounds_the_windows(kind, limit, monkeypatch):
    """``Blocks.slack`` caps how far a window grows past the narrowest one to cut the segments: 0 keeps the
    narrowest windows, any slack keeps a window within it (with no segment count low enough, ``limit`` 0, the
    window reaches the cap), and the plan and its host models hold either way."""
    mesh, layout = _layout(kind)
    if limit is not None:
        monkeypatch.setattr(stream_layout, '_segment_limit', lambda groups: limit)
    rng = np.random.default_rng(7)
    nodes = rng.normal(size=(1, mesh.nnode, 3)).astype(np.float32)
    for elements, nodes_block in ((2, 1), (5, 4)):
        for slack in (0, 3, stream_layout.DEFAULT_BLOCKS.slack):
            plan = stream_layout.check(stream_layout.plan(layout, stream_layout.Blocks(elements, nodes_block, 5, 1,
                                                                                       slack)))
            for stream, schedules in ((plan.elements, layout.gather), (plan.nodes, (layout.scatter,))):
                narrowest = _narrowest(stream, schedules)
                cap = min(stream.source_rows, narrowest + slack)
                assert narrowest <= stream.window <= cap, (stream.kind, slack)
                if slack == 0 or limit == 0:
                    assert stream.window == cap, (stream.kind, slack)
            assert_array_equal(stream_layout.gather(plan, nodes), nodes[:, mesh.tets])


def test_mesh_plan_is_the_checked_plan_kept_per_mesh(monkeypatch):
    """``mesh_plan`` lays a mesh out once and plans each blocks once (the buffers aside): the builder's check,
    ``step_fem``'s choice and the kernel build share the plan. Another mesh gets its own layout."""
    mesh, layout = _layout('block')
    monkeypatch.setattr(stream_layout, '_LAYOUTS', {})
    monkeypatch.setattr(stream_layout, '_PLANS', {})
    calls = []
    build = fem_wide_layout.build

    def counted(*args, **kwargs):
        calls.append(args)
        return build(*args, **kwargs)

    monkeypatch.setattr(fem_wide_layout, 'build', counted)
    blocks = stream_layout.Blocks(2, 1, 5, 2)
    got = stream_layout.mesh_plan(mesh.tets, mesh.nnode, blocks)
    expected = stream_layout.plan(layout, blocks)
    assert len(calls) == 1 and got.blocks == blocks
    assert all(getattr(got, name) == getattr(expected, name) for name in ('elements', 'material', 'nodes', 'advance'))
    assert_array_equal(got.layout.corners, layout.corners)
    again = stream_layout.mesh_plan(np.asarray(mesh.tets, np.int32), mesh.nnode, blocks._replace(buffers=1))
    assert len(calls) == 1 and again.layout is got.layout and again.elements is got.elements
    assert again.blocks == blocks._replace(buffers=1)
    other = stream_layout.mesh_plan(mesh.tets, mesh.nnode, (1, 1, 1, 1))
    assert len(calls) == 1 and other.layout is got.layout and other.blocks == stream_layout.Blocks(1, 1, 1, 1)
    reversed_tets = np.ascontiguousarray(np.asarray(mesh.tets)[::-1])
    assert stream_layout.mesh_plan(reversed_tets, mesh.nnode).layout is not got.layout and len(calls) == 2
    with pytest.raises(ValueError, match='integer'):
        stream_layout.mesh_plan(np.asarray(mesh.tets, np.float32), mesh.nnode)
