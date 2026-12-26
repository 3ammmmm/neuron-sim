"""Bucketed MPM transfer: the brick and bucket plan, host re-bucketing, and the reference model of the wide step
against the reference of ``mpm_step_entry``.

Tests without a marker use NumPy alone. The simulator tests run the per-brick scatter and gather of the model on
the matrix-engine exchange emitters in the NKI simulator.
"""

from math import prod

import mujoco
import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.runtime import loader
from neuron_sim.runtime.exchange_ops import static as exchange_static
from neuron_sim.mpm.core import mpm_step_state as state
from neuron_sim.mpm.core.mpm_spatial_step import host, static
from neuron_sim.mpm.core.mpm_spatial_step import reference as spatial
from neuron_sim.mpm.core.mpm_step_entry import reference as entry
from neuron_sim.mpm.core.mpm_wide_step import static as wide
from neuron_sim.types import make_data_class

BLOCK = static.BLOCK
NONE = exchange_static.NONE
H = 0.05
CORNERS = np.indices((2, 2, 2)).reshape(3, 8).T
# The cube scene: 14 x 14 x 14 particles, two per cell and axis, in a 16 x 16 x 16 node grid.
SIDE, SHAPE, STEPS = 14, (16, 16, 16), 4
# Fields with the same bits on both paths:
# - the stencil, weights and material validity, computed before the first transfer, and the fields the elastic step
#   passes through (affine, plastic_ratio, stress, pressure);
# - deformation_valid, computed after the transfers but from the stencil alone (an active particle with a valid
#   node of non-zero gradient);
# - abnormal: the strays on this path, all false on the step's reference; equal because every compared batch is
#   in slot order with no stray;
# - flipped (J < 0) comes from the velocity gradient, which differs by float32 rounding. It matches only because
#   these scenes keep J far from 0 (|F - I| <= 0.02 at the start, four steps of 2 ms).
EXACT = ('node_index', 'neighbor_valid', 'weight', 'weight_gradient', 'material_valid', 'deformation_valid',
         'flipped', 'affine', 'plastic_ratio', 'stress', 'pressure', 'abnormal')


def _stencil_nodes(cell, shape):
    """The eight z-fastest stencil nodes of each base cell ``(..., 3)``, base node first, as the step orders them."""
    return np.ravel_multi_index(tuple(np.moveaxis(cell[..., None, :] + CORNERS, -1, 0)), shape)


def _bricks(shape, partitions, rows, drift=1, per=1):
    """``mpm_wide_step.static.bricks`` with ``per`` rows of particles per bucket (``rows`` None: one brick)."""
    node_rows = -(-prod(shape) // partitions)
    count = 1 if rows is None else -(-node_rows // min(rows, node_rows))
    return wide.bricks(shape, count * partitions * per, partitions, rows, drift)


def _random(rng, bricks, active_count):
    """``(cell, node_index, active)`` of particles in every slot of a plan: random base cells, ``active_count`` of
    them active, in random slots."""
    cell = np.stack([rng.integers(0, nodes - 1, bricks.nparticle) for nodes in bricks.grid_shape], axis=-1)
    active = np.zeros(bricks.nparticle, bool)
    active[rng.choice(bricks.nparticle, active_count, replace=False)] = True
    return cell, _stencil_nodes(cell, bricks.grid_shape), active


def _planned(seed, shape, partitions, rows, drift=1, per=2, share=3):
    """Random particles placed in slot order by ``host.plan``: ``(rng, bricks, cell, node_index, active)``."""
    rng = np.random.default_rng(seed)
    bricks = _bricks(shape, partitions, rows, drift, per)
    cell, node_index, active = _random(rng, bricks, bricks.nparticle // share)
    order = host.plan(bricks, node_index, active)
    return rng, bricks, cell[order], node_index[order], active[order]


# Bricks: every node has one home


@pytest.mark.parametrize('shape, partitions, rows, drift', [
    ((16, 16, 16), 128, 8, 1), ((16, 16, 16), 128, 8, 0), ((9, 5, 5), 16, 5, 1), ((7, 6, 5), 32, 2, 2),
    ((9, 9, 9), 64, None, 1), ((17, 9, 9), 128, 2, 0)])
def test_every_node_in_exactly_one_brick(shape, partitions, rows, drift):
    bricks = _bricks(shape, partitions, rows, drift)
    static.check_bricks(bricks)
    owner = np.full(bricks.nnode, -1)
    for brick, (first, last) in enumerate(static.home_nodes(bricks).tolist()):
        assert (owner[first:last] == -1).all()
        owner[first:last] = brick
    assert (owner >= 0).all() and (np.diff(owner) >= 0).all()
    slots = wide.node_slots(np.arange(bricks.nnode), partitions)
    assert len(np.unique(slots)) == bricks.nnode
    assert (slots % BLOCK < partitions).all() and (slots // BLOCK < bricks.node_rows).all()
    # The windows are those of the wide step's window slots (mpm_wide_step.static.local).
    window = static.window_nodes(bricks)
    nodes, brick = np.arange(bricks.nnode)[:, None], np.arange(bricks.count)[None]
    local = wide.local(nodes, brick, bricks)
    in_window = (nodes >= window[:, 0]) & (nodes < window[:, 1])
    assert_array_equal((local >= 0) & (local < BLOCK * bricks.window), in_window)
    # A particle based anywhere in a home reaches only nodes of that brick's window.
    cells = np.indices(np.subtract(shape, 1)).reshape(3, -1).T
    stencils = _stencil_nodes(cells, shape)
    assert static.inside(stencils, np.ones(stencils.shape, bool), owner[stencils[:, 0]], bricks).all()


@pytest.mark.parametrize('shape, partitions, rows, drift', [
    ((16, 16, 16), 128, 8, 0), ((9, 5, 5), 16, 5, 1), ((7, 6, 5), 32, 2, 2), ((17, 9, 9), 128, 2, 0)])
def test_strays_are_the_wide_step_flag(shape, partitions, rows, drift):
    rng = np.random.default_rng(1)
    bricks = _bricks(shape, partitions, rows, drift, per=2)
    _, node_index, active = _random(rng, bricks, bricks.nparticle // 2)
    mine = static.strays(node_index, active, bricks)
    theirs = wide.stray(node_index[None], np.broadcast_to(active[:, None], node_index.shape)[None], bricks)[0]
    assert_array_equal(mine, theirs)
    assert mine.any() and not mine.all()


def test_plan_bricks_is_the_cheapest():
    """Over the fewest rows that give each brick count, the chosen bricks cost least, and their buckets hold the
    most active particles any brick is home to, with the slack, and every particle."""
    rng = np.random.default_rng(2)
    shape = (12, 10, 9)
    cell = np.stack([rng.integers(2, 7, (2, 900)), rng.integers(0, 9, (2, 900)), rng.integers(0, 8, (2, 900))], -1)
    node_index, active = _stencil_nodes(cell, shape), rng.random((2, 900)) < .9
    chosen = static.plan_bricks(shape, node_index, active, partitions=32, drift=1)
    node_rows = -(-prod(shape) // 32)
    fewest = {}
    for rows in range(1, node_rows + 1):
        fewest.setdefault(-(-node_rows // rows), rows)
    keys = []
    for rows in fewest.values():
        plan = static.plan_bricks(shape, node_index, active, partitions=32, drift=1, rows=rows)
        assert plan.rows == rows
        keys.append((plan.count * plan.window * plan.particle_rows, plan.nparticle))
    assert (chosen.count * chosen.window * chosen.particle_rows, chosen.nparticle) == min(keys)
    if chosen.count == 1:
        assert chosen.nparticle == 900
    else:
        assert chosen.capacity % 32 == 0 and chosen.count * chosen.capacity >= 900
        homes = static.homes(node_index, active, chosen)
        most = max(np.bincount(row[row >= 0], minlength=chosen.count).max() for row in homes)
        assert chosen.capacity >= most * (1 + static.SLACK)


@pytest.mark.parametrize('rows', [0, -2, 2.5, True])
def test_plan_bricks_refuses_bad_rows(rows):
    node_index = _stencil_nodes(np.zeros((4, 3), np.int64), (6, 6, 6))
    with pytest.raises(ValueError, match='rows must be an integer'):
        static.plan_bricks((6, 6, 6), node_index, np.ones(4, bool), partitions=32, rows=rows)


# Buckets: every particle in exactly one bucket


@pytest.mark.parametrize('shape, partitions, rows, drift', [
    ((16, 16, 16), 128, 8, 1), ((9, 10, 11), 32, 6, 0), ((17, 9, 9), 128, 2, 0), ((9, 9, 9), 64, None, 1)])
def test_every_particle_in_exactly_one_bucket(shape, partitions, rows, drift):
    rng = np.random.default_rng(3)
    bricks = _bricks(shape, partitions, rows, drift, per=2)
    _, node_index, active = _random(rng, bricks, bricks.nparticle // 3)
    order = host.plan(bricks, node_index, active)
    static.check_order(order, bricks.nparticle)
    placed, live = node_index[order], active[order]
    bucket = static.slot_buckets(bricks)
    assert_array_equal(np.bincount(bucket, minlength=bricks.count), [bricks.capacity] * bricks.count)
    if bricks.count > 1:
        assert_array_equal(bucket[live], static.homes(placed, live, bricks)[live])
    assert not static.strays(placed, live, bricks).any()
    assert live.sum() == active.sum()
    for brick in range(bricks.count):
        mine = order[(bucket == brick) & live]
        assert (np.diff(mine) > 0).all()                                   # active particles keep their order


def test_plan_refuses_a_full_brick():
    bricks = wide.bricks((9, 5, 5), 48, 16, 5, 1)
    cell = np.zeros((48, 3), int)
    active = np.arange(48) < 17
    with pytest.raises(ValueError, match='plan the bricks again'):
        host.plan(bricks, _stencil_nodes(cell, bricks.grid_shape), active)


def test_rebucket_moves_only_strays():
    _, bricks, cell, node_index, active = _planned(4, (17, 9, 9), 128, 2, drift=0)
    shifted = cell.copy()
    shifted[:, 0] = np.minimum(shifted[:, 0] + 1, 15)
    moved_index = _stencil_nodes(shifted, bricks.grid_shape)
    stray = static.strays(moved_index, active, bricks)
    assert stray.any() and not stray[active].all()
    order, moved, replanned = host.rebucket(bricks, moved_index, active)
    assert_array_equal(moved, np.flatnonzero(stray))
    assert not replanned
    stay = active & ~stray
    assert_array_equal(order[stay], np.flatnonzero(stay))                  # nobody else changes slot
    after, live = moved_index[order], active[order]
    assert live.sum() == active.sum() and not static.strays(after, live, bricks).any()
    again, none, replanned = host.rebucket(bricks, after, live)
    assert_array_equal(again, np.arange(bricks.nparticle))
    assert not none.size and not replanned


def test_rebucket_replans_when_no_window_has_room():
    """The stray fits only the window of brick 1, whose bucket is full of particles based in brick 0: planned
    again, brick 0's particles go home and the stray takes a slot of bucket 1. One more particle based in brick
    0 is more than a bucket holds."""
    bricks = wide.bricks((9, 5, 5), 48, 16, 5, 1)
    assert (bricks.count, bricks.capacity, bricks.lead, bricks.window) == (3, 16, 2, 11)
    assert static.window_nodes(bricks).tolist() == [[0, 144], [48, 224], [128, 225]]
    cell = np.zeros((48, 3), int)
    cell[0] = (4, 3, 3)                                                    # based in brick 1, outside window 0
    cell[16:32] = [(2, j, k) for j in range(4) for k in range(4)]          # based in brick 0, inside window 1
    active = np.zeros(48, bool)
    active[[0, *range(16, 32)]] = True
    node_index = _stencil_nodes(cell, bricks.grid_shape)
    assert static.strays(node_index, active, bricks).tolist() == [True] + [False] * 47
    order, moved, replanned = host.rebucket(bricks, node_index, active)
    assert replanned and moved.tolist() == [0]
    assert order.tolist() == [*range(16, 32), 0, *range(1, 16), *range(32, 48)]
    assert not static.strays(node_index[order], active[order], bricks).any()
    cell[32], active[32] = (2, 0, 0), True
    with pytest.raises(ValueError, match='plan the bricks again'):
        host.rebucket(bricks, _stencil_nodes(cell, bricks.grid_shape), active)


# Transfer model


@pytest.mark.parametrize('partitions, rows, drift', [(128, 2, 1), (32, 6, 0), (128, None, 1)])
def test_transfer_model_sums_and_reads_every_node(partitions, rows, drift):
    """Small integers, so the sums are exact: equal to np.add.at in node order."""
    rng, bricks, _, node_index, active = _planned(5, (9, 10, 11), partitions, rows, drift)
    valid = np.broadcast_to(active[:, None], node_index.shape)
    items = rng.integers(-8, 9, (bricks.nparticle, 8, 4)).astype(np.float32)
    nodes, stray = spatial.particle_to_grid(bricks, node_index, valid, items)
    sums = np.zeros((bricks.nnode, 4), np.float32)
    np.add.at(sums, node_index[active], items[active])
    assert not stray.any()
    assert_array_equal(nodes, sums)
    field = rng.standard_normal((bricks.nnode, 3)).astype(np.float32)
    read = spatial.grid_to_particle(bricks, node_index, valid, field)
    assert_array_equal(read[active], field[node_index[active]])
    assert_array_equal(read[~active], 0)


def test_slots_refused_past_float32_exactness():
    """A 128³ grid in one brick has 2**21 / P node rows of 128 slots, 2**28 / P slots: exact in float32 at P = 32,
    not at P = 16."""
    node_index, valid = np.zeros((1, 8), np.int64), np.ones((1, 8), bool)
    fits = wide.bricks((128, 128, 128), 32, 32)
    assert_array_equal(spatial.local_slots(fits, node_index, valid), 0)
    with pytest.raises(ValueError, match='2\\*\\*24'):
        spatial.local_slots(wide.bricks((128, 128, 128), 16, 16), node_index, valid)


def test_strays_lose_only_their_exchange_outside_the_window():
    rng, bricks, cell, _, active = _planned(6, (17, 9, 9), 128, 2, drift=0)
    cell[:, 0] = np.minimum(cell[:, 0] + 1, 15)
    node_index = _stencil_nodes(cell, bricks.grid_shape)
    valid = np.broadcast_to(active[:, None], node_index.shape)
    items = rng.integers(-8, 9, (bricks.nparticle, 8, 4)).astype(np.float32)
    nodes, stray = spatial.particle_to_grid(bricks, node_index, valid, items)
    assert_array_equal(stray, static.strays(node_index, active, bricks))
    assert stray.any()
    bounds = static.window_nodes(bricks)[static.slot_buckets(bricks)]
    reached = valid & (node_index >= bounds[:, :1]) & (node_index < bounds[:, 1:])
    assert not reached[stray].all()
    sums = np.zeros((bricks.nnode, 4), np.float32)
    np.add.at(sums, node_index[reached], items[reached])
    assert_array_equal(nodes, sums)
    field = rng.standard_normal((bricks.nnode, 3)).astype(np.float32)
    read = spatial.grid_to_particle(bricks, node_index, valid, field)
    assert_array_equal(read[reached], field[node_index[reached]])
    assert_array_equal(read[~reached], 0)


def test_nonfinite_sources_poison_their_nodes():
    rng, bricks, _, node_index, active = _planned(7, (9, 10, 11), 128, 2)
    valid = np.broadcast_to(active[:, None], node_index.shape)
    items = rng.integers(-8, 9, (bricks.nparticle, 8, 4)).astype(np.float32)
    particle = int(np.flatnonzero(active)[0])
    items[particle, 3, 1] = np.nan
    nodes, _ = spatial.particle_to_grid(bricks, node_index, valid, items)
    hit = np.unique(node_index[particle])
    assert np.isnan(nodes[hit]).all()
    items[particle] = 0
    sums = np.zeros((bricks.nnode, 4), np.float32)
    np.add.at(sums, node_index[active], items[active])
    rest = np.setdiff1d(np.arange(bricks.nnode), hit)
    assert_array_equal(nodes[rest], sums[rest])
    field = rng.standard_normal((bricks.nnode, 3)).astype(np.float32)
    bad = node_index[particle, 0]
    field[bad, 2] = np.inf
    read = spatial.grid_to_particle(bricks, node_index, valid, field)
    reads = valid & (node_index == bad)
    assert np.isnan(read[reads]).all()
    others = valid & ~reads
    assert_array_equal(read[others], field[node_index[others]])


# The step against the reference of mpm_step_entry


def _cube(side=SIDE, shape=SHAPE, nenv=1, seed=0):
    """A jelly cube of ``side``³ particles, two per cell and axis from cell 3 up, moving and spinning down onto a
    ground plane: the topology owner's particles, in its order. Particle 5 is invalid and particle 9 lies outside
    the grid, in every environment."""
    count = side ** 3
    rng = np.random.default_rng(seed)
    lattice = 3 * H + (np.indices((side,) * 3).reshape(3, -1).T + .5) * (H / 2)
    position = lattice + rng.uniform(-.15, .15, (nenv, count, 3)) * (H / 2)
    centre = 3 * H + side * H / 4
    velocity = np.array([4., 2.5, -1.5]) + np.cross([0., 0., 8.], position - centre)
    position[:, 9] = (2., .3, .3)
    valid = np.ones((nenv, count), bool)
    valid[:, 5] = False
    strain = rng.uniform(-.02, .02, (nenv, count, 3, 3))
    deformation = np.eye(3) + (strain + strain.swapaxes(-1, -2)) / 2
    grid = np.indices(shape).reshape(3, -1).T * H
    return dict(position=position.astype(np.float32), velocity=velocity.astype(np.float32), valid=valid,
                deformation=deformation.astype(np.float32), grid=grid.astype(np.float32), shape=shape)


def _plan(cube, **settings):
    """The bricks ``static.plan_bricks`` picks for the cube's particles in every environment."""
    stencils = [host.stencil(cube['position'][env], cube['valid'][env], cube['grid'], cube['shape'])
                for env in range(len(cube['valid']))]
    active = np.stack([item[0] for item in stencils])
    node_index = np.stack([item[1] for item in stencils])
    return static.plan_bricks(cube['shape'], node_index, active, **settings)


def _scene(cube, nparticle):
    """Model and batch with ``nparticle`` slots: the cube's particles in the first slots, invalid ones after."""
    shape = cube['shape']
    nenv, count = cube['valid'].shape
    sizes = dict(nparticle=nparticle, grid_shape=' '.join(map(str, shape)), nneighbor=8, nplane=1)
    numeric = ''.join(f'<numeric name="mpm_{name}" data="{value}"/>' for name, value in sizes.items())
    xml = f'<mujoco><option timestep=".002" gravity="0 0 -9.81"/><custom>{numeric}</custom></mujoco>'
    model = loader.put_model(mujoco.MjModel.from_xml_string(xml))
    plan = state.build(model, nenv, np.float32)
    values = {name: np.zeros(size, plan.dtypes[name]) for name, size in plan.shapes.items()}
    data = make_data_class(values)(nenv, np.float32, **values)
    real = slice(0, count)
    data.particle_position[:, real] = cube['position']
    data.particle_velocity[:, real] = cube['velocity']
    data.particle_valid[:, real] = cube['valid']
    data.env_id[:] = np.arange(nenv)
    data.particle_id[:] = -1
    data.particle_id[:, real] = np.arange(count)
    data.particle_mass[:, real] = 1000 * (H / 2) ** 3
    data.reference_volume[:, real] = (H / 2) ** 3
    data.lame_lambda[:, real] = 2e4
    data.shear_modulus[:, real] = 1e4
    data.deformation_gradient[:] = np.eye(3)
    data.deformation_gradient[:, real] = cube['deformation']
    data.volume_ratio[:] = 1
    data.volume_ratio[:, real] = np.linalg.det(cube['deformation'])
    data.plastic_ratio[:] = 1
    data.grid_position[:] = cube['grid']
    data.point[:, 0] = (0, 0, 2.5 * H)
    data.normal[:, 0] = (0, 0, 1)
    data.distance[:] = .6 * H
    data.friction[:] = .5
    data.enabled[:] = True
    plan.validate(values, plan.axes)
    return model, plan, data


def _check(plan, actual, expected, rtol=1e-4, atol=1e-4):
    """Same bits for the fields computed before the first transfer; float32 rounding of the node sums for the
    rest: ``|actual - expected| <= rtol |expected| + atol max|expected|`` per field. Empty nodes are exactly 0."""
    for name in plan.binding.writes:
        got, want = getattr(actual, name), getattr(expected, name)
        assert got.shape == want.shape and got.dtype == want.dtype, name
        if name in EXACT or want.dtype.kind != 'f':
            assert_array_equal(got, want, err_msg=name)
            continue
        assert np.isfinite(got).all() and np.isfinite(want).all(), name
        reference = want.astype(np.float64)
        bound = rtol * np.abs(reference) + atol * np.abs(reference).max(initial=0)
        excess = np.abs(got - reference) - bound
        assert (excess <= 0).all(), (name, float(excess.max()), float(bound.max(initial=0)))
    empty = expected.grid_mass == 0
    for name in state.GRID:
        assert_array_equal(getattr(actual, name)[empty], getattr(expected, name)[empty], err_msg=name)


@pytest.fixture(scope='module')
def trajectory():
    """The model's own trajectory over STEPS steps, re-bucketed before each; each step is also run by the step's
    reference from the same input. Bricks of 8 node rows (four x planes) at P = 128 with no drift, so a particle
    is moved as soon as its stencil leaves its bucket's window."""
    cube = _cube()
    bricks = _plan(cube, partitions=BLOCK, drift=0, rows=8)
    model, plan, data = _scene(cube, bricks.nparticle)
    data, order = host.prepare(model, data, bricks)
    steps = []
    for _ in range(STEPS):
        step = spatial.advance(model, data, bricks)
        steps.append((step, entry.run(model, step.input)))
        data = step.data
    return model, plan, bricks, order, steps


def test_bricks_of_the_cube(trajectory):
    _, _, bricks, order, _ = trajectory
    assert (bricks.count, bricks.rows, bricks.lead, bricks.window, bricks.capacity) == (4, 8, 0, 11, 2048)
    static.check_order(order, bricks.nparticle)


@pytest.mark.parametrize('step', range(STEPS))
def test_steps_match_the_step_reference(trajectory, step):
    _, plan, _, _, steps = trajectory
    result, expected = steps[step]
    _check(plan, result.data, expected)
    assert not result.data.abnormal.any() and expected.grid_mass.any()
    if not step:
        assert expected.reaction.any()


def test_particles_cross_bricks_and_are_rebucketed(trajectory):
    _, _, bricks, _, steps = trajectory
    assert not steps[0][0].moved[0].size and not any(step.replanned[0] for step, _ in steps)
    assert sum(step.moved[0].size for step, _ in steps) > 0
    bucket = static.slot_buckets(bricks)
    for (previous, _), (step, _) in zip(steps, steps[1:], strict=False):
        before = previous.data
        assert_array_equal(step.input.particle_position[0], before.particle_position[0][step.order[0]])
        assert_array_equal(step.input.particle_id[0], before.particle_id[0][step.order[0]])
        active, node_index = host.stencil(before.particle_position[0], before.particle_valid[0],
                                          before.grid_position[0], SHAPE)
        moved = step.moved[0]
        assert (static.homes(node_index, active, bricks)[moved] != bucket[moved]).all()
        live, after = host.stencil(step.input.particle_position[0], step.input.particle_valid[0],
                                   step.input.grid_position[0], SHAPE)
        assert not static.strays(after, live, bricks).any()


def test_strays_are_flagged_without_rebucketing(trajectory):
    model, _, bricks, _, steps = trajectory
    data = steps[-1][0].data
    position = data.particle_position.copy()
    position[..., 0] += 1.2 * H
    pushed = data.replace(particle_position=position)
    active, node_index = host.stencil(position[0], data.particle_valid[0], data.grid_position[0], SHAPE)
    stray = static.strays(node_index, active, bricks)
    assert stray.any()
    result = spatial.run(model, pushed, bricks)
    assert_array_equal(result.abnormal[0], stray)
    assert result.grid_mass.sum() < entry.run(model, pushed).grid_mass.sum()     # the strays' lost deposits


@pytest.mark.parametrize('partitions', [128, 64])
def test_planned_bricks_match_the_step_reference(partitions):
    cube = _cube(side=8, shape=(12, 12, 12), seed=1)
    bricks = _plan(cube, partitions=partitions)
    model, plan, data = _scene(cube, bricks.nparticle)
    data, _ = host.prepare(model, data, bricks)
    result = spatial.run(model, data, bricks)
    _check(plan, result, entry.run(model, data))
    assert not result.abnormal.any()


def test_environments_plan_and_step_apart():
    cube = _cube(side=6, shape=(10, 10, 10), nenv=2, seed=3)
    bricks = _plan(cube, partitions=BLOCK, rows=2, drift=0)
    assert bricks.count > 1
    model, plan, data = _scene(cube, bricks.nparticle)
    data, order = host.prepare(model, data, bricks)
    assert order.shape == (2, bricks.nparticle)
    result = spatial.run(model, data, bricks)
    _check(plan, result, entry.run(model, data))


def test_permute_moves_every_particle_field(trajectory):
    model, plan, bricks, _, steps = trajectory
    data = steps[0][0].input
    order = np.random.default_rng(11).permutation(bricks.nparticle)
    moved = host.permute(model, data, order)
    for name, axes in plan.axes.items():
        expected = getattr(data, name)[:, order] if axes[1:2] == ('particle',) else getattr(data, name)
        assert_array_equal(getattr(moved, name), expected, err_msg=name)
    with pytest.raises(ValueError, match='permutation'):
        host.permute(model, data, np.zeros(bricks.nparticle, int))


def test_check_detects_a_wrong_grid(trajectory):
    _, plan, _, _, steps = trajectory
    step, expected = steps[1]
    wrong = step.data.grid_mass.copy()
    wrong[0, wrong[0].argmax()] *= 1.001
    with pytest.raises(AssertionError, match='grid_mass'):
        _check(plan, step.data.replace(grid_mass=wrong), expected)


def test_refusals(trajectory):
    model, plan, bricks, _, steps = trajectory
    data = steps[0][0].input
    wide_data = {name: getattr(data, name).astype(np.float64) if getattr(data, name).dtype == np.float32
                 else getattr(data, name) for name in plan.shapes}
    with pytest.raises(TypeError, match='float32'):
        spatial.run(model, make_data_class(wide_data)(1, np.float64, **wide_data), bricks)
    other = wide.bricks(SHAPE, bricks.nparticle // 2, BLOCK, 8, 0)
    with pytest.raises(ValueError, match='bricks for grid'):
        spatial.run(model, data, other)


# The per-brick exchange on the emitters


def _simulate(cx, inputs, outputs):
    """Lower ``cx`` with ``exchange_ops.kernel.execute_ops`` in one kernel and run it in the NKI simulator.

    ``inputs``: two ``(tile, physical array)`` pairs DMAed into their whole slots; ``outputs``: whole tiles read
    back, returned as a tuple of arrays.
    """
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime.exchange_ops import kernel as exchange
    from tests.support import kernel_contract_checks as checks

    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    for tile in (*(tile for tile, _ in inputs), *outputs):
        assert tile.ref()[1:] == (0, shapes[tile.slot][2], 0, shapes[tile.slot][3]), 'whole tiles only'
    sources = tuple(tile.slot for tile, _ in inputs)
    results = tuple(tile.slot for tile in outputs)
    arrays = tuple(np.ascontiguousarray(array, np.float32).reshape(shapes[tile.slot]) for tile, array in inputs)
    assert len(arrays) == 2

    @nki.jit
    def kernel(a, b):
        slots = [nl.ndarray(shape, dtype, buffer=nl.sbuf) for shape, dtype in zip(shapes, dtypes, strict=True)]
        for slot, arg in zip(sources, (a, b), strict=True):
            nisa.dma_copy(dst=slots[slot], src=arg)
        exchange.execute_ops(slots, ops)
        out = []
        for slot in results:
            tensor = nl.ndarray(shapes[slot], dtypes[slot], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=tensor, src=slots[slot])
            out.append(tensor)
        return out[0] if len(out) == 1 else tuple(out)

    with checks.simulator_only():
        got = nki.simulate(kernel)(*arrays)
    return got if isinstance(got, tuple) else (got,)


def _context():
    pytest.importorskip('nki')
    from neuron_sim.runtime import conv

    return conv.Context(1, partitions=BLOCK)


def _device_inputs(bricks, node_index, valid, values):
    """The particle tile of ``values`` ``(n, k)`` and the index tile in window slots, as the wide step holds them
    once its brick loop has shifted the slots."""
    shift = (BLOCK * bricks.rows * static.slot_buckets(bricks))[:, None]
    local = spatial.local_slots(bricks, node_index, valid)
    local = np.where(local >= 0, local - shift, NONE).astype(np.float32)
    rows = bricks.count * bricks.particle_rows
    return (exchange_static.pack(values, bricks.partitions, rows=rows)[:, None],
            exchange_static.pack(local, bricks.partitions, rows=rows, fill=NONE)[:, None])


@pytest.mark.simulator
def test_brick_scatter_on_simulator():
    """Per brick, eight stencil-node terms of width 5 added into the brick's window: small integers, so the
    simulator's node sums equal the model's bit for bit."""
    from neuron_sim.runtime.exchange_ops import kernel as exchange

    rng, bricks, _, node_index, active = _planned(8, (9, 6, 7), 128, 1, per=1, share=2)
    assert bricks.count > 1 and bricks.lead
    valid = np.broadcast_to(active[:, None], node_index.shape)
    items = rng.integers(-8, 9, (bricks.nparticle, 8, 4)).astype(np.float32)
    want, _ = spatial.particle_to_grid(bricks, node_index, valid, items)
    flagged = np.concatenate([items, np.zeros((bricks.nparticle, 8, 1), np.float32)], axis=-1)
    items_p, index_p = _device_inputs(bricks, node_index, valid, flagged.reshape(bricks.nparticle, 40))
    cx = _context()
    total = bricks.count * bricks.particle_rows
    items_t, index_t, sums = cx.temp(total, 40), cx.temp(total, 8), cx.temp(bricks.padded_rows, 5)
    cx.issue('fill', sums, sums, 0.)
    for brick in range(bricks.count):
        start = brick * bricks.particle_rows
        terms = [(items_t.rows(start, bricks.particle_rows).cols(5 * j, 5),
                  index_t.rows(start, bricks.particle_rows).cols(j)) for j in range(8)]
        exchange.emit_scatter(cx, sums.rows(brick * bricks.rows, bricks.window), terms, add=True)
    got, = _simulate(cx, [(items_t, items_p), (index_t, index_p)], [sums])
    nodes = exchange_static.unpack(got[:, 0, bricks.lead:bricks.lead + bricks.node_rows], bricks.nnode)
    assert_array_equal(nodes[:, :4], want)
    assert_array_equal(nodes[:, 4], 0)


@pytest.mark.simulator
def test_brick_gather_on_simulator():
    """Per brick and stencil node, a gather from the brick's window: the model's values bit for bit."""
    from neuron_sim.runtime.exchange_ops import kernel as exchange

    rng, bricks, _, node_index, active = _planned(9, (9, 6, 7), 128, 1, per=1, share=2)
    valid = np.broadcast_to(active[:, None], node_index.shape)
    field = rng.standard_normal((bricks.nnode, 3)).astype(np.float32)
    want = spatial.grid_to_particle(bricks, node_index, valid, field)
    padded = np.zeros((BLOCK, 1, bricks.padded_rows, 4), np.float32)
    padded[:, 0, bricks.lead:bricks.lead + bricks.node_rows, :3] = exchange_static.pack(
        field, BLOCK, rows=bricks.node_rows)
    _, index_p = _device_inputs(bricks, node_index, valid, np.zeros((bricks.nparticle, 1), np.float32))
    cx = _context()
    total = bricks.count * bricks.particle_rows
    source_t, index_t, values_t = cx.temp(bricks.padded_rows, 4), cx.temp(total, 8), cx.temp(total, 32)
    for brick in range(bricks.count):
        start = brick * bricks.particle_rows
        window = source_t.rows(brick * bricks.rows, bricks.window)
        for j in range(8):
            exchange.emit_gather(cx, values_t.rows(start, bricks.particle_rows).cols(4 * j, 4), window,
                                 index_t.rows(start, bricks.particle_rows).cols(j))
    got, = _simulate(cx, [(source_t, padded), (index_t, index_p)], [values_t])
    values = exchange_static.unpack(got[:, 0], bricks.nparticle).reshape(bricks.nparticle, 8, 4)
    assert_array_equal(values[..., :3], want)
