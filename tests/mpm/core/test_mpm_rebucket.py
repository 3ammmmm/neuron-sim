"""The wide MPM step with several bricks that keeps its own bucket order (``mpm_rebucket``).

Tests without a marker use NumPy alone: the band, the settings, the device pairing of ``mpm_spatial_step.reference``,
the host fallback of ``mpm_spatial_step.host``, the sizing of ``mpm_spatial_step.static`` and the particle order of
the solver. The simulator tests run the kernel of ``mpm_wide_step`` against ``mpm_spatial_step.reference.step``
over several steps in which particles cross bricks.

The kernel sums the node values in another order than the reference of ``mpm_step_entry``, so the node sums and
everything computed from them agree to float32 rounding; the stencil, the integer and boolean outputs and the moved
inputs (copies) agree exactly.
"""

from math import prod
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.runtime import layout, loader
from neuron_sim.mpm.core import mpm_step_state as state
from neuron_sim.mpm.core.mpm_spatial_step import host, static
from neuron_sim.mpm.core.mpm_spatial_step import reference as spatial
from neuron_sim.mpm.core.mpm_step_entry import reference as entry
from neuron_sim.mpm.core.mpm_wide_step import static as wide
from neuron_sim.types import make_data_class

H = 0.05
# The moved per-particle inputs: the step copies them with their particles, bit for bit.
COPIED = ('particle_mass', 'reference_volume', 'lame_lambda', 'shear_modulus', 'bulk_modulus', 'viscosity', 'affine',
          'plastic_ratio')
# Same bits on both paths (see test_mpm_spatial_step.EXACT): the stencil, the validity flags, the passed-through
# fields and, here, the moved inputs.
EXACT = ('node_index', 'neighbor_valid', 'weight', 'weight_gradient', 'material_valid', 'deformation_valid',
         'flipped', 'stress', 'pressure', 'abnormal') + COPIED
# The kernel against the NumPy reference: the stencil weights are compared to a tolerance, as in test_mpm_wide_step.
KERNEL_EXACT = tuple(name for name in EXACT if name not in ('weight', 'weight_gradient'))


def _numerics(nparticle, shape, partitions=None, rows=None, rebucket=None, drift=None, nplane=1):
    sizes = dict(nparticle=nparticle, grid_shape=' '.join(map(str, shape)), nneighbor=8, nplane=nplane)
    for name, value in (('partitions', partitions), ('brick_rows', rows), ('rebucket', rebucket),
                        ('brick_drift', drift)):
        if value is not None:
            sizes[name] = value
    numeric = ''.join(f'<numeric name="mpm_{name}" data="{value}"/>' for name, value in sizes.items())
    xml = f'<mujoco><option timestep=".002" gravity="0 0 -9.81"/><custom>{numeric}</custom></mujoco>'
    model = loader.put_model(mujoco.MjModel.from_xml_string(xml))
    return layout.with_partitions(model, partitions) if partitions else model


def _base(shape, i, j, k):
    return (i * shape[1] + j) * shape[2] + k


def _stencil(shape, base):
    """The eight z-fastest stencil nodes of base nodes ``(n,)``, base first."""
    _, ny, nz = shape
    offsets = np.array([0, 1, nz, nz + 1, ny * nz, ny * nz + 1, ny * nz + nz, ny * nz + nz + 1])
    return np.asarray(base)[:, None] + offsets


# The band and the settings


@pytest.mark.parametrize('shape, partitions, rows', [
    ((8, 6, 6), 32, 2), ((16, 16, 16), 128, 8), ((16, 16, 16), 128, 1), ((24, 24, 24), 128, 5), ((9, 7, 5), 16, 3)])
def test_one_cell_of_motion_stays_in_the_band(shape, partitions, rows):
    """A base node moved by at most one cell along each axis changes its home brick by at most ``band``."""
    nnode = prod(shape)
    count = -(-nnode // (rows * partitions))
    bricks = wide.bricks(shape, count * partitions, partitions, rows, rebucket=True)
    assert bricks.rebucketed and 1 <= bricks.band <= bricks.count - 1
    cells = np.indices(tuple(size - 1 for size in shape)).reshape(3, -1).T
    home = rows * partitions
    for step in np.indices((3, 3, 3)).reshape(3, -1).T - 1:
        moved = np.clip(cells + step, 0, np.array(shape) - 2)
        before = np.ravel_multi_index(cells.T, shape) // home
        after = np.ravel_multi_index(moved.T, shape) // home
        assert np.abs(after - before).max() <= bricks.band
    assert bricks.band_rows == (2 * bricks.band + 1) * bricks.particle_rows
    assert bricks.padded_particle_rows == (bricks.count + 2 * bricks.band) * bricks.particle_rows


def test_one_brick_never_rebuckets():
    bricks = wide.bricks((6, 6, 6), 500, 128, None, rebucket=True)
    assert bricks.count == 1 and bricks.band == 0 and not bricks.rebucketed


def test_settings_from_the_model():
    plain = _numerics(4 * 128, (12, 6, 6), partitions=128, rows=1)
    assert not wide.of(plain).rebucket and not wide.rebucketed(plain)
    assert state.build(plain, 1, np.float32).binding == state.BINDING
    model = _numerics(4 * 128, (12, 6, 6), partitions=128, rows=1, rebucket=1)
    assert wide.of(model).rebucketed and wide.rebucketed(model)
    plan = state.build(model, 1, np.float32)
    assert plan.binding == state.REBUCKETED
    assert set(wide.MOVED) <= set(plan.binding.writes) and plan.binding.reads == state.BINDING.reads
    assert not wide.rebucketed(_numerics(4 * 128, (12, 6, 6), partitions=128, rows=1, rebucket=0))
    assert not wide.rebucketed(_numerics(512, (12, 6, 6), rebucket=1))
    with pytest.raises(ValueError, match='mpm_rebucket'):
        wide.of(_numerics(4 * 128, (12, 6, 6), partitions=128, rows=1, rebucket=2))


@pytest.mark.parametrize('value, expected', [(True, True), (False, False), (np.bool_(True), True), (1, True),
                                             (0, False), (1.0, True), (None, False)])
def test_rebucket_stat_takes_a_bool_or_0_or_1(value, expected):
    stat = {} if value is None else {wide.REBUCKET: value}
    assert wide._rebucket(SimpleNamespace(stat=stat)) is expected


@pytest.mark.parametrize('value', [2, -1, .5])
def test_rebucket_stat_refuses_other_values(value):
    with pytest.raises(ValueError, match='mpm_rebucket'):
        wide._rebucket(SimpleNamespace(stat={wide.REBUCKET: value}))


# The device pairing (reference)


def _hand_made():
    """Five bricks of two node rows at P = 32 on an 8 x 6 x 6 grid, one row of 32 slots per bucket. Every slot of
    buckets 0 to 3 holds a particle homed in its bucket's brick, bucket 4 is empty; then slots 3, 7 and 9 of
    bucket 0 hold particles homed in brick 1 (slot 9 beyond bucket 0's window), and slots 40 and 50 of bucket 1
    are empty."""
    shape = (8, 6, 6)
    bricks = wide.bricks(shape, 5 * 32, 32, 2, rebucket=True)
    assert (bricks.count, bricks.capacity, bricks.band) == (5, 32, 1)
    homes = [_base(shape, 0, 1, 1), _base(shape, 2, 1, 1), _base(shape, 4, 1, 1), _base(shape, 6, 0, 0)]
    base = np.full(bricks.nparticle, homes[0])
    valid = np.ones(bricks.nparticle, bool)
    for brick, node in enumerate(homes):
        base[brick * 32:(brick + 1) * 32] = node
    valid[4 * 32:] = False
    base[[3, 7]] = _base(shape, 2, 0, 0), _base(shape, 2, 3, 2)
    base[9] = _base(shape, 3, 1, 3)
    valid[[40, 50]] = False
    assert list(static.homes(_stencil(shape, base[[3, 7, 9]]), np.ones(3, bool), bricks)) == [1, 1, 1]
    return bricks, _stencil(shape, base), valid


def test_pairing_is_rank_by_rank_in_slot_order():
    """The movers homed in a brick and the empty slots of its bucket are paired in slot order; a mover with no
    empty slot left keeps its slot and, as a stray, is unplaced."""
    bricks, node_index, valid = _hand_made()
    order, moved, unplaced = spatial.rebucket(bricks, node_index, valid, valid)
    assert (order[3], order[40], order[7], order[50]) == (40, 3, 50, 7)
    assert order[9] == 9 and unplaced[9] and unplaced.sum() == 1
    assert_array_equal(np.flatnonzero(moved), [3, 7, 40, 50])
    assert_array_equal(order[order], np.arange(bricks.nparticle))          # swaps only
    assert static.strays(node_index, valid, bricks)[9]


def test_pairing_without_rebucket_moves_nothing():
    bricks, node_index, valid = _hand_made()
    plain = wide.bricks(bricks.grid_shape, bricks.nparticle, bricks.partitions, bricks.rows)
    order, moved, unplaced = spatial.rebucket(plain, node_index, valid, valid)
    assert_array_equal(order, np.arange(plain.nparticle)) and not moved.any() and not unplaced.any()


def test_pairing_reaches_only_the_band():
    """A particle homed beyond the band stays; it is unplaced when its stencil leaves the window."""
    shape = (16, 16, 16)
    bricks = wide.bricks(shape, 4 * 512, 128, 8, rebucket=True)
    assert (bricks.count, bricks.band) == (4, 1)
    base = np.full(bricks.nparticle, _base(shape, 1, 1, 1))
    valid = np.zeros(bricks.nparticle, bool)
    valid[:10] = True
    valid[1536:1540] = True
    base[1536:1540] = _base(shape, 12, 1, 1)
    base[5] = _base(shape, 13, 2, 2)                        # brick 3: three bricks from bucket 0
    node_index = _stencil(shape, base)
    order, moved, unplaced = spatial.rebucket(bricks, node_index, valid, valid)
    assert not moved.any() and unplaced[5] and unplaced.sum() == 1


def test_move_poisons_nonfinite_fields_of_moved_slots():
    model, _, bricks, data = _cube_scene()
    order = np.broadcast_to(np.arange(bricks.nparticle), (1, bricks.nparticle)).copy()
    stay, go = 0, 1
    empty = int(np.flatnonzero(~data.particle_valid[0])[-1])
    order[0, [go, empty]] = empty, go
    moved = order != np.arange(bricks.nparticle)
    data = data.replace(particle_velocity=data.particle_velocity.copy())
    data.particle_velocity[0, [stay, go], 0] = np.inf
    out = spatial.move(model, data, order, moved)
    assert np.isnan(out.particle_velocity[0, empty]).all()                  # the moved particle, all components
    assert out.particle_velocity[0, stay, 0] == np.inf                     # a slot that stays keeps its bits
    assert_array_equal(out.particle_velocity[0, stay, 1:], data.particle_velocity[0, stay, 1:])
    assert_array_equal(out.particle_position[0, empty], data.particle_position[0, go])
    assert out.particle_id[0, empty] == data.particle_id[0, go]


# The step reference over a trajectory


def _cube_scene(side=10, shape=(16, 16, 16), nenv=1, seed=0, rows=8):
    """A jelly cube of ``side``³ particles, two per cell and axis, moving fast along x and spinning, above a ground
    plane; bricks of ``rows`` node rows at P = 128 with re-bucketing, the frame in bucket order (``host.arrange``)."""
    count = side ** 3
    rng = np.random.default_rng(seed)
    lattice = 3 * H + (np.indices((side,) * 3).reshape(3, -1).T + .5) * (H / 2)
    position = (lattice + rng.uniform(-.15, .15, (nenv, count, 3)) * (H / 2)).astype(np.float32)
    centre = 3 * H + side * H / 4
    velocity = (np.array([12., 2., -1.]) + np.cross([0., 0., 6.], position - centre)).astype(np.float32)
    valid = np.ones((nenv, count), bool)
    grid = (np.indices(shape).reshape(3, -1).T * H).astype(np.float32)
    active, node_index = zip(*(host.stencil(position[env], valid[env], grid, shape) for env in range(nenv)),
                             strict=True)
    sized = static.plan_bricks(shape, np.stack(node_index), np.stack(active), rows=rows)
    bricks = wide.bricks(shape, sized.nparticle, sized.partitions, sized.rows, sized.drift, rebucket=True)
    model = _numerics(bricks.nparticle, shape)
    plan = state.build(model, nenv, np.float32)
    values = {name: np.zeros(size, plan.dtypes[name]) for name, size in plan.shapes.items()}
    real = slice(0, count)
    values['particle_position'][:, real] = position
    values['particle_position'][:, count:] = grid[0]
    values['particle_velocity'][:, real] = velocity
    values['particle_valid'][:, real] = True
    values['env_id'][:] = np.arange(nenv)
    values['particle_id'][:] = np.arange(bricks.nparticle)
    values['particle_mass'][:, real] = 1000 * (H / 2) ** 3
    values['reference_volume'][:, real] = (H / 2) ** 3
    values['lame_lambda'][:, real] = 2e4
    values['shear_modulus'][:, real] = 1e4
    values['bulk_modulus'][:, real] = 3e4
    values['viscosity'][:, real] = rng.uniform(0, 1, (nenv, count))
    values['deformation_gradient'][:] = np.eye(3)
    values['affine'][:, real] = rng.normal(0, .1, (nenv, count, 3, 3))
    values['volume_ratio'][:] = 1
    values['plastic_ratio'][:] = 1
    values['plastic_ratio'][:, real] = rng.uniform(.9, 1., (nenv, count))
    values['grid_position'][:] = grid
    values['point'][:, 0] = (0, 0, 2.5 * H)
    values['normal'][:, 0] = (0, 0, 1)
    values['distance'][:] = .6 * H
    values['friction'][:] = .5
    values['enabled'][:] = True
    values, _ = host.arrange(bricks, values)
    plan.validate(values, plan.axes)
    return model, plan, bricks, make_data_class(values)(nenv, np.float32, **values)


def _next(data):
    """The next frame: history and moved inputs carried, scratch cleared."""
    return data.replace(**{name: np.zeros_like(getattr(data, name)) for name in state.CLEAR})


def _check(plan, actual, expected, rtol=1e-4, atol=1e-4, exact=EXACT):
    """Same bits for ``exact`` and the integer and boolean fields; float32 rounding of the node sums for the rest."""
    for name in plan.binding.writes:
        got, want = getattr(actual, name), getattr(expected, name)
        assert got.shape == want.shape and got.dtype == want.dtype, name
        if name in exact or want.dtype.kind != 'f':
            assert_array_equal(got, want, err_msg=name)
            continue
        assert np.isfinite(got).all() and np.isfinite(want).all(), name
        reference = want.astype(np.float64)
        bound = rtol * np.abs(reference) + atol * np.abs(reference).max(initial=0)
        excess = np.abs(got - reference) - bound
        assert (excess <= 0).all(), (name, float(excess.max()), float(bound.max(initial=0)))


STEPS = 5


@pytest.fixture(scope='module')
def trajectory():
    """STEPS steps of the step's reference, each also run by the reference of ``mpm_step_entry`` from the batch
    the transfers ran on."""
    model, plan, bricks, data = _cube_scene()
    first = data
    steps = []
    for _ in range(STEPS):
        step = spatial.step(model, data, bricks)
        steps.append((step, entry.run(model, step.input)))
        data = _next(step.data)
    return model, plan, bricks, first, steps


def test_planned_bricks(trajectory):
    _, _, bricks, data, _ = trajectory
    assert bricks.rebucketed and bricks.count == 4 and bricks.band == 1
    active, node_index = host.stencil(data.particle_position[0], data.particle_valid[0], data.grid_position[0],
                                      bricks.grid_shape)
    home = static.homes(node_index, active, bricks)
    assert (home[active] == static.slot_buckets(bricks)[active]).all()


@pytest.mark.parametrize('step', range(STEPS))
def test_steps_match_the_step_reference(trajectory, step):
    _, plan, _, _, steps = trajectory
    result, expected = steps[step]
    _check(plan, result.data, expected)
    assert not result.data.abnormal.any() and expected.grid_mass.any()


def test_particles_cross_bricks_and_stay_home(trajectory):
    """Particles change bricks every few steps; the step moves each to its new home's bucket, swapping slots with an
    empty one, and the identities follow."""
    _, _, bricks, first, steps = trajectory
    assert sum(step.moved[0].size for step, _ in steps) >= 8
    for step, _ in steps:
        assert not any(step.replanned)
        order = step.order[0]
        assert_array_equal(order[order], np.arange(bricks.nparticle))
        moved = step.moved[0]
        assert_array_equal(step.input.particle_id[0, moved], step.data.particle_id[0, moved])
        active, node_index = host.stencil(step.input.particle_position[0], step.input.particle_valid[0],
                                          step.input.grid_position[0], bricks.grid_shape)
        home = static.homes(node_index, active, bricks)
        assert (home[active] == static.slot_buckets(bricks)[active]).all()
    ids = steps[-1][0].data.particle_id[0]
    assert_array_equal(np.sort(ids), np.arange(bricks.nparticle))


def test_particles_keep_their_values_across_moves(trajectory):
    """The moved inputs follow their particle: read by particle identity, they never change."""
    _, _, _, first, steps = trajectory
    slot_of = np.argsort(first.particle_id[0])
    for step, _ in steps:
        ids = step.data.particle_id[0]
        for name in COPIED:
            by_id = getattr(first, name)[0][slot_of]
            assert_array_equal(getattr(step.data, name)[0], by_id[ids], err_msg=name)


# The host fallback


def _frame(data, names):
    return {name: np.array(getattr(data, name), copy=True) for name in names}


def test_arrange_puts_every_particle_home_and_repair_moves_strays():
    model, plan, bricks, data = _cube_scene(seed=1)
    names = [name for name, axes in plan.axes.items() if tuple(axes[1:2]) == ('particle',)] + ['grid_position']
    frame = _frame(data, names)
    shuffle = np.random.default_rng(5).permutation(bricks.nparticle)
    for name in names[:-1]:
        frame[name] = frame[name][:, shuffle]
    arranged, order = host.arrange(bricks, frame)
    static.check_order(order, bricks.nparticle)
    active, node_index = host.stencil(arranged['particle_position'][0], arranged['particle_valid'][0],
                                      arranged['grid_position'][0], bricks.grid_shape)
    assert not static.strays(node_index, active, bricks).any()

    arranged['particle_position'][0, :50, 0] += 6 * H                     # far beyond any window
    active, node_index = host.stencil(arranged['particle_position'][0], arranged['particle_valid'][0],
                                      arranged['grid_position'][0], bricks.grid_shape)
    assert static.strays(node_index, active, bricks).any()
    ids = arranged['particle_id'].copy()
    repaired, failed = host.repair(bricks, arranged)
    assert repaired == (0,) and failed == ()
    active, node_index = host.stencil(arranged['particle_position'][0], arranged['particle_valid'][0],
                                      arranged['grid_position'][0], bricks.grid_shape)
    assert not static.strays(node_index, active, bricks).any()
    assert_array_equal(np.sort(arranged['particle_id'][0]), np.sort(ids[0]))
    assert host.repair(bricks, arranged) == ((), ())


def test_repair_reports_a_full_brick():
    model, plan, bricks, data = _cube_scene(seed=2)
    names = [name for name, axes in plan.axes.items() if tuple(axes[1:2]) == ('particle',)] + ['grid_position']
    frame = _frame(data, names)
    frame['particle_valid'][:] = True
    frame['particle_position'][:] = frame['grid_position'][0, 0] + 1.2 * H         # every particle in brick 0
    before = {name: value.copy() for name, value in frame.items()}
    assert host.repair(bricks, frame) == ((), (0,))
    for name, value in before.items():
        assert_array_equal(frame[name], value, err_msg=name)


# Sizing


def test_plan_rebucket_fits_the_limits():
    model, plan, bricks, data = _cube_scene(side=14)
    active, node_index = host.stencil(data.particle_position[0], data.particle_valid[0], data.grid_position[0],
                                      bricks.grid_shape)
    shape = bricks.grid_shape

    def fits(item, step_limit):
        program, step = static.rebucket_instructions(item, 1)
        return (static.rebucket_bytes(item, 1) <= 212_984 and program <= 1_000_000
                and (step_limit is None or step <= step_limit))

    for step_limit in (None, 1_000_000):
        chosen = static.plan_rebucket(shape, node_index, active, 1, 212_984, 1_000_000, step_limit)
        assert chosen is not None and chosen.rebucketed and chosen.count > 1 and fits(chosen, step_limit)
        for rows in (1, 2, 4, 8, 16):
            other = static.plan_bricks(shape, node_index, active, rows=rows)
            other = wide.bricks(shape, other.nparticle, other.partitions, other.rows, rebucket=True)
            if other.count > 1 and fits(other, step_limit):
                assert static.rebucket_instructions(chosen, 1)[1] <= static.rebucket_instructions(other, 1)[1]
    assert static.plan_rebucket(shape, node_index, active, 1, 212_984, 1000) is None
    assert static.plan_rebucket(shape, node_index, active, 1, 212_984, 1_000_000, 1000) is None
    assert static.plan_rebucket(shape, node_index, active, 1, 1000, 1_000_000) is None


def test_sizes_grow_with_the_buckets_and_windows():
    small = wide.bricks((16, 16, 16), 4 * 512, 128, 8, rebucket=True)
    large = wide.bricks((16, 16, 16), 4 * 1024, 128, 8, rebucket=True)
    wider = wide.bricks((16, 16, 16), 4 * 512, 128, 8, drift=2, rebucket=True)
    sizes = (static.rebucket_bytes, lambda item, nplane: static.rebucket_instructions(item, nplane)[0],
             lambda item, nplane: static.rebucket_instructions(item, nplane)[1])
    for size in sizes:
        assert size(small, 1) < size(large, 1)
        assert size(small, 1) < size(wider, 1)
        assert size(small, 1) < size(small, 7)
    program, step = static.rebucket_instructions(small, 1)
    assert program < step < small.count * program


# The solver's view of the frame


def test_solver_frame_in_bucket_order_and_identity_checked():
    from neuron_sim.mpm import solver

    model, plan, bricks, data = _cube_scene(seed=3)
    names = [name for name, axes in plan.axes.items() if tuple(axes[1:2]) == ('particle',)]
    assert set(solver._particle_names(plan)) == set(names)
    values = {name: np.array(getattr(data, name), copy=True) for name in plan.shapes}
    shuffle = np.random.default_rng(7).permutation(bricks.nparticle)
    for name in names:
        values[name] = values[name][:, shuffle]
    values['particle_position'][0, :20, 0] += 6 * H
    bucketed = solver._bucketed(bricks, plan, values)
    active, node_index = host.stencil(bucketed['particle_position'][0], bucketed['particle_valid'][0],
                                      bucketed['grid_position'][0], bricks.grid_shape)
    assert not static.strays(node_index, active, bricks).any()
    slots = np.argsort(bucketed['particle_id'][0])
    origin = np.argsort(values['particle_id'][0])
    for name in names:
        assert_array_equal(bucketed[name][0][slots], values[name][0][origin], err_msg=name)
    values['particle_id'][0, 0] = values['particle_id'][0, 1]
    with pytest.raises(ValueError, match='particle_id'):
        solver._bucketed(bricks, plan, values)


def test_solver_gives_empty_slots_the_unused_ids():
    from neuron_sim.mpm import solver

    identity = np.array([[4, -1, 0, -1, 2, -1], [0, 1, 2, 3, 4, 5]])
    assert_array_equal(solver._identities(identity), [[4, 1, 0, 3, 2, 5], [0, 1, 2, 3, 4, 5]])
    assert_array_equal(identity[0], [4, -1, 0, -1, 2, -1])
    for bad in ([[0, 0, -1]], [[0, 3, -1]]):
        with pytest.raises(ValueError, match='particle_id'):
            solver._identities(np.array(bad))
    model, plan, bricks, data = _cube_scene(seed=3)
    values = {name: np.array(getattr(data, name), copy=True) for name in plan.shapes}
    empty = np.arange(0, bricks.nparticle, 7)
    values['particle_id'][0, empty] = -1
    bucketed = solver._bucketed(bricks, plan, values)
    assert_array_equal(np.sort(bucketed['particle_id'][0]), np.arange(bricks.nparticle))
    assert (values['particle_id'][0, empty] == -1).all()


# The kernel (simulator)


def _kernel_scene(nenv=1, seed=0):
    """The cube scene with the numerics of the wide step: P = 128, bricks of 8 node rows, ``mpm_rebucket``."""
    model, plan, bricks, data = _cube_scene(nenv=nenv, seed=seed)
    model = _numerics(bricks.nparticle, bricks.grid_shape, partitions=bricks.partitions, rows=bricks.rows,
                      rebucket=1, drift=bricks.drift)
    assert wide.of(model) == bricks
    return model, state.build(model, nenv, np.float32), bricks, data


def _run(model, data):
    from neuron_sim.runtime import conv as _conv
    from tests.support.kernel_contract_checks import simulator_only

    with simulator_only():
        actual, info = _conv.run_segment(model, data, 'mpm_step_entry')
    assert info['executed'] == 'simulator'
    return actual


@pytest.mark.simulator
def test_kernel_ports_and_loops():
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.runtime.exchange_ops import kernel as exchange_kernel
    from neuron_sim.mpm.core.mpm_step_entry import kernel as entry_kernel

    model, plan, bricks, _ = _kernel_scene()
    kernel = entry_kernel.build(model)
    assert kernel.bricks == bricks and kernel.partitions == 128
    assert {'particle_id', 'bulk_modulus', 'viscosity', 'affine', 'plastic_ratio'} <= set(kernel.input_names)
    assert not {'env_id', 'volume_ratio'} & set(kernel.input_names)
    assert set(wide.MOVED) <= set(kernel.output_names)
    # Four runtime loops (pairing, move, particle to grid, grid to particle); the per-bucket stores and the prefix
    # counts sit in their bodies. Two constant tiles at the top level: the buckets of the rows and the slot numbers.
    assert kernel.op_kinds['brick_loop'] == 4 and kernel.op_kinds['wide_const'] == 2
    assert kernel.sbuf_estimate == kernel.live_peak + exchange_kernel.IDENTITY_BYTES <= _conv.CAPACITY
    assert kernel.sbuf_estimate <= static.rebucket_bytes(bricks, plan.dimensions.nplane)
    plain = entry_kernel.build(_numerics(bricks.nparticle, bricks.grid_shape, partitions=128, rows=bricks.rows))
    assert plain.op_kinds['brick_loop'] == 2 and 'wide_const' not in plain.op_kinds


@pytest.mark.simulator
def test_kernel_against_the_step_reference_over_steps():
    """Four steps in which particles cross bricks: each step of the kernel against the step's reference from the same
    batch; the next step starts from the reference's result."""
    model, plan, bricks, data = _kernel_scene(nenv=2)
    moved = 0
    for _ in range(4):
        expected = spatial.step(model, data, bricks)
        actual = _run(model, data)
        _check(plan, actual, expected.data, rtol=1e-3, atol=1e-3, exact=KERNEL_EXACT)
        assert not actual.abnormal.any()
        moved += sum(item.size for item in expected.moved)
        data = _next(expected.data)
    assert moved >= 8


@pytest.mark.simulator
def test_kernel_flags_a_particle_it_cannot_place():
    """A particle thrown three bricks away is beyond the band: it keeps its slot, flagged in ``abnormal``, as the
    reference has it; every other particle is moved home as usual."""
    model, plan, bricks, data = _kernel_scene(seed=4)
    victim = int(np.flatnonzero(data.particle_valid[0])[0])
    data = data.replace(particle_position=data.particle_position.copy())
    data.particle_position[0, victim, 0] = data.grid_position[0, -1, 0] - 1.5 * H
    expected = spatial.step(model, data, bricks)
    assert expected.data.abnormal[0, victim] and expected.data.abnormal.sum() == 1
    actual = _run(model, data)
    assert_array_equal(actual.abnormal, expected.data.abnormal)
    assert_array_equal(actual.particle_id, expected.data.particle_id)
    assert_array_equal(actual.node_index, expected.data.node_index)
