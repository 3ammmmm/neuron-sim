"""The cell-sorted SPH step (``sph_sorted_step``): its data contract and its reference model against today's SPH
reference (``step_sph.reference._advance``: ``sph_fluid_step``, ``sph_boundary`` and ``sph_particle_step``).

NumPy only, no marker. The two models add the same terms in different orders: today a particle's density terms in
ascending order of value and its pair forces in ascending slot of the other end; the sorted model both in ascending
sorted position (cell order). So the whole step is compared to a tolerance, and the order is checked on its own:
put back into today's order, the sorted model's terms give today's values bit for bit.
"""

from dataclasses import replace
from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from neuron_sim.runtime.layout import field_shapes
from neuron_sim.sph.core.sph_sorted_step import reference as model
from neuron_sim.sph.core.sph_sorted_step import static
from neuron_sim.sph.core.step_sph import reference as today

SPACING = 0.05
SUPPORT = 2 * SPACING
VISCOSITY = 0.05
LOWER, UPPER = (-0.1, -0.1, -0.05), (0.35, 0.35, 0.4)
FLUID_SIDE = (4, 4, 5)
TOLERANCE = {np.float64: 1e-10, np.float32: 2e-4}
COMPARED = ('density', 'pressure', 'pressure_force', 'viscous_force', 'force', 'total_force', 'pos', 'vel')
WALL_COMPARED = ('density_increment', 'boundary_density', 'boundary_pressure', 'boundary_pressure_force',
                 'boundary_viscous_force', 'reaction', 'torque')
SLOT_OUTPUTS = COMPARED + WALL_COMPARED[:5] + ('degree', 'bad_mass')
PAIRS = static.SORTED_PAIR_OUTPUTS


def _scene(dtype=np.float64, nenv=2, walls=True, skin=0.0, pad=0, seed=7):
    """A jittered 4 x 4 x 5 block of liquid in shuffled slots, one invalid and one massless particle; with
    ``walls`` a floor (wall 0, at rest) and a side wall (wall 1, moving) of boundary samples. ``pad`` invalid fluid
    slots with non-finite positions follow the real ones. Returns today's state and the sorted dimensions."""
    rng = np.random.default_rng(seed)
    lattice = np.indices(FLUID_SIDE).reshape(3, -1).T
    count = len(lattice)
    pos = 0.02 + SPACING * (lattice[rng.permutation(count)] + rng.uniform(-0.1, 0.1, (nenv, count, 3)))
    vel = rng.normal(0, 0.1, (nenv, count, 3))
    mass = 1000 * SPACING ** 3 * rng.uniform(0.9, 1.1, (nenv, count))
    params = np.stack([1000 * rng.uniform(0.95, 1.05, (nenv, count)), 50 * rng.uniform(0.8, 1.2, (nenv, count))],
                      axis=-1)
    valid = np.ones((nenv, count), bool)
    valid[0, 3] = False
    mass[-1, 5] = 0
    if pad:
        pos = np.concatenate([pos, np.full((nenv, pad, 3), np.nan)], axis=1)
        vel = np.concatenate([vel, np.zeros((nenv, pad, 3))], axis=1)
        mass = np.concatenate([mass, np.zeros((nenv, pad))], axis=1)
        params = np.concatenate([params, np.zeros((nenv, pad, 2))], axis=1)
        valid = np.concatenate([valid, np.zeros((nenv, pad), bool)], axis=1)
    slots = count + pad
    scene = SimpleNamespace(pos=pos.astype(dtype), vel=vel.astype(dtype), mass=mass.astype(dtype), valid=valid,
                            material_params=params.astype(dtype),
                            external_force=(mass[..., None] * np.array([0, 0, -9.81])).astype(dtype),
                            dt=np.linspace(1e-3, 2e-3, nenv).astype(dtype), nboundary=0)
    nwall = 0
    if walls:
        grid = np.arange(-0.05, 0.3 + 1e-9, SPACING)
        floor = np.stack(np.meshgrid(grid, grid, [0.0], indexing='ij'), axis=-1).reshape(-1, 3)
        side = np.stack(np.meshgrid([-0.04], grid[1:], np.arange(0.03, 0.3, SPACING), indexing='ij'),
                        axis=-1).reshape(-1, 3)
        points = np.concatenate([floor, side])
        nboundary, nwall = len(points), 2
        boundary_valid = np.ones((nenv, nboundary), bool)
        boundary_valid[-1, 2] = False
        wall_vel = np.zeros((nenv, nwall, 3))
        wall_vel[:, 1, 0] = np.linspace(0.1, -0.05, nenv)
        wall_omega = np.zeros((nenv, nwall, 3))
        wall_omega[:, 1, 2] = 0.5
        pairs = np.stack(np.divmod(np.arange(slots * nboundary), nboundary), axis=1)
        scene.__dict__.update(
            nboundary=nboundary, boundary_pos=np.broadcast_to(points, (nenv, nboundary, 3)).astype(dtype),
            boundary_mass=np.full((nenv, nboundary), 1000 * SPACING ** 3, dtype), boundary_valid=boundary_valid,
            wall_id=np.broadcast_to(np.repeat([0, 1], [len(floor), len(side)]), (nenv, nboundary)).copy(),
            wall_center=np.broadcast_to([[0.0, 0.0, 0.0], [-0.04, 0.15, 0.15]], (nenv, nwall, 3)).astype(dtype),
            wall_vel=wall_vel.astype(dtype), wall_omega=wall_omega.astype(dtype),
            boundary_pair=np.broadcast_to(pairs, (nenv, *pairs.shape)).copy(),
            boundary_pair_valid=np.ones((nenv, len(pairs)), bool))
    dims = static.plan(slots, scene.nboundary, nwall, LOWER, UPPER, SUPPORT, skin, SPACING)
    return scene, dims


def _today(scene, dtype):
    """Today's step of the whole batch: ``step_sph.reference._advance`` with no pair truncation."""
    count = scene.pos.shape[1]
    config = SimpleNamespace(origin=np.asarray(LOWER, dtype), cell_size=dtype(SUPPORT),
                             capacity=count * (count - 1) // 2,
                             viscosity=dtype(VISCOSITY), nboundary=scene.nboundary)
    return today._advance(config, scene, np.ones(len(scene.pos), bool), dtype(SUPPORT))


def _sorted(scene, dims, skin=0.0, cache=None):
    return model.run(dims, scene, SUPPORT, skin, VISCOSITY, cache)


def _close(actual, expected, dtype, name):
    tolerance = TOLERANCE[dtype]
    scale = max(float(np.abs(expected).max(initial=0)), 1e-30)
    assert_allclose(actual, expected, rtol=tolerance, atol=tolerance * scale, err_msg=name)


def _to_slots(values, order):
    """Rows in cell order back to slot order."""
    values = np.asarray(values)
    result = np.empty_like(values)
    np.put_along_axis(result, order.astype(np.int64).reshape(*order.shape, *(1,) * (values.ndim - 2)), values, axis=1)
    return result


def _to_cells(values, order, nslot):
    """Fluid rows in slot order, zero for the boundary slots, in cell order."""
    values = np.asarray(values)
    padded = np.zeros((len(values), nslot, *values.shape[2:]), values.dtype)
    padded[:, :values.shape[1]] = values
    return np.take_along_axis(padded, order.astype(np.int64).reshape(*order.shape, *(1,) * (values.ndim - 2)), axis=1)


def _fold_by_slot(terms, cache, nparticle, kind):
    """Fold each particle's per-list-slot ``terms`` over its fluid or boundary neighbours in ascending slot of the
    neighbour (today's order). Rows in slot order."""
    entries = static.slot_lists(cache.neighbor, cache.order)
    values = _to_slots(terms, cache.order)
    keep = entries >= nparticle if kind == 'boundary' else (entries >= 0) & (entries < nparticle)
    shape = (*keep.shape, *(1,) * (values.ndim - 3))
    rank = np.argsort(np.where(keep, entries, np.iinfo(np.int32).max), axis=-1, kind='stable')
    ordered = np.take_along_axis(np.where(keep.reshape(shape), values, 0), rank.reshape(shape), axis=2)
    return model.fold(ordered, axis=2)


# ------------------------------------------------------------------------------------------------ the contract

def test_sorted_dimensions_and_refusals():
    dims = static.SortedDimensions(10, 4, 2, 16, (3, 4, 5), (0, 0, 0), 0.1)
    assert (dims.nslot, dims.ncell, dims.nstart, dims.rows) == (14, 60, 61, 1)
    assert dims.origin == (0.0, 0.0, 0.0) and not dims.pair_outputs
    assert static.SortedDimensions(200, 0, 0, 8, (1, 1, 1), (0, 0, 0), 1.0).rows == 2
    for kwargs, match in ((dict(nparticle=-1), 'nparticle'), (dict(nwall=0), 'wall'),
                          (dict(grid_shape=(3, 0, 5)), 'grid_shape'), (dict(cell_size=0.0), 'cell_size'),
                          (dict(origin=(0, np.inf, 0)), 'origin'), (dict(grid_shape=(256, 256, 256)), 'below'),
                          (dict(nparam=1), 'material')):
        with pytest.raises(ValueError, match=match):
            replace(dims, **kwargs)


def test_sorted_fields_list_the_contract():
    dims = static.SortedDimensions(10, 4, 2, 16, (3, 4, 5), (0, 0, 0), 0.1)
    specs = {spec.name: spec for spec in static.sorted_fields(dims)}
    assert set(specs) == set(static.SORTED_STATE + static.SORTED_CACHE + static.SORTED_INPUT + static.SORTED_OUTPUT)
    assert not set(PAIRS) & set(specs)
    with_pairs = {spec.name: spec for spec in static.sorted_fields(replace(dims, pair_outputs=True))}
    assert set(with_pairs) == set(specs) | set(PAIRS)
    shapes = {name: field_shapes(spec, dims)[0] for name, spec in with_pairs.items()}
    assert shapes['neighbor'] == (14, 16) and shapes['start'] == (61,) and shapes['reaction'] == (2, 3)
    assert shapes['pressure_pair'] == (14, 16, 3) and shapes['material_params'] == (14, 2) and shapes['dt'] == ()
    assert {name for name, spec in specs.items() if spec.zero == -1} == {'wall', 'order', 'neighbor'}
    assert all(spec.tile == 'env' and spec.stage == 'sph' for spec in specs.values())


def test_neighbor_width_covers_a_lattice():
    assert static.neighbor_width(2.0) == 56
    assert static.neighbor_width(0.1) == 8
    for ratio in (1.5, 2.0, 2.5, 3.0):
        side = np.arange(-4, 5)
        offsets = np.stack(np.meshgrid(side, side, side), axis=-1).reshape(-1, 3)
        lattice = int(np.count_nonzero(np.sum(offsets ** 2, axis=1) < ratio ** 2)) - 1
        width = static.neighbor_width(ratio)
        assert lattice <= width and width % 8 == 0
    for bad in (0, -1, np.inf):
        with pytest.raises(ValueError):
            static.neighbor_width(bad)


def test_plan_covers_the_box_with_cells_as_wide_as_the_list_radius():
    dims = static.plan(100, 20, 1, LOWER, UPPER, SUPPORT, 0.25 * SPACING, SPACING, pair_outputs=True)
    radius = SUPPORT + 0.25 * SPACING
    assert dims.cell_size == pytest.approx(radius * (1 + static.CELL_MARGIN), rel=1e-15)
    extent = np.subtract(UPPER, LOWER)
    assert (np.asarray(dims.grid_shape) * dims.cell_size >= extent).all()
    assert ((np.asarray(dims.grid_shape) - 1) * dims.cell_size < extent).all()
    assert dims.neighbors == static.neighbor_width(radius / SPACING)
    assert (dims.nslot, dims.origin, dims.pair_outputs) == (120, LOWER, True)
    with pytest.raises(ValueError, match='box'):
        static.plan(1, 0, 0, UPPER, LOWER, SUPPORT, 0, SPACING)


def test_merge_puts_the_samples_after_the_particles():
    merged = static.merge(np.zeros((1, 2, 3)), np.ones((1, 2, 3)), np.ones((1, 2)), np.array([[True, False]]),
                          np.full((1, 3, 3), 2.0), np.full((1, 3), 0.5), np.array([[True, False, True]]),
                          np.array([[0, 1, 1]]))
    assert_array_equal(merged['boundary'], [[False, False, True, True, True]])
    assert_array_equal(merged['wall'], [[-1, -1, 0, -1, 1]])
    assert merged['wall'].dtype == np.int32
    assert_array_equal(merged['valid'], [[True, False, True, False, True]])
    assert_array_equal(merged['mass'], [[1, 1, 0.5, 0.5, 0.5]])
    assert_array_equal(merged['pos'][0, 2:], 2.0)
    assert not merged['vel'][0, 2:].any() and (merged['vel'][0, :2] == 1).all()
    alone = static.merge(np.zeros((2, 4, 3)), np.zeros((2, 4, 3)), np.ones((2, 4)), np.ones((2, 4), bool))
    assert alone['pos'].shape == (2, 4, 3) and not alone['boundary'].any()


def test_keys_sort_and_cell_starts():
    dims = static.SortedDimensions(5, 1, 1, 8, (2, 3, 4), (0, 0, 0), 1.0)
    pos = np.array([[[1.5, 0.5, 3.5], [0.5, 2.5, 0.5], [0.5, 0.5, 0.5], [9, 9, 9], [0.5, 0.5, 0.5],
                     [-3, 1.5, 2.5]]])
    active = np.array([[True, True, True, False, True, True]])
    assert_array_equal(static.cells(pos, dims)[0], [[1, 0, 3], [0, 2, 0], [0, 0, 0], [1, 2, 3], [0, 0, 0], [0, 1, 2]])
    key = static.keys(pos, active, dims)
    assert_array_equal(key, [[15, 8, 0, 24, 0, 6]])
    order, sorted_key = static.sort(key)
    assert order.dtype == np.int32
    assert_array_equal(order, [[2, 4, 5, 1, 0, 3]])
    assert_array_equal(sorted_key, [[0, 0, 6, 8, 15, 24]])
    start = static.starts(sorted_key, dims)
    expected = [0] + [2] * 6 + [3] * 2 + [4] * 7 + [5] * 9
    assert start.dtype == np.int32
    assert_array_equal(start, [expected])


def test_ranges_visit_the_stencil_in_ascending_sorted_position():
    rng = np.random.default_rng(3)
    dims = static.SortedDimensions(300, 0, 0, 8, (5, 4, 6), (0, 0, 0), 1.0)
    pos = rng.uniform(-0.5, [5.5, 4.5, 6.5], (2, 300, 3))
    active = rng.random((2, 300)) < 0.9
    order, key = static.sort(static.keys(pos, active, dims))
    start = static.starts(key, dims)
    cell = static.cells(np.take_along_axis(pos, order[..., None].astype(np.int64), axis=1), dims)
    runs = static.ranges(cell, start, dims)
    assert runs.shape == (2, 300, 9, 2)
    for env, index in product(range(2), range(300)):
        visited = np.concatenate([np.arange(first, end) for first, end in runs[env, index]])
        assert (np.diff(visited) > 0).all()
        near = (np.abs(cell[env] - cell[env, index]).max(axis=-1) <= 1) & (key[env] < dims.ncell)
        assert_array_equal(visited, np.flatnonzero(near))


def test_lists_hold_every_neighbour_in_ascending_sorted_position():
    skin = 0.5 * SPACING
    scene, dims = _scene(np.float32, skin=skin)
    slots = static.merge(scene.pos, scene.vel, scene.mass, scene.valid, scene.boundary_pos, scene.boundary_mass,
                         scene.boundary_valid, scene.wall_id)
    cache = model.build(slots, model.active(slots), SUPPORT, skin, dims)
    radius = np.float32(SUPPORT) + np.float32(skin)
    boundary = cache.order >= dims.nparticle
    with np.errstate(invalid='ignore'):
        for env, index in product(range(2), range(dims.nslot)):
            near = []
            if cache.active[env, index] and not boundary[env, index]:
                delta = cache.pos[env, index] - cache.pos[env]
                inside = cache.active[env] & (np.sum(delta * delta, axis=-1) < radius * radius)
                near = np.flatnonzero(inside & (np.arange(dims.nslot) != index))
            assert cache.count[env, index] == len(near)
            assert_array_equal(cache.neighbor[env, index, :len(near)], near[:dims.neighbors])
            assert (cache.neighbor[env, index, len(near):] == static.NONE).all()
    data = SimpleNamespace(nenv=2, dtype=np.float32, order=cache.order, key=cache.key, start=cache.start,
                           neighbor=cache.neighbor, count=cache.count,
                           **{name: np.take_along_axis(slots[name], cache.order.astype(np.int64), axis=1)
                              for name in ('valid', 'boundary', 'wall')})
    specs = [spec for spec in static.sorted_fields(dims) if hasattr(data, spec.name)]
    static.check_sorted_layout(dims, specs, data)
    row = int(np.flatnonzero(cache.count[0] >= 2)[0])
    swapped = cache.neighbor.copy()
    swapped[0, row, :2] = swapped[0, row, 1::-1]
    with pytest.raises(ValueError, match='ascending'):
        static.check_sorted_layout(dims, specs, SimpleNamespace(**{**vars(data), 'neighbor': swapped}))
    counted, listing = cache.count.copy(), cache.neighbor.copy()
    sample = int(np.flatnonzero(boundary[0])[0])
    counted[0, sample], listing[0, sample, 0] = 1, 0 if sample else 1
    with pytest.raises(ValueError, match='boundary'):
        static.check_sorted_layout(dims, specs,
                                   SimpleNamespace(**{**vars(data), 'count': counted, 'neighbor': listing}))
    with pytest.raises(ValueError, match='count'):
        static.check_sorted_layout(dims, specs, SimpleNamespace(**{**vars(data), 'count': counted}))


def _straddling_pairs(dims, radius, steps=64):
    """Float32 x positions next to every inner cell boundary of a 1-D grid along x (the boundary and ``steps``
    consecutive float32 values on each side), and for each sign the farthest float32 partner closer than ``radius``
    on that side (squared distance below ``radius**2`` in float32, as ``reference.build`` tests it)."""
    boundary = np.float32(dims.origin[0] + np.arange(1, dims.grid_shape[0]) * dims.cell_size)
    around, up, down = [boundary], boundary, boundary
    for _ in range(steps):
        up, down = np.nextafter(up, np.float32(np.inf)), np.nextafter(down, np.float32(-np.inf))
        around += [up, down]
    first = np.stack(around)                                            # (2 steps + 1, boundaries)
    limit = radius * radius
    partners = []
    for sign in (1, -1):
        other = np.float32(first.astype(np.float64) + sign * float(radius))
        for _ in range(1000):
            outside = ~((other - first) * (other - first) < limit)
            if not outside.any():
                break
            other = np.where(outside, np.nextafter(other, first), other)
        assert not outside.any()
        partners.append(other)
    return first, partners


def _line(x, dims):
    """``(n, 3)`` float32 positions at ``x`` along the middle of the grid's y and z extent."""
    middle = [dims.origin[axis] + 0.5 * dims.grid_shape[axis] * dims.cell_size for axis in (1, 2)]
    return np.stack([x, np.full_like(x, middle[0]), np.full_like(x, middle[1])], axis=-1).astype(np.float32)


def test_cells_keep_close_pairs_adjacent_on_a_large_float32_grid():
    """On a grid of 300 cells along x from an origin at -7.7 m, float32 rounding of ``cells`` moves a coordinate by
    up to about 3e-5 cells near the far end. Every pair closer than the list radius, placed across each cell
    boundary, must still land at most one cell apart, or ``build`` drops it without setting ``overflow``. (With the
    cell only 1e-5 wider than the radius this grid put 16 of these pairs two cells apart.)"""
    support = 0.0375
    origin = -7.7
    dims = static.plan(1, 0, 0, (origin, 0.0, 0.0), (origin + 300 * support, 0.1, 0.1), support, 0.0, support / 2)
    assert dims.grid_shape[0] == 300
    radius = np.float32(support)
    assert radius <= static.list_radius_limit(dims)
    assert dims.cell_size >= support * (1 + 2 * static.cell_rounding(dims.grid_shape))
    first, partners = _straddling_pairs(dims, radius)
    first_cell = static.cells(_line(first.ravel(), dims), dims)
    for other in partners:
        other_cell = static.cells(_line(other.ravel(), dims), dims)
        assert (np.abs(other_cell - first_cell).max(axis=-1) <= 1).all()


def test_build_finds_pairs_across_cell_boundaries_of_a_large_float32_grid():
    """The same grid: one pair per third cell boundary (the farthest partner closer than the radius), far enough
    from the other pairs that each particle's list is exactly its partner."""
    support = 0.0375
    origin = -7.7
    planned = static.plan(1, 0, 0, (origin, 0.0, 0.0), (origin + 300 * support, 0.1, 0.1), support, 0.0, support / 2)
    radius = np.float32(support)
    first, partners = _straddling_pairs(planned, radius)
    picked = np.arange(0, first.shape[1], 3)
    lead = np.argmax(partners[0] - first, axis=0)[picked]               # the farthest partner per boundary
    x = np.stack([first[lead, picked], partners[0][lead, picked]], axis=-1).ravel()   # pair i: slots 2i, 2i + 1
    count = len(x)
    dims = replace(planned, nparticle=count)
    pos = _line(x, dims)[None]
    slots = static.merge(pos, np.zeros_like(pos), np.ones((1, count), np.float32), np.ones((1, count), bool))
    cache = model.build(slots, model.active(slots), radius, np.float32(0), dims)
    assert_array_equal(cache.count, 1)
    lists = static.slot_lists(cache.neighbor, cache.order)
    assert_array_equal(lists[0, :, 0], np.arange(count) ^ 1)
    assert (lists[0, :, 1:] == static.NONE).all()


def test_plan_widens_the_cell_on_a_very_long_grid():
    """Above about 1,000 cells on an axis, ``CELL_MARGIN`` is less than the float32 rounding of ``cells``; ``plan``
    widens the cell to twice ``cell_rounding`` and ``build`` refuses a radius the cells cannot hold."""
    short = static.plan(1, 0, 0, (0, 0, 0), (100.0, 1.0, 1.0), 1.0, 0.0, 0.5)
    assert short.cell_size == pytest.approx(1 + static.CELL_MARGIN, rel=1e-15)
    long = static.plan(1, 0, 0, (0, 0, 0), (3000.0, 1.0, 1.0), 1.0, 0.0, 0.5)
    margin = 2 * static.cell_rounding(long.grid_shape)
    assert margin > static.CELL_MARGIN
    assert long.cell_size >= 1 + margin and long.grid_shape[0] * long.cell_size >= 3000
    assert static.list_radius_limit(long) >= 1.0
    slots = static.merge(np.zeros((1, 1, 3)), np.zeros((1, 1, 3)), np.ones((1, 1)), np.ones((1, 1), bool))
    narrow = replace(long, cell_size=1 + static.CELL_MARGIN)
    assert static.list_radius_limit(narrow) < 1.0
    with pytest.raises(ValueError, match='fit the cell'):
        model.build(slots, model.active(slots), 1.0, 0.0, narrow)
    model.build(slots, model.active(slots), 1.0, 0.0, long)


# ------------------------------------------------------------------------------------------ against today's step

@pytest.mark.parametrize('walls', [False, True])
@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_step_matches_todays_reference(dtype, walls):
    scene, dims = _scene(dtype, walls=walls)
    out, expected = _sorted(scene, dims), _today(scene, dtype)
    assert out['rebuild'].all() and not out['overflow'].any()
    for name in COMPARED + (WALL_COMPARED if walls else ()):
        _close(out[name], expected[name], dtype, name)
    for name in ('degree', 'bad_mass'):
        assert_array_equal(out[name], expected[name], err_msg=name)
    assert out['bad_mass'][-1, 5] and not out['bad_mass'][0, 3]
    if not walls:
        assert not any(out[name].any() for name in WALL_COMPARED[:5])
        assert out['reaction'].shape == (2, 0, 3)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_density_terms_in_todays_order_give_todays_density_bit_for_bit(dtype):
    """Today adds a particle's density terms in ascending order of value, its boundary increments in ascending
    sample index; every term is the same bits here, so only the order of the sums differs."""
    scene, dims = _scene(dtype)
    out, expected = _sorted(scene, dims), _today(scene, dtype)
    cache, count = out['cache'], dims.nparticle
    fluid, boundary = model.density_terms(out['state'], cache.neighbor, SUPPORT)
    assert fluid.shape == (2, dims.nslot, dims.neighbors + 1) and boundary.shape == (2, dims.nslot, dims.neighbors)
    assert_array_equal(_to_slots(model.fold(np.sort(fluid, axis=-1)), cache.order)[:, :count], expected['density'])
    increment = _fold_by_slot(boundary, cache, count, 'boundary')[:, :count]
    assert_array_equal(increment, expected['density_increment'])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_pair_terms_in_todays_order_give_todays_forces_bit_for_bit(dtype):
    """From today's densities, each pair term is the same bits; folded in ascending slot of the other end (today's
    pair-list order) they give today's forces exactly."""
    scene, dims = _scene(dtype)
    out, expected = _sorted(scene, dims), _today(scene, dtype)
    cache, count = out['cache'], dims.nparticle
    given = [_to_cells(expected[name], cache.order, dims.nslot)
             for name in ('density', 'pressure', 'boundary_density', 'boundary_pressure')]
    pairs = model.forces(out['state'], cache.neighbor, SUPPORT, VISCOSITY, *given)
    for pair, name, kind in (('pressure_pair', 'pressure_force', 'fluid'), ('viscous_pair', 'viscous_force', 'fluid'),
                             ('pressure_pair', 'boundary_pressure_force', 'boundary'),
                             ('viscous_pair', 'boundary_viscous_force', 'boundary')):
        assert_array_equal(_fold_by_slot(pairs[pair], cache, count, kind)[:, :count], expected[name], err_msg=name)
    assert_array_equal(_to_slots(pairs['degree'], cache.order)[:, :count], expected['degree'])


# --------------------------------------------------------------------------------- padding, overflow and the cache

def test_padding_slots_change_no_bit():
    scene, dims = _scene(np.float32)
    padded, padded_dims = _scene(np.float32, pad=7)
    out, wide = _sorted(scene, dims), _sorted(padded, padded_dims)
    count = dims.nparticle
    for name in SLOT_OUTPUTS:
        assert_array_equal(wide[name][:, :count], out[name], err_msg=name)
    for name in ('reaction', 'torque', 'overflow'):
        assert_array_equal(wide[name], out[name], err_msg=name)
    cache = wide['cache']
    pads = (cache.order >= count) & (cache.order < count + 7)
    assert (cache.key[pads] == padded_dims.ncell).all() and not cache.count[pads].any()
    for env in range(2):
        assert not np.isin(np.flatnonzero(pads[env]), cache.neighbor[env]).any()
    rows = static.pad(np.ones((2, dims.nslot), np.float32), dims, fill=-1)
    assert rows.shape == (2, dims.rows * static.BLOCK) and (rows[:, dims.nslot:] == -1).all()
    with pytest.raises(ValueError):
        static.pad(np.ones((2, dims.rows * static.BLOCK + 1)), dims)


def test_overflow_keeps_the_first_neighbours_of_each_list():
    scene, dims = _scene(np.float64)
    narrow = replace(dims, neighbors=8)
    full, cut = _sorted(scene, dims), _sorted(scene, narrow)
    assert not full['overflow'].any() and cut['overflow'].all()
    assert_array_equal(cut['cache'].order, full['cache'].order)
    assert_array_equal(cut['cache'].count, full['cache'].count)
    assert_array_equal(cut['cache'].neighbor, full['cache'].neighbor[..., :8])
    fluid, _ = model.density_terms(full['state'], full['cache'].neighbor, SUPPORT)
    density = _to_slots(model.fold(fluid[..., :9]), full['cache'].order)[:, :dims.nparticle]
    assert_array_equal(cut['density'], density)
    assert (cut['degree'] <= 8).all() and (full['degree'] > 8).any()


def test_lists_are_kept_within_half_the_skin_and_lose_no_pair():
    skin = 0.5 * SPACING
    scene, dims = _scene(np.float64, skin=skin)
    first = _sorted(scene, dims, skin)
    rng = np.random.default_rng(11)
    step_size = 0.24 * skin / np.sqrt(3)
    moved = SimpleNamespace(**{**vars(scene), 'pos': scene.pos + rng.uniform(-step_size, step_size, scene.pos.shape)})
    again = _sorted(moved, dims, skin, first['cache'])
    assert not again['rebuild'].any() and again['cache'] is first['cache']
    expected = _today(moved, np.float64)
    for name in COMPARED + WALL_COMPARED:
        _close(again[name], expected[name], np.float64, name)
    assert_array_equal(again['degree'], expected['degree'])
    far = moved.pos.copy()
    far[1, 10, 0] += skin
    jumped = _sorted(SimpleNamespace(**{**vars(moved), 'pos': far}), dims, skin, first['cache'])
    assert_array_equal(jumped['rebuild'], [False, True])
    assert_array_equal(jumped['cache'].order[0], first['cache'].order[0])
    assert_array_equal(_sorted(moved, dims, 0.4 * SPACING, first['cache'])['rebuild'], [True, True])
    _close(jumped['density'], _today(SimpleNamespace(**{**vars(moved), 'pos': far}), np.float64)['density'],
           np.float64, 'density')


def test_a_particle_with_a_non_finite_position_keeps_its_state():
    scene, dims = _scene(np.float32)
    scene.pos[0, 7] = np.nan
    out = _sorted(scene, dims)
    assert np.isnan(out['pos'][0, 7]).all()
    assert_array_equal(out['vel'][0, 7], scene.vel[0, 7])
    assert out['density'][0, 7] == 0 and out['degree'][0, 7] == 0 and not out['bad_mass'][0, 7]
    cache = out['cache']
    position = int(np.flatnonzero(cache.order[0] == 7)[0])
    assert cache.key[0, position] == dims.ncell and position not in cache.neighbor[0]
    others = np.arange(dims.nparticle) != 7
    assert np.isfinite(out['pos'][0, others]).all() and np.isfinite(out['force'][0, others]).all()


def test_pair_outputs_are_optional_and_fold_to_the_forces():
    scene, dims = _scene(np.float64)
    plain = _sorted(scene, dims)
    assert not set(PAIRS) & set(plain)
    out = _sorted(scene, replace(dims, pair_outputs=True))
    for name in PAIRS:
        assert out[name].shape[:3] == (2, dims.nslot, dims.neighbors)
    for name in SLOT_OUTPUTS:
        assert_array_equal(out[name], plain[name], err_msg=name)
    cache = out['cache']
    present = cache.neighbor >= 0
    other = np.take_along_axis(cache.order, np.where(present, cache.neighbor, 0).reshape(2, -1).astype(np.int64),
                               axis=1).reshape(cache.neighbor.shape)
    for kind, mask in (('fluid', present & (other < dims.nparticle)),
                       ('boundary', present & (other >= dims.nparticle))):
        for pair, name in (('pressure_pair', 'pressure_force'), ('viscous_pair', 'viscous_force')):
            name = name if kind == 'fluid' else 'boundary_' + name
            folded = model.fold(np.where(mask[..., None], out[pair], 0), axis=2)
            assert_array_equal(_to_slots(folded, cache.order)[:, :dims.nparticle], out[name], err_msg=name)
