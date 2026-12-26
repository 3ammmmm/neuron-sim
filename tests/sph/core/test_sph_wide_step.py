"""The wide SPH kernels (``sph_wide_step``): the host layout and block lists, then each kernel on the simulator
against the reference model of the cell-sorted step (``sph_sorted_step.reference``).

The layout tests are NumPy only. The kernel tests run one stage at a time from the reference model's own inputs
and compare with its outputs: the sort, cell starts, block lists and neighbour lists exactly; the densities,
pressures and forces to a float32 tolerance (the GpSimd square root and the order of the reaction sum
differ from NumPy). The last test chains the five kernels for two steps and compares with ``reference.run``.
"""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from neuron_sim.sph.core.sph_sorted_step import reference as model
from neuron_sim.sph.core.sph_sorted_step import static as sorted_static
from neuron_sim.sph.core.sph_sorted_step.static import SortedDimensions
from neuron_sim.sph.core.sph_wide_step import static

SPACING = 0.05
SUPPORT = 2 * SPACING
SKIN = 0.2 * SPACING
VISCOSITY = 0.05
LOWER, UPPER = (-0.1, -0.1, -0.05), (0.45, 0.45, 0.45)
FLUID_SIDE = (6, 6, 5)
TOLERANCE = 2e-4
FLOAT_OUTPUTS = ('density', 'pressure', 'density_increment', 'boundary_density', 'boundary_pressure')
FORCE_OUTPUTS = ('pos', 'vel', 'pressure_force', 'viscous_force', 'force', 'total_force', 'boundary_pressure_force',
                 'boundary_viscous_force')


# Scenes


def _scene(nenv=2, walls=True, seed=3):
    """A jittered 6 x 6 x 5 block of liquid in shuffled slots, one invalid and one massless particle; with
    ``walls`` a floor (wall 0) and a moving, spinning side wall (wall 1). Over 128 slots, so several target blocks.
    Returns today's float32 state and the sorted dimensions."""
    rng = np.random.default_rng(seed)
    lattice = np.indices(FLUID_SIDE).reshape(3, -1).T
    count = len(lattice)
    pos = 0.02 + SPACING * (lattice[rng.permutation(count)] + rng.uniform(-0.1, 0.1, (nenv, count, 3)))
    mass = 1000 * SPACING ** 3 * rng.uniform(0.9, 1.1, (nenv, count))
    params = np.stack([1000 * rng.uniform(0.95, 1.05, (nenv, count)), 50 * rng.uniform(0.8, 1.2, (nenv, count))],
                      axis=-1)
    valid = np.ones((nenv, count), bool)
    valid[0, 3] = False
    mass[-1, 5] = 0
    f32 = np.float32
    scene = SimpleNamespace(pos=pos.astype(f32), vel=rng.normal(0, 0.1, (nenv, count, 3)).astype(f32),
                            mass=mass.astype(f32), valid=valid, material_params=params.astype(f32),
                            external_force=(mass[..., None] * np.array([0, 0, -9.81])).astype(f32),
                            dt=np.linspace(1e-3, 2e-3, nenv).astype(f32), nboundary=0)
    nwall = 0
    if walls:
        grid = np.arange(-0.05, 0.4 + 1e-9, SPACING)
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
        scene.__dict__.update(
            nboundary=nboundary, boundary_pos=np.broadcast_to(points, (nenv, nboundary, 3)).astype(f32),
            boundary_mass=np.full((nenv, nboundary), 1000 * SPACING ** 3, f32), boundary_valid=boundary_valid,
            wall_id=np.broadcast_to(np.repeat([0, 1], [len(floor), len(side)]), (nenv, nboundary)).copy(),
            wall_center=np.broadcast_to([[0.0, 0.0, 0.0], [-0.04, 0.2, 0.15]], (nenv, nwall, 3)).astype(f32),
            wall_vel=wall_vel.astype(f32), wall_omega=wall_omega.astype(f32))
    dims = sorted_static.plan(count, scene.nboundary, nwall, LOWER, UPPER, SUPPORT, SKIN, SPACING)
    return scene, dims


def _slots(scene, dims):
    """The merged slots in slot order and the material parameters with zeros for the boundary particles."""
    samples = (() if not dims.nboundary else
               (scene.boundary_pos, scene.boundary_mass, scene.boundary_valid, scene.wall_id))
    slots = sorted_static.merge(scene.pos, scene.vel, scene.mass, scene.valid, *samples)
    nenv = len(scene.pos)
    params = np.concatenate([scene.material_params, np.zeros((nenv, dims.nboundary, dims.nparam), np.float32)],
                            axis=1)
    return slots, params


def _take(values, order):
    return np.take_along_axis(np.asarray(values), np.asarray(order, np.int64).reshape(
        *np.shape(order), *(1,) * (np.ndim(values) - 2)), axis=1)


def _cell_state(result):
    """The reference's entry state in cell order (``run``'s ``state``) as the sort writes it."""
    state = result['state']
    return dict(pos=state['pos'], vel=state['vel'], mass=state['mass'], active=state['active'],
                boundary=state['boundary'], wall=state['wall'], valid=state['valid'], rest=state['rest'],
                stiffness=state['stiffness'])


def _per_env(function, lay, *arrays):
    return np.stack([function(lay, *(array[env] for array in arrays)) for env in range(len(arrays[0]))])


# Host layout (NumPy)


@pytest.mark.parametrize('grid', [(1, 1, 1), (3, 4, 5), (7, 2, 9)])
def test_offsets_cover_the_neighbour_columns(grid):
    """The nine column offsets are the keys of the (dx, dy, 0) neighbour columns, in ascending order."""
    _, ny, nz = grid
    offsets = static.offsets(grid)
    assert offsets == tuple(sorted(offsets)) and len(offsets) == 9
    centre = (1 * ny + 1) * nz + 1
    expected = sorted(((1 + dx) * ny + (1 + dy)) * nz + 1 - centre for dx in (-1, 0, 1) for dy in (-1, 0, 1))
    assert list(offsets) == expected


def test_passes():
    assert static.passes(0) == 1 and static.passes(127) == 1 and static.passes(128) == 2
    assert static.passes(2 ** 14 - 1) == 2 and static.passes(2 ** 14) == 3


def _keys(dims, nenv=1, seed=0, inactive=0.1):
    """Random sorted keys of one environment in the contract's form: active keys ascending, then ``ncell``."""
    rng = np.random.default_rng(seed)
    key = rng.integers(0, dims.ncell, dims.nslot)
    key[rng.random(dims.nslot) < inactive] = dims.ncell
    return np.sort(key)


def _dims(nslot, grid, neighbors=8):
    return SortedDimensions(nslot, 0, 0, neighbors, grid, (0.0, 0.0, 0.0), 1.0)


@pytest.mark.parametrize('nslot, grid', [(300, (4, 5, 6)), (1000, (10, 10, 10)), (129, (2, 3, 2)), (128, (1, 1, 1))])
def test_block_lists_hold_every_neighbour_block(nslot, grid):
    """Every block holding a slot of a neighbour cell of a slot of the target block is listed, once, ascending."""
    dims = _dims(nslot, grid)
    lay = static.layout(dims, sources=dims.rows)
    key = _keys(dims)
    blocks, count, overflow = static.block_lists(lay, key)
    assert blocks.shape == (static.BLOCK * lay.block_rows, lay.sources)
    assert not overflow
    padded = static.physical_keys(lay, key)
    nx, ny, nz = grid
    cell = np.stack(np.unravel_index(np.minimum(padded, dims.ncell - 1), grid), axis=-1)
    for target in range(lay.rows):
        listed = blocks[target, :count[target]].astype(int)
        assert_array_equal(listed, np.unique(listed))
        assert (blocks[target, count[target]:] == lay.rows).all()
        needed = set()
        for slot in range(static.BLOCK * target, static.BLOCK * (target + 1)):
            if padded[slot] >= dims.ncell:
                continue
            near = np.abs(cell - cell[slot]).max(axis=1) <= 1
            near &= padded < dims.ncell
            needed |= set((np.flatnonzero(near) // static.BLOCK).tolist())
        assert needed <= set(listed.tolist()), target
    assert (blocks[lay.rows:] == lay.rows).all() and (count[lay.rows:] == 0).all()


def test_block_lists_overflow():
    dims = _dims(2000, (3, 3, 3))
    lay = static.layout(dims, sources=2)
    blocks, count, overflow = static.block_lists(lay, _keys(dims, inactive=0))
    assert overflow and count.max() > 2
    assert static.sources_needed(static.layout(dims, sources=1), _keys(dims, inactive=0)) == count.max()


def test_layout_refusals():
    dims = _dims(300, (4, 5, 6))
    for sources in (0, -1, 2.5, True):
        with pytest.raises(ValueError):
            static.layout(dims, sources=sources)
    with pytest.raises(ValueError):
        static.layout(_dims(300, (4, 5, 6), neighbors=0))
    assert static.layout(dims).sources == min(static.DEFAULT_SOURCES, dims.rows)
    assert static.layout(dims, sources=static.MAX_SOURCES).sources == static.MAX_SOURCES
    with pytest.raises(ValueError, match='at most'):
        static.layout(dims, sources=static.MAX_SOURCES + 1)


def test_tables():
    """The scratch tables of one environment: the row layout of the docstring, zeros past the slots."""
    scene, dims = _scene(nenv=1)
    result = model.run(dims, scene, SUPPORT, SKIN, VISCOSITY)
    lay = static.layout(dims)
    state = {name: value[0] for name, value in _cell_state(result).items()}
    table = static.slot_table(lay, state)
    assert table.shape == static.scratch_shapes(lay)['slot_table'][0]
    assert_array_equal(table[:dims.nslot, 0:3], state['pos'])
    assert_array_equal(table[:dims.nslot, static.column('active')], state['active'])
    assert not table[dims.nslot:].any()
    cache = result['cache']
    keys = static.key_blocks(lay, cache.key[0])
    assert keys.shape == (lay.rows + 1, static.BLOCK) and (keys[-1] == dims.ncell + 1).all()
    assert_array_equal(keys.reshape(-1)[:dims.nslot], cache.key[0])
    blocks = static.cache_blocks(lay, cache.pos[0], cache.active[0])
    assert blocks.shape == (lay.rows + 1, len(static.CACHE), static.BLOCK)
    flat = blocks.swapaxes(1, 2).reshape(-1, len(static.CACHE))
    assert_array_equal(flat[:dims.nslot, 0:3], cache.pos[0])
    assert not flat[dims.nslot:].any()


# Kernels (simulator)


def _host_shapes(lay):
    """Per field, ``(tail, dtype)`` of one environment as the kernels' Data carries it."""
    dims = lay.dims
    n, walls = dims.nslot, (dims.nwall if dims.nboundary else 0)
    f32, i32 = np.float32, np.int32
    shapes = dict(pos=((n, 3), f32), vel=((n, 3), f32), mass=((n,), f32), material_params=((n, dims.nparam), f32),
                  valid=((n,), i32), boundary=((n,), i32), wall=((n,), i32), order=((n,), i32), key=((n,), i32),
                  cache_pos=((n, 3), f32), cache_active=((n,), i32), support=((), f32), skin=((), f32),
                  cache_support=((), f32), cache_skin=((), f32), rebuild=((), i32), start=((dims.nstart,), i32),
                  neighbor=((n, dims.neighbors), i32), count=((n,), i32), overflow=((), i32),
                  block_overflow=((), i32), degree=((n,), i32), bad_mass=((n,), i32), external_force=((n, 3), f32),
                  dt=((), f32))
    shapes.update({name: ((n,), f32) for name in FLOAT_OUTPUTS})
    shapes.update({name: ((n, 3), f32) for name in FORCE_OUTPUTS[2:]})
    shapes.update({name: ((walls, 3), f32) for name in ('wall_center', 'wall_vel', 'wall_omega', 'reaction',
                                                         'torque')})
    shapes.update({name: value for name, value in static.scratch_shapes(lay).items() if name != 'block_overflow'})
    return shapes


def _launch(kernel, lay, inputs):
    """Run ``kernel`` on the simulator over the environments of ``inputs`` (name -> ``(E, ...)``): the outputs."""
    from neuron_sim.types import make_data_class
    from tests.support.kernel_contract_checks import simulator_only

    shapes = _host_shapes(lay)
    nenv = len(next(iter(inputs.values())))
    names = tuple(dict.fromkeys(kernel.reads + kernel.writes))
    fields = {}
    for name in names:
        tail, dtype = shapes[name]
        value = inputs.get(name)
        fields[name] = (np.zeros((nenv, *tail), dtype) if value is None else
                        np.ascontiguousarray(np.broadcast_to(np.asarray(value, dtype), (nenv, *tail))))
    data = make_data_class(names)(nenv=nenv, dtype=np.float32, **fields)
    with simulator_only():
        result = kernel.simulate(data)
    return {name: getattr(result, name) for name in kernel.writes}


def _build(dims, stage, sources=None):
    from neuron_sim.sph.core.sph_wide_step import kernel

    return kernel.build(dims, stage, VISCOSITY, sources)


def _close(actual, expected, name):
    expected = np.asarray(expected, np.float32)
    scale = max(float(np.abs(expected).max(initial=0)), 1e-30)
    assert_allclose(actual, expected, rtol=TOLERANCE, atol=TOLERANCE * scale, err_msg=name)


def _fresh(scene, dims):
    """The sort kernel's inputs for a scene that has no build yet: slot order, no cache."""
    slots, params = _slots(scene, dims)
    nenv, nslot = slots['pos'].shape[:2]
    return dict(pos=slots['pos'], vel=slots['vel'], mass=slots['mass'], material_params=params,
                valid=slots['valid'], boundary=slots['boundary'], wall=slots['wall'],
                order=np.broadcast_to(np.arange(nslot), (nenv, nslot)), key=np.full((nenv, nslot), dims.ncell),
                cache_pos=np.full((nenv, nslot, 3), np.nan), cache_active=np.zeros((nenv, nslot)),
                support=np.full(nenv, SUPPORT), skin=np.full(nenv, SKIN), cache_support=np.full(nenv, np.nan),
                cache_skin=np.full(nenv, np.nan))


@pytest.mark.simulator
def test_kernel_ports():
    """Five stages, 128 partitions per environment, the validity and index ports padded as the contract stores
    them, the scratch tables compact, and the per-list-slot outputs refused."""
    from neuron_sim.sph.core.sph_wide_step import kernel

    _, dims = _scene(nenv=1)
    for stage, segment in zip(kernel.STAGES, kernel.SEGMENTS, strict=True):
        built = _build(dims, stage)
        assert built.segment == segment and built.partitions == static.PARTITIONS and built.G == 1
        assert built.batch_envs == 1
        assert built.live_peak and built.sbuf_estimate >= built.live_peak
        for name in built.reads + built.writes:
            assert built.port_tiles[name] in ('wide', 'replicated', 'compact')
        for name, fill in built.port_fills.items():
            assert fill == {'valid': 0., 'boundary': 0., 'cache_active': 0., 'wall': -1., 'order': -1.,
                            'neighbor': float(static.NONE)}[name]
        for name in static.SCRATCH[:-1]:
            if name in built.reads + built.writes:
                assert built.port_tiles[name] == 'compact'
    with pytest.raises(ValueError, match='pair_outputs'):
        kernel.build(replace(dims, pair_outputs=True), 'sort')
    with pytest.raises(ValueError, match='unknown'):
        kernel.build(dims, 'integrate')
    with pytest.raises(ValueError):
        kernel.build(dims, 'forces', viscosity=-1.)


@pytest.mark.simulator
def test_forces_reaction_sum_per_psum_bank():
    """The reaction and torque sum over the partitions takes one matmul per PSUM bank (512 columns, 6 per wall):
    85 walls fit one, 90 need two. The force stage has no other matmul."""
    for walls, matmuls in ((85, 1), (90, 2)):
        dims = SortedDimensions(200, 100, walls, 8, (4, 4, 4), (0.0, 0.0, 0.0), 1.0)
        built = _build(dims, 'forces')
        assert built.instructions['Tensor'] == matmuls, walls
        assert {'reaction', 'torque'} <= set(built.writes)


@pytest.mark.simulator
def test_sort_builds_as_the_reference():
    """No build yet: the sort rebuilds, orders the slots by (cell, slot) and writes the cache and the tables."""
    scene, dims = _scene()
    lay = static.layout(dims)
    result = model.run(dims, scene, SUPPORT, SKIN, VISCOSITY)
    cache = result['cache']
    slots, params = _slots(scene, dims)
    out = _launch(_build(dims, 'sort'), lay, _fresh(scene, dims))
    assert_array_equal(out['rebuild'], 1)
    assert_array_equal(out['order'], cache.order)
    assert_array_equal(out['key'], cache.key)
    for name in ('pos', 'vel', 'mass', 'valid', 'boundary', 'wall'):
        assert_array_equal(out[name], _take(slots[name], cache.order).astype(out[name].dtype), err_msg=name)
    assert_array_equal(out['material_params'], _take(params, cache.order))
    assert_array_equal(out['cache_pos'], cache.pos)
    assert_array_equal(out['cache_active'], cache.active)
    assert_array_equal(out['cache_support'], np.float32(SUPPORT))
    assert_array_equal(out['cache_skin'], np.float32(SKIN))
    state = _cell_state(result)
    assert_array_equal(out['slot_table'], np.stack([static.slot_table(lay, {name: value[env] for name, value in
                                                                              state.items()})
                                                     for env in range(len(scene.pos))]))
    assert_array_equal(out['key_blocks'], _per_env(static.key_blocks, lay, cache.key))
    assert_array_equal(out['cache_blocks'], _per_env(static.cache_blocks, lay, cache.pos, cache.active))


@pytest.mark.simulator
def test_sort_follows_the_skin_rule():
    """With a build, the sort keeps the order while no active slot moved half the skin, and sorts again (by cell,
    then original slot) once one did; ``rebuild`` per environment as ``reference.rebuild_mask``."""
    scene, dims = _scene()
    lay = static.layout(dims)
    sort = _build(dims, 'sort')
    first = _launch(sort, lay, _fresh(scene, dims))
    cache = model.run(dims, scene, SUPPORT, SKIN, VISCOSITY)['cache']
    moved = dict(first)
    pos = first['pos'].copy()
    pos[..., 0] += np.float32(0.2 * SKIN)
    far = int(np.flatnonzero((first['cache_active'][1] == 1) & (first['boundary'][1] == 0))[0])
    pos[1, far] += np.float32(SPACING)
    moved['pos'] = pos
    inputs = {name: moved[name] for name in sort.reads if name in moved}
    inputs.update(support=np.full(2, SUPPORT), skin=np.full(2, SKIN))
    out = _launch(sort, lay, inputs)

    slot_pos = np.empty_like(pos)
    np.put_along_axis(slot_pos, first['order'][..., None].astype(np.int64), pos, axis=1)
    slots, _ = _slots(scene, dims)
    slots = dict(slots, pos=slot_pos)
    act = model.active(slots)
    expected = model.rebuild_mask(cache, slots, act, SUPPORT, SKIN)
    assert_array_equal(expected, [False, True])
    assert_array_equal(out['rebuild'], expected)
    assert_array_equal(out['order'][0], first['order'][0])
    assert_array_equal(out['key'][0], first['key'][0])
    assert_array_equal(out['pos'][0], pos[0])
    assert_array_equal(out['cache_pos'][0], first['cache_pos'][0])
    fresh = model.build(slots, act, SUPPORT, SKIN, dims)
    assert_array_equal(out['order'][1], fresh.order[1])
    assert_array_equal(out['key'][1], fresh.key[1])
    assert_array_equal(out['cache_pos'][1], fresh.pos[1])
    assert_array_equal(out['cache_active'][1], fresh.active[1])


@pytest.mark.simulator
@pytest.mark.parametrize('sources', [None, 2])
def test_ranges(sources):
    """Cell starts as ``static.starts`` and the candidate blocks as ``static.block_lists``. The scene has padding
    positions, and ``key`` declares no fill, so the kernel sees copies of the first key there: it must count them
    as ``ncell``, as ``static.physical_keys`` does."""
    scene, dims = _scene()
    assert dims.nslot % static.BLOCK
    lay = static.layout(dims, sources)
    cache = model.run(dims, scene, SUPPORT, SKIN, VISCOSITY)['cache']
    out = _launch(_build(dims, 'ranges', sources), lay,
                  dict(key=cache.key, key_blocks=_per_env(static.key_blocks, lay, cache.key)))
    assert_array_equal(out['start'], cache.start)
    for env in range(len(scene.pos)):
        blocks, _, overflow = static.block_lists(lay, cache.key[env])
        assert_array_equal(out['blocks'][env], blocks)
        assert out['block_overflow'][env] == overflow


@pytest.mark.simulator
def test_lists():
    """The padded neighbour lists, untruncated counts and overflow of ``reference.build``."""
    scene, dims = _scene()
    lay = static.layout(dims)
    result = model.run(dims, scene, SUPPORT, SKIN, VISCOSITY)
    cache = result['cache']
    lists = [static.block_lists(lay, cache.key[env]) for env in range(len(scene.pos))]
    out = _launch(_build(dims, 'lists'), lay, dict(
        blocks=np.stack([blocks for blocks, _, _ in lists]),
        cache_blocks=_per_env(static.cache_blocks, lay, cache.pos, cache.active), cache_pos=cache.pos,
        cache_active=cache.active, boundary=result['state']['boundary'], support=np.full(2, SUPPORT),
        skin=np.full(2, SKIN), block_overflow=np.array([overflow for _, _, overflow in lists])))
    assert_array_equal(out['neighbor'], cache.neighbor)
    assert_array_equal(out['count'], cache.count)
    assert_array_equal(out['overflow'], (cache.count > dims.neighbors).any(axis=1))


@pytest.mark.simulator
def test_lists_overflow():
    """A list wider than ``neighbors`` keeps its first entries in sorted order and sets ``overflow``."""
    scene, dims = _scene(nenv=1)
    narrow = replace(dims, neighbors=8)
    lay = static.layout(narrow)
    result = model.run(dims, scene, SUPPORT, SKIN, VISCOSITY)
    cache, state = result['cache'], result['state']
    blocks, _, overflow = static.block_lists(lay, cache.key[0])
    out = _launch(_build(narrow, 'lists'), lay, dict(
        blocks=blocks[None], cache_blocks=_per_env(static.cache_blocks, lay, cache.pos, cache.active),
        cache_pos=cache.pos, cache_active=cache.active, boundary=state['boundary'], support=np.full(1, SUPPORT),
        skin=np.full(1, SKIN), block_overflow=np.array([overflow])))
    assert_array_equal(out['neighbor'], cache.neighbor[..., :8])
    assert_array_equal(out['count'], cache.count)
    assert_array_equal(out['overflow'], [True])


def _evaluate(result, dims):
    cache = result['cache']
    state = result['state']
    nenv = len(cache.order)
    dt = np.broadcast_to(np.asarray(result['dt'], np.float32), (nenv,))
    return model.evaluate(state, cache.neighbor, np.full(nenv, SUPPORT, np.float32), VISCOSITY, dt,
                          dims.nboundary)


@pytest.mark.simulator
@pytest.mark.parametrize('walls', [True, False])
def test_density(walls):
    """Fluid density with the particle's own term first, the boundary increment, total density and pressures."""
    scene, dims = _scene(walls=walls)
    lay = static.layout(dims)
    result = model.run(dims, scene, SUPPORT, SKIN, VISCOSITY)
    result['dt'] = scene.dt
    expected = _evaluate(result, dims)
    state = _cell_state(result)
    tables = np.stack([static.slot_table(lay, {name: value[env] for name, value in state.items()})
                       for env in range(len(scene.pos))])
    out = _launch(_build(dims, 'density'), lay, dict(neighbor=result['cache'].neighbor, slot_table=tables,
                                                    support=np.full(len(scene.pos), SUPPORT)))
    for name in FLOAT_OUTPUTS:
        _close(out[name], expected[name], name)
    assert_array_equal(out['degree'], expected['degree'])
    _close(out['fluid_table'], _per_env(static.fluid_table, lay, *(expected[name] for name in
                                                                  ('density', 'pressure', 'boundary_density',
                                                                   'boundary_pressure'))), 'fluid_table')


@pytest.mark.simulator
@pytest.mark.parametrize('walls', [True, False])
def test_forces(walls):
    """Pair forces, their sums, wall reactions and the semi-implicit step from the reference densities."""
    scene, dims = _scene(walls=walls)
    lay = static.layout(dims)
    result = model.run(dims, scene, SUPPORT, SKIN, VISCOSITY)
    result['dt'] = scene.dt
    expected = _evaluate(result, dims)
    state = _cell_state(result)
    nenv = len(scene.pos)
    inputs = dict(neighbor=result['cache'].neighbor,
                  slot_table=np.stack([static.slot_table(lay, {name: value[env] for name, value in state.items()})
                                       for env in range(nenv)]),
                  fluid_table=_per_env(static.fluid_table, lay, *(expected[name] for name in
                                                                  ('density', 'pressure', 'boundary_density',
                                                                   'boundary_pressure'))),
                  external_force=result['state']['external_force'], dt=scene.dt, support=np.full(nenv, SUPPORT))
    if walls:
        inputs.update({name: result['state'][name] for name in ('wall_center', 'wall_vel', 'wall_omega')})
    out = _launch(_build(dims, 'forces'), lay, inputs)
    for name in FORCE_OUTPUTS:
        _close(out[name], expected[name], name)
    assert_array_equal(out['bad_mass'], expected['bad_mass'])
    if walls:
        for name in ('reaction', 'torque'):
            _close(out[name], expected[name], name)


def _chain(kernels, lay, inputs):
    """One step through the five kernels; ``inputs`` holds the sort's inputs and the per-step fields, the
    external force in slot order."""
    sorted_ = _launch(kernels['sort'], lay, {name: inputs[name] for name in kernels['sort'].reads})
    ranges = _launch(kernels['ranges'], lay, sorted_)
    lists = _launch(kernels['lists'], lay, {**sorted_, **ranges, 'support': inputs['support'],
                                            'skin': inputs['skin']})
    density = _launch(kernels['density'], lay, {**lists, 'slot_table': sorted_['slot_table'],
                                                'support': inputs['support']})
    step = {**sorted_, **lists, **density}
    order = sorted_['order'].astype(np.int64)
    external = _take(inputs['external_force'], order)
    forces = _launch(kernels['forces'], lay, {**step, 'external_force': external, 'dt': inputs['dt'],
                                              'support': inputs['support'],
                                              **{name: inputs[name] for name in ('wall_center', 'wall_vel',
                                                                                 'wall_omega') if name in inputs}})
    return {**step, **forces}


def _back(values, order, count):
    result = np.empty_like(values)
    np.put_along_axis(result, np.asarray(order, np.int64).reshape(*order.shape, *(1,) * (values.ndim - 2)), values,
                      axis=1)
    return result[:, :count]


@pytest.mark.simulator
def test_two_steps_against_run():
    """The five kernels in a row, two steps against ``reference.run``: on the second, environment 0 keeps the build
    and environment 1 (the larger dt) builds again, a surface particle having moved more than half the skin."""
    scene, dims = _scene()
    lay = static.layout(dims)
    kernels = {stage: _build(dims, stage) for stage in ('sort', 'ranges', 'lists', 'density', 'forces')}
    nenv, count = scene.pos.shape[:2]
    inputs = _fresh(scene, dims)
    external = np.concatenate([scene.external_force, np.zeros((nenv, dims.nboundary, 3), np.float32)], axis=1)
    inputs.update(external_force=external, dt=scene.dt,
                  **{name: getattr(scene, name) for name in ('wall_center', 'wall_vel', 'wall_omega')})
    cache = None
    for step in range(2):
        expected = model.run(dims, scene, SUPPORT, SKIN, VISCOSITY, cache)
        out = _chain(kernels, lay, inputs)
        assert_array_equal(out['rebuild'], expected['rebuild'])
        assert_array_equal(out['order'], expected['cache'].order)
        assert_array_equal(out['overflow'], expected['overflow'])
        for name in ('density', 'pressure', 'boundary_density', 'pos', 'vel', 'total_force'):
            _close(_back(out[name], out['order'], count), expected[name], f'{name} step {step}')
        _close(out['reaction'], expected['reaction'], f'reaction step {step}')
        cache = expected['cache']
        scene.pos, scene.vel = expected['pos'].astype(np.float32), expected['vel'].astype(np.float32)
        inputs = {**inputs, **{name: out[name] for name in ('vel', 'mass', 'material_params', 'valid', 'boundary',
                                                             'wall', 'order', 'key', 'cache_pos', 'cache_active',
                                                             'cache_support', 'cache_skin')}}
        inputs['pos'] = out['pos']
    # The reference's skin rule on step 2: env 0 moves at most 0.0016 (kept), env 1 (dt 2e-3) moves a surface
    # particle 0.0076 > skin / 2 = 0.005 (rebuilt). Both branches of the sort run.
    assert_array_equal(out['rebuild'], [0, 1])
