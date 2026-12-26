"""Contract and index arithmetic of the cell-sorted SPH step: sizes, stored fields, cells, keys, the sort, cell
ranges and boundary particles.

The contract (docs/design/device-scene-size.md, section 5.10) for scenes too large for the all-pairs step of
``sph_step_state``. The sizes are ``SortedDimensions``; the stored fields are ``sorted_fields`` and
``check_sorted_layout`` validates a snapshot of them.

- Slots. The fluid particles keep today's slots ``0 .. nparticle - 1``; boundary sample ``s`` becomes boundary
  particle ``nparticle + s`` (``merge``). Boundary particles are sorted, binned and found like fluid particles,
  so the ``nparticle x nboundary`` pair list of the all-pairs step goes away.
- Active. A fluid slot is active when it is valid with a finite position and a finite positive mass; a boundary
  slot when it is valid with a finite position and mass (``reference.active``).
- Cells. ``cells`` is ``floor((pos - origin) * (1 / cell_size))`` in the position dtype, clamped to the grid. The
  kernels compute it the same way, so they sort the same way. In float32 two particles' coordinates can be off
  from their true difference by about ``3 x 2**-23`` times the coordinate, so two particles closer than the list
  radius could land two cells apart far from the origin. The cell is therefore wider than the list radius by more
  than that rounding on the largest axis (``cell_rounding``): ``plan`` widens it by
  ``max(CELL_MARGIN, 2 x cell_rounding)`` and ``reference.build`` refuses a list radius above ``list_radius_limit``.
- Keys and sort. ``keys`` is ``(x * ny + y) * nz + z`` for an active slot and ``ncell`` for an inactive one;
  ``sort`` is stable, so slots of one cell keep their slot order (fluid before boundary) and inactive slots end
  the order. Sorted position ``i`` holds slot ``order[i]``.
- Cell ranges. ``starts[c]`` is the first sorted position of cell ``c``; ``starts[ncell]`` is the number of active
  slots. A particle's 27 neighbour cells are nine runs of three cells adjacent in key order (``ranges``), and the
  runs come in ascending key order, so reading them in turn visits candidates in ascending sorted position.
- Lists. Each active fluid particle lists the other active slots within the list radius, in ascending sorted
  position, padded with ``NONE`` up to ``neighbors``; ``count`` is the untruncated number. A list longer than
  ``neighbors`` keeps its first ``neighbors`` entries and sets the environment's ``overflow``. Boundary
  particles and inactive slots list nothing.

Host only: NumPy, no device toolchain.
"""

import math
from dataclasses import dataclass
from itertools import product

import numpy as np

from neuron_sim.runtime.layout import FieldSpec, field_shapes

# --------------------------------------------------------------------------------------------- the contract
#
# Sizes and stored fields of the cell-sorted step (docs/design/device-scene-size.md, section 5.10), for scenes too
# large for the all-pairs step of ``sph_step_state``.

SORTED_KEY_LIMIT = 2 ** 24
"""Cell keys, sorted indices and neighbour slots stay below this bound, so float32 holds them exactly."""


@dataclass(frozen=True)
class SortedDimensions:
    """Sizes and cell grid of one environment of the cell-sorted SPH step.

    Slots: the ``nparticle`` fluid particles first (today's slots), then the ``nboundary`` boundary samples as
    boundary particles (slot ``nparticle + s`` is sample ``s``): ``nslot`` slots in all. The step stores every
    per-slot field in cell order, sorted position ``i`` holding slot ``order[i]``.

    Cells: cubes of side ``cell_size`` from ``origin``, ``grid_shape`` cells per axis, key
    ``(x * ny + y) * nz + z`` (z fastest); a position outside the grid takes the nearest cell. ``cell_size`` is
    at least the list radius (support plus skin), so a particle's neighbours lie in the 27 cells around it.

    ``neighbors`` is the width of each fluid particle's padded neighbour list. ``pair_outputs`` adds the
    per-list-slot pair forces (``SORTED_PAIR_OUTPUTS``), about ``28 * neighbors`` bytes per slot.
    """

    nparticle: int
    nboundary: int
    nwall: int
    neighbors: int
    grid_shape: tuple
    origin: tuple
    cell_size: float
    nparam: int = 2
    pair_outputs: bool = False

    def __post_init__(self):
        for name in ('nparticle', 'nboundary', 'nwall', 'neighbors', 'nparam'):
            value = getattr(self, name)
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 0:
                raise ValueError(f'{name} must be a nonnegative integer, got {value!r}')
            object.__setattr__(self, name, int(value))
        if self.nparam < 2 or (self.nboundary and not self.nwall):
            raise ValueError('expected two material channels and a wall for boundary particles')
        shape = tuple(self.grid_shape)
        if (len(shape) != 3 or any(isinstance(size, (bool, np.bool_)) or not isinstance(size, (int, np.integer))
                                   or size < 1 for size in shape)):
            raise ValueError(f'grid_shape must be three positive integers, got {self.grid_shape!r}')
        object.__setattr__(self, 'grid_shape', tuple(int(size) for size in shape))
        origin = tuple(float(value) for value in self.origin)
        if len(origin) != 3 or not np.isfinite(origin).all():
            raise ValueError(f'origin must be three finite numbers, got {self.origin!r}')
        object.__setattr__(self, 'origin', origin)
        cell = float(self.cell_size)
        if not np.isfinite(cell) or cell <= 0:
            raise ValueError(f'cell_size must be finite and positive, got {self.cell_size!r}')
        object.__setattr__(self, 'cell_size', cell)
        if not isinstance(self.pair_outputs, (bool, np.bool_)):
            raise ValueError('pair_outputs must be a bool')
        object.__setattr__(self, 'pair_outputs', bool(self.pair_outputs))
        if self.nstart > SORTED_KEY_LIMIT or self.nslot > SORTED_KEY_LIMIT:
            raise ValueError(f'{self.ncell:,} cells and {self.nslot:,} slots: both must stay below '
                             f'{SORTED_KEY_LIMIT:,} (float32-exact keys and indices)')

    @property
    def nslot(self):
        """Fluid and boundary particles of one environment."""
        return self.nparticle + self.nboundary

    @property
    def ncell(self):
        """Cells of the grid; the key of an inactive slot."""
        return int(np.prod(self.grid_shape))

    @property
    def nstart(self):
        """Entries of the cell start table: one per cell and one for the end of the active slots."""
        return self.ncell + 1

    @property
    def rows(self):
        """Rows of 128 sorted slots (one target block per row)."""
        return -(-self.nslot // 128)


SORTED_STATE = ('pos', 'vel', 'mass', 'material_params', 'valid', 'boundary', 'wall', 'order')
SORTED_CACHE = ('key', 'start', 'neighbor', 'count', 'cache_pos', 'cache_active', 'cache_support', 'cache_skin')
SORTED_INPUT = ('support', 'skin', 'dt', 'external_force', 'wall_center', 'wall_vel', 'wall_omega')
SORTED_OUTPUT = ('density', 'pressure', 'degree', 'pressure_force', 'viscous_force', 'force', 'total_force',
                 'density_increment', 'boundary_density', 'boundary_pressure', 'boundary_pressure_force',
                 'boundary_viscous_force', 'reaction', 'torque', 'bad_mass', 'overflow', 'rebuild')
SORTED_PAIR_OUTPUTS = ('pressure_pair', 'viscous_pair', 'viscosity_weight')
_SORTED_GROUPS = (
    ('real', ('nslot', 3), 'pos vel external_force cache_pos pressure_force viscous_force force total_force '
                           'boundary_pressure_force boundary_viscous_force'),
    ('real', ('nslot',), 'mass density pressure density_increment boundary_density boundary_pressure'),
    ('real', ('nslot', 'nparam'), 'material_params'),
    ('bool', ('nslot',), 'valid boundary cache_active bad_mass'),
    ('int', ('nslot',), 'wall order key count degree'),
    ('int', ('nstart',), 'start'),
    ('int', ('nslot', 'neighbors'), 'neighbor'),
    ('real', (), 'support skin dt cache_support cache_skin'),
    ('bool', (), 'overflow rebuild'),
    ('real', ('nwall', 3), 'wall_center wall_vel wall_omega reaction torque'),
    ('real', ('nslot', 'neighbors', 3), 'pressure_pair viscous_pair'),
    ('real', ('nslot', 'neighbors'), 'viscosity_weight'),
)
_SORTED_INDEX = ('wall', 'order', 'neighbor')


def sorted_fields(model):
    """FieldSpecs of the cell-sorted step for a ``SortedDimensions`` model, in cell order per slot.

    Every integer field is int32 (``SORTED_KEY_LIMIT``). Index fields (``wall``, ``order``, ``neighbor``) pad
    with -1. The pair outputs are listed only when ``model.pair_outputs``. Placements on the device (the
    ``FieldSpec.tile`` of each field) are the wide kernels' choice (``sph_wide_step``; ``step_sph_sorted`` stores
    them so on trainium); here every field is ``"env"``.
    """
    names = SORTED_STATE + SORTED_CACHE + SORTED_INPUT + SORTED_OUTPUT
    if model.pair_outputs:
        names += SORTED_PAIR_OUTPUTS
    specs = tuple(FieldSpec(name, shape, kind, 'sph', name, zero=-1 if name in _SORTED_INDEX else 0)
                  for kind, shape, group in _SORTED_GROUPS for name in group.split() if name in names)
    if sorted(spec.name for spec in specs) != sorted(names):
        raise ValueError('incomplete or duplicate sorted SPH fields')
    return specs


def check_sorted_layout(model, specs, data):
    """Validate a snapshot of the cell-sorted step: shapes, dtypes and the order contract of the cache.

    ``data`` holds a ``(nenv, ...)`` array per field of ``specs`` (attributes) and ``data.dtype``. Checked per
    environment: ``order`` is a permutation of the slots and ``boundary`` / ``wall`` agree with it; ``key`` is
    ascending and ``start`` is where each key begins; each list holds ascending sorted indices of other slots,
    then -1, never more than ``count`` of them; boundary particles list nothing.
    """
    for spec in specs:
        value = getattr(data, spec.name)
        dtype = {'real': data.dtype, 'bool': bool, 'int': np.int32}[spec.kind]
        if value.shape != (data.nenv, *field_shapes(spec, model)[0]) or value.dtype != dtype:
            raise ValueError(f'invalid {spec.name} shape or dtype')
    slots = np.arange(model.nslot)
    if not (np.sort(data.order, axis=1) == slots).all():
        raise ValueError('order is not a permutation of the slots')
    if not np.array_equal(data.boundary, data.order >= model.nparticle):
        raise ValueError('boundary disagrees with order')
    owners = data.wall[data.boundary & data.valid]
    if (owners < 0).any() or (owners >= model.nwall).any() or (data.wall[~data.boundary] != -1).any():
        raise ValueError('invalid wall')
    if (np.diff(data.key, axis=1) < 0).any() or (data.key < 0).any() or (data.key > model.ncell).any():
        raise ValueError('key is not ascending in [0, ncell]')
    for env, row in enumerate(data.key):
        if not np.array_equal(data.start[env], np.searchsorted(row, np.arange(model.nstart))):
            raise ValueError('start does not mark where each cell begins')
    neighbor = data.neighbor
    present = neighbor >= 0
    listed = present.sum(axis=-1)
    if (neighbor < -1).any() or (neighbor >= model.nslot).any() or (present[..., 1:] & ~present[..., :-1]).any():
        raise ValueError('neighbour lists hold sorted positions below nslot, then -1')
    if (np.diff(np.where(present, neighbor, model.nslot), axis=-1)[present[..., 1:]] <= 0).any():
        raise ValueError('neighbour lists are not strictly ascending')
    if (neighbor == np.arange(model.nslot)[:, None]).any():
        raise ValueError('a particle lists itself')
    if (listed > data.count).any() or ((listed < data.count) & (listed < model.neighbors)).any():
        raise ValueError('count disagrees with the lists')
    if (data.count[data.boundary] != 0).any():
        raise ValueError('boundary particles list no neighbours')


# --------------------------------------------------------------------------------------------- index arithmetic

BLOCK = 128
"""Sorted slots per target block: one row of the sorted slots, one per partition."""
NONE = -1
"""Padding of the neighbour lists and of ``order`` / ``wall`` past the slots."""
REACH = 1
"""Cells on each side of a particle's cell that its neighbours can be in (``cell_size`` >= list radius)."""
SLACK = 1.5
"""Neighbour list width over the neighbours of a particle inside a regular lattice."""
CELL_MARGIN = 1e-3
"""Least relative widening of the cell over the list radius (``plan``). Above the float32 rounding of ``cells``
(``cell_rounding``) on grids up to about 1,000 cells per axis; a larger grid widens the cell further."""


def cell_rounding(grid_shape):
    """Bound on the float32 rounding of a difference of two ``cells`` coordinates, in cells, on ``grid_shape``.

    Each coordinate ``u = (pos - origin) * inverse`` takes two roundings (the subtraction and the product) and the
    rounded ``inverse``; with the position itself on a float32 grid, two particles' coordinates can differ from
    their true difference by up to about ``3 x 2**-23 x u``. This returns ``2**-21 x (max(grid_shape) + 1)``, a
    third above that at the far end of the grid (a position outside the grid takes the edge cell, so it is never
    farther). A cell wider than the list radius by this fraction keeps every pair inside the radius within one
    cell of each other.
    """
    return 2.0 ** -21 * (max(int(size) for size in grid_shape) + 1)


def list_radius_limit(dims):
    """Largest list radius ``support + skin`` (metres) the cells of ``dims`` hold: ``cell_size`` over
    ``1 + max(CELL_MARGIN / 2, cell_rounding(dims.grid_shape))``.

    ``plan`` leaves room above its own radius; ``reference.build`` refuses a radius above this limit. Half of
    ``CELL_MARGIN`` is kept as a floor so a radius rounded to float32 still fits the cell ``plan`` made for it.
    """
    return dims.cell_size / (1 + max(CELL_MARGIN / 2, cell_rounding(dims.grid_shape)))


def neighbor_width(radius_over_spacing, slack=SLACK):
    """List width for a list radius of ``radius_over_spacing`` particle spacings: ``slack`` times the lattice
    points of a sphere of that radius (``4/3 pi r**3``), rounded up to a multiple of 8, at least 8.

    A particle at a wall sees half a sphere of fluid and a disc of boundary particles, fewer than a full sphere,
    so the same width serves it. Raises ValueError on a radius or slack that is not finite and positive.
    """
    ratio, slack = float(radius_over_spacing), float(slack)
    if not math.isfinite(ratio) or ratio <= 0 or not math.isfinite(slack) or slack <= 0:
        raise ValueError(f'expected a finite positive radius over spacing and slack, got {radius_over_spacing!r}, '
                         f'{slack!r}')
    return 8 * max(1, math.ceil(slack * 4.0 / 3.0 * math.pi * ratio ** 3 / 8))


def plan(nparticle, nboundary, nwall, lower, upper, support, skin, spacing, *, nparam=2, pair_outputs=False,
         slack=SLACK):
    """``SortedDimensions`` of a scene in the box ``lower`` to ``upper`` (metres).

    The cell is the list radius ``support + skin`` widened by ``CELL_MARGIN``, or by twice ``cell_rounding`` of the
    grid when that is more (above about 1,000 cells on an axis); the grid covers the box (a position outside takes
    the nearest cell). The list width is ``neighbor_width((support + skin) / spacing)``.
    """
    lower, upper = (np.asarray(corner, np.float64).reshape(3) for corner in (lower, upper))
    radius = float(support) + float(skin)
    if not math.isfinite(radius) or float(support) <= 0 or float(skin) < 0:
        raise ValueError(f'expected a positive support and a nonnegative skin, got {support!r}, {skin!r}')
    if not np.isfinite(lower).all() or not np.isfinite(upper).all() or (upper <= lower).any():
        raise ValueError(f'expected a box with lower below upper, got {lower.tolist()}, {upper.tolist()}')
    shape = _cover(upper - lower, radius * (1 + CELL_MARGIN))
    margin = max(CELL_MARGIN, 2 * cell_rounding(shape))
    cell = radius * (1 + margin)
    shape = _cover(upper - lower, cell)            # no larger than before, so ``margin`` still covers its rounding
    return SortedDimensions(nparticle, nboundary, nwall, neighbor_width(radius / float(spacing), slack), shape,
                            tuple(lower.tolist()), cell, nparam, pair_outputs)


def _cover(extent, cell):
    return tuple(max(1, math.ceil(float(side) / cell)) for side in extent)


def cells(pos, dims):
    """``(..., 3)`` int64 cell coordinates of ``pos`` ``(..., 3)``, clamped to the grid; 0 where not finite.

    Computed in the dtype of ``pos``: ``floor((pos - origin) * inverse)`` with ``inverse = 1 / cell_size``
    rounded to that dtype, as the kernels compute it.
    """
    pos = np.asarray(pos)
    dtype = pos.dtype if pos.dtype in (np.float32, np.float64) else np.dtype(np.float64)
    origin = np.asarray(dims.origin, dtype)
    inverse = dtype.type(1) / dtype.type(dims.cell_size)
    with np.errstate(invalid='ignore', over='ignore'):
        scaled = np.floor((pos.astype(dtype) - origin) * inverse)
    scaled = np.where(np.isfinite(scaled), scaled, 0)
    return np.clip(scaled, 0, np.asarray(dims.grid_shape) - 1).astype(np.int64)


def keys(pos, active, dims):
    """``(..., n)`` int64 cell keys, z fastest; ``dims.ncell`` for an inactive slot."""
    cell = cells(pos, dims)
    _, ny, nz = dims.grid_shape
    key = (cell[..., 0] * ny + cell[..., 1]) * nz + cell[..., 2]
    return np.where(np.asarray(active, bool), key, dims.ncell)


def sort(key):
    """``(order, sorted_key)``: the stable ascending order of ``key`` ``(..., n)`` along its last axis (int32) and
    the keys in that order."""
    key = np.asarray(key)
    order = np.argsort(key, axis=-1, kind='stable')
    return order.astype(np.int32), np.take_along_axis(key, order, axis=-1)


def starts(sorted_key, dims):
    """``(..., nstart)`` int32: the first sorted position of each cell, and the active count last."""
    sorted_key = np.asarray(sorted_key, np.int64)
    lead, count = sorted_key.shape[:-1], sorted_key.shape[-1]
    rows = sorted_key.reshape(math.prod(lead), count)
    offset = np.arange(len(rows), dtype=np.int64)[:, None] * dims.nstart
    probes = np.arange(dims.nstart, dtype=np.int64)[None] + offset
    found = np.searchsorted((rows + offset).ravel(), probes.ravel()).reshape(len(rows), dims.nstart)
    found -= np.arange(len(rows), dtype=np.int64)[:, None] * count
    return found.astype(np.int32).reshape(*lead, dims.nstart)


def ranges(cell, start, dims, reach=REACH):
    """``(..., n, (2 reach + 1)**2, 2)`` int64: per particle, the ``[first, end)`` sorted positions of each run of
    its stencil, the cells ``(x + dx, y + dy, z - reach .. z + reach)`` for ``dx``, ``dy`` in ascending order.

    ``cell`` ``(..., n, 3)`` are the particles' cells, ``start`` ``(..., nstart)`` the cell starts. A run outside
    the grid is empty (``first == end == 0``). The runs are disjoint and ascending.
    """
    cell = np.asarray(cell, np.int64)
    start = np.asarray(start, np.int64)
    nx, ny, nz = dims.grid_shape
    steps = np.asarray(list(product(range(-reach, reach + 1), repeat=2)), np.int64)
    x = cell[..., 0, None] + steps[:, 0]
    y = cell[..., 1, None] + steps[:, 1]
    inside = (x >= 0) & (x < nx) & (y >= 0) & (y < ny)
    column = (np.clip(x, 0, nx - 1) * ny + np.clip(y, 0, ny - 1)) * nz
    low = column + np.maximum(cell[..., 2, None] - reach, 0)
    high = column + np.minimum(cell[..., 2, None] + reach, nz - 1) + 1
    flat = (*low.shape[:-2], -1)
    first = np.take_along_axis(start, low.reshape(flat), axis=-1).reshape(low.shape)
    end = np.take_along_axis(start, high.reshape(flat), axis=-1).reshape(high.shape)
    return np.stack([np.where(inside, first, 0), np.where(inside, end, 0)], axis=-1)


def merge(pos, vel, mass, valid, boundary_pos=None, boundary_mass=None, boundary_valid=None, wall_id=None):
    """Today's particles and boundary samples as one set of slots: fluid first, then the samples.

    Fluid fields are ``(E, n, ...)``, sample fields ``(E, b, ...)`` (None: no samples). Returns a dict of slot
    fields: ``pos``, ``vel`` (0 for boundary particles; their velocity comes from the walls at each step),
    ``mass``, ``valid``, ``boundary`` (True for samples) and ``wall`` (int32, -1 for fluid and for an invalid
    sample).
    """
    pos = np.asarray(pos)
    nenv = len(pos)
    if boundary_pos is None:
        boundary_pos = np.zeros((nenv, 0, 3), pos.dtype)
        boundary_mass = np.zeros((nenv, 0), pos.dtype)
        boundary_valid = np.zeros((nenv, 0), bool)
        wall_id = np.zeros((nenv, 0), np.int32)
    boundary_pos = np.asarray(boundary_pos, pos.dtype)
    boundary_valid = np.asarray(boundary_valid, bool)
    count = boundary_pos.shape[1]
    wall = np.where(boundary_valid, np.asarray(wall_id), -1).astype(np.int32)
    return dict(pos=np.concatenate([pos, boundary_pos], axis=1),
                vel=np.concatenate([np.asarray(vel, pos.dtype), np.zeros_like(boundary_pos)], axis=1),
                mass=np.concatenate([np.asarray(mass, pos.dtype), np.asarray(boundary_mass, pos.dtype)], axis=1),
                valid=np.concatenate([np.asarray(valid, bool), boundary_valid], axis=1),
                boundary=np.concatenate([np.zeros(np.shape(valid), bool), np.ones((nenv, count), bool)], axis=1),
                wall=np.concatenate([np.full(np.shape(valid), -1, np.int32), wall], axis=1))


def pad(values, dims, fill=0):
    """``values`` ``(E, nslot, ...)`` padded along the slot axis to whole rows of ``BLOCK`` with ``fill``.

    Padding slots are invalid: they sort last and enter no list, so they change no value of the other slots.
    """
    values = np.asarray(values)
    extra = dims.rows * BLOCK - values.shape[1]
    if extra < 0:
        raise ValueError(f'expected at most {dims.rows * BLOCK} slots, got {values.shape[1]}')
    widths = [(0, 0), (0, extra)] + [(0, 0)] * (values.ndim - 2)
    return np.pad(values, widths, constant_values=fill)


def slot_lists(neighbor, order):
    """The neighbour lists in slot terms: ``(E, nslot, K)`` int32, row ``s`` the list of slot ``s``, each entry
    the slot of a neighbour (``NONE`` padding kept); still in the list's order (ascending sorted position)."""
    neighbor = np.asarray(neighbor)
    order = np.asarray(order, np.int64)
    present = neighbor >= 0
    gathered = np.take_along_axis(order, np.where(present, neighbor, 0).reshape(len(order), -1), axis=1)
    slots = np.where(present, gathered.reshape(neighbor.shape), NONE).astype(np.int32)
    result = np.full_like(slots, NONE)
    np.put_along_axis(result, np.broadcast_to(order[..., None], slots.shape).astype(np.int64), slots, axis=1)
    return result
