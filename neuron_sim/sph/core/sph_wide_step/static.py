"""Layout of the wide SPH kernels: one environment over the 128 partitions of a launch, slots in cell order.

Host only: NumPy and the index arithmetic of ``sph_sorted_step.static``, no device toolchain.

The kernels (``kernel``) run the cell-sorted step of ``sph_sorted_step`` (step 14's contract) with ``P = 128``
partitions per environment (``runtime.layout.Placement``): sorted position ``i`` sits in partition ``i % 128``, row
``i // 128``, so row ``b`` of a per-slot tile is target block ``b``, the 128 consecutive sorted positions
``128 * b .. 128 * b + 127``. A launch covers one environment. ``rows`` (``R``) is ``dims.rows``.

Per-slot fields of the contract (``sph_sorted_step.static.sorted_fields``) are ``"wide"`` ports; the per-environment
scalars and the wall fields are ``"replicated"``; the cell start table is ``"wide"`` over cells. Beside them the
kernels hand each other the scratch values of ``SCRATCH``, which the resident program keeps on the device: five
tables, each one ``"compact"`` row per environment, and the flag ``block_overflow``, a ``"replicated"`` scalar
(``scratch_shapes`` gives the host shape of each, the kernel ports their tiles):

``slot_table`` ``(128 R + 1, len(TABLE))``
    Row ``i`` holds sorted position ``i``'s current state in the columns of ``TABLE``; the last row is a zero row
    (inactive) that ``NONE`` list entries read. Written by the sort, read by the per-neighbour gathers.
``fluid_table`` ``(128 R + 1, len(FLUID))``
    Fluid density and pressure, total density and pressure per sorted position, and a zero last row. Written by
    the density kernel, read by the force kernel.
``key_blocks`` ``(R + 1, 128)``
    Sorted keys, row ``b`` the keys of block ``b``; the last row holds ``ncell + 1``. The two-level searches of the
    ranges kernel read single rows of it.
``cache_blocks`` ``(R + 1, 4, 128)``
    Per block, field-major: the positions at the last build (x, y, z) and the active flag at the build; the last
    row is zero (inactive). The list kernel loads candidate blocks from it, one row into every partition.
``blocks`` ``(128 Rb, sources)``, ``Rb = ceil(R / 128)``
    Row ``b``: the candidate blocks of target block ``b`` in ascending order, padded with ``R`` (the zero block).
``block_overflow`` ``()``
    1 when a target block has more candidate blocks than ``sources``. Written by the ranges kernel, read by the
    list kernel.

Candidate blocks (:func:`block_lists`, the exact model of the ranges kernel). With ``kmin`` the first key of a
target block and ``kmax`` its largest key below ``ncell``, every particle of the block has its 27 neighbour cells
inside the nine key intervals ``[kmin + o - 1, kmax + o + 1]``, ``o = dx * ny * nz + dy * nz`` for ``dx, dy`` in
``-1, 0, 1`` (``OFFSETS``, ascending). Interval ``d`` covers the blocks from the first whose last key is not
below its low end to the last whose first key is not above its high end. The intervals ascend, so taking each
from one past the highest block already taken visits every candidate block once, in ascending order. A block
whose first key is ``ncell`` (nothing active) has no candidates. A target block with more than ``sources``
candidate blocks keeps the first ``sources`` and sets ``block_overflow``, which the list kernel adds to
``overflow``: such a block can miss neighbours, as a list longer than ``neighbors`` does.
"""

from dataclasses import dataclass

import numpy as np

from neuron_sim.sph.core.sph_sorted_step import static as sorted_static

BLOCK = 128
PARTITIONS = 128
NONE = sorted_static.NONE
TABLE = ('x', 'y', 'z', 'vx', 'vy', 'vz', 'mass', 'active', 'boundary', 'wall', 'valid', 'rest', 'stiffness')
FLUID = ('density', 'pressure', 'boundary_density', 'boundary_pressure')
CACHE = ('x', 'y', 'z', 'active')
SCRATCH = ('slot_table', 'fluid_table', 'key_blocks', 'cache_blocks', 'blocks', 'block_overflow')
# Radix digits of the stable sort: base 128, one one-hot column per partition.
DIGIT_BITS = 7
# Encoded candidate of the list extraction: BIG - sorted position, above 0 for every position below 2**24.
BIG = float(2 ** 24)
DEFAULT_SOURCES = 27
# The list kernel's max8 reads sources * 128 candidates per partition, at most 16384 elements per instruction.
MAX_SOURCES = 128


def column(name):
    """Column of ``name`` in ``slot_table``."""
    return TABLE.index(name)


@dataclass(frozen=True)
class Layout:
    """Sizes of one environment on the wide kernels, from a ``SortedDimensions`` ``dims``."""

    dims: object
    sources: int

    @property
    def nslot(self):
        return self.dims.nslot

    @property
    def rows(self):
        """Target blocks ``R``: rows of 128 sorted positions."""
        return self.dims.rows

    @property
    def slots(self):
        """Physical slots ``128 R``; ``slots`` is also the zero row of the slot tables."""
        return BLOCK * self.rows

    @property
    def block_rows(self):
        """Rows ``Rb`` of the target-block tiles of the ranges kernel: block ``b`` at partition ``b % 128``."""
        return -(-self.rows // BLOCK)

    @property
    def cell_rows(self):
        """Rows of the wide cell start table."""
        return -(-self.dims.nstart // BLOCK)

    @property
    def neighbors(self):
        return self.dims.neighbors

    @property
    def offsets(self):
        return offsets(self.dims.grid_shape)

    @property
    def key_passes(self):
        """Radix passes over the cell keys ``0 .. ncell``."""
        return passes(self.dims.ncell)

    @property
    def order_passes(self):
        """Radix passes over the original slots ``0 .. 128 R - 1`` that break ties between equal keys."""
        return passes(self.slots - 1)

    @property
    def extract_rounds(self):
        """``max8`` rounds of the list kernel: eight list entries each."""
        return -(-self.neighbors // 8)


def passes(largest):
    """Radix passes of ``DIGIT_BITS`` bits for values ``0 .. largest`` (at least one)."""
    return max(1, -(-int(largest).bit_length() // DIGIT_BITS))


def offsets(grid_shape):
    """The nine key offsets ``dx * ny * nz + dy * nz`` of the neighbour columns, ascending (ties kept)."""
    _, ny, nz = grid_shape
    return tuple(sorted(dx * ny * nz + dy * nz for dx in (-1, 0, 1) for dy in (-1, 0, 1)))


def layout(dims, sources=None):
    """The ``Layout`` of ``dims`` with ``sources`` candidate blocks per target block (default
    ``min(DEFAULT_SOURCES, rows)``).

    Raises ValueError when ``sources`` is not an int from 1 to ``MAX_SOURCES``, when ``neighbors`` is below one,
    or when the sorted positions or keys leave the float32 exact range of the contract.
    """
    rows = dims.rows
    if sources is None:
        sources = min(DEFAULT_SOURCES, max(1, rows))
    if isinstance(sources, bool) or not isinstance(sources, (int, np.integer)) or sources < 1:
        raise ValueError(f'sources must be a positive int, got {sources!r}')
    if sources > MAX_SOURCES:
        raise ValueError(f'sources must be at most {MAX_SOURCES} (the max8 width of the list kernel), got {sources}')
    if dims.neighbors < 1:
        raise ValueError('the wide SPH kernels need at least one list slot')
    if BLOCK * rows + BLOCK >= 2 ** 24 or dims.nstart + 1 >= 2 ** 24:
        raise ValueError(f'{dims.nslot} slots and {dims.ncell} cells leave the float32-exact range')
    return Layout(dims, int(sources))


def physical_keys(lay, sorted_key):
    """``(128 R,)`` int64: one environment's sorted keys ``(nslot,)`` with the padding slots at ``ncell``."""
    key = np.full(lay.slots, lay.dims.ncell, np.int64)
    key[:lay.nslot] = np.asarray(sorted_key, np.int64)
    return key


def block_lists(lay, sorted_key):
    """``(blocks, count, overflow)`` of one environment from its sorted keys ``(nslot,)``: the ranges kernel.

    ``blocks`` ``(128 Rb, sources)`` int64, row ``b`` the candidate blocks of target block ``b`` padded with
    ``R``; ``count`` ``(128 Rb,)`` the untruncated number of candidate blocks; ``overflow`` whether any count is
    above ``sources``.
    """
    rows, ncell = lay.rows, lay.dims.ncell
    key = physical_keys(lay, sorted_key).reshape(rows, BLOCK)
    first, last = key[:, 0], key[:, -1]
    top = np.where(key < ncell, key, -1).max(axis=1)
    out = np.full((BLOCK * lay.block_rows, lay.sources), rows, np.int64)
    count = np.zeros(BLOCK * lay.block_rows, np.int64)
    for block in range(rows):
        low_key = first[block]
        if low_key >= ncell:
            continue
        taken, entries = -1, []
        for offset in lay.offsets:
            low, high = low_key + offset - 1, top[block] + offset + 1
            begin = max(int(np.count_nonzero(last < low)), taken + 1)
            end = int(np.count_nonzero(first <= high)) - 1
            entries.extend(range(begin, end + 1))
            taken = max(taken, end)
        count[block] = len(entries)
        kept = entries[:lay.sources]
        out[block, :len(kept)] = kept
    return out, count, bool((count > lay.sources).any())


def sources_needed(lay, sorted_key):
    """The most candidate blocks any target block of these sorted keys needs: a ``sources`` that does not
    overflow for this state (a builder adds a margin for the motion before the next build)."""
    _, count, _ = block_lists(lay, sorted_key)
    return int(count.max(initial=0))


def scratch_shapes(lay):
    """Per scratch field, ``(tail, dtype)`` of one environment (the host shape without the environment axis)."""
    return {'slot_table': ((lay.slots + 1, len(TABLE)), np.float32),
            'fluid_table': ((lay.slots + 1, len(FLUID)), np.float32),
            'key_blocks': ((lay.rows + 1, BLOCK), np.float32),
            'cache_blocks': ((lay.rows + 1, len(CACHE), BLOCK), np.float32),
            'blocks': ((BLOCK * lay.block_rows, lay.sources), np.float32),
            'block_overflow': ((), np.int32)}


def slot_table(lay, state):
    """``(128 R + 1, len(TABLE))`` float32: the ``slot_table`` the sort kernel writes for one environment's state
    in cell order (``state`` maps ``pos``, ``vel``, ``mass``, ``active``, ``boundary``, ``wall``, ``valid``,
    ``rest``, ``stiffness`` to ``(nslot, ...)`` arrays); padding and the last row are zero."""
    table = np.zeros((lay.slots + 1, len(TABLE)), np.float32)
    count = lay.nslot
    table[:count, 0:3] = state['pos']
    table[:count, 3:6] = state['vel']
    for name in ('mass', 'active', 'boundary', 'wall', 'valid', 'rest', 'stiffness'):
        table[:count, column(name)] = state[name]
    return table


def fluid_table(lay, density, pressure, boundary_density, boundary_pressure):
    """``(128 R + 1, len(FLUID))`` float32: the ``fluid_table`` of one environment, zero past the slots."""
    table = np.zeros((lay.slots + 1, len(FLUID)), np.float32)
    for index, values in enumerate((density, pressure, boundary_density, boundary_pressure)):
        table[:lay.nslot, index] = values
    return table


def key_blocks(lay, sorted_key):
    """``(R + 1, 128)`` float32: the ``key_blocks`` of one environment, the last row ``ncell + 1``."""
    table = np.full((lay.rows + 1, BLOCK), lay.dims.ncell + 1, np.float32)
    table[:lay.rows] = physical_keys(lay, sorted_key).reshape(lay.rows, BLOCK)
    return table


def cache_blocks(lay, cache_pos, cache_active):
    """``(R + 1, 4, 128)`` float32: the ``cache_blocks`` of one environment, zero past the slots."""
    values = np.zeros((lay.slots + BLOCK, len(CACHE)), np.float32)
    values[:lay.nslot, 0:3] = cache_pos
    values[:lay.nslot, 3] = cache_active
    return np.ascontiguousarray(values.reshape(lay.rows + 1, BLOCK, len(CACHE)).swapaxes(1, 2))
