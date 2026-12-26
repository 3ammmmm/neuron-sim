"""Host layout and schedules of the matrix-engine exchange: where an item sits and which blocks meet.

Layout
------
An exchange moves values between two item sets of one environment that lie across partitions: element corners
and mesh nodes (FEM), particle stencil entries and grid nodes (MPM). Both sides are ``Context`` tiles of shape
``(128, G, rows, width)``. Row ``r`` of a tile is one block: the 128 partitions of that row. The exchange works
block by block, so a block is the unit of the one-hot matrices and of the schedules.

With ``P`` partitions per environment (``P`` divides 128), environment ``e`` of a group owns partitions
``e*P .. e*P + P - 1``, and its local item ``k`` sits at

    partition = e*P + k % P,  row = k // P,  slot = 128 * row + partition.

``P = 128`` (one environment per group) gives ``slot = k``: item ``k`` at partition ``k % 128``, row
``k // 128``. A slot is the item's address inside its tile. This is the ``"wide"`` layout of
``runtime.layout.Placement``, so a wide field stored by the runtime is already in this layout.

Index tables hold local slots
-----------------------------
The exchange ops read the target of each item from an index tile that holds the target's local slot as float32
(exact up to 2**24), or ``NONE`` for an item with no target. The local slot is the slot the target would have in
environment 0: ``128 * (k // P) + k % P`` (``index_table``). The device adds the item's environment base
``e*P`` (``env_base``), so one environment's index table is the same in every position of a launch, as the
runtime's per-environment fields are, and the copies of environment 0 that pad the last launch reach only their
own partitions. ``NONE`` lies below ``-127``, so adding a base never turns it into a slot.

Schedules
---------
A schedule is a tuple with one entry per target block (a row of the tile written), each entry the tuple of
source blocks (rows of the tile read) to visit, in that order. ``gather_schedule`` and ``scatter_schedule``
compute the smallest schedule from a static index table; a source block left out of a schedule contributes
nothing. The order of the source blocks is the order of accumulation in PSUM.

Host only: NumPy, no device toolchain.
"""

import numpy as np

BLOCK = 128
# fp32 values per partition in one PSUM bank: the widest exchange one matmul can produce.
PSUM_BANK_FLOATS = 512
# The index value of an item with no target: below -127, so that no environment base turns it into a slot, and
# exact in float32. Wide index fields pad with it (``FieldSpec.tile_fill=NONE``).
NONE = -1.0e6


def check_partitions(partitions):
    """Return ``partitions`` when it is an int that divides 128, else raise ValueError."""
    if type(partitions) is not int or partitions < 1 or BLOCK % partitions:
        raise ValueError(f'partitions per environment must divide {BLOCK}, got {partitions!r}')
    return partitions


def rows_for(count, partitions=BLOCK):
    """Rows (blocks) one environment of ``count`` items needs with ``partitions`` partitions each."""
    check_partitions(partitions)
    if type(count) is not int or count < 0:
        raise ValueError(f'count must be a non-negative int, got {count!r}')
    return -(-count // partitions)


def env_base(partitions=BLOCK):
    """The first partition ``e*P`` of the environment that owns each of the 128 partitions, float32 ``(128,)``."""
    check_partitions(partitions)
    lanes = np.arange(BLOCK)
    return (lanes - lanes % partitions).astype(np.float32)


def slots(count, partitions=BLOCK, env=0):
    """Slots of the local items ``0 .. count - 1`` of environment ``env``, an int64 array of length ``count``."""
    check_partitions(partitions)
    if type(env) is not int or not 0 <= env < BLOCK // partitions:
        raise ValueError(f'env must be in [0, {BLOCK // partitions}) with {partitions} partitions, got {env!r}')
    rows_for(count, partitions)
    local = np.arange(count, dtype=np.int64)
    return BLOCK * (local // partitions) + env * partitions + local % partitions


def pack(values, partitions=BLOCK, env=0, rows=None, out=None, fill=0.0):
    """Place one environment's items ``values`` ``(count, width)`` into a physical ``(128, rows, width)`` block.

    ``rows`` defaults to ``rows_for(count, partitions)``. With ``out`` (a ``(128, rows, width)`` array) the items
    are written into it in place and the rest of ``out`` is kept, so several environments share one block;
    otherwise a new float32 array filled with ``fill`` is returned. Raises ValueError when the items do not fit.
    """
    values = np.asarray(values, np.float32)
    if values.ndim != 2:
        raise ValueError(f'values must be (count, width), got shape {values.shape}')
    count, width = values.shape
    need = rows_for(count, partitions)
    if out is not None and rows is not None and out.ndim == 3 and out.shape[1] != rows:
        raise ValueError(f'rows is {rows}, the given block has {out.shape[1]}')
    if out is None:
        rows = need if rows is None else rows
        out = np.full((BLOCK, rows, width), fill, np.float32)
    if out.shape[0] != BLOCK or out.shape[2] != width or out.shape[1] < need:
        raise ValueError(f'{count} items of width {width} need a (128, >= {need}, {width}) block, got {out.shape}')
    where = slots(count, partitions, env)
    out[where % BLOCK, where // BLOCK] = values
    return out


def unpack(physical, count, partitions=BLOCK, env=0):
    """The ``(count, width)`` items of environment ``env`` in a physical ``(128, rows, width)`` block."""
    physical = np.asarray(physical)
    where = slots(count, partitions, env)
    return physical[where % BLOCK, where // BLOCK]


def index_table(targets, partitions=BLOCK):
    """Local slots, as float32, of the target items ``targets`` (target numbers inside one environment).

    The local slot is the target's slot in environment 0; the device adds the item's environment base, so the
    table is the same whichever environment of a launch holds it. ``targets`` is an int array of any shape; a
    negative entry means no target and gives ``NONE``. The result has the shape of ``targets``; pack it with
    ``fill=NONE`` (a wide index field: ``FieldSpec.tile_fill=NONE``) so that padding items have no target either.
    """
    targets = np.asarray(targets)
    if targets.dtype.kind not in 'iu':
        raise ValueError(f'targets must be integers, got {targets.dtype}')
    flat = targets.reshape(-1).astype(np.int64)
    out = np.full(flat.shape, NONE, np.float32)
    live = flat >= 0
    if live.any():
        out[live] = slots(int(flat[live].max()) + 1, partitions)[flat[live]]
    if live.any() and out[live].max() + BLOCK >= 2 ** 24:
        raise ValueError('slots above 2**24 are not exact in float32')
    return out.reshape(targets.shape)


def _blocks_of(index, target_rows):
    """``(item block, target block)`` pairs met by a physical index array, items on axis 0 and rows on axis -2."""
    index = np.asarray(index, np.float32)
    if index.ndim not in (3, 4) or index.shape[0] != BLOCK:
        raise ValueError(f'an index table is (128, rows, k) or (128, G, rows, k), got shape {index.shape}')
    rows = index.shape[-2]
    item_block = np.broadcast_to(np.arange(rows).reshape((1,) * (index.ndim - 2) + (rows, 1)), index.shape)
    live = (index >= 0) & (index < BLOCK * target_rows) & (index == np.floor(index))
    pairs = set(zip(item_block[live].tolist(), (index[live] // BLOCK).astype(np.int64).tolist(), strict=True))
    return rows, pairs


def gather_schedule(index, source_rows):
    """The gather schedule of an item-side index table: per item block, the source blocks its items read.

    ``index`` holds the slots of the source items each item reads, shape ``(128, rows, k)`` or
    ``(128, G, rows, k)`` (every column, every group). ``source_rows`` is the row count of the source tile;
    slots outside it and ``NONE`` are ignored. Each entry is sorted ascending.
    """
    rows, pairs = _blocks_of(index, source_rows)
    return tuple(tuple(sorted(source for item, source in pairs if item == block)) for block in range(rows))


def scatter_schedule(index, target_rows):
    """The scatter schedule of an item-side index table: per target block, the item blocks that add into it.

    ``index`` holds the slots of the target each item adds into, shape ``(128, rows, k)`` or
    ``(128, G, rows, k)``; pass the columns of every term together (``np.concatenate`` on the last axis), as one
    schedule serves all terms. ``target_rows`` is the row count of the target tile. Each entry is sorted.
    """
    _, pairs = _blocks_of(index, target_rows)
    return tuple(tuple(sorted(item for item, target in pairs if target == block)) for block in range(target_rows))


def dense_schedule(target_rows, source_rows):
    """Every source block for every target block, in ascending order: the schedule when none is given."""
    return tuple(tuple(range(source_rows)) for _ in range(target_rows))


def check_schedule(schedule, target_rows, source_rows):
    """Return ``schedule`` as a tuple of int tuples, or raise ValueError.

    It must have one entry per target block, and each entry distinct source blocks in ``[0, source_rows)``.
    None gives ``dense_schedule(target_rows, source_rows)``.
    """
    if schedule is None:
        return dense_schedule(target_rows, source_rows)
    if any(not isinstance(block, (int, np.integer)) or isinstance(block, bool) for entry in schedule
           for block in entry):
        raise ValueError('schedule entries must hold int block numbers')
    schedule = tuple(tuple(int(block) for block in entry) for entry in schedule)
    if len(schedule) != target_rows:
        raise ValueError(f'the schedule has {len(schedule)} entries for {target_rows} target blocks')
    for target, entry in enumerate(schedule):
        if any(not 0 <= block < source_rows for block in entry):
            raise ValueError(f'schedule entry {target} names a block outside [0, {source_rows}): {entry}')
        if len(set(entry)) != len(entry):
            raise ValueError(f'schedule entry {target} repeats a block: {entry}')
    return schedule
