"""Host models of the matrix-engine exchange ops, in NumPy float32, in the order the kernel accumulates.

Every array is a physical tile ``(128, G, rows, width)`` as the kernel holds it (see ``static``: item at
partition ``slot % 128``, row ``slot // 128``). Index tiles have width 1 and hold local target slots as float32
(``static.index_table``), or ``NONE``. ``partitions`` (P) is the partition count of one environment: an item on
partition ``c`` reaches the slot ``index + static.env_base(P)[c]``, as on the device. P = 128 adds nothing.

Order of accumulation, the same as the lowering in ``kernel.py``:

- One matmul is one (target block, source block) pair. Its result for one output is the sum over the 128 source
  partitions, in ascending partition order, of ``onehot * value`` in float32, zeros included, so that a NaN or an
  infinity anywhere in the source block reaches every output of the block (``0 * inf`` is NaN), as it does on the
  matrix engine.
- The matmuls of one target block accumulate in PSUM in float32 in schedule order: for ``scatter`` every source
  block of the first term, then of the second term, and so on.
- ``scatter(add=True)`` adds the PSUM total to the destination once, in float32.

The matrix engine's own order inside one matmul is not specified. With at most two non-zero products per output
in one matmul (every gather, and a scatter whose items in one block hit a target at most twice) the order cannot
change the result, and the model is exact. With more, results agree to float32 rounding.
"""

import numpy as np

from neuron_sim.runtime.exchange_ops import static

_LANES = np.arange(static.BLOCK, dtype=np.float32)


def _physical(array, name, width=None):
    array = np.asarray(array)
    if array.ndim != 4 or array.shape[0] != static.BLOCK:
        raise ValueError(f'{name} must be a (128, G, rows, width) tile, got shape {array.shape}')
    if width is not None and array.shape[3] != width:
        raise ValueError(f'{name} must have width {width}, got {array.shape[3]}')
    return array.astype(np.float32, copy=False)


def _matmul(stationary, moving):
    """``stationary.T @ moving`` summed over partitions in ascending order in float32 (both ``(128, .)``)."""
    products = stationary[:, :, None] * moving[:, None, :]
    return np.cumsum(products, axis=0, dtype=np.float32)[-1]


def _shifted(index, partitions):
    """The slots an index tile reaches: local slots plus each partition's environment base (NONE stays negative)."""
    base = static.env_base(partitions)
    if not base.any():
        return index
    return np.add(index, base[:, None, None, None], dtype=np.float32)


def onehot(index, block, partitions=static.BLOCK):
    """``(128, G, rows, 128)``: 1.0 where the item's slot equals ``128 * block + j``, else 0.0."""
    index = _shifted(_physical(index, 'index', 1), partitions)
    return (index == (static.BLOCK * block + _LANES)).astype(np.float32)


def gather(nodes, index, schedule=None, partitions=static.BLOCK):
    """Each item reads the source item at its slot: ``out[item] = nodes[index[item]]``.

    ``nodes`` ``(128, G, source_rows, width)``, ``index`` ``(128, G, rows, 1)``. Returns ``(128, G, rows, width)``.
    For item block ``t`` the source blocks ``schedule[t]`` are visited in order (default: all, ascending). An item
    whose slot is ``NONE``, outside the source tile or in a block its schedule leaves out reads 0.
    """
    nodes = _physical(nodes, 'nodes')
    index = _shifted(_physical(index, 'index', 1), partitions)
    groups, source_rows, width = nodes.shape[1:]
    if index.shape[1] != groups:
        raise ValueError(f'index has {index.shape[1]} groups, nodes {groups}')
    if width > static.PSUM_BANK_FLOATS:
        raise ValueError(f'width {width} is above {static.PSUM_BANK_FLOATS}')
    rows = index.shape[2]
    schedule = static.check_schedule(schedule, rows, source_rows)
    out = np.zeros((static.BLOCK, groups, rows, width), np.float32)
    for g in range(groups):
        for target, sources in enumerate(schedule):
            total = None
            for source in sources:
                hot = (index[:, g, target, 0][:, None] == static.BLOCK * source + _LANES).astype(np.float32)
                partial = _matmul(hot.T, nodes[:, g, source, :])
                total = partial if total is None else np.add(total, partial, dtype=np.float32)
            if total is not None:
                out[:, g, target, :] = total
    return out


def scatter(dst, terms, schedule=None, add=False, partitions=static.BLOCK):
    """Each item adds its value into the target item at its slot.

    ``dst`` ``(128, G, rows, width)`` gives the shape and, with ``add``, the values added to. ``terms`` is a
    sequence of ``(items, index)``: ``items`` ``(128, G, item_rows, width)`` and ``index``
    ``(128, G, item_rows, 1)``; every term has the same item row count. For target block ``t`` the item blocks
    ``schedule[t]`` are visited in order for each term in turn (default: all, ascending). Returns a new array:
    the PSUM total of every target block, written over ``dst`` (``add=False``, 0 for a block with an empty
    schedule) or added to it (``add=True``, unchanged for an empty schedule).
    """
    dst = _physical(dst, 'dst')
    groups, rows, width = dst.shape[1:]
    if width > static.PSUM_BANK_FLOATS:
        raise ValueError(f'width {width} is above {static.PSUM_BANK_FLOATS}')
    terms = tuple((_physical(items, 'items', width), _shifted(_physical(index, 'index', 1), partitions))
                  for items, index in terms)
    if not terms:
        raise ValueError('scatter needs at least one term')
    item_rows = terms[0][0].shape[2]
    for items, index in terms:
        if items.shape[1] != groups or index.shape[1] != groups or items.shape[2] != item_rows \
                or index.shape[2] != item_rows:
            raise ValueError('every term needs the groups of dst and the item rows of the first term')
    schedule = static.check_schedule(schedule, rows, item_rows)
    out = dst.copy() if add else np.zeros_like(dst)
    for g in range(groups):
        for target, sources in enumerate(schedule):
            total = None
            for items, index in terms:
                for source in sources:
                    hot = (index[:, g, source, 0][:, None] == static.BLOCK * target + _LANES).astype(np.float32)
                    partial = _matmul(hot, items[:, g, source, :])
                    total = partial if total is None else np.add(total, partial, dtype=np.float32)
            if total is None:
                continue
            out[:, g, target, :] = np.add(out[:, g, target, :], total, dtype=np.float32) if add else total
    return out


def clean(values):
    """``(clean, bad)``: non-finite entries set to 0 (others bit for bit), and per item 1.0 when any was non-finite.

    ``values`` ``(128, G, rows, width)``; ``bad`` is ``(128, G, rows, 1)``.
    """
    values = _physical(values, 'values')
    finite = np.isfinite(values)
    cleaned = np.where(finite, values, np.float32(0)).astype(np.float32)
    bad = (~finite).any(axis=3, keepdims=True).astype(np.float32)
    return cleaned, bad


def partition_or(flag, partitions):
    """``(128, G, 1, 1)``: 1.0 on every partition of an environment when any of its flags, on any row, is set.

    ``flag`` ``(128, G, rows, 1)`` of 0.0 / 1.0; ``partitions`` (divides 128) is the partition count of one
    environment, so partitions ``e*P .. e*P + P - 1`` form environment ``e`` of each group.
    """
    flag = _physical(flag, 'flag', 1)
    size = static.check_partitions(partitions)
    rows_any = flag.max(axis=(2, 3))                                     # (128, G)
    envs = rows_any.reshape(static.BLOCK // size, size, flag.shape[1]).sum(axis=1, dtype=np.float32)
    counts = np.repeat(envs, size, axis=0)                               # (128, G)
    return (counts >= 0.5).astype(np.float32)[:, :, None, None]
