"""The wide layout of one FEM mesh over P partitions, its exchange schedules, and a NumPy host model of it.

Today's FEM kernels keep one environment in one SBUF partition. For a mesh that does not fit, the wide path
(design note ``docs/design/device-scene-size.md``, section 5, steps 7 to 9) spreads one environment over ``P``
partitions (``P = 128``: one environment per core). This module is step 7: where each element and node sits,
and which blocks the element-to-node gather and the node-to-element scatter visit. It is host only (NumPy, no
device toolchain). Only the wide path calls it (the step-8 stages in ``fem_resident``, with the default mesh
order); a mesh that fits one partition keeps today's kernels and never reaches it.

Mesh ordering
-------------
The exchange works block by block: a block is one row of a tile, the 128 partitions of that row, and every
pair of an element block and a node block that share a corner costs one matmul. So the elements are sorted by
the ranks of their nodes, smallest rank first (``element_ordering``), and the node ranks come from one of two
numberings (``build(order=...)``):

- ``"nodes"``: the mesh's own node numbering. The voxel mesher numbers nodes x-major, which is already local.
- ``"rcm"``: reverse Cuthill-McKee (``node_ordering``: breadth-first from a peripheral node), for meshes from a
  file or a mesher whose numbering is not local.
- ``"auto"`` builds both and keeps the one with fewer matrix-engine ops (``exchange_counts``), ``"nodes"`` on
  a tie.
- ``"none"`` (default) keeps the mesh order of elements and nodes: wide element ``k`` is mesh element ``k``.

Element ``k`` of the wide order is mesh element ``tet_order[k]``; node ``k`` is mesh node ``node_order[k]``.
The ordering changes only which blocks meet, never a value: the host model takes and returns arrays in mesh
order.

Which order a kernel may use: ``tets``, ``corners``, the schedules and :func:`index_tile` are all in wide
numbering. The runtime stores a wide field in the order it is given (``runtime.layout.Placement.spread``), so
with the default ``"none"`` the fields stay in mesh order and nothing else changes. With any other order every
per-element and per-node field the kernel reads or writes next to these tables must be stored in wide order:
:func:`to_wide` before upload, :func:`from_wide` after read. Mixing a reordered layout with fields in mesh order
reads the wrong nodes, and :func:`check` cannot see it (every corner is still covered exactly once).

Chunk map
---------
Element ``k`` (wide order) of environment ``e`` sits at partition ``e*P + k % P``, row ``k // P``; so does
node ``k``. That is the ``"wide"`` layout of ``runtime.layout.Placement(P, "wide")`` and the slot layout of
``runtime.exchange_ops.static``. The element tile has ``tet_rows = ceil(T / P)`` rows, the node tile
``node_rows = ceil(N / P)``. ``chunk_map`` gives the partition and row of every mesh element and node.

Index table and schedules
-------------------------
``corners`` ``(T, 4)`` holds, per wide element and corner, the local slot of the corner's node (the slot in
environment 0, ``static.index_table``); the exchange ops add each partition's environment base on the device.
It is the value of a wide index field, padded with ``static.NONE`` (``FieldSpec.tile_fill=NONE``), and the
same in every environment and launch position. ``gather[j]`` is the gather schedule of corner ``j``: per
element block, the node blocks its corner ``j`` reads. ``scatter`` is the one schedule of the four corner
terms: per node block, the element blocks that add into it. With them, step 8 calls

    emit_gather(cx, corner_x.cols(3 * j, 3), node_x, corners.cols(j), layout.gather[j])      for j in 0..3
    emit_scatter(cx, node_f, [(corner_f.cols(3 * j, 3), corners.cols(j)) for j in range(4)], layout.scatter)

Every row of the element tile holds the same elements in every environment of a launch, so one schedule
serves all ``128 / P`` environments of a block. :func:`index_tile` is ``corners`` as the physical
``(128, tet_rows, 4)`` tile a launch loads. ``coverage`` and ``check`` replay the one-hot matrices of
these calls on the host and confirm that every tetrahedron corner is read once and added once, into its own
environment, and that padding items reach nothing.

Host model
----------
``gather`` and ``scatter`` run the whole wide layout on the host: they pack each launch's environments into
the physical tiles (copies of environment 0 pad the last launch, as the runtime does), run the exchange's
host models (``exchange_ops.reference``) with the schedules, and unpack. The gather is exact: it equals
``nodes[:, tets]``, signed zeros aside (a gathered ``-0.0`` comes back ``+0.0`` when another product of its
block is ``+0.0``, as on the matrix engine). The scatter adds in the matrix engine's block order instead of
mesh order, so it equals today's ``np.add.at`` node sums to float32 rounding, and exactly when the sums are
exact (small integers).
Values must be finite: with ``P < 128`` step 8 cleans every exchange source first (``emit_clean``).
"""

from typing import NamedTuple

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.exchange_ops import reference as exchange
from neuron_sim.runtime.exchange_ops import static

OPERATOR = Operator(
    name="fem_wide_layout",
    summary="Lay one FEM mesh out over P partitions: ordering, chunk map, corner gather and scatter schedules.",
    reference=("gather", "scatter"),
    kernel=(),
    static=("ORDERS", "FemWideLayout", "Coverage", "ExchangeCounts", "node_ordering", "element_ordering", "build",
            "chunk_map", "index_tile", "to_wide", "from_wide", "launches", "coverage", "check", "exchange_counts",
            "gather", "scatter"),
    host=(),
    device_entry=None,
    status="reference",
    internal=True,
)

_BLOCK = static.BLOCK
_EDGES = np.array([(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)])
_LANES = np.arange(_BLOCK)
_KINDS = ('element', 'node')
ORDERS = ('auto', 'nodes', 'rcm', 'none')
# Pseudo-peripheral search: at most this many breadth-first sweeps per connected component.
_SWEEPS = 8


class FemWideLayout(NamedTuple):
    """One mesh laid out over ``partitions`` partitions per environment (see the module docstring).

    ``tet_order`` ``(T,)`` and ``node_order`` ``(N,)``: the mesh element and node at each wide position.
    ``tet_rank`` and ``node_rank``: their inverses (the wide position of each mesh element and node).
    ``tets`` ``(T, 4)``: the wide elements in wide node numbers. ``corners`` ``(T, 4)`` float32: local slots of
    the corner nodes. ``gather``: four schedules, one per corner column. ``scatter``: the schedule of the four
    corner terms. Every array is read-only.

    ``tets``, ``corners`` and the schedules are in wide numbering. Unless ``tet_order`` and ``node_order`` are the
    identity (``build(order="none")``), every wide field used with them goes through :func:`to_wide` on upload
    and :func:`from_wide` on read (module docstring, "Which order a kernel may use").
    """

    partitions: int
    tet_order: np.ndarray
    node_order: np.ndarray
    tet_rank: np.ndarray
    node_rank: np.ndarray
    tets: np.ndarray
    corners: np.ndarray
    gather: tuple
    scatter: tuple

    @property
    def ntet(self):
        return len(self.tet_order)

    @property
    def nnode(self):
        return len(self.node_order)

    @property
    def tet_rows(self):
        """Rows (blocks) of the element tile."""
        return static.rows_for(self.ntet, self.partitions)

    @property
    def node_rows(self):
        """Rows (blocks) of the node tile."""
        return static.rows_for(self.nnode, self.partitions)

    @property
    def envs(self):
        """Environments in one launch: ``128 / P``."""
        return _BLOCK // self.partitions


class Coverage(NamedTuple):
    """What the one-hot matrices of the schedules reach, replayed on the host for one full launch.

    ``gather`` and ``scatter`` ``(envs, T, 4)`` int, mesh element order: how many times each corner of each
    environment of a launch is read from its node, and added into it. ``padding``: hits of padding items (rows
    past ``T``). ``foreign``: hits that land in a partition of another environment.
    """

    gather: np.ndarray
    scatter: np.ndarray
    padding: int
    foreign: int


class ExchangeCounts(NamedTuple):
    """Matrix-engine work of one gather of the four corners and one scatter of the four corner terms.

    ``gather``: matmuls of the four corner gathers (one ``nc_transpose`` each as well). ``scatter``: matmuls of
    the scatter. ``dense_gather`` and ``dense_scatter``: the same with no schedule (every block pair).
    """

    gather: int
    scatter: int
    dense_gather: int
    dense_scatter: int


def _readonly(array):
    array = np.ascontiguousarray(array)
    array.setflags(write=False)
    return array


def _tets(tets, nnode):
    tets = np.asarray(tets)
    if tets.ndim != 2 or tets.shape[1] != 4 or tets.dtype.kind not in 'iu':
        raise ValueError(f'expected integer tetrahedron indices (tet, 4), got {tets.dtype} {tets.shape}')
    if not len(tets):
        raise ValueError('the mesh has no tetrahedra')
    tets = tets.astype(np.int64)
    if nnode is None:
        nnode = int(tets.max()) + 1
    if isinstance(nnode, (bool, np.bool_)) or not isinstance(nnode, (int, np.integer)) or nnode < 1:
        raise ValueError(f'nnode must be a positive int, got {nnode!r}')
    if tets.min() < 0 or tets.max() >= nnode:
        raise IndexError('tetrahedron node index out of bounds')
    return tets, int(nnode)


def _adjacency(tets, nnode):
    """CSR node graph of the mesh edges: ``(start (N + 1,), neighbours)``, each node's neighbours ascending."""
    first = tets[:, _EDGES[:, 0]].ravel()
    second = tets[:, _EDGES[:, 1]].ravel()
    source = np.concatenate((first, second))
    target = np.concatenate((second, first))
    keep = source != target
    keys = np.unique(source[keep] * nnode + target[keep])
    start = np.searchsorted(keys // nnode, np.arange(nnode + 1))
    return start, keys % nnode


def _neighbours(nodes, start, neighbours):
    """The neighbours of every node of ``nodes``, concatenated (with repeats)."""
    count = start[nodes + 1] - start[nodes]
    total = int(count.sum())
    if not total:
        return np.zeros(0, np.int64)
    offset = np.repeat(start[nodes] - np.concatenate(([0], np.cumsum(count)[:-1])), count)
    return neighbours[offset + np.arange(total)]


def _last_level(root, start, neighbours, nnode):
    """``(depth, nodes of the last level)`` of a breadth-first sweep from ``root``."""
    seen = np.zeros(nnode, bool)
    seen[root] = True
    frontier = np.array([root])
    depth = 0
    while True:
        near = np.unique(_neighbours(frontier, start, neighbours))
        near = near[~seen[near]]
        if not near.size:
            return depth, frontier
        seen[near] = True
        frontier = near
        depth += 1


def _peripheral(seed, start, neighbours, degree, nnode):
    """A pseudo-peripheral node of ``seed``'s component (George and Liu): sweep to the far end and back."""
    root = seed
    depth, last = _last_level(root, start, neighbours, nnode)
    for _ in range(_SWEEPS):
        candidate = int(last[np.lexsort((last, degree[last]))[0]])
        far, far_last = _last_level(candidate, start, neighbours, nnode)
        if far <= depth:
            break
        root, depth, last = candidate, far, far_last
    return root


def node_ordering(tets, nnode=None):
    """Reverse Cuthill-McKee order of the mesh nodes: ``order[k]`` is the mesh node at wide position ``k``.

    Each connected component (nodes no tetrahedron uses are components of their own) starts from a
    pseudo-peripheral node of least degree; neighbours join in order of degree, then number. Deterministic.
    """
    tets, nnode = _tets(tets, nnode)
    start, neighbours = _adjacency(tets, nnode)
    degree = np.diff(start)
    seen = np.zeros(nnode, bool)
    order = []
    for seed in np.lexsort((np.arange(nnode), degree)).tolist():
        if seen[seed]:
            continue
        root = _peripheral(seed, start, neighbours, degree, nnode)
        seen[root] = True
        queue = [root]
        head = 0
        while head < len(queue):
            node = queue[head]
            head += 1
            near = neighbours[start[node]:start[node + 1]]
            near = near[~seen[near]]
            if near.size:
                near = near[np.lexsort((near, degree[near]))]
                seen[near] = True
                queue.extend(near.tolist())
        order.extend(queue)
    return np.asarray(order[::-1], np.int64)


def element_ordering(tets, node_rank):
    """The element order of the wide layout: by the smallest wide rank of the four nodes, then the largest,
    then the mesh number. ``node_rank[n]`` is the wide position of mesh node ``n``."""
    tets = np.asarray(tets, np.int64)
    ranks = np.asarray(node_rank, np.int64)[tets]
    return np.lexsort((np.arange(len(tets)), ranks.max(axis=1), ranks.min(axis=1))).astype(np.int64)


def _inverse(order):
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    return rank


def _table(corners, partitions, envs=1):
    """The physical ``(128, 1, rows, 4)`` index tile of a launch: the corner table in positions ``0 .. envs-1``.

    Positions from ``envs`` on hold ``NONE``."""
    rows = static.rows_for(len(corners), partitions)
    tile = np.full((_BLOCK, 1, rows, 4), static.NONE, np.float32)
    for position in range(envs):
        static.pack(corners, partitions, position, out=tile[:, 0])
    return tile


def _layout(tets, nnode, partitions, node_order, tet_order):
    node_rank = _inverse(node_order)
    wide = node_rank[tets[tet_order]]
    corners = static.index_table(wide, partitions)
    table = _table(corners, partitions)[:, 0]
    node_rows = static.rows_for(nnode, partitions)
    gather_schedules = tuple(static.gather_schedule(table[:, :, j:j + 1], node_rows) for j in range(4))
    scatter_schedule = static.scatter_schedule(table, node_rows)
    return FemWideLayout(partitions, _readonly(tet_order), _readonly(node_order), _readonly(_inverse(tet_order)),
                         _readonly(node_rank), _readonly(wide), _readonly(corners), gather_schedules,
                         scatter_schedule)


def _ordered(tets, nnode, partitions, node_order):
    return _layout(tets, nnode, partitions, node_order, element_ordering(tets, _inverse(node_order)))


def _cost(layout):
    """Matrix-engine ops of one exchange of the four corners each way: a gather matmul comes with a transpose."""
    counts = exchange_counts(layout)
    return 2 * counts.gather + counts.scatter


def build(tets, nnode=None, partitions=_BLOCK, order='none'):
    """The wide layout of a mesh ``tets`` ``(T, 4)`` of ``nnode`` nodes (default: the largest index + 1).

    ``partitions`` (P) divides 128. ``order`` is one of :data:`ORDERS` (see the module docstring). The default
    ``"none"`` keeps the mesh order, so the layout pairs with fields stored in mesh order. Any other order
    renumbers elements and nodes: the fields must then be stored in wide order (:func:`to_wide`,
    :func:`from_wide`). Raises ValueError or IndexError on a bad mesh, P or order.
    """
    partitions = static.check_partitions(partitions)
    if order not in ORDERS:
        raise ValueError(f'order must be one of {ORDERS}, got {order!r}')
    tets, nnode = _tets(tets, nnode)
    identity = np.arange(nnode, dtype=np.int64)
    if order == 'none':
        return _layout(tets, nnode, partitions, identity, np.arange(len(tets), dtype=np.int64))
    if order == 'nodes':
        return _ordered(tets, nnode, partitions, identity)
    rcm = _ordered(tets, nnode, partitions, node_ordering(tets, nnode))
    if order == 'rcm':
        return rcm
    mesh = _ordered(tets, nnode, partitions, identity)
    return rcm if _cost(rcm) < _cost(mesh) else mesh


def chunk_map(layout, env=0):
    """``(elements (T, 2), nodes (N, 2))``: the partition and row of every mesh element and node, in mesh
    order, for launch position ``env`` (``0 <= env < 128 / P``)."""
    def where(count, rank):
        slot = static.slots(count, layout.partitions, env)[rank]
        return np.stack((slot % _BLOCK, slot // _BLOCK), axis=1)

    return where(layout.ntet, layout.tet_rank), where(layout.nnode, layout.node_rank)


def index_tile(layout, envs=None):
    """``(128, tet_rows, 4)`` float32: ``layout.corners`` as the physical index tile of one launch, the value of
    the wide index field in launch positions ``0 .. envs-1`` (default: all ``128 / P``) and ``NONE`` elsewhere.

    It equals ``runtime.layout.Placement(P, "wide", static.NONE).spread`` of the corner table repeated for every
    environment, and is the same in every launch. In wide numbering: see :class:`FemWideLayout`.
    """
    envs = layout.envs if envs is None else envs
    if isinstance(envs, (bool, np.bool_)) or not isinstance(envs, (int, np.integer)) or not 0 <= envs <= layout.envs:
        raise ValueError(f'envs must be an int in 0..{layout.envs}, got {envs!r}')
    return _table(layout.corners, layout.partitions, int(envs))[:, 0]


def _order(layout, kind):
    if kind not in _KINDS:
        raise ValueError(f'kind must be one of {_KINDS}, got {kind!r}')
    return layout.tet_order if kind == 'element' else layout.node_order


def to_wide(layout, values, kind):
    """``values`` ``(nenv, count, ...)`` in mesh order, as ``(nenv, count, ...)`` in wide order.

    ``kind`` is ``'element'`` (count = T) or ``'node'`` (count = N).
    """
    order = _order(layout, kind)
    values = np.asarray(values)
    if values.ndim < 2 or values.shape[1] != len(order):
        raise ValueError(f'expected (nenv, {len(order)}, ...) {kind} values, got shape {values.shape}')
    return values[:, order]


def from_wide(layout, values, kind):
    """Undo :func:`to_wide`: ``(nenv, count, ...)`` in wide order, as mesh order."""
    order = _order(layout, kind)
    values = np.asarray(values)
    if values.ndim < 2 or values.shape[1] != len(order):
        raise ValueError(f'expected (nenv, {len(order)}, ...) {kind} values, got shape {values.shape}')
    out = np.empty_like(values)
    out[:, order] = values
    return out


def launches(nenv, partitions=_BLOCK):
    """The environments of each launch, ``128 / P`` per launch, environment ``i`` at position ``i % (128 / P)``;
    copies of environment 0 pad the last launch, as the runtime pads it."""
    envs = _BLOCK // static.check_partitions(partitions)
    if isinstance(nenv, (bool, np.bool_)) or not isinstance(nenv, (int, np.integer)) or nenv < 1:
        raise ValueError(f'nenv must be a positive int, got {nenv!r}')
    nenv = int(nenv)
    return tuple(tuple(env if env < nenv else 0 for env in range(first, first + envs))
                 for first in range(0, nenv, envs))


def coverage(layout):
    """Replay the one-hot matrices of the four corner gathers and of the scatter for one full launch.

    Every position of the launch holds the corner table, as the runtime stores it. The one-hot is
    ``exchange_ops.reference.onehot``: local slot plus the environment base. Returns a :class:`Coverage`.
    """
    P, envs = layout.partitions, layout.envs
    T = layout.ntet
    table = _table(layout.corners, P, envs)
    rows = layout.tet_rows
    owner = _LANES // P                                             # environment of each partition
    gathered = np.zeros((_BLOCK, rows, 4), np.int64)
    added = np.zeros((_BLOCK, rows, 4), np.int64)
    foreign = 0

    def hits(item_row, j, block):
        nonlocal foreign
        hot = exchange.onehot(table[:, :, item_row:item_row + 1, j:j + 1], block, P)[:, 0, 0]   # (128, 128)
        foreign += int((hot * (owner[:, None] != owner[None, :])).sum())
        return hot.sum(axis=1).astype(np.int64)

    for j in range(4):
        for item_row, blocks in enumerate(layout.gather[j]):
            for block in blocks:
                gathered[:, item_row, j] += hits(item_row, j, block)
    for block, item_rows in enumerate(layout.scatter):
        for item_row in item_rows:
            for j in range(4):
                added[:, item_row, j] += hits(item_row, j, block)
    live = np.zeros((_BLOCK, rows), bool)
    per_env = [np.stack([static.unpack(counts, T, P, env)[layout.tet_rank] for env in range(envs)])
               for counts in (gathered, added)]
    for env in range(envs):
        where = static.slots(T, P, env)
        live[where % _BLOCK, where // _BLOCK] = True
    padding = int(gathered[~live].sum() + added[~live].sum())
    return Coverage(per_env[0], per_env[1], padding, foreign)


def check(layout):
    """Return ``layout`` when every corner is read once and added once, into its own environment, and padding
    items reach nothing; else raise ValueError naming what is wrong."""
    seen = coverage(layout)
    for name, counts in (('gathered', seen.gather), ('scattered', seen.scatter)):
        if (counts != 1).any():
            env, tet, corner = np.argwhere(counts != 1)[0].tolist()
            raise ValueError(f'corner {corner} of tetrahedron {tet} (launch position {env}) is {name} '
                             f'{int(counts[env, tet, corner])} times, expected once')
    if seen.padding:
        raise ValueError(f'padding items reach {seen.padding} nodes; their index must be NONE')
    if seen.foreign:
        raise ValueError(f'{seen.foreign} one-hot entries cross into another environment')
    return layout


def exchange_counts(layout):
    """The :class:`ExchangeCounts` of the layout's schedules (per group and launch)."""
    gather_count = sum(len(blocks) for schedule in layout.gather for blocks in schedule)
    scatter_count = 4 * sum(len(blocks) for blocks in layout.scatter)
    dense = layout.tet_rows * layout.node_rows
    return ExchangeCounts(gather_count, scatter_count, 4 * dense, 4 * dense)


def _floats(values, shape, name):
    values = np.asarray(values)
    if values.dtype.kind != 'f' or values.ndim != len(shape) + 2 or values.shape[1:-1] != shape:
        raise ValueError(f'{name} must be float (nenv, {", ".join(map(str, shape))}, width), got '
                         f'{values.dtype} {values.shape}')
    if not np.isfinite(values).all():
        raise ValueError(f'{name} must be finite: clean exchange sources first')
    return values.astype(np.float32)


def _columns(width):
    return [(low, min(low + static.PSUM_BANK_FLOATS, width)) for low in range(0, width, static.PSUM_BANK_FLOATS)]


def gather(layout, nodes):
    """Host model of the four corner gathers: ``nodes`` ``(nenv, N, width)`` float in mesh order gives
    ``(nenv, T, 4, width)`` float32 corner values in mesh order, equal to ``nodes[:, tets]`` (signed zeros
    aside: a ``-0.0`` node value can come back ``+0.0``, as on the matrix engine; see the module docstring).

    Per launch: the node values and the corner table are packed into their physical tiles, every corner column
    is gathered with ``exchange_ops.reference.gather`` and its schedule (widths above 512 in column slices, as
    the kernel splits them), and the launch's own environments are unpacked.
    """
    P, T = layout.partitions, layout.ntet
    nodes = _floats(nodes, (layout.nnode,), 'nodes')
    nenv, _, width = nodes.shape
    wide = to_wide(layout, nodes, 'node')
    out = np.empty((nenv, T, 4, width), np.float32)
    table = _table(layout.corners, P, layout.envs)          # every launch is full (padded): the same table
    for first, batch in zip(range(0, nenv, layout.envs), launches(nenv, P), strict=True):
        node_tile = np.zeros((_BLOCK, 1, layout.node_rows, width), np.float32)
        for position, env in enumerate(batch):
            static.pack(wide[env], P, position, out=node_tile[:, 0])
        for j in range(4):
            for low, high in _columns(width):
                got = exchange.gather(node_tile[..., low:high], table[..., j:j + 1], layout.gather[j], P)
                for position in range(min(layout.envs, nenv - first)):
                    out[first + position, layout.tet_order, j, low:high] = static.unpack(got[:, 0], T, P, position)
    return out


def scatter(layout, corners):
    """Host model of the corner scatter: ``corners`` ``(nenv, T, 4, width)`` float in mesh order gives the node
    sums ``(nenv, N, width)`` float32 in mesh order, like today's ``np.add.at`` over ``tets``.

    Per launch: the corner values are packed as one ``(T, 4 * width)`` element field, as the kernel holds them,
    and the four corner terms are scattered with ``exchange_ops.reference.scatter`` and the layout's schedule
    into a zeroed node tile; sums follow the matrix engine's order, so they agree with ``np.add.at`` to float32
    rounding.
    """
    P, T, N = layout.partitions, layout.ntet, layout.nnode
    corners = _floats(corners, (T, 4), 'corners')
    nenv, width = corners.shape[0], corners.shape[-1]
    wide = to_wide(layout, corners, 'element').reshape(nenv, T, 4 * width)
    out = np.empty((nenv, N, width), np.float32)
    table = _table(layout.corners, P, layout.envs)          # every launch is full (padded): the same table
    for first, batch in zip(range(0, nenv, layout.envs), launches(nenv, P), strict=True):
        items = np.zeros((_BLOCK, 1, layout.tet_rows, 4 * width), np.float32)
        for position, env in enumerate(batch):
            static.pack(wide[env], P, position, out=items[:, 0])
        for low, high in _columns(width):
            terms = [(items[..., j * width + low:j * width + high], table[..., j:j + 1]) for j in range(4)]
            dst = np.zeros((_BLOCK, 1, layout.node_rows, high - low), np.float32)
            got = exchange.scatter(dst, terms, layout.scatter, add=False, partitions=P)
            for position in range(min(layout.envs, nenv - first)):
                out[first + position, layout.node_order, low:high] = static.unpack(got[:, 0], N, P, position)
    return out
