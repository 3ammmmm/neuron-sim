"""Brick and bucket plan of the wide MPM step: which bricks to cut the grid into, and where each particle belongs.

The layout is the wide step's, defined in ``mpm_wide_step.static`` and summed up here. One environment is spread
over ``P`` partitions in the ``"wide"`` layout: particle slot ``k`` and grid node ``f`` (z fastest) sit in
partition ``k % P`` (``f % P``) of the environment, row ``k // P`` (``f // P``). At P = 128 every partition of a
core holds a share of one scene.

- Bricks. Brick ``b`` is home to the nodes ``b * rows * P`` to ``(b + 1) * rows * P - 1`` (``home_nodes``): the
  bricks assign the node rows, and so the grid, to the partitions in runs of ``rows`` rows. Every node has one
  home. Brick ``b`` exchanges with the nodes of its window (``window_nodes``): its home, ``lead`` rows below it
  and the rows above it that the stencil of a particle based in the home, or ``drift`` cells past it, reaches.
- Buckets. The particle slots are cut into one bucket of ``capacity`` slots per brick, in brick order: slot ``k``
  is in bucket ``k // capacity`` (``slot_buckets``). The step's port order is the slot order, so the topology
  owner keeps its particles in it: a particle belongs in the bucket of its home brick, the home of its base node
  (``homes``; the lowest of its eight stencil nodes), and empty slots hold invalid particles.
- Strays. An active particle with a stencil node outside the window of its slot's bucket is a stray (``strays``,
  the ``abnormal`` flag of the wide step): its exchange with those nodes is lost, so the host moves it before the
  next step (``host.rebucket``).

``plan_bricks`` picks ``rows`` and the bucket capacity for a set of particles: the fewest matrix-engine blocks
per step, with room for the particles to move. The builder that chooses the wide step stores the result in the
model (``mpm_wide_step.static.of`` reads it back).

A wide step that keeps its own bucket order (``mpm_rebucket``) is sized by ``rebucket_bytes`` (SBUF bytes per
partition, a bound on its peak) and ``rebucket_instructions`` (exchange instructions in the program and per step,
counted as the exchange emitters count them); ``plan_rebucket`` picks the brick rows of the fewest instructions
within the limits. ``scene.build`` ranks its brick plans the same way (``build_mpm._brick_plans``) for a scene
that fits neither one partition nor one brick.

Host only: NumPy, no device toolchain.
"""

import numpy as np

from neuron_sim.mpm.core.mpm_wide_step import static as wide
from neuron_sim.runtime.exchange_ops import static as exchange

BLOCK = exchange.BLOCK
# Share of extra slots per bucket above the most active particles any brick is home to when planned.
SLACK = 0.25


def homes(node_index, active, bricks):
    """``(..., n)`` int64: the home brick of each active particle (that of its base node ``node_index[..., 0]``),
    -1 for an inactive one. ``node_index`` ``(..., n, 8)`` is the step's stencil; ``active`` ``(..., n)``."""
    base = np.asarray(node_index)[..., 0].astype(np.int64)
    return np.where(np.asarray(active, bool), base // (bricks.rows * bricks.partitions), -1)


def slot_buckets(bricks):
    """``(nparticle,)`` int64: the bucket (brick) of each particle slot."""
    return np.arange(bricks.nparticle, dtype=np.int64) // max(bricks.capacity, 1)


def home_nodes(bricks):
    """``(count, 2)`` int64: per brick the first node it is home to and one past its last."""
    size = bricks.rows * bricks.partitions
    first = np.arange(bricks.count, dtype=np.int64) * size
    return np.stack([np.minimum(first, bricks.nnode), np.minimum(first + size, bricks.nnode)], axis=-1)


def window_nodes(bricks):
    """``(count, 2)`` int64: per brick the first node of its window and one past its last, within the grid.

    The window of brick ``b`` is the padded node rows ``b * rows`` to ``b * rows + window - 1``, the node rows
    ``b * rows - lead`` on; a node in a row of the window is in the window, whatever its partition.
    """
    first = np.arange(bricks.count, dtype=np.int64) * bricks.rows - bricks.lead
    nodes = np.stack([first, first + bricks.window], axis=-1) * bricks.partitions
    return np.clip(nodes, 0, bricks.nnode)


def inside(node_index, neighbor_valid, bucket, bricks):
    """``(..., n)`` bool: every valid stencil node of each particle is in the window of brick ``bucket``.

    ``node_index`` and ``neighbor_valid`` ``(..., n, 8)``; ``bucket`` broadcasts to ``(..., n)``.
    """
    node = np.asarray(node_index, np.int64)
    bounds = window_nodes(bricks)[np.asarray(bucket, np.int64)]
    within = (node >= bounds[..., :1]) & (node < bounds[..., 1:])
    return (within | ~np.asarray(neighbor_valid, bool)).all(axis=-1)


def strays(node_index, active, bricks):
    """``(..., n)`` bool: the active particles with a stencil node outside the window of their slot's bucket.

    ``node_index`` ``(..., n, 8)`` and ``active`` ``(..., n)`` in slot order; ``n`` is ``bricks.nparticle``. This
    is ``mpm_wide_step.static.stray`` for a stencil computed on the host.
    """
    active = np.asarray(active, bool)
    return active & ~inside(node_index, active[..., None], slot_buckets(bricks), bricks)


def _candidates(node_rows):
    """Row counts worth trying: for each brick count, the fewest rows that give it."""
    return sorted({-(-node_rows // count) for count in range(1, node_rows + 1)})


def plan_bricks(grid_shape, node_index, active, partitions=BLOCK, drift=wide.DEFAULT_DRIFT, rows=None,
                slack=SLACK):
    """The ``mpm_wide_step.static.Bricks`` that serves the particles with stencils ``node_index`` at least cost.

    ``node_index`` ``(..., n, 8)`` and ``active`` ``(..., n)``: the particles of every environment the plan must
    serve, ``n`` per environment, any order. For each ``rows`` (``rows`` given: that one), the bucket capacity is
    the most active particles a brick is home to in any environment, plus ``slack``, rounded up to whole rows of
    ``P`` and large enough that the buckets hold all ``n`` particles; one brick holds them all as they are. The
    cost is the matrix-engine blocks of one exchange per stencil node, ``count * window * particle_rows``; ties go
    to fewer slots, then to fewer rows. Raises ValueError on a ``rows`` that is not an integer of at least 1, or a
    negative ``slack``.
    """
    shape = tuple(int(size) for size in grid_shape)
    partitions = exchange.check_partitions(partitions)
    node_index = np.asarray(node_index, np.int64)
    active = np.asarray(active, bool)
    if node_index.shape != (*active.shape, 8) or active.ndim < 1:
        raise ValueError(f'expected node_index (..., n, 8) and active (..., n), got {node_index.shape} and '
                         f'{active.shape}')
    if slack < 0:
        raise ValueError(f'slack must be at least 0, got {slack!r}')
    if rows is not None:
        if isinstance(rows, (bool, np.bool_)) or int(rows) != rows or rows < 1:
            raise ValueError(f'rows must be an integer of at least 1, got {rows!r}')
        rows = int(rows)
    count_all = active.shape[-1]
    base = node_index[..., 0][active].reshape(-1)
    environments = np.broadcast_to(np.arange(int(np.prod(active.shape[:-1]))).reshape(active.shape[:-1] + (1,)),
                                   active.shape)[active]
    node_rows = -(-int(np.prod(shape)) // partitions)
    best = None
    for trial in ([rows] if rows is not None else _candidates(node_rows)):
        count = -(-node_rows // min(trial, node_rows))
        if count == 1:
            plan = wide.bricks(shape, count_all, partitions, trial, drift)
        else:
            per = np.zeros((environments.max(initial=0) + 1, count), np.int64)
            np.add.at(per, (environments, base // (trial * partitions)), 1)
            most = int(np.ceil(per.max(initial=0) * (1 + slack)))
            capacity = partitions * max(-(-most // partitions), -(-count_all // (count * partitions)), 1)
            plan = wide.bricks(shape, count * capacity, partitions, trial, drift)
        key = (plan.count * plan.window * plan.particle_rows, plan.nparticle, plan.rows)
        if best is None or key < best[0]:
            best = key, plan
    return best[1]


def check_bricks(bricks):
    """Raise ValueError unless the bricks' homes cover every node exactly once and every home lies in its brick's
    window."""
    home, window = home_nodes(bricks), window_nodes(bricks)
    owners = np.zeros(bricks.nnode, np.int64)
    for first, last in home.tolist():
        owners[first:last] += 1
    if (owners != 1).any():
        raise ValueError(f'{int((owners != 1).sum())} nodes do not have exactly one home brick')
    if ((home[:, 0] < window[:, 0]) | (home[:, 1] > window[:, 1]))[home[:, 1] > home[:, 0]].any():
        raise ValueError('a brick is home to nodes outside its window')


def check_order(order, nparticle):
    """Return ``order`` as an int64 array ``(..., nparticle)`` when each of its rows is a permutation, else raise
    ValueError. Slot ``k`` of a reordered environment holds the particle of slot ``order[..., k]``."""
    order = np.asarray(order)
    if order.dtype.kind not in 'iu' or order.shape[-1:] != (nparticle,):
        raise ValueError(f'an order is integers (..., {nparticle}), got {order.dtype} {order.shape}')
    order = order.astype(np.int64)
    if not (np.sort(order, axis=-1) == np.arange(nparticle)).all():
        raise ValueError('an order must be a permutation of the particle slots')
    return order


def _chunks(rows):
    return -(-rows // exchange.PSUM_BANK_FLOATS)


def rebucket_instructions(bricks, nplane):
    """``(program, step)``: exchange instructions of the wide step with re-bucketing (``bricks.rebucketed``), in
    the program (each brick loop's body once) and in one step (every brick).

    Counted as the emitters of ``runtime.exchange_ops`` count them: per (target block, source block) pair of a
    gather a one-hot, a transpose, a PSUM copy and a matmul; per (target block, term, item block) of a scatter a
    one-hot and a matmul; per op an iota, per target block a copy, with P < 128 the base column; per clean five.
    Per brick: the pairing (two prefix counts, two scatters and two gathers over the bucket and the ``band``
    buckets around it), the move (one gather over the band, eleven cleans), the transfer to the grid (eight
    scatter terms over the window) and from it (eight gathers over the window); once per step the lattice nodes,
    the reactions and the clean of the node velocities. About ``count * particle_rows * (48 * window + 12 *
    band_rows)``.
    """
    shift = int(bricks.partitions < BLOCK)
    clean = 5

    def gather(rows, pairs):
        return 1 + 4 * pairs + rows + 2 * shift

    def scatter(terms, pairs, filled):
        return 1 + 2 * terms * pairs + filled + 2 * shift

    def rank(rows):
        return 3 + 4 * _chunks(rows) + 2 * rows

    r, band, window = bricks.particle_rows, bricks.band_rows, bricks.window
    pairs = (rank(band) + rank(r) + scatter(1, r * r, r) + scatter(1, r * band, r) + gather(band, band * r)
             + gather(r, r * r))
    move = 11 * clean + gather(r, r * band)
    to_grid = clean + scatter(8, window * r, window)
    from_grid = 8 * gather(r, r * window)
    once = 5 * (clean + gather(1, 1)) + int(nplane) * (clean + scatter(1, 1, 1) + gather(1, 1)) + clean
    body = pairs + move + to_grid + from_grid
    return once + body, once + bricks.count * body


# Words per partition of the step's fixed tiles: the lattice nodes, the 128-wide exchange scratch (iota, one-hot,
# stationary, the prefix-count matrices) and the PSUM-wide totals of the prefix count.
_FIXED_WORDS = 4096
# The nc_transpose identity of the exchange gathers (``exchange_ops.kernel.IDENTITY_BYTES``).
_IDENTITY_BYTES = BLOCK * 4


def rebucket_bytes(bricks, nplane):
    """SBUF bytes per partition the wide step with re-bucketing needs, a bound on its peak, the identity of the
    gathers included.

    The step keeps whole, per particle: position, velocity, deformation gradient, mass, reference volume, the two
    Lame moduli and the validity (20 words), the stencil (48 words), its window slots (8) and ``abnormal``; per
    node row the grid and boundary fields; and, inside each brick loop, one bucket's working set and the window's
    node rows. Per stage this counts every tile that may be live at once, the loop bodies' scratch twice, so the
    kernel's first-fit peak (``live_peak`` of the build) stays below it.
    """
    R = bricks.count * bricks.particle_rows
    r, band, window = bricks.particle_rows, bricks.band_rows, bricks.window
    padded, nodes, stack = bricks.padded_rows, bricks.node_rows, bricks.padded_particle_rows
    planes = 16 * int(nplane)
    homes = 18 * R
    pairs = 7 * R + 3 * stack + 2 * (3 * band + 2 * r) + 12 * band + 4 * r
    move = 33 * stack + 36 * R + 33 * band + 22 * r + 2 * (63 * band + 56 * r)
    stencil = 88 * R
    to_grid = 77 * R + 8 * padded + 8 * window + 66 * r + 624 * r
    grid = 73 * R + 64 * nodes + planes
    from_grid = 73 * R + 3 * nodes + 8 * padded + 4 * window + 57 * r + 354 * r
    peak = max(homes, pairs, move, stencil, to_grid, grid, from_grid)
    return 4 * (peak + _FIXED_WORDS + planes) + _IDENTITY_BYTES


def plan_rebucket(grid_shape, node_index, active, nplane, capacity, program_limit, step_limit=None,
                  partitions=BLOCK, drift=wide.DEFAULT_DRIFT, slack=SLACK):
    """The bricks of a wide step with re-bucketing for these particles, or None when none fits.

    For each brick row count with more than one brick (one brick is the wide step without re-bucketing),
    :func:`plan_bricks` sizes the buckets for the particles (``node_index`` and ``active`` as there); the plan
    fits when :func:`rebucket_bytes` is at most ``capacity`` (bytes per partition) and the program and step counts
    of :func:`rebucket_instructions` at most ``program_limit`` and ``step_limit`` (None: no step limit). Returns
    the fitting ``mpm_wide_step.static.Bricks`` (with ``rebucket``) of the fewest instructions per step, then the
    fewest bytes.
    """
    shape = tuple(int(size) for size in grid_shape)
    partitions = exchange.check_partitions(partitions)
    node_rows = -(-int(np.prod(shape)) // partitions)
    best = None
    for trial in _candidates(node_rows):
        if -(-node_rows // trial) == 1:
            continue
        sized = plan_bricks(shape, node_index, active, partitions, drift, trial, slack)
        plan = wide.bricks(shape, sized.nparticle, partitions, sized.rows, drift, rebucket=True)
        need = rebucket_bytes(plan, nplane)
        program, steps = rebucket_instructions(plan, nplane)
        fits = need <= capacity and program <= program_limit and (step_limit is None or steps <= step_limit)
        if fits and (best is None or (steps, need) < best[0]):
            best = (steps, need), plan
    return None if best is None else best[1]
