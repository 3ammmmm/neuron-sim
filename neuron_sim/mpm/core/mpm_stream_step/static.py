"""Blocks of the streamed elastic PIC step: which particle rows each iteration of its runtime loops loads from HBM.

Host only: NumPy, no device toolchain.

The streamed step (``mpm_stream_step.kernel``) is the wide step of ``mpm_wide_step`` with the particles left in
HBM. One environment is spread over ``P`` partitions in the ``"wide"`` layout of ``runtime.layout.Placement``, on
the same ports and in the same stored layout as the wide step: particle ``k`` in partition ``k % P`` of its
environment, row ``k // P``, grid node ``f`` likewise. The grid stays in SBUF for the whole step. The particles are
read and written a block of rows at a time, in two runtime loops: particle to grid, then grid to particle.

Blocks
------
A block is ``rows`` consecutive particle rows (``rows * P`` particle slots). Block ``j`` covers the particle rows
``j * rows`` to ``j * rows + rows - 1`` and exchanges with the window of node rows of ``mpm_wide_step.static.Bricks``:

- One brick (no ``mpm_brick_rows``): the window is every node row, the same for every block, and any particle
  order is correct. The particle rows are cut into ``blocks`` blocks of ``rows`` rows and, when ``rows`` does not
  divide them, one last block of ``tail`` rows.
- Several bricks: a block is one bucket (``rows`` is the bucket's ``particle_rows``) and works on its brick's
  window, so the particles must be in bucket order (``mpm_wide_step.static``; a particle outside its window is a
  stray, flagged in ``abnormal``). The window of block ``j`` starts at padded node row ``j * window_step``, with
  ``window_step`` the bricks' ``rows``. There is no tail.

``buffers`` sets of block tiles take turns: with 2, each loop iteration runs two blocks, one per set, and loads
both blocks' particles before it computes either, so the loads of one block can overlap the work of the other.

Settings
--------
``mpm_stream_rows`` (``model.stat`` or the model numeric of that name) turns streaming on for a model whose MPM step
spans ``P > 1`` partitions (``mpm_wide_step.static.partitions``); its value is the particle rows per block, 0 for
the default (``DEFAULT_ROWS``; with several bricks one bucket). ``mpm_stream_buffers`` gives ``buffers`` (1 or 2,
default ``DEFAULT_BUFFERS``). Without ``mpm_stream_rows`` the wide step keeps every particle in SBUF, as before.

Who sets them: ``scene.build`` (``build_mpm.numerics``) declares them, beside ``mpm_partitions`` = 128, for an
elastic scene whose wide step does not fit SBUF; the brick rows, when there are any, are the bricks step's
(``mpm_wide_step.static.of`` reads them).
"""

from dataclasses import dataclass

import numpy as np

from neuron_sim.mpm.core.mpm_wide_step import static as wide
from neuron_sim.runtime.exchange_ops import static as exchange

ROWS = 'mpm_stream_rows'
BUFFERS = 'mpm_stream_buffers'
# Particle rows per block with one brick when the model gives no number (1,024 particles at P = 128).
DEFAULT_ROWS = 8
# Sets of block tiles: 2 overlaps the loads of one block with the work of the other.
DEFAULT_BUFFERS = 2


def _count(value, name, low, high=None):
    if isinstance(value, (bool, np.bool_)) or int(value) != value or value < low or (high is not None and
                                                                                     value > high):
        bound = f'at least {low}' if high is None else f'from {low} to {high}'
        raise ValueError(f'{name} must be an integer {bound}, got {value!r}')
    return int(value)


@dataclass(frozen=True)
class Stream:
    """The block plan of one model. Build it with :func:`stream` or :func:`of`; every size is in rows of one
    environment's ``P`` partitions."""

    bricks: wide.Bricks
    rows: int
    buffers: int

    @property
    def partitions(self):
        return self.bricks.partitions

    @property
    def particle_rows(self):
        """Rows of a particle field in HBM: ``ceil(nparticle / P)``, every bucket for several bricks."""
        return self.bricks.count * self.bricks.particle_rows

    @property
    def blocks(self):
        """Blocks of ``rows`` rows."""
        return self.particle_rows // self.rows

    @property
    def tail(self):
        """Rows of the last block when ``rows`` does not divide the particle rows (0 otherwise)."""
        return self.particle_rows % self.rows

    @property
    def count(self):
        """Every block, the tail included."""
        return self.blocks + (self.tail > 0)

    @property
    def window(self):
        """Node rows one block works on: every node row with one brick, its brick's window with several."""
        return self.bricks.window

    @property
    def window_step(self):
        """Padded node rows between the windows of two blocks: 0 with one brick, the bricks' ``rows`` with several."""
        return self.bricks.rows if self.bricks.count > 1 else 0

    @property
    def sets(self):
        """Sets of block tiles the loops use: ``buffers``, at most one per full block."""
        return max(1, min(self.buffers, self.blocks))

    def spans(self):
        """``(first particle row, rows, first window row)`` of every block, in the order the step runs them."""
        out = [(block * self.rows, self.rows, block * self.window_step) for block in range(self.blocks)]
        if self.tail:
            out.append((self.blocks * self.rows, self.tail, 0))
        return tuple(out)


def stream(bricks, rows=None, buffers=DEFAULT_BUFFERS):
    """The :class:`Stream` of ``bricks`` (``mpm_wide_step.static.Bricks``).

    ``rows`` is the particle rows per block: None or 0 for ``DEFAULT_ROWS`` (at most every row) with one brick, or
    one bucket with several. With several bricks a block must be one bucket, so another ``rows`` raises ValueError.
    ``buffers`` is 1 or 2. Raises ValueError for a plan without particles, and for bricks that keep their own bucket
    order (``Bricks.rebucketed``), which the streamed step does not do.
    """
    if not isinstance(bricks, wide.Bricks):
        raise TypeError(f'expected mpm_wide_step.static.Bricks, got {type(bricks).__name__}')
    if bricks.nparticle < 1:
        raise ValueError('the streamed step needs at least one particle')
    if getattr(bricks, 'rebucketed', False):
        raise ValueError(f'the streamed step does not keep the bucket order itself: drop {wide.REBUCKET} or stream '
                         'with one brick')
    buffers = _count(buffers, 'buffers', 1, 2)
    rows = 0 if rows is None else _count(rows, 'rows', 0)
    if bricks.count > 1:
        if rows not in (0, bricks.particle_rows):
            raise ValueError(f'with {bricks.count} bricks a block is one bucket of {bricks.particle_rows} rows, '
                             f'got rows={rows}')
        rows = bricks.particle_rows
    else:
        total = bricks.particle_rows
        rows = min(rows or DEFAULT_ROWS, total)
    return Stream(bricks, rows, buffers)


def _numeric(model, name):
    """The single integer value of model numeric ``name``, or None when the model has none."""
    names = getattr(model, 'names', None)
    addresses = getattr(model, 'name_numericadr', None)
    if names is None or addresses is None:
        return None
    raw = np.asarray(names).tobytes()
    key = name.encode()
    for slot, address in enumerate(addresses):
        if raw[address:raw.index(b'\0', address)] == key:
            start, size = model.numeric_adr[slot], model.numeric_size[slot]
            values = np.asarray(model.numeric_data[start:start + size])
            if values.size != 1 or not np.isfinite(values).all() or values[0] != np.floor(values[0]):
                raise ValueError(f'invalid {name}: {values.tolist()}')
            return int(values[0])
    return None


def _setting(model, name):
    value = getattr(model, 'stat', {}).get(name)
    return _numeric(model, name) if value is None else value


def streamed(model):
    """Whether the model's MPM step streams its particles from HBM: a wide step (``mpm_wide_step.static.partitions``
    above 1) with an ``mpm_stream_rows`` setting."""
    return wide.partitions(model) > 1 and _setting(model, ROWS) is not None


def of(model):
    """The :class:`Stream` of ``model``'s MPM step (see Settings in the module docstring). Raises ValueError when
    the model does not stream (:func:`streamed`)."""
    if not streamed(model):
        raise ValueError(f'the model does not stream its MPM particles: it needs {wide.PARTITIONS} above 1 and '
                         f'{ROWS}')
    buffers = _setting(model, BUFFERS)
    return stream(wide.of(model), _setting(model, ROWS), DEFAULT_BUFFERS if buffers is None else buffers)


@dataclass(frozen=True)
class Blocks:
    """The blocks of a :class:`Stream` seen as bricks: the attributes of ``mpm_wide_step.static.Bricks`` that the
    bucketed transfer model (``mpm_spatial_step.reference``) reads, so that model runs the transfers block by block
    in the streamed step's order (``mpm_stream_step.reference``).

    With several bricks this is the bricks themselves (:func:`as_bricks` returns them). With one brick every block
    has the whole grid as its window, ``rows`` 0 (no window step) and ``particle_rows`` the block rows; the tail,
    when there is one, is a full block whose rows past the particles hold no particle, which adds exact zeros.
    """

    grid_shape: tuple
    nparticle: int
    partitions: int
    count: int
    particle_rows: int
    node_rows: int

    rows = 0
    lead = 0
    band = 0
    rebucketed = False

    @property
    def nnode(self):
        return int(np.prod(self.grid_shape))

    @property
    def window(self):
        return self.node_rows

    @property
    def padded_rows(self):
        return self.node_rows

    @property
    def capacity(self):
        return self.particle_rows * self.partitions


def as_bricks(plan):
    """The brick view of a :class:`Stream` (:class:`Blocks` with one brick, its ``bricks`` with several)."""
    bricks = plan.bricks
    if bricks.count > 1:
        return bricks
    return Blocks(bricks.grid_shape, bricks.nparticle, bricks.partitions, plan.count, plan.rows, bricks.node_rows)


def exchange_counts(plan):
    """``(per block, per step)``: matrix-engine blocks of the particle-grid exchange, one stencil node and one
    direction, ``rows * window`` per full block. The per-step count is what the wide step pays once, summed over
    the blocks; with one brick it equals the wide step's ``particle_rows * node_rows``."""
    per = plan.rows * plan.window
    return per, sum(rows * plan.window for _, rows, _ in plan.spans())


def check(plan):
    """Raise ValueError unless the blocks cover every particle row once, in order, and every window lies inside the
    padded node rows of the bricks."""
    spans = plan.spans()
    covered = 0
    for first, rows, window in spans:
        if first != covered or rows < 1:
            raise ValueError(f'block at row {first} does not follow row {covered}')
        if window < 0 or window + plan.window > plan.bricks.padded_rows:
            raise ValueError(f'the window at row {window} leaves the {plan.bricks.padded_rows} padded node rows')
        covered += rows
    if covered != plan.particle_rows:
        raise ValueError(f'the blocks cover {covered} of {plan.particle_rows} particle rows')
    if exchange.BLOCK * (plan.bricks.padded_rows + 1) >= 2 ** 24:
        raise ValueError(f'slots above 2**24 are not exact in float32: {plan.bricks.padded_rows} padded node rows')
