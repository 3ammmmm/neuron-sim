"""Bricks of the wide elastic PIC step: the particles and grid nodes one iteration of its runtime loop reads.

Host only: NumPy, no device toolchain.

Layout
------
The wide step (``mpm_wide_step.kernel``) spreads one environment over ``P`` partitions (``P`` divides 128 and is
above 1) in the ``"wide"`` layout of ``runtime.layout.Placement``: particle ``k`` sits in partition ``k % P`` of
its environment, row ``k // P``, and grid node ``f`` (flat, z fastest) likewise. Inside one environment the slot of
row ``r``, partition ``p`` is ``128 * r + p``, the numbering of ``runtime.exchange_ops.static``
(:func:`node_slots`).

Bricks
------
The node rows are cut into homes of ``rows`` rows: brick ``b`` is home to the nodes ``b * rows * P`` to
``(b + 1) * rows * P - 1``. The particles are stored in buckets of ``capacity`` slots, one per brick and in brick
order: particle slot ``k`` belongs to brick ``k // capacity``. A particle belongs in the bucket of the brick that
is home to its base node (the lowest of its eight stencil nodes); empty slots hold invalid particles. The bucket
planner of the topology owner keeps that order and moves particles between buckets on the host.

Brick ``b`` works on a window of ``window`` node rows. The window holds every stencil node of a particle whose
base node lies in the home of ``b`` or at most ``drift`` cells away from it along each axis, so a particle may
move ``drift`` cells after the planner placed it before it must be placed again. The node tiles of the step are
padded by ``lead`` rows in front, and the window of brick ``b`` is the padded rows ``b * rows`` to
``b * rows + window - 1``: an affine row range, which a runtime loop can address. A node's slot in the window of
brick ``b`` is ``node_slots(node) + 128 * lead - 128 * rows * b`` (:func:`local`). A valid particle with a stencil
node outside its window is a stray (:func:`stray`): the step flags it in ``abnormal`` and its exchange with the
nodes outside the window is lost, so the planner must place it again before the next step.

Without a ``rows`` setting the whole grid is one brick (``count`` 1, ``lead`` 0, the window is every node row):
any particle order is then correct, at the cost of exchanging every particle row with every node row.

Settings
--------
``partitions``, ``rows`` and ``drift`` come from ``model.stat`` (keys ``mpm_partitions``, ``mpm_brick_rows``,
``mpm_brick_drift``) or else from the model numerics of the same names (:func:`partitions`, :func:`of`). Only
``mpm_partitions`` chooses the wide step: the model-wide ``runtime.layout.PARTITIONS``, which another topic may set
for its own kernels, does not move the MPM step off today's kernel. The device stores a wide field with the
model-wide P, so a model whose MPM step is wide must carry the same P there too
(``runtime.layout.with_partitions(model, P)``); the kernel build refuses a model where the two differ.

Who sets them: ``scene.build`` (``build_mpm.numerics``) declares ``mpm_partitions`` = 128 for an elastic scene whose
step does not fit one partition. When one brick fits, it declares no brick rows, so the step runs one brick and any
particle order is correct. The MPM attach (``ns.mpm.Options``, ``step_mpm.enable``) applies that P with
``step_mpm.prepare`` on the simulator and trainium.

Re-bucketing
------------
Several bricks need the particles kept in bucket order between steps. A model that sets ``mpm_brick_rows`` alone
keeps that order itself (``mpm_spatial_step.host``). With ``mpm_rebucket`` = 1 as well (a stat of 1 or True, or
a numeric of 1; the setting :func:`of` reads into ``Bricks.rebucket``) the step keeps it: before its transfers it
moves every active particle whose home brick is not its bucket's to an empty slot (an invalid particle) of its
home's bucket, when that bucket lies at most ``band`` buckets away and has an empty slot left
(``mpm_spatial_step.reference.rebucket`` models the pairing). The particles so stay in the buckets of their
homes, and one cell of motion per step never takes one beyond the band. The fields of :data:`MOVED` move with
their particles, so the step writes them too: the frame stays in slot order, and the particle identity
(``particle_id``) says which particle a slot holds. A particle the step cannot place keeps its slot; when its
stencil has left the window it is a stray, flagged in ``abnormal``, and the host re-buckets it
(``mpm_spatial_step.host.repair``, ``Solver.rebucket`` of ``ns.mpm``).
``scene.build`` declares ``mpm_brick_rows`` and ``mpm_rebucket`` for an elastic scene that fits neither one partition
nor one brick, and a particle capacity of whole buckets (``mpm_nparticle``).
"""

from dataclasses import dataclass, replace
from math import prod

import numpy as np

from neuron_sim.mpm.core.mpm_batch_state import static as batch
from neuron_sim.runtime.exchange_ops import static as exchange

PARTITIONS = 'mpm_partitions'
ROWS = 'mpm_brick_rows'
DRIFT = 'mpm_brick_drift'
REBUCKET = 'mpm_rebucket'
# Cells a particle may move from the home of its bucket before the planner places it again.
DEFAULT_DRIFT = 1
# The per-particle fields the step's re-bucketing moves with their particles: the history the step reads, the
# per-particle inputs and the identity. ``volume_ratio`` is history too, but the step recomputes it from the
# deformation gradient and never reads it.
MOVED = ('particle_position', 'particle_velocity', 'deformation_gradient', 'affine', 'plastic_ratio',
         'particle_mass', 'reference_volume', 'lame_lambda', 'shear_modulus', 'bulk_modulus', 'viscosity',
         'particle_valid', 'particle_id')


def _count(value, name, low):
    if isinstance(value, (bool, np.bool_)) or int(value) != value or value < low:
        raise ValueError(f'{name} must be an integer of at least {low}, got {value!r}')
    return int(value)


@dataclass(frozen=True)
class Bricks:
    """The brick plan of one model. Build it with :func:`bricks` or :func:`of`; every size is in rows of one
    environment's ``P`` partitions unless it says nodes or slots."""

    grid_shape: tuple
    nparticle: int
    partitions: int
    rows: int
    drift: int
    rebucket: bool = False

    @property
    def nnode(self):
        return prod(self.grid_shape)

    @property
    def node_rows(self):
        """Rows of a node tile: ``ceil(nnode / P)``."""
        return -(-self.nnode // self.partitions)

    @property
    def reach(self):
        """Highest stencil node above the base node: ``ny * nz + nz + 1``."""
        _, ny, nz = self.grid_shape
        return ny * nz + nz + 1

    @property
    def count(self):
        """Bricks: homes of ``rows * P`` nodes that cover every node."""
        return max(1, -(-self.nnode // (self.rows * self.partitions)))

    @property
    def lead(self):
        """Padding rows in front of the nodes in the padded node tiles (0 for one brick)."""
        if self.count == 1:
            return 0
        return -(-self.drift * self.reach // self.partitions)

    @property
    def window(self):
        """Node rows one brick works on (every node row for one brick)."""
        if self.count == 1:
            return self.node_rows
        return self.rows + self.lead + -(-(self.drift + 1) * self.reach // self.partitions)

    @property
    def padded_rows(self):
        """Rows of the padded node tiles: the nodes after ``lead`` rows, and every window."""
        return max(self.lead + self.node_rows, (self.count - 1) * self.rows + self.window)

    @property
    def capacity(self):
        """Particle slots in the bucket of one brick."""
        if self.count == 1:
            return self.nparticle
        return self.nparticle // self.count

    @property
    def particle_rows(self):
        """Particle rows of one bucket: ``capacity / P`` (``ceil(nparticle / P)`` for one brick)."""
        return -(-self.capacity // self.partitions)

    @property
    def band(self):
        """Bricks on each side of its bucket's that the step's re-bucketing reaches (0 for one brick).

        The step moves every active particle whose home brick is not its bucket's, so after a step a particle sits
        in the bucket of its home. One cell of motion moves its base node by at most ``reach`` nodes, and so its
        home by at most ``ceil(reach / (rows * P))`` bricks (at least 1): that is the band. A particle homed
        farther stays, and is flagged in ``abnormal`` only when its stencil leaves its bucket's window.
        """
        if self.count == 1:
            return 0
        return min(self.count - 1, max(1, -(-self.reach // (self.rows * self.partitions))))

    @property
    def band_rows(self):
        """Particle rows of the buckets one re-bucketing iteration reads: ``(2 * band + 1)`` buckets."""
        return (2 * self.band + 1) * self.particle_rows

    @property
    def padded_particle_rows(self):
        """Rows of the padded particle tiles of the re-bucketing: ``band`` empty buckets before and after."""
        return (self.count + 2 * self.band) * self.particle_rows

    @property
    def rebucketed(self):
        """Whether the step itself keeps the bucket order (``rebucket`` with more than one brick)."""
        return self.rebucket and self.count > 1


def bricks(grid_shape, nparticle, partitions=exchange.BLOCK, rows=None, drift=DEFAULT_DRIFT, rebucket=False):
    """The :class:`Bricks` of a grid and a particle capacity; ``rows=None`` makes the whole grid one brick.

    With more than one brick, ``nparticle`` must be ``count * capacity`` with ``capacity`` a multiple of ``P``,
    so that every bucket is whole rows. Raises ValueError otherwise, with the sizes that would fit. ``rebucket``
    makes the step keep the bucket order itself (see Re-bucketing in the module docstring).
    """
    shape = tuple(_count(size, 'grid_shape', 2) for size in grid_shape)
    if len(shape) != 3:
        raise ValueError(f'grid_shape must have three axes, got {grid_shape!r}')
    nparticle = _count(nparticle, 'nparticle', 0)
    partitions = exchange.check_partitions(partitions)
    drift = _count(drift, 'drift', 0)
    node_rows = -(-prod(shape) // partitions)
    rows = node_rows if rows is None else min(_count(rows, 'rows', 1), node_rows)
    plan = Bricks(shape, nparticle, partitions, rows, drift, bool(rebucket))
    unit = plan.count * partitions
    if plan.count > 1 and nparticle % unit:
        raise ValueError(f'{plan.count} bricks of {partitions} partitions need a particle capacity that is a '
                         f'multiple of {unit}, got {nparticle}; the next one is {-(-nparticle // unit) * unit}')
    return plan


def _numeric(model, name):
    """The single value of model numeric ``name``, or None when the model has none."""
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


def partitions(model):
    """Partitions per environment of the model's MPM step: 1 for today's step, more for the wide step.

    The MPM setting ``mpm_partitions`` (stat or numeric), 1 without one; the model-wide
    ``runtime.layout.partitions(model)`` is not read here (see Settings in the module docstring).
    """
    value = _setting(model, PARTITIONS)
    return 1 if value is None else exchange.check_partitions(_count(value, PARTITIONS, 1))


def of(model):
    """The :class:`Bricks` of ``model``'s MPM step (see Settings in the module docstring)."""
    sizes = batch.dimensions(model)
    drift = _setting(model, DRIFT)
    return bricks(sizes.grid_shape, sizes.nparticle, partitions(model), _setting(model, ROWS),
                  DEFAULT_DRIFT if drift is None else drift, _rebucket(model))


def _rebucket(model):
    """The ``mpm_rebucket`` switch of ``model``: False without the setting; a stat may be a bool or 0 / 1, a
    numeric 0 / 1; anything else raises ValueError."""
    value = _setting(model, REBUCKET)
    if value is None:
        return False
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if _count(value, REBUCKET, 0) > 1:
        raise ValueError(f'{REBUCKET} must be 0 or 1, got {value!r}')
    return bool(value)


def rebucketed(model):
    """Whether ``model``'s MPM step keeps its bucket order itself: a wide step of several bricks with
    ``mpm_rebucket`` (:attr:`Bricks.rebucketed`). False for today's step."""
    return partitions(model) > 1 and _rebucket(model) and of(model).rebucketed


def node_slots(node, partitions=exchange.BLOCK):
    """Slots ``128 * (node // P) + node % P`` of node numbers ``node`` inside one environment (int64)."""
    node = np.asarray(node, np.int64)
    partitions = exchange.check_partitions(partitions)
    return exchange.BLOCK * (node // partitions) + node % partitions


def local(node, brick, plan):
    """Slots of node numbers ``node`` in the window of brick ``brick`` (any shapes that broadcast)."""
    return (node_slots(node, plan.partitions) + exchange.BLOCK * plan.lead
            - exchange.BLOCK * plan.rows * np.asarray(brick, np.int64))


def stray(node_index, neighbor_valid, plan):
    """``(nenv, nparticle)`` bool: valid particles with a stencil node outside the window of their bucket's brick.

    ``node_index`` and ``neighbor_valid`` are the ``(nenv, nparticle, 8)`` stencil the step writes. This is the
    ``abnormal`` flag the wide step writes.
    """
    node_index, neighbor_valid = np.asarray(node_index), np.asarray(neighbor_valid, bool)
    if plan.count == 1:
        return np.zeros(node_index.shape[:2], bool)
    brick = (np.arange(node_index.shape[1]) // plan.capacity)[None, :, None]
    slots = local(node_index, brick, plan)
    outside = (slots < 0) | (slots >= exchange.BLOCK * plan.window)
    return (outside & neighbor_valid).any(axis=-1)


def wide_fields(fields, axes, keep=()):
    """``fields`` with the tiles of the wide step: particle and node fields ``"wide"`` (``particle_valid`` pads
    with 0, so padding particles are invalid), plane fields ``"replicated"``; the names in ``keep`` and fields
    with other leading axes are unchanged. ``axes`` maps a field name to its axes without the environment."""
    out = []
    for spec in fields:
        first = tuple(axes.get(spec.name, ()))[:1]
        if spec.name in keep or not first:
            out.append(spec)
        elif first[0] in ('particle', 'node'):
            out.append(replace(spec, tile='wide', tile_fill=0. if spec.name == 'particle_valid' else None))
        elif first[0] == 'plane':
            out.append(replace(spec, tile='replicated', tile_fill=None))
        else:
            out.append(spec)
    return tuple(out)
