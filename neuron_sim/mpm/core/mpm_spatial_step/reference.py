"""Reference model of the wide MPM step: ``mpm_step_entry`` with the particle-grid transfers done brick by brick
across the partitions, as the matrix-engine exchange ops of the wide step do them.

The batch is in slot order (``static``; ``host.prepare`` and ``host.rebucket`` put it there) and each
environment is modelled on its own, in environment slot 0 of ``(128, 1, rows, width)`` tiles with ``P``
partitions per environment (the other environments of a launch add only zeros to it). Per-particle and per-node
maths are the reference functions of ``mpm_step_entry.reference.run``, unchanged. The two transfers go through
the host models of ``runtime.exchange_ops`` in the order of the wide step (``mpm_wide_step.kernel``):

- Particle to grid. Per particle and stencil node the item is the mass ``w m``, the momentum ``w m v``, the slot
  force of ``mpm_stress_scatter`` and a non-finite flag: the items are cleaned first and the flag is 1 for a
  particle with any non-finite item. For brick 0, 1, ... in turn, the items of its bucket are scattered and added
  into the window of node rows of the padded node sums (``scatter(add=True)``, one term per stencil node, the
  item blocks of the bucket in ascending order). Afterwards a node whose flag sum is at least 0.5 holds NaN.
- Grid to particle. The node velocities and a flag are cleaned into a padded tile; per brick each stencil node's
  velocity is gathered from its bucket's window, and a velocity read from a flagged node is NaN. The recovered
  velocity and the velocity gradient then sum the eight stencil nodes in order, as ``mpm_grid_to_particle`` and
  ``mpm_deformation_update`` do.

What differs from ``mpm_step_entry.reference.run``:

- The node sums (mass, momentum, grid force) add the same values in another order: brick, stencil node, item
  block, then the partitions of one block in ascending order. They, and everything computed from them, agree to
  float32 rounding, not bit for bit. The plane reactions are those of ``mpm_grid_boundary`` in node order; the
  wide step sums them per partition, then over the partitions.
- ``abnormal`` flags the strays (``static.strays``). A stray's exchange with the stencil nodes outside its window
  is lost: those nodes miss its items and it reads 0 velocity from them. With no stray, as after re-bucketing,
  every particle exchanges with all its nodes and ``abnormal`` is all false, as the step's reference writes it.
- A non-finite transfer source gives NaN in the nodes it reaches (and in the particles that read such a node with
  a non-zero weight), where the step's reference may hold an infinity.

Schedules: each brick visits, per window block, only the item blocks that reach it (``exchange_ops.static``); the
wide step visits every item block of the bucket. The blocks left out add exact zeros, so the sums are the same.

Not supported: fiber reinforcement. float32 only, as on the device.

Re-bucketing on the device (``mpm_rebucket``): :func:`step` models the wide step that keeps its own bucket order.
Before its transfers the step pairs strays with empty slots (:func:`rebucket`) and swaps each pair with a gather
on the matrix engine (:func:`move`); then it runs as :func:`run` on the moved batch, which it also writes back.
"""

from dataclasses import dataclass

import numpy as np

from neuron_sim.mpm.core import mpm_step_state as state
from neuron_sim.mpm.core.mpm_batch_state import reference as mpm_batch_state
from neuron_sim.mpm.core.mpm_deformation_update.reference import mpm_deformation_update
from neuron_sim.mpm.core.mpm_grid_to_particle.reference import mpm_grid_to_particle
from neuron_sim.mpm.core.mpm_grid_update.reference import mpm_grid_update
from neuron_sim.mpm.core.mpm_grid_update.static import mass_floor
from neuron_sim.mpm.core.mpm_particle_advection.reference import mpm_particle_advection
from neuron_sim.mpm.core.mpm_spatial_step import host
from neuron_sim.mpm.core.mpm_spatial_step import static
from neuron_sim.mpm.core.mpm_wide_step import static as wide
from neuron_sim.mpm.domain.mpm_grid_boundary.reference import mpm_grid_boundary
from neuron_sim.mpm.material.mpm_elastic_step.reference import _stencil
from neuron_sim.mpm.material.mpm_stress_scatter.reference import mpm_stress_scatter
from neuron_sim.runtime.exchange_ops import reference as exchange
from neuron_sim.runtime.exchange_ops import static as exchange_static

_PLANES = ('point', 'normal', 'wall_velocity', 'distance', 'friction', 'enabled')
_BLOCK = exchange_static.BLOCK
_NONE = exchange_static.NONE


def local_slots(bricks, node_index, neighbor_valid):
    """``(n, 8)`` float32: each stencil node's slot in the padded node tiles, ``128 * (f // P) + f % P + 128 *
    lead`` for node ``f``, or ``NONE`` where the neighbor is not valid. Brick ``b`` subtracts ``128 * rows * b``
    to make it a slot of its window.

    Raises ValueError when the padded node tiles have slots that float32 does not hold exactly (every slot and
    every brick offset is below ``128 * padded_rows``; the check is ``exchange_ops.static.index_table``'s).
    """
    if _BLOCK * (bricks.padded_rows + 1) >= 2 ** 24:
        raise ValueError(f'slots above 2**24 are not exact in float32: {bricks.padded_rows} padded node rows')
    slots = wide.node_slots(np.asarray(node_index, np.int64), bricks.partitions) + _BLOCK * bricks.lead
    return np.where(np.asarray(neighbor_valid, bool), slots, _NONE).astype(np.float32)


def _particles(values, bricks, fill=0.0):
    """One environment's per-particle rows ``(n, width)`` as a ``(128, 1, rows, width)`` tile, environment 0."""
    rows = bricks.count * bricks.particle_rows
    return exchange_static.pack(values, bricks.partitions, rows=rows, fill=fill)[:, None]


def _from_particles(tile, bricks):
    return exchange_static.unpack(tile[:, 0], bricks.nparticle, bricks.partitions)


def _bricks(bricks, index):
    """Per brick, in brick order: the particle rows of its bucket, the padded node rows of its window, and the
    bucket's index tile in window slots."""
    for brick in range(bricks.count):
        rows = slice(brick * bricks.particle_rows, (brick + 1) * bricks.particle_rows)
        window = slice(brick * bricks.rows, brick * bricks.rows + bricks.window)
        offset = np.float32(_BLOCK * bricks.rows * brick)
        yield rows, window, np.subtract(index[:, :, rows], offset, dtype=np.float32)


def particle_to_grid(bricks, node_index, neighbor_valid, items):
    """Scatter one environment's per-node particle items into the nodes, brick by brick. Returns ``(nodes,
    stray)``.

    ``node_index``, ``neighbor_valid`` ``(n, 8)`` and ``items`` ``(n, 8, width)`` are in slot order. ``nodes``
    ``(nnode, width)`` is z fastest, NaN in every column of a node that a non-finite item reaches. ``stray``
    ``(n,)``: particles with a valid stencil node outside their bucket's window, whose items for it are lost.
    """
    items = np.asarray(items, np.float32)
    count, corners, width = items.shape
    if count != bricks.nparticle or np.shape(node_index) != (count, corners):
        raise ValueError(f'expected items ({bricks.nparticle}, k, width) and node_index ({bricks.nparticle}, k)')
    source, bad = exchange.clean(_particles(items.reshape(count, corners * width), bricks))
    blocks = source.shape[:3]
    flagged = np.concatenate([source.reshape(*blocks, corners, width),
                              np.broadcast_to(bad[..., None, :], (*blocks, corners, 1))], axis=-1)
    flagged = flagged.reshape(*blocks, corners * (width + 1))
    index = _particles(local_slots(bricks, node_index, neighbor_valid), bricks, _NONE)
    sums = np.zeros((_BLOCK, 1, bricks.padded_rows, width + 1), np.float32)
    stray = np.zeros((*blocks, 1), np.float32)
    for rows, window, local in _bricks(bricks, index):
        outside = (local < 0) | (local >= _BLOCK * bricks.window)
        stray[:, :, rows] = (outside & (index[:, :, rows] >= 0)).any(axis=-1, keepdims=True)
        terms = [(flagged[:, :, rows, j * (width + 1):(j + 1) * (width + 1)], local[..., j:j + 1])
                 for j in range(corners)]
        schedule = exchange_static.scatter_schedule(local, bricks.window)
        sums[:, :, window] = exchange.scatter(sums[:, :, window], terms, schedule, add=True,
                                              partitions=bricks.partitions)
    nodes = exchange_static.unpack(sums[:, 0, bricks.lead:bricks.lead + bricks.node_rows], bricks.nnode,
                                   bricks.partitions)
    nodes = np.where(nodes[:, width:] >= .5, np.float32(np.nan), nodes)[:, :width]
    return nodes, _from_particles(stray, bricks)[:, 0] > .5


def grid_to_particle(bricks, node_index, neighbor_valid, nodes):
    """Gather node values at each stencil node, brick by brick. Returns ``(n, 8, width)`` in slot order.

    ``nodes`` ``(nnode, width)`` z fastest. A stencil node that is not valid or lies outside the bucket's window
    reads 0; a value read from a node with a non-finite entry is NaN in every column.
    """
    nodes = np.asarray(nodes, np.float32)
    if nodes.ndim != 2 or len(nodes) != bricks.nnode:
        raise ValueError(f'expected nodes ({bricks.nnode}, width)')
    width = nodes.shape[1]
    padded = np.zeros((_BLOCK, 1, bricks.padded_rows, width + 1), np.float32)
    padded[:, 0, bricks.lead:bricks.lead + bricks.node_rows, :width] = exchange_static.pack(
        nodes, bricks.partitions, rows=bricks.node_rows)
    source, bad = exchange.clean(padded)
    source[..., width:] = bad
    index = _particles(local_slots(bricks, node_index, neighbor_valid), bricks, _NONE)
    values = np.zeros((_BLOCK, 1, index.shape[2], 8 * (width + 1)), np.float32)
    for rows, window, local in _bricks(bricks, index):
        for j in range(8):
            column = local[..., j:j + 1]
            schedule = exchange_static.gather_schedule(column, bricks.window)
            values[:, :, rows, j * (width + 1):(j + 1) * (width + 1)] = exchange.gather(
                source[:, :, window], column, schedule, partitions=bricks.partitions)
    values = _from_particles(values, bricks).reshape(bricks.nparticle, 8, width + 1)
    return np.where(values[..., width:] >= .5, np.float32(np.nan), values)[..., :width]


def _environment(model, frame, env, bricks, out):
    """One environment's step into the arrays of ``out``."""
    shape, nnode = bricks.grid_shape, bricks.nnode
    dt = np.float32(model.opt.timestep)
    gravity = np.asarray(model.opt.gravity, np.float32)
    origin, spacing = host.lattice(frame.grid_position[env], shape)
    position, velocity, mass, valid = (getattr(frame, name)[env] for name in (
        'particle_position', 'particle_velocity', 'particle_mass', 'particle_valid'))
    deformation = frame.deformation_gradient[env]
    volume, lame, shear = (getattr(frame, name)[env] for name in ('reference_volume', 'lame_lambda', 'shear_modulus'))
    active, index, weight, gradient = _stencil(position, valid, origin, spacing, shape)
    neighbors = np.broadcast_to(active[:, None], index.shape)
    piola, tau, slot_force, _, material_valid = mpm_stress_scatter(
        deformation[None], volume[None], lame[None], shear[None], index[None], gradient[None], active[None],
        neighbors[None], nnode)

    share = weight * np.where(active, mass, 0)[:, None]
    moving = np.where(active[:, None], velocity, 0)
    items = np.concatenate([share[..., None], share[..., None] * moving[:, None, :], slot_force[0]], axis=-1)
    grid, stray = particle_to_grid(bricks, index, neighbors, items)
    grid_mass, momentum, force = grid[:, 0], grid[:, 1:4], grid[:, 4:7]
    free = mpm_grid_update(grid_mass[None], momentum[None], (force + frame.external_force[env])[None], gravity, dt,
                           mass_floor(model))[0]
    if frame.point.shape[1]:
        planes = [getattr(frame, name)[env:env + 1] for name in _PLANES]
        _, constrained, impulse, reaction = mpm_grid_boundary(
            frame.grid_position[env:env + 1], grid_mass[None], (grid_mass[:, None] * free)[None], *planes)
        constrained, impulse = constrained[0], impulse[0]
        out['reaction'][env] = reaction[0]
    else:
        constrained, impulse = free.copy(), np.zeros_like(free)

    nodal = grid_to_particle(bricks, index, neighbors, constrained)
    local = nodal.reshape(1, -1, 3)
    lookup = np.arange(local.shape[1]).reshape(1, *index.shape)
    recovered = mpm_grid_to_particle(local, lookup, weight[None], active[None], neighbors[None])[0]
    advanced = mpm_particle_advection(position[None], recovered[None], dt, active[None])[0]
    rate, updated, ratio, deformation_valid, flipped = (value[0] for value in mpm_deformation_update(
        local, lookup, gradient[None], deformation[None], dt, active[None], neighbors[None]))
    values = {
        'grid_mass': grid_mass, 'grid_momentum': momentum, 'grid_force': force, 'free_velocity': free,
        'grid_velocity': constrained, 'impulse': impulse, 'node_index': index, 'neighbor_valid': neighbors,
        'weight': weight, 'weight_gradient': gradient, 'piola': piola[0], 'tau': tau[0], 'slot_force': slot_force[0],
        'material_valid': material_valid[0], 'particle_velocity_new': recovered, 'particle_position': advanced,
        'particle_velocity': np.where(active[:, None], recovered, velocity), 'velocity_gradient': rate,
        'deformation_gradient': updated, 'volume_ratio': ratio, 'volume': volume * ratio,
        'deformation_valid': deformation_valid, 'flipped': flipped, 'abnormal': stray,
    }
    for name, value in values.items():
        out[name][env] = value


def run(model, data, bricks=None):
    """One step of ``mpm_step_entry.reference.run`` with the wide step's transfers; returns the stepped batch.

    ``data`` is in slot order for ``bricks`` (default: the model's, ``mpm_wide_step.static.of``). ``abnormal``
    flags the strays; when there are any, their exchange is partly lost (see the module docstring).
    """
    layout = state.build(model, data.nenv, data.dtype)
    if layout.materials is not None:
        raise NotImplementedError('the bucketed step has no fiber ports')
    if np.dtype(data.dtype) != np.float32:
        raise TypeError('the bucketed step is float32, as the matrix-engine exchange is')
    plan = mpm_batch_state.build(model, data.nenv, data.dtype)
    if plan.nparticle and plan.nneighbor != 8:
        raise ValueError('trilinear PIC requires eight neighbors')
    bricks = wide.of(model) if bricks is None else bricks
    if bricks.grid_shape != tuple(plan.grid_shape) or bricks.nparticle != plan.nparticle:
        raise ValueError(f'bricks for grid {bricks.grid_shape} and {bricks.nparticle} particles; the model has grid '
                         f'{tuple(plan.grid_shape)} and {plan.nparticle}')
    frame = plan._exchange(data)
    if not plan.nparticle:
        return frame
    names = ('grid_mass', 'grid_momentum', 'grid_force', 'free_velocity', 'grid_velocity', 'impulse', 'reaction',
             'node_index', 'neighbor_valid', 'weight', 'weight_gradient', 'piola', 'tau', 'slot_force',
             'material_valid', 'particle_velocity_new', 'particle_position', 'particle_velocity',
             'velocity_gradient', 'deformation_gradient', 'volume_ratio', 'volume', 'deformation_valid', 'flipped',
             'abnormal')
    out = {name: getattr(frame, name).copy() for name in names}
    for env in range(data.nenv):
        _environment(model, frame, env, bricks, out)
    return frame.replace(**out)


@dataclass(frozen=True)
class Step:
    """What ``advance`` returns: ``input``, the batch in the slot order the step ran on; ``data``, the stepped
    batch; the ``order`` applied per environment (``(nenv, nparticle)``); per environment the slots of the strays
    (``moved``) and whether the order was planned again from scratch (``replanned``)."""

    input: object
    data: object
    order: np.ndarray
    moved: tuple
    replanned: tuple


def advance(model, data, bricks=None):
    """Re-bucket every environment for the particles of ``data`` (``host.rebucket``), then ``run`` one step."""
    bricks = wide.of(model) if bricks is None else bricks
    orders, moved, replanned = [], [], []
    for env in range(data.nenv):
        active, node_index = host.stencil(data.particle_position[env], data.particle_valid[env],
                                          data.grid_position[env], bricks.grid_shape)
        order, slots, again = host.rebucket(bricks, node_index, active)
        orders.append(order)
        moved.append(slots)
        replanned.append(again)
    order = np.array(orders, np.int64).reshape(data.nenv, bricks.nparticle)
    ready = host.permute(model, data, order)
    return Step(ready, run(model, ready, bricks), order, tuple(moved), tuple(replanned))


def rebucket(bricks, node_index, active, valid):
    """The pairing of the step's own re-bucketing for one environment. Returns ``(order, moved, unplaced)``.

    ``node_index`` ``(n, 8)`` and ``active`` ``(n,)`` are the stencil of the particles in their current slots
    (``host.stencil``), ``valid`` ``(n,)`` their ``particle_valid``. A mover is an active particle whose home brick
    (``static.homes``) is not the brick of its slot's bucket but lies at most ``bricks.band`` bricks from it; the
    empty slots are the invalid particles. For each brick, the movers homed there, in slot order, are paired one to
    one with the empty slots of its bucket, in slot order, as far as both go, and each pair swaps its slots:
    ``order[k]`` is the slot whose particle slot ``k`` holds after the step moved them (``host.permute``),
    ``moved`` ``(n,)`` the slots that changed, and ``unplaced`` ``(n,)`` the strays (``static.strays``) that kept
    their slot (homed beyond the band, or no empty slot left), which the step flags in ``abnormal``. With one
    brick, or no ``rebucket`` in the plan, nothing moves.
    """
    node_index = np.asarray(node_index, np.int64)
    active, valid = np.asarray(active, bool), np.asarray(valid, bool)
    order = np.arange(bricks.nparticle, dtype=np.int64)
    if not bricks.rebucketed:
        return order, np.zeros(bricks.nparticle, bool), np.zeros(bricks.nparticle, bool)
    bucket = static.slot_buckets(bricks)
    home = static.homes(node_index, active, bricks)
    stray = static.strays(node_index, active, bricks)
    mover = active & (home != bucket) & (np.abs(home - bucket) <= bricks.band)
    for brick in range(bricks.count):
        movers = np.flatnonzero(mover & (home == brick))
        empties = np.flatnonzero(~valid & (bucket == brick))
        pairs = min(len(movers), len(empties))
        order[movers[:pairs]] = empties[:pairs]
        order[empties[:pairs]] = movers[:pairs]
    moved = order != np.arange(bricks.nparticle)
    return order, moved, stray & ~moved


def move(model, data, order, moved):
    """``data`` with its particles in the slot order ``order`` (``(nenv, nparticle)``), as the step moves them.

    Every particle field moves (``host.permute``). The step reads a moved slot through a 0/1 gather on the matrix
    engine with each float field of ``mpm_wide_step.static.MOVED`` cleaned on its own: in a slot of ``moved``
    (``(nenv, nparticle)``) a field with any non-finite component holds NaN in all its components. A slot that keeps
    its particle keeps its bits.
    """
    ready = host.permute(model, data, order)
    moved = np.asarray(moved, bool)
    changes = {}
    for name in wide.MOVED:
        value = getattr(ready, name)
        if value.dtype.kind != 'f':
            continue
        bad = moved & ~np.isfinite(value.reshape(*value.shape[:2], -1)).all(axis=-1)
        if bad.any():
            value = value.copy()
            value[bad] = np.nan
            changes[name] = value
    return ready.replace(**changes) if changes else ready


def step(model, data, bricks=None):
    """One step of the wide step with ``mpm_rebucket``: :func:`rebucket` each environment, :func:`move` the
    particles, then :func:`run` on the moved batch. Returns a :class:`Step`: ``input`` is the moved batch the
    transfers ran on, ``data`` the stepped batch (the kernel's outputs, the moved inputs included), ``moved`` per
    environment the slots that changed, ``replanned`` all False.

    The stepped ``abnormal`` flags the strays the step could not place, whose exchange is partly lost.
    """
    bricks = wide.of(model) if bricks is None else bricks
    orders = np.empty((data.nenv, bricks.nparticle), np.int64)
    moves = np.zeros((data.nenv, bricks.nparticle), bool)
    for env in range(data.nenv):
        active, node_index = host.stencil(data.particle_position[env], data.particle_valid[env],
                                          data.grid_position[env], bricks.grid_shape)
        orders[env], moves[env], _ = rebucket(bricks, node_index, active, data.particle_valid[env])
    ready = move(model, data, orders, moves)
    moved = tuple(np.flatnonzero(row) for row in moves)
    return Step(ready, run(model, ready, bricks), orders, moved, (False,) * data.nenv)
