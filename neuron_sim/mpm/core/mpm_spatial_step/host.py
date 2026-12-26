"""Host side of the bucketed MPM step: the stencil the step will compute, the slot order, and re-bucketing.

The wide step reads its ports in slot order, bucket by bucket (``static``). The host keeps the particles in that
order as the topology owner: ``plan`` gives a slot order from scratch, ``rebucket`` moves only the particles that
became strays, and ``permute`` applies an order to every particle field of a batch. Identities (``env_id``,
``particle_id``) move with the particles, so the owner can follow them.

Re-bucketing swaps each stray with an empty slot (an inactive particle) of a bucket whose window holds its whole
stencil, its home bucket first, then the nearest. When no such bucket has an empty slot the order is planned again
from scratch; when a brick is home to more active particles than a bucket holds, that fails with ValueError and
the bricks must be planned again (``static.plan_bricks``), which is a new model.

A wide step with ``mpm_rebucket`` keeps the order itself (``reference.rebucket`` models it); the host then only
steps in when the step could not place a stray: ``repair`` re-buckets the environments of a frame mapping (the MPM
solver's state, environment first), and ``arrange`` plans a whole frame from scratch, as ``scene.build`` does for
the first frame.
"""

import numpy as np

from neuron_sim.mpm.core import mpm_step_state as state
from neuron_sim.mpm.core.mpm_spatial_step import static
from neuron_sim.mpm.core.mpm_wide_step import static as wide
from neuron_sim.mpm.material.mpm_elastic_step.reference import _stencil


def lattice(grid_position, grid_shape):
    """Origin and per-axis spacing of a z-fastest Cartesian node table ``(nnode, 3)``, read as the MPM step reads
    them: node 0, and the first step along each axis."""
    nodes = np.asarray(grid_position).reshape(*grid_shape, 3)
    origin = nodes[0, 0, 0]
    spacing = np.array([nodes[1, 0, 0, 0], nodes[0, 1, 0, 1], nodes[0, 0, 1, 2]]) - origin
    return origin, spacing


def stencil(position, valid, grid_position, grid_shape):
    """``(active, node_index)`` of one environment's particles as the step computes them: active ``(n,)`` bool
    (valid and inside the closed grid) and the eight stencil nodes ``(n, 8)`` int64, z fastest, base node first."""
    origin, spacing = lattice(grid_position, grid_shape)
    active, index, _, _ = _stencil(np.asarray(position), np.asarray(valid, bool), origin, spacing, tuple(grid_shape))
    return active, index.astype(np.int64)


def plan(bricks, node_index, active):
    """A slot order from scratch for one environment: ``(nparticle,)`` int64, slot ``k`` takes the particle of
    slot ``order[k]``.

    Bucket by bucket: the active particles the brick is home to, in their current order, then inactive ones.
    One brick keeps the current order. Raises ValueError when a brick is home to more active particles than a
    bucket holds.
    """
    active = np.asarray(active, bool)
    if active.shape != (bricks.nparticle,):
        raise ValueError(f'{active.shape} particles given for {bricks.nparticle} slots')
    order = np.arange(bricks.nparticle, dtype=np.int64)
    if bricks.count == 1:
        return order
    home = static.homes(node_index, active, bricks)
    members = np.bincount(home[active], minlength=bricks.count)
    if (members > bricks.capacity).any():
        brick = int(members.argmax())
        raise ValueError(f'brick {brick} is home to {int(members[brick])} active particles, more than a bucket of '
                         f'{bricks.capacity} slots holds: plan the bricks again (plan_bricks)')
    idle = np.flatnonzero(~active)
    used = 0
    for brick in range(bricks.count):
        mine = np.flatnonzero(home == brick)
        start, fill = brick * bricks.capacity, bricks.capacity - len(mine)
        order[start:start + len(mine)] = mine
        order[start + len(mine):start + bricks.capacity] = idle[used:used + fill]
        used += fill
    return order


def rebucket(bricks, node_index, active):
    """Move one environment's strays. Returns ``(order, moved, replanned)``.

    ``node_index`` ``(nparticle, 8)`` and ``active`` ``(nparticle,)`` in the current slot order. ``order`` is
    the new slot order (the identity when there is no stray), ``moved`` the current slots of the particles that
    were strays, ascending, and ``replanned`` True when the order was planned again from scratch.
    """
    node_index = np.asarray(node_index, np.int64)
    active = np.asarray(active, bool)
    identity = np.arange(bricks.nparticle, dtype=np.int64)
    moved = np.flatnonzero(static.strays(node_index, active, bricks))
    if not moved.size:
        return identity, moved, False
    bucket = static.slot_buckets(bricks)
    content = identity.copy()
    empty = {brick: list(np.flatnonzero(~active & (bucket == brick))) for brick in range(bricks.count)}
    homes = static.homes(node_index, active, bricks)
    everyone = np.arange(bricks.count)
    for slot in moved.tolist():
        fits = static.inside(np.broadcast_to(node_index[slot], (bricks.count, 8)),
                             np.ones((bricks.count, 8), bool), everyone, bricks)
        choices = sorted(np.flatnonzero(fits).tolist(), key=lambda brick: (abs(brick - homes[slot]), brick))
        target = next((brick for brick in choices if empty[brick]), None)
        if target is None:
            return plan(bricks, node_index, active), moved, True
        free = empty[target].pop(0)
        content[slot], content[free] = content[free], content[slot]
        empty[int(bucket[slot])].append(slot)
        empty[int(bucket[slot])].sort()
    return content, moved, False


def permute(model, data, order):
    """``data`` with every particle field of each environment in a new slot order: slot ``k`` of environment
    ``e`` takes the particle of slot ``order[e, k]`` (an ``(nparticle,)`` order serves every environment).

    Only the history the step reads matters for the step; scratch and identities move along all the same.
    """
    layout = state.build(model, data.nenv, data.dtype)
    if layout.materials is not None:
        raise NotImplementedError('the bucketed step has no fiber ports')
    count = layout.dimensions.nparticle
    order = np.broadcast_to(static.check_order(order, count), (data.nenv, count))
    changes = {}
    for name, axes in layout.axes.items():
        if axes[1:2] == ('particle',):
            value = getattr(data, name)
            changes[name] = np.take_along_axis(value, order.reshape(order.shape + (1,) * (value.ndim - 2)), axis=1)
    return data.replace(**changes)


def prepare(model, data, bricks=None):
    """Plan every environment's slot order from scratch and apply it. Returns ``(data, order)``, ``order``
    ``(nenv, nparticle)``. ``bricks`` defaults to the model's (``mpm_wide_step.static.of``)."""
    bricks = wide.of(model) if bricks is None else bricks
    orders = []
    for env in range(data.nenv):
        active, node_index = stencil(data.particle_position[env], data.particle_valid[env],
                                     data.grid_position[env], bricks.grid_shape)
        orders.append(plan(bricks, node_index, active))
    order = np.array(orders, np.int64).reshape(data.nenv, bricks.nparticle)
    return permute(model, data, order), order


def _particle_fields(frame):
    """The names of ``frame`` (a mapping by field) whose first axis after the environment is the particle."""
    return tuple(name for name in frame if tuple(state.AXES.get(name, ()))[:1] == ('particle',))


def _reorder(frame, names, env, order):
    """Apply the slot order ``order`` to the particle fields ``names`` of environment ``env``, in place."""
    for name in names:
        frame[name][env] = frame[name][env][order]


def arrange(bricks, frame):
    """Plan every environment of a frame from scratch (:func:`plan`). Returns ``(frame, order)``: a new mapping
    with every particle field in the new slot order, and ``order`` ``(nenv, nparticle)``.

    ``frame`` maps field names to arrays with the environment first (an ``ns.mpm.Options`` state); it needs
    ``particle_position``, ``particle_valid`` and ``grid_position``. Raises ValueError as :func:`plan`.
    """
    out = {name: np.array(value, copy=True) for name, value in frame.items()}
    names = _particle_fields(out)
    nenv = len(out['particle_position'])
    orders = np.empty((nenv, bricks.nparticle), np.int64)
    for env in range(nenv):
        active, node_index = stencil(out['particle_position'][env], out['particle_valid'][env],
                                     out['grid_position'][env], bricks.grid_shape)
        orders[env] = plan(bricks, node_index, active)
        _reorder(out, names, env, orders[env])
    return out, orders


def repair(bricks, frame, envs=None):
    """The host fallback of a step that keeps its own bucket order: re-bucket the strays of environments ``envs``
    (default all) of a frame mapping in place (:func:`rebucket`). Returns ``(repaired, failed)``: the environments
    whose order changed, and those whose bricks are home to more active particles than a bucket holds (left as
    they are: their strays stay strays, flagged in ``abnormal`` by the next step).
    """
    names = _particle_fields(frame)
    nenv = len(frame['particle_position'])
    repaired, failed = [], []
    for env in range(nenv) if envs is None else envs:
        active, node_index = stencil(frame['particle_position'][env], frame['particle_valid'][env],
                                     frame['grid_position'][env], bricks.grid_shape)
        try:
            order, moved, _ = rebucket(bricks, node_index, active)
        except ValueError:
            failed.append(int(env))
            continue
        if moved.size:
            _reorder(frame, names, env, order)
            repaired.append(int(env))
    return tuple(repaired), tuple(failed)
