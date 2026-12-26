"""Routing of row-indexed NoSlip contact history between shard snapshots of the attached simulation.

``sim.tool('noslip_shard_layout', shards=placement)`` returns the snapshot of the current frame cut along
``placement``: ``Shard`` values of ``runtime.shard.shard_state_migration`` with ``rows`` as a sequence,
where a row ``(env_id, local)`` takes environment ``env_id`` of the simulation. The snapshot is a tuple
of ``(Shard, rows)`` with the contact identities and active constraint rows of each shard.
``sim.tool('noslip_shard_layout', shards=placement, before=snapshot)`` cuts the current frame along the
new placement and returns the ``HistoryTransfer`` routes of
``noslip_shard_layout.plan_noslip_migration(model, before, after)``; ``new_ids``, ``reset_ids`` and
``history`` are passed on. Needs ``Options(noslip_iterations=n)``. Snapshots hold ``contact_geom`` in
model geom ids (the convex pieces of decomposed meshes), not the MJCF ids of ``sim.read``.
"""

from types import SimpleNamespace

import numpy as np

from neuron_sim.solver.noslip.noslip_shard_layout import plan_noslip_migration
from neuron_sim.solver.wiring import _read

_FIELDS = ('contact_cand', 'contact_geom', 'contact_dim', 'efc_active', 'efc_type', 'efc_id')


def _snapshot(sim, shards):
    values = _read.read(sim, *_FIELDS)
    result = []
    for shard in shards:
        rows = np.zeros(shard.nenv, dtype=np.intp)
        for env_id, local in shard.rows:
            if not 0 <= env_id < sim._data.nenv:
                raise ValueError(f'noslip_shard_layout: env_id {env_id} is not an environment of the simulation')
            if 0 <= local < shard.nenv:
                rows[local] = env_id
        result.append((shard, SimpleNamespace(nenv=shard.nenv,
                                              **{name: value[rows].copy() for name, value in values.items()})))
    return tuple(result)


def run(sim, shards, before=None, new_ids=(), reset_ids=(), history=None):
    if not sim.solver('solver').options.noslip_iterations:
        raise ValueError('noslip_shard_layout: routes NoSlip history; '
                         'attach ns.solver.Options(noslip_iterations=n)')
    after = _snapshot(sim, shards)
    if before is None:
        return after
    return plan_noslip_migration(sim._model, before, after, new_ids=new_ids, reset_ids=reset_ids, history=history)
