"""Binds the attached loop graph and its state to the copy plan of a shard repartition."""

import numpy as np

from neuron_sim.constraint.wiring import _loop


def _shards(solver, shards):
    """One loop record per core of ``shards``: row ``local`` holds environment ``env_id``."""
    values = solver.read()
    batches = {}
    for shard in shards:
        rows = np.zeros(shard.nenv, np.intp)
        for env_id, local in shard.rows:
            rows[local] = env_id
        batches[shard.core] = _loop.record(values, rows)
    return batches


def run(sim, before, after, batches=None, target_model=None, topology=None):
    """Return the ``Move`` records that copy the loop state from the ``before`` shards to the ``after`` shards.

    ``before`` and ``after`` are ``shard_state_migration.Shard`` lists over this simulation's
    environment IDs. ``batches`` are the committed source records by core; when None they are cut from
    the current loop state of this simulation along ``before``. ``target_model`` is the ``LoopModel`` of a
    graph transition and ``topology`` its fresh target-order records by core; both default to the
    attached graph unchanged. Nothing is written. The moves cover the fields of the ``loop='sweep'``
    recovery (supported_loop_step); the outputs that ``loop='moving'`` adds are rewritten by every step
    and are not moved, and ``loop='wake'`` raises ``NotImplementedError``, because its carried sleep
    state would not move with the environments.
    """
    from neuron_sim.constraint.maximal import partition_closed_loop

    solver, graph = _loop.graph(sim, 'partition_closed_loop')
    _loop.refuse_carried(solver, 'partition_closed_loop')
    before, after = tuple(before), tuple(after)
    if batches is None:
        batches = _shards(solver, before)
    return partition_closed_loop.plan_closed_loop(graph, before, after, batches,
                                                  target_model=target_model, topology=topology)
