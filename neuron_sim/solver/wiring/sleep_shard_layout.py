"""Snapshot transfer layout of the attached sleep advance between environment shards.

``sim.tool('sleep_shard_layout', before=shards, after=shards)`` returns the ``SleepShardLayout`` of
``sleep_shard_layout.plan_sleep_migration`` for the simulation's sleep advance: its declared fields grouped
as history, inputs, events, masks and scratch, and the row transfers from the ``before`` to the ``after``
placement (``Shard`` values of ``runtime.shard.shard_state_migration``). Nothing is moved. Needs
``Options(sleep=Sleep(...))``.
"""

from neuron_sim.solver.sleep.sleep_shard_layout import plan_sleep_migration


def run(sim, before, after):
    if sim.solver('solver').options.sleep is None:
        raise ValueError('sleep_shard_layout: plans the sleep advance; attach ns.solver.Options(sleep=Sleep(...))')
    return plan_sleep_migration(sim._model, before, after)
