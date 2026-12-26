"""Row map of the packed cable ports for environments that move between a device batch and its shards."""

from neuron_sim import ops


def run(sim, before, after, new_ids=(), reset_ids=()):
    """``cable_shard_layout`` of this simulation's model for the placements ``before`` and ``after``."""
    return ops.locate('cable_shard_layout', 'host').cable_shard_layout(sim._model, before, after, new_ids=new_ids,
                                                                        reset_ids=reset_ids)
