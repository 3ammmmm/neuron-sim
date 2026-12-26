"""Binds the simulation's model and batch to the general drive's field transfers across environment shards."""

from neuron_sim.actuation.core import actuation_shard_layout
from neuron_sim.runtime.shard import environment_shards


def run(sim, groups, G=1):
    """Return the ``ActuationShardLayout`` of the simulation's batch partitioned by ``groups``.

    ``groups`` is the number of shards or the environment rows of each shard, as
    ``environment_shards.build`` takes them.
    """
    placement = environment_shards.build(sim._model, sim._data, groups, G=G)
    return actuation_shard_layout.build(sim._model, placement)
