"""Binds the simulation's FEM model and batch to the description of its environment-shard partition and migration."""

from neuron_sim.fem.core import fem_shard_layout


def run(sim, groups, G=1):
    """Return the ``FemShardLayout`` of the simulation's FEM batch partitioned by ``groups``.

    ``groups`` is the number of shards or the environment rows of each shard, as
    ``fem_shard_layout.build`` takes them. The description covers the elastic and the history advance
    as attached without terms or variants; any other declaration raises ``ValueError``.
    """
    return fem_shard_layout.build(sim._model, sim._data, groups, G=G)
