"""Routes of the simulation's committed pose export frames across environment shards."""

from types import SimpleNamespace

from neuron_sim import ops


def run(sim, time, groups, G=1):
    """Return the ``PosePublication`` of the attached pose export partitioned by ``groups``.

    ``groups`` is the number of shards or the environment rows of each shard, as
    ``pose_publish_shard_layout.build`` takes them; the rows carry the current simulation time. Needs
    ``Options(poses=...)`` attached with the host pose export; otherwise ``build`` raises ``ValueError``.
    """
    batch = SimpleNamespace(nenv=len(time), dtype=time.dtype, time=time)
    return ops.locate('pose_publish_shard_layout', 'host').build(sim._model, batch, groups, G=G)
