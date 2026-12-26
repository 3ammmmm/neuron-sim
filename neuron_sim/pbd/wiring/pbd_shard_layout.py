"""Row transfers of a simulation's PBD advance between the global batch and core shards."""


def run(sim, groups, G=1):
    """Return ``pbd_shard_layout.build`` of the simulation's model and batch for one activity snapshot.

    ``groups`` is a core count or a partition of the environment IDs; ``G`` the group size of a
    tile. Rebuild after ``Solver.write(enabled=...)``. Needs the batch on the host (``cpu`` or
    ``simulator``) and no ``Options(carried=...)`` fields, which are not part of the advance's binding.
    """
    from neuron_sim.pbd.core import pbd_shard_layout

    return pbd_shard_layout.build(sim._model, sim._data, groups, G=G)
