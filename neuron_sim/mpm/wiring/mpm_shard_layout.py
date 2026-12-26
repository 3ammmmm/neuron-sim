"""Row map of the attached MPM frame onto one shard: ``sim.tool('mpm_shard_layout', physical_envs=..., mapping=...)``.

``mapping`` lists ``(batch row, shard row)`` pairs; ``physical_envs`` is the shard's row count.
The result says, for every field the attached advance reads, which scalar ranges move between the
batch and the shard (scatter one way, gather the other), which fields the shard rebuilds every step,
and which shard rows are padding. The advance is the one declared by ``Sim.attach``; its batch size
is the simulation's. Every advance the topic declares is mapped: the default elastic advance, the
fiber advance and the host composition of the selected stages and terms. Fields that the selected
operators add to the frame are copied with role ``added_state`` (axes as in
``neuron_sim.mpm.wiring.state.ADDED``), the simulation time a host stage reads with role ``input``.
"""

from neuron_sim.mpm.core import mpm_shard_layout
from neuron_sim.mpm.wiring import state

__all__ = ['run']


def run(sim, physical_envs, mapping):
    """Return the ``ShardLayout`` of the attached advance for ``mapping``."""
    added_axes = {name: entry[0] for name, entry in state.ADDED.items()}
    return mpm_shard_layout.build(sim._model, sim._data.nenv, physical_envs, mapping, added_axes=added_axes)
