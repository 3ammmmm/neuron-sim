"""Tool glue of ``cloth_coupling_shard``: ``sim.tool('cloth_coupling_shard', previous=..., core=0, others=...)``.

Maps the cloth seams and cloth-to-rigid attachments of the attached cloth-rigid link by stable identity
(``map_cloth_coupling``). The current link state of this Sim is the batch of core ``core``; ``others``
maps further cores to Sims with a cloth-rigid link of the same cloth model, whose link states are
read the same way. Pass the map returned before environments moved as ``previous``: the new map
then gives each seam and attachment its source and target location and the released attachments.
Nothing is written.
"""

from neuron_sim import ops
from neuron_sim.coupling.wiring import _joined

__all__ = ['FIELDS', 'run']

FIELDS = ('cloth_env_id', 'cloth_count', 'cloth_position', 'cloth_face_id', 'cloth_faces', 'cloth_seam_id',
          'cloth_seam_edges', 'cloth_seam_active', 'cloth_seam_damage', 'exchange_face_active',
          'exchange_attachment_id', 'exchange_active', 'exchange_attachment_face', 'exchange_attachment_seam',
          'exchange_body', 'exchange_xpos')


def _batch(sim):
    solver = sim.solver('coupling')
    if solver.pair != ('cloth', 'rigid'):
        raise ValueError(f'cloth_coupling_shard needs the cloth-rigid coupling link; '
                         f'attached: {_joined.attached(solver)}')
    return solver.read(*FIELDS)


def run(sim, previous=None, core=0, others=None):
    """Return ``map_cloth_coupling({core: link state of sim, **others}, previous)``."""
    shards = {core: _batch(sim)}
    for other_core, other in (others or {}).items():
        if other_core in shards:
            raise ValueError(f'cloth_coupling_shard: core {other_core} given twice')
        shards[other_core] = _batch(other)
    return ops.locate('cloth_coupling_shard', 'host').map_cloth_coupling(shards, previous)
