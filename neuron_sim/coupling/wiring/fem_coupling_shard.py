"""Tool glue of ``fem_coupling_shard``: ``sim.tool('fem_coupling_shard', core=0)``.

Builds the identity and settlement ledger (``CouplingFrame``) of one rigid step of the attached
fem-rigid link: the link's exchange model gives the attachments (link, element, corner nodes and
body identities), the link's material substep edges give every environment's clock, from the first
edge to the last. The environments of this Sim are the rows of core ``core`` in batch order. Stage,
settle, migrate and publish through the returned frame. Nothing is written.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.coupling.wiring import _joined

__all__ = ['run']


def run(sim, core=0):
    """Return ``CouplingFrame(links, (Shard(core, nenv, rows),), edges[0], edges[-1], clocks)`` for ``sim``."""
    from neuron_sim.coupling.fem_rigid import fem_rigid_step
    from neuron_sim.runtime.shard.shard_state_migration import Shard

    solver = sim.solver('coupling')
    if solver.pair != ('fem', 'rigid'):
        raise ValueError(f'fem_coupling_shard needs the fem-rigid coupling link; attached: {_joined.attached(solver)}')
    links, edges, _ = sim._model.stat[fem_rigid_step.__name__]
    env_id = np.asarray(solver.read('env_id')['env_id'])
    rows = tuple((int(env), row) for row, env in enumerate(env_id))
    clocks = {env: tuple(edges) for env, _ in rows}
    frame = ops.locate('fem_coupling_shard', 'host').CouplingFrame
    return frame(links, (Shard(core, len(rows), rows),), edges[0], edges[-1], clocks)
