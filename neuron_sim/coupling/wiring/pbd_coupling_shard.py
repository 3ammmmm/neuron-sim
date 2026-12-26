"""Matches the settled PBD-rigid attachments of the attached link to destination shards by stable identity."""

import numpy as np

from neuron_sim.coupling.wiring import _joined


def shard(sim, core=0, env_id=None):
    """The attached pbd-rigid link as one source shard: its rows, identities and committed history."""
    from neuron_sim.coupling.pbd_rigid import pbd_rigid_step
    from neuron_sim.coupling.pbd_rigid.pbd_coupling_shard import CouplingShard
    from neuron_sim.coupling.wiring import pbd_rigid_restore

    solver = sim.solver('coupling')
    if solver.pair != ('pbd', 'rigid'):
        raise ValueError(f'pbd_coupling_shard needs the pbd-rigid link; attached: {_joined.attached(solver)}')
    if sim._device == 'trn':
        raise NotImplementedError('pbd_coupling_shard: the resident pbd-rigid step keeps its ledger on the device')
    config = pbd_rigid_step._config(sim._model)
    state = solver.read('valid', 'pbd_enabled', pbd_rigid_step._key('body_valid'))
    count = len(state['valid'])
    return CouplingShard(core, np.arange(count, dtype=np.int64) if env_id is None else np.asarray(env_id),
                         state['pbd_enabled'], np.array(config.topology.node_id, np.uint64),
                         np.array(config.rigid_id, np.uint64), state['valid'],
                         state[pbd_rigid_step._key('body_valid')], pbd_rigid_restore.committed(solver))


def run(sim, after, core=0, env_id=None, before=()):
    from neuron_sim.coupling.pbd_rigid.pbd_coupling_shard import migrate_coupling

    return migrate_coupling((shard(sim, core, env_id), *before), tuple(after))
