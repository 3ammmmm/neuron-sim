"""Gathers selected environments of the settled SPH-rigid link into a new shard with rebound ports."""

import numpy as np


def source(sim, env_id=None, attachment_id=None):
    """The settled SPH-rigid link as a source mapping, and the ports of its last step.

    Environment identities default to the row numbers and attachment identities to the sample slots.
    """
    from neuron_sim.coupling.sph_rigid.sph_coupling_shard import _ROUTING
    from neuron_sim.coupling.sph_rigid.sph_rigid_ports import bind_sph_rigid_ports
    from neuron_sim.coupling.wiring.sph_wall_binding import bodies, frame, link
    from neuron_sim.sph.core import sph_step_state as sph

    solver = link(sim, 'sph_coupling_shard')
    settled = frame(sim) - 1
    if settled < 0:
        raise ValueError('sph_coupling_shard: no settled exchange; step the simulation first')
    state = solver.read(*sph.STATE, 'boundary_valid', 'wall_id', 'boundary_mass', 'sph_sample_id', 'sph_owner',
                        'sph_local')
    count, samples = state['boundary_valid'].shape
    rigid = sim.read('xipos', 'xquat', 'cvel')
    values = {name: state[name] for name in sph.STATE}
    values.update(boundary_id=state['sph_sample_id'], body_id=bodies(sim, count),
                  boundary_valid=state['boundary_valid'], wall_id=state['wall_id'], wall_body_id=state['sph_owner'],
                  env_id=np.arange(count, dtype=np.int64) if env_id is None else np.asarray(env_id),
                  attachment_id=(np.broadcast_to(np.arange(samples, dtype=np.int64), (count, samples))
                                 if attachment_id is None else np.asarray(attachment_id)),
                  boundary_local=state['sph_local'], boundary_mass=state['boundary_mass'], xpos=rigid['xipos'],
                  xquat=rigid['xquat'], velocity=rigid['cvel'][..., 3:], omega=rigid['cvel'][..., :3],
                  committed_step=np.full(count, settled, np.int64))
    return values, bind_sph_rigid_ports(settled, **{name: values[name] for name in _ROUTING})


def run(sim, target, env_id=None, attachment_id=None):
    from neuron_sim.coupling.sph_rigid.sph_coupling_shard import migrate_sph_coupling

    values, ports = source(sim, env_id, attachment_id)
    return migrate_sph_coupling(values, target, ports)
