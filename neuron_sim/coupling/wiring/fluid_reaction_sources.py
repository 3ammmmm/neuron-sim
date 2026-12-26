"""Binds the contributing particles of each rigid-body reaction slot of the attached SPH-rigid or MPM-rigid link."""

from types import SimpleNamespace

import numpy as np

from neuron_sim.coupling.wiring import _joined


def run(sim, motion_version=None, env_id=None, grid_version=None):
    """Reaction sources of the last exchange; ``motion_version`` defaults to the current frame number.

    The MPM-rigid step leaves ``contact_version`` naming the next interval; the sources are bound for the
    interval of its last exchange, ``contact_version - 1``, against ``grid_version`` (default: the link's).
    """
    from neuron_sim.coupling.sph_rigid.fluid_reaction_sources import bind_mpm_sources, bind_sph_sources
    from neuron_sim.coupling.wiring.sph_wall_binding import bodies, frame

    solver = sim.solver('coupling')
    version = frame(sim) if motion_version is None else motion_version
    if solver.pair == ('sph', 'rigid'):
        if grid_version is not None:
            raise ValueError('fluid_reaction_sources: grid_version belongs to the mpm-rigid link')
        state = solver.read('particle_id', 'generation', 'valid', 'mass', 'boundary_valid', 'wall_id',
                            'boundary_pair', 'boundary_pair_valid', 'sph_sample_id', 'sph_owner')
        count = len(state['valid'])
        return bind_sph_sources(version, SimpleNamespace(**state),
                                env_id=np.arange(count, dtype=np.int64) if env_id is None else env_id,
                                boundary_id=state['sph_sample_id'], body_id=bodies(sim, count),
                                wall_body_id=state['sph_owner'])
    if solver.pair == ('mpm', 'rigid'):
        if env_id is not None:
            raise ValueError('fluid_reaction_sources: the mpm-rigid link carries its own env_id')
        state = solver.read()
        state['contact_version'] = state['contact_version'] - 1
        return bind_mpm_sources(version, SimpleNamespace(**state),
                                grid_version=state['grid_version'] if grid_version is None else grid_version)
    raise ValueError(f'fluid_reaction_sources needs the sph-rigid or mpm-rigid link; '
                     f'attached: {_joined.attached(solver)}')
