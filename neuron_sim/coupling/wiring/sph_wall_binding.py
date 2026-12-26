"""Resolves static wall attachments to the sample slots of the attached SPH-rigid link and sets their body offsets."""

import numpy as np

from neuron_sim.coupling.wiring import _joined


def frame(sim):
    """The frame number the next SPH-rigid step binds its ports at."""
    return int(round(float(sim.read('time')['time'][0]) / sim._model.opt.timestep))


def link(sim, name):
    """The coupling solver of the attached sph-rigid link."""
    solver = sim.solver('coupling')
    if solver.pair != ('sph', 'rigid'):
        raise ValueError(f'{name} needs the sph-rigid link; attached: {_joined.attached(solver)}')
    return solver


def bodies(sim, count):
    """Body identities as the SPH-rigid step binds them: the model body slots."""
    return np.broadcast_to(np.arange(sim._model.nbody, dtype=np.int32), (count, sim._model.nbody))


def run(sim, attachments):
    from neuron_sim.coupling.sph_rigid.sph_wall_binding import bind_sph_wall
    from neuron_sim.runtime import attach

    solver = link(sim, 'sph_wall_binding')
    state = solver.read('particle_id', 'valid', 'boundary_valid', 'wall_id', 'boundary_pair', 'boundary_pair_valid',
                        'sph_sample_id', 'sph_owner', 'sph_local')
    count = len(state['valid'])
    body_id = bodies(sim, count)
    fixed = np.broadcast_to(sim._model.body_weldid == 0, body_id.shape)
    binding = bind_sph_wall(frame(sim), attachments=attachments, particle_id=state['particle_id'],
                            valid=state['valid'], boundary_id=state['sph_sample_id'],
                            boundary_valid=state['boundary_valid'], body_id=body_id, wall_id=state['wall_id'],
                            wall_body_id=state['sph_owner'], fixed=fixed, pair=state['boundary_pair'],
                            pair_valid=state['boundary_pair_valid'], dtype=state['sph_local'].dtype)
    attach.write_state(sim, sph_local=np.array(binding.boundary_local))
    return binding
