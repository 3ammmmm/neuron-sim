"""sph_wall_binding as a tool of the sph-rigid link: attachments resolved to sample slots and their offsets set."""

import numpy as np
from numpy.testing import assert_array_equal

import neuron_sim as ns
from neuron_sim.coupling.sph_rigid import sph_rigid_step as coupled
from neuron_sim.coupling.sph_rigid.sph_wall_binding import Attachment, bind_sph_wall
from neuron_sim.runtime import step_extension
from tests.coupling.sph_rigid.test_sph_rigid_step_behaviour import CONFIG, scene


def sph_link(count=3, local=None):
    """The step test's SPH-rigid scene attached as ns.coupling.Link('sph', 'rigid')."""
    sim, data, offset, owner = scene('reference', count)
    sim.attach(ns.coupling.Options(ns.coupling.Link('sph', 'rigid', config=CONFIG, initial=data, wall_body_id=owner,
                                                    boundary_local=offset if local is None else local)))
    return sim, offset, owner


def bodies(sim, count):
    return np.broadcast_to(np.arange(sim._model.nbody, dtype=np.int32), (count, sim._model.nbody))


def test_sph_wall_binding_tool():
    count = 3
    sim, local, owner = sph_link(count)
    moved = local.copy()
    moved[..., 1] = .375
    attachments = [Attachment(env, 0, int(owner[env, 0]), 0, tuple(moved[env, 0])) for env in range(count)]
    entry = coupled.read_state(sim)
    binding = sim.tool('sph_wall_binding', attachments=attachments)
    expected = bind_sph_wall(0, attachments=attachments, particle_id=entry.particle_id, valid=entry.valid,
                             boundary_id=np.zeros((count, 1), np.int32), boundary_valid=entry.boundary_valid,
                             body_id=bodies(sim, count), wall_id=entry.wall_id, wall_body_id=owner,
                             fixed=np.broadcast_to(sim._model.body_weldid == 0, (count, sim._model.nbody)),
                             pair=entry.boundary_pair, pair_valid=entry.boundary_pair_valid, dtype=np.float32)
    assert binding.points == expected.points
    for name, value in expected.exchange_inputs().items():
        assert_array_equal(getattr(binding, name), value)
    assert_array_equal(step_extension.read_state(sim)['sph_local'], moved)
    reference, _, _ = sph_link(count, moved)
    sim.step()
    reference.step()
    assert_array_equal(coupled.read_state(sim).pos, coupled.read_state(reference).pos)
    assert_array_equal(sim.read('qvel')['qvel'], reference.read('qvel')['qvel'])
