"""sph_cable_body as the step of the sph-cable-rigid link, against the operator on the link's arrays.

The cable hangs on no body here, so the particles and the cable do not depend on the bodies and the link puts
no load on them.
"""

import numpy as np
from numpy.testing import assert_allclose

import neuron_sim as ns
from neuron_sim import ops
from neuron_sim.sim import Sim
from tests.cloth.wiring.case import DT, XML
from tests.coupling.wiring.test_mpm_cable_body import NENV


def particles(rng):
    """Four SPH particles near the cable, with a given fluid density."""
    return dict(position=rng.uniform(.25, .75, (NENV, 4, 3)).astype(np.float32),
                velocity=rng.uniform(-.5, .5, (NENV, 4, 3)).astype(np.float32),
                mass=np.ones((NENV, 4), np.float32), density=np.full((NENV, 4), 1000., np.float32),
                valid=np.ones((NENV, 4), bool))


def bodies(nbody):
    """The model's bodies as the link takes them at rest: no body is bound, so their values do not matter."""
    return dict(xpos=np.zeros((NENV, nbody, 3), np.float32),
                xquat=np.tile(np.float32([1, 0, 0, 0]), (NENV, nbody, 1)),
                body_velocity=np.zeros((NENV, nbody, 3), np.float32), omega=np.zeros((NENV, nbody, 3), np.float32),
                body_mass=np.zeros(nbody, np.float32), inertia=np.zeros((nbody, 3, 3), np.float32))


def arrays():
    """Four particles and a four-node cable with one fixed end, and the operator's arrays."""
    rng = np.random.default_rng(41)
    cable = dict(position=np.broadcast_to(np.array([[.2, .5, .5], [.4, .5, .5], [.6, .5, .5], [.8, .5, .5]],
                                                   np.float32), (NENV, 4, 3)).copy(),
                 velocity=rng.uniform(-.5, .5, (NENV, 4, 3)).astype(np.float32),
                 inv_mass=np.ones((NENV, 4), np.float32), fixed=np.zeros((NENV, 4), bool))
    cable['fixed'][:, 0] = True
    return dict(sph=particles(rng), cable=cable, edges=np.array([[0, 1], [1, 2], [2, 3]]),
                rest_length=np.float32(.2), stiffness=4., damping=.25, smoothing_length=.5, axial_drag=.5,
                transverse_drag=2., body_id=np.full(4, -1), anchor=np.zeros(3, np.float32))


def test_link_kinds():
    link = ns.coupling.Link('rigid', 'cable', 'sph', **arrays())
    assert not link.joined and link.pair == ('sph', 'cable', 'rigid')


def fluid_density(sph, smoothing_length):
    """The fluid-only density the link forms from the current particles at the start of a step."""
    return ops.reference('sph_density')(sph['position'], sph['mass'], sph['valid'], smoothing_length)[2]


def expected_step(sim, given, sph, cable):
    """The operator on ``sph`` and ``cable`` with the density formed from the particles."""
    parameters = {name: given[name] for name in ('edges', 'rest_length', 'stiffness', 'damping', 'smoothing_length',
                                                 'axial_drag', 'transverse_drag', 'body_id', 'anchor')}
    return ops.reference('sph_cable_body')(
        sph['position'], sph['velocity'], sph['mass'], fluid_density(sph, given['smoothing_length']), sph['valid'],
        cable['position'], cable['velocity'], cable['inv_mass'], dt=np.float32(DT), fixed=cable['fixed'],
        **bodies(sim._model.nbody), **parameters)


def test_sph_cable_body_step():
    given = arrays()
    sim = Sim(XML, NENV, 'reference')
    sim.attach(ns.coupling.Options(ns.coupling.Link('sph', 'cable', 'rigid', **given)))
    sim.step()
    state = sim.solver('coupling').read()
    sph, cable = given['sph'], given['cable']
    expected = expected_step(sim, given, sph, cable)
    assert not np.array_equal(expected.vel, sph['velocity'])
    assert_allclose(state['sph_density'], fluid_density(sph, given['smoothing_length']))
    assert_allclose(state['sph_position'], expected.pos)
    assert_allclose(state['sph_velocity'], expected.vel)
    assert_allclose(state['cable_position'], expected.position)
    assert_allclose(state['cable_velocity'], expected.velocity)
    assert_allclose(state['cable_reaction'], expected.reaction)
    assert not state['qfrc_coupling'].any()


def test_sph_cable_body_density_follows_particles():
    """The second step runs on the density of the moved particles, not on the density given at attach."""
    given = arrays()
    sim = Sim(XML, NENV, 'reference')
    sim.attach(ns.coupling.Options(ns.coupling.Link('sph', 'cable', 'rigid', **given)))
    sim.step()
    sim.step()
    state = sim.solver('coupling').read()
    first = expected_step(sim, given, given['sph'], given['cable'])
    sph = dict(given['sph'], position=first.pos, velocity=first.vel)
    cable = dict(given['cable'], position=first.position, velocity=first.velocity)
    second = expected_step(sim, given, sph, cable)
    density = fluid_density(sph, given['smoothing_length'])
    assert not np.array_equal(density, fluid_density(given['sph'], given['smoothing_length']))
    assert_allclose(state['sph_density'], density, rtol=1e-5)
    assert_allclose(state['sph_position'], second.pos, rtol=1e-5, atol=1e-6)
    assert_allclose(state['sph_velocity'], second.vel, rtol=1e-5, atol=1e-6)
    assert_allclose(state['cable_position'], second.position, rtol=1e-5, atol=1e-6)
    assert_allclose(state['cable_velocity'], second.velocity, rtol=1e-5, atol=1e-6)
