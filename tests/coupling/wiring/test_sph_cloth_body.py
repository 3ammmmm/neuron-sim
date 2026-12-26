"""sph_cloth_body as the step of the sph-cloth-rigid link, against the operator on the link's arrays.

The attachment is switched off here, so the particles and the cloth do not depend on the bodies and the link
puts no load on them.
"""

import numpy as np
from numpy.testing import assert_allclose

import neuron_sim as ns
from neuron_sim import ops
from neuron_sim.sim import Sim
from tests.cloth.wiring.case import DT, XML
from tests.coupling.wiring.test_mpm_cable_body import NENV
from tests.coupling.wiring.test_sph_cable_body import bodies, fluid_density, particles


def arrays():
    """Four particles and a four-node cloth with two samples and one inactive attachment."""
    rng = np.random.default_rng(43)
    cloth = dict(position=np.broadcast_to(np.array([[.3, .3, .5], [.7, .3, .5], [.3, .7, .5], [.7, .7, .5]],
                                                   np.float32), (NENV, 4, 3)).copy(),
                 velocity=rng.uniform(-.5, .5, (NENV, 4, 3)).astype(np.float32),
                 mass=np.ones((NENV, 4), np.float32), fixed=np.zeros((NENV, 4), bool))
    return dict(sph=particles(rng), cloth=cloth, triangles=np.array([[0, 1, 2], [1, 3, 2]]),
                sample_face=np.array([0, 1]), barycentric=np.full((2, 3), 1 / 3, np.float32), surface_density=.5,
                smoothing_length=.5, reference_density=1000., pressure_coefficient=2., viscosity=.125,
                bindings=np.array([[0, 1, 2, 1]]), weights=np.full((1, 3), 1 / 3, np.float32),
                local_offset=np.zeros(3, np.float32), stiffness=4., damping=.25, active=np.zeros((NENV, 1), bool))


def test_link_kinds():
    link = ns.coupling.Link('cloth', 'rigid', 'sph', **arrays())
    assert not link.joined and link.pair == ('sph', 'cloth', 'rigid')


def expected_step(sim, given, sph, cloth):
    """The operator on ``sph`` and ``cloth`` with the density formed from the particles."""
    parameters = {name: value for name, value in given.items() if name not in ('sph', 'cloth')}
    return ops.reference('sph_cloth_body')(
        pos=sph['position'], vel=sph['velocity'], mass=sph['mass'],
        fluid_density=fluid_density(sph, given['smoothing_length']), valid=sph['valid'], node_pos=cloth['position'],
        node_vel=cloth['velocity'], node_mass=cloth['mass'], fixed=cloth['fixed'], dt=np.float32(DT),
        **bodies(sim._model.nbody), **parameters)


def test_sph_cloth_body_step():
    given = arrays()
    sim = Sim(XML, NENV, 'reference')
    sim.attach(ns.coupling.Options(ns.coupling.Link('sph', 'cloth', 'rigid', **given)))
    sim.step()
    state = sim.solver('coupling').read()
    sph = given['sph']
    expected = expected_step(sim, given, sph, given['cloth'])
    assert not np.array_equal(expected['vel'], sph['velocity'])
    assert_allclose(state['sph_density'], fluid_density(sph, given['smoothing_length']))
    assert_allclose(state['sph_position'], expected['pos'])
    assert_allclose(state['sph_velocity'], expected['vel'])
    assert_allclose(state['cloth_position'], expected['node_pos'])
    assert_allclose(state['cloth_velocity'], expected['node_vel'])
    assert not state['qfrc_coupling'].any()


def test_sph_cloth_body_density_follows_particles():
    """The second step runs on the density of the moved particles, not on the density given at attach."""
    given = arrays()
    sim = Sim(XML, NENV, 'reference')
    sim.attach(ns.coupling.Options(ns.coupling.Link('sph', 'cloth', 'rigid', **given)))
    sim.step()
    sim.step()
    state = sim.solver('coupling').read()
    first = expected_step(sim, given, given['sph'], given['cloth'])
    sph = dict(given['sph'], position=first['pos'], velocity=first['vel'])
    cloth = dict(given['cloth'], position=first['node_pos'], velocity=first['node_vel'])
    second = expected_step(sim, given, sph, cloth)
    density = fluid_density(sph, given['smoothing_length'])
    assert not np.array_equal(density, fluid_density(given['sph'], given['smoothing_length']))
    assert_allclose(state['sph_density'], density, rtol=1e-5)
    assert_allclose(state['sph_position'], second['pos'], rtol=1e-5, atol=1e-6)
    assert_allclose(state['sph_velocity'], second['vel'], rtol=1e-5, atol=1e-6)
    assert_allclose(state['cloth_position'], second['node_pos'], rtol=1e-5, atol=1e-6)
    assert_allclose(state['cloth_velocity'], second['node_vel'], rtol=1e-5, atol=1e-6)
