"""sph_cloth_coupling as the step of the sph-cloth link, against the operator on the link's arrays."""

import numpy as np
from numpy.testing import assert_allclose

import neuron_sim as ns
from neuron_sim import ops
from neuron_sim.sim import Sim
from tests.cloth.wiring.case import DT, XML
from tests.coupling.wiring.test_mpm_cable_body import NENV
from tests.coupling.wiring.test_sph_cable_body import fluid_density
from tests.coupling.wiring.test_sph_cloth_body import arrays as body_arrays

KEYS = ('sph', 'cloth', 'triangles', 'sample_face', 'barycentric', 'surface_density', 'smoothing_length',
        'reference_density', 'pressure_coefficient', 'viscosity')


def arrays():
    """The particles, the cloth and the surface samples of the sph-cloth-rigid case, without its attachments."""
    given = body_arrays()
    return {name: given[name] for name in KEYS}


def test_link_kinds():
    assert ns.coupling.Link('sph', 'cloth').joined
    link = ns.coupling.Link('cloth', 'sph', **arrays())
    assert not link.joined and link.pair == ('sph', 'cloth')


def expected_step(given, sph, cloth):
    """The operator on ``sph`` and ``cloth`` with the density formed from the particles."""
    parameters = {name: value for name, value in given.items() if name not in ('sph', 'cloth')}
    return ops.reference('sph_cloth_coupling')(
        pos=sph['position'], vel=sph['velocity'], mass=sph['mass'],
        fluid_density=fluid_density(sph, given['smoothing_length']), valid=sph['valid'], node_pos=cloth['position'],
        node_vel=cloth['velocity'], node_mass=cloth['mass'], fixed=cloth['fixed'], dt=np.float32(DT), **parameters)


def test_sph_cloth_coupling_step():
    given = arrays()
    sim = Sim(XML, NENV, 'reference')
    sim.attach(ns.coupling.Options(ns.coupling.Link('sph', 'cloth', **given)))
    sim.step()
    state = sim.solver('coupling').read()
    sph = given['sph']
    expected = expected_step(given, sph, given['cloth'])
    assert not np.array_equal(expected['vel'], sph['velocity'])
    assert_allclose(state['sph_density'], fluid_density(sph, given['smoothing_length']))
    assert_allclose(state['sph_position'], expected['pos'])
    assert_allclose(state['sph_velocity'], expected['vel'])
    assert_allclose(state['cloth_position'], expected['node_pos'])
    assert_allclose(state['cloth_velocity'], expected['node_vel'])
    assert_allclose(state['cloth_reaction'], expected['fixed_reaction'])


def test_sph_cloth_coupling_density_follows_particles():
    """The second step runs on the density of the moved particles, not on the density given at attach."""
    given = arrays()
    sim = Sim(XML, NENV, 'reference')
    sim.attach(ns.coupling.Options(ns.coupling.Link('sph', 'cloth', **given)))
    sim.step()
    sim.step()
    state = sim.solver('coupling').read()
    first = expected_step(given, given['sph'], given['cloth'])
    sph = dict(given['sph'], position=first['pos'], velocity=first['vel'])
    cloth = dict(given['cloth'], position=first['node_pos'], velocity=first['node_vel'])
    second = expected_step(given, sph, cloth)
    density = fluid_density(sph, given['smoothing_length'])
    assert not np.array_equal(density, fluid_density(given['sph'], given['smoothing_length']))
    assert_allclose(state['sph_density'], density, rtol=1e-5)
    assert_allclose(state['sph_position'], second['pos'], rtol=1e-5, atol=1e-6)
    assert_allclose(state['sph_velocity'], second['vel'], rtol=1e-5, atol=1e-6)
    assert_allclose(state['cloth_position'], second['node_pos'], rtol=1e-5, atol=1e-6)
    assert_allclose(state['cloth_velocity'], second['node_vel'], rtol=1e-5, atol=1e-6)
    assert_allclose(state['cloth_reaction'], second['fixed_reaction'], rtol=1e-5, atol=1e-6)
