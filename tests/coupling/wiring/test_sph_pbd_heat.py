"""sph_pbd_heat on the joined sph-pbd link, against the operator on the state both topics just advanced to.

``joined`` attaches the SPH unit case and the PBD unit case together; the other tests of the sph-pbd link import
it.
"""

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

import neuron_sim as ns
from neuron_sim import ops
from neuron_sim.sim import Sim
from tests.cloth.wiring import case
from tests.coupling.wiring.test_cloth_pbd_heat import NENV, pbd_options
from tests.sph.wiring.test_sph_compression_loss import CONFIG, state

CONSTANTS = dict(heat_capacity=4., node_heat_capacity=3., smoothing_length=4., conductance=2.)


def joined(*terms):
    """The SPH unit case and the PBD unit case with carried node temperatures attached together and, with
    ``terms``, the joined sph-pbd link running them."""
    options = (ns.sph.Options(CONFIG, state(nenv=NENV)), pbd_options())
    if terms:
        options += (ns.coupling.Options(ns.coupling.Link('sph', 'pbd'), terms=terms),)
    sim = Sim(case.XML, NENV, 'reference')
    sim.attach(*options)
    return sim


def test_sph_pbd_heat():
    plain, heated = joined(), joined(ops.Use('sph_pbd_heat', **CONSTANTS))
    plain.step()
    heated.step()
    fluid = plain.solver('sph').read('pos', 'temperature', 'valid')
    pbd = plain.solver('pbd').read('position', 'valid', 'thermal_temperature')
    held = pbd['thermal_temperature']
    shape = fluid['temperature'].shape
    expected = ops.reference('sph_pbd_heat')(
        fluid['pos'], fluid['temperature'], np.full(shape, 4, np.float32), fluid['valid'], np.zeros(shape, bool),
        np.full(shape, 4, np.float32), pbd['position'].astype(np.float32), held.astype(np.float32),
        np.full(held.shape, 3, np.float32), pbd['valid'], np.zeros(held.shape, bool), np.float32(2),
        np.float32(case.DT))
    assert not np.array_equal(expected['temperature'], fluid['temperature'])
    assert_allclose(heated.solver('sph').read('temperature')['temperature'], expected['temperature'])
    assert_allclose(heated.solver('pbd').read('thermal_temperature')['thermal_temperature'],
                    expected['node_temperature'])


def test_pbd_environment_switched_off_keeps_its_temperatures():
    """PBD ``enabled`` false in environment 1: its PBD nodes are held at their temperature, as fixed ones."""
    sim = joined(ops.Use('sph_pbd_heat', **CONSTANTS))
    enabled = np.ones(sim.nenv, bool)
    enabled[1] = False
    sim.solver('pbd').write(enabled=enabled)
    before = sim.solver('pbd').read('thermal_temperature')['thermal_temperature'].copy()
    sim.step()
    after = sim.solver('pbd').read('thermal_temperature')['thermal_temperature']
    assert_array_equal(after[1], before[1])
