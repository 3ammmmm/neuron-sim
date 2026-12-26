"""The ``after`` term ``sph_scalar_transport`` against the operator on the frame the step left.

Also defines ``CONFIG``, ``FRACTIONS``, ``cloud`` and ``stepped``, the small SPH case the other
term-state tests of this folder import.
"""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

import neuron_sim as ns
from neuron_sim import ops
from neuron_sim.sph.wiring._frame import frame
from tests.runtime.test_step_extension_behaviour import XML

CONFIG = ns.sph.Config(4, 6)
FRACTIONS = np.array([[.75, .25], [.125, .5], [.5, 0.], [0., 1.]], np.float32)


def cloud(config=CONFIG, nenv=2):
    """Four particles within one support radius, materials 0, 0, 1, 1; environment 1 differs in one position."""
    data = ns.sph.state(config, nenv)
    data.pos[:] = [[.25, .25, .25], [.75, .25, .25], [.25, .75, .25], [.75, .75, .5]]
    data.pos[1:, 3] = [.5, .5, .75]
    data.vel[:, 0] = [.125, 0., 0.]
    data.temperature[:] = [300., 310., 305., 295.]
    data.material_id[:, 2:] = 1
    data.dt[:] = .015625
    return data


def stepped(term, data=None, config=CONFIG, **term_state):
    """Two reference-device simulations from ``data``, with and without ``term``, each stepped once."""
    data = cloud(config) if data is None else data
    sims = []
    for terms in ((term,), ()):
        sim = ns.Sim(XML, data.nenv, device='reference')
        sim.attach(ns.sph.Options(config, data, terms=terms, **term_state))
        sim.step()
        sims.append(sim)
    return sims


def test_scalar_transport_after_step():
    start = np.broadcast_to(FRACTIONS, (2, 4, 2)).copy()
    sim, plain = stepped(ns.ops.Use('sph_scalar_transport', diffusivity=.5, fixed=False), concentration=start)
    fields = frame(plain)
    dt = plain.solver('sph').read('dt')['dt']
    expected = ops.reference('sph_scalar_transport')(
        fields['pos'], fields['mass'], fields['density'], start, fields['support'][0], .5, dt, fields['valid'],
        fields['pair'], fields['pair_valid'], fixed=np.zeros((2, 4), bool), cumulative_exchange=np.zeros_like(start))
    assert not np.array_equal(expected['concentration'], start)
    actual = sim.solver('sph').read('pos', 'concentration', 'cumulative_exchange')
    assert_array_equal(actual['pos'], fields['pos'])
    assert_array_equal(actual['concentration'], expected['concentration'])
    assert_array_equal(actual['cumulative_exchange'], expected['cumulative_exchange'])
    assert_array_equal(plain.solver('sph').read('concentration')['concentration'], start)
    sim.solver('sph').reset()
    assert_array_equal(sim.solver('sph').read('concentration')['concentration'], start)


def test_scalar_transport_needs_concentration():
    with pytest.raises(ValueError, match='concentration'):
        ns.Sim(XML, 2, device='reference').attach(ns.sph.Options(CONFIG, cloud(), terms=('sph_scalar_transport',)))
