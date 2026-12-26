"""The query ``sph_periodic_section`` against the operator between two frames of the step."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.sph.wiring.test_sph_heat_transport import _sim

NORMAL = np.array([[1, 0, 0], [0, 1, 0]])
BOX = np.array([.2, 1., 1.], np.float32)
FRAME = ('particle_id', 'generation', 'valid', 'pos', 'crossings', 'mass', 'vel')


def test_periodic_section_query():
    sim = _sim()
    first = sim.query('sph_periodic_section', normal=NORMAL, box_size=BOX)
    assert not first['count'].any() and not first['mass_flux'].any()
    history = first['history']
    sim.step()
    actual = sim.query('sph_periodic_section', normal=NORMAL, box_size=BOX, history=history)
    current = sim.solver('sph').read(*FRAME)
    current['valid'] = current['valid'] & (current['mass'] > 0)
    current['center'] = np.zeros((len(current['pos']), len(NORMAL), 3), np.float32)
    expected = ops.reference('sph_periodic_section')(history, current, BOX, NORMAL)
    for name in ('count', 'mass_flux', 'momentum_flux'):
        assert_array_equal(actual[name], expected[name], err_msg=name)
    assert expected['mass_flux'][:, 0].all()
    for name, value in expected['history'].items():
        assert_array_equal(actual['history'][name], value, err_msg=name)
