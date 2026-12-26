"""The query ``sph_section_flux`` against the operator between two frames of the step."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.sph.wiring.test_sph_heat_transport import _sim

CENTER = np.array([.55, 0., 0.], np.float32)
HALF_EDGES = np.array([[0., 1., 0.], [0., 0., 1.]], np.float32)


def test_section_flux_query():
    sim = _sim()
    first = sim.query('sph_section_flux', center=CENTER, half_edges=HALF_EDGES, heat_capacity=2.)
    assert not first['count'].any()
    start = first['frame']
    sim.step()
    actual = sim.query('sph_section_flux', center=CENTER, half_edges=HALF_EDGES, heat_capacity=2., start=start)
    end = sim.solver('sph').read('pos', 'vel', 'mass', 'temperature', 'valid', 'particle_id')
    shape = end['mass'].shape
    end['valid'] = end['valid'] & (end['mass'] > 0)
    end.update(heat_capacity=np.full(shape, 2., np.float32), concentration=np.zeros((*shape, 1), np.float32))
    expected = ops.reference('sph_section_flux')(start, end, CENTER, CENTER, HALF_EDGES)
    assert expected['count'][:, 0].all()
    for name, value in expected.items():
        assert_array_equal(actual[name], value, err_msg=name)
    for name in ('pos', 'vel', 'mass', 'temperature', 'valid', 'particle_id', 'heat_capacity', 'concentration'):
        assert_array_equal(actual['frame'][name], end[name], err_msg=name)
