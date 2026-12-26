"""The query ``sph_component_tracking`` against the operator on the current frame, over two frames."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from neuron_sim.sph.wiring._frame import frame
from tests.sph.wiring.test_sph_heat_transport import _sim
from tests.sph.wiring.test_sph_surface_exchange import surface


def _expected(sim, history):
    fields = frame(sim)
    nenv = len(fields['pos'])
    weight = np.stack([surface(fields, env, 0., 0., 1., 0., 0., 0.)['exposed'][0] for env in range(nenv)])
    particle_id = sim.solver('sph').read('particle_id')['particle_id']
    return ops.reference('sph_component_tracking')(
        fields['pos'], fields['vel'], fields['mass'], weight, particle_id, fields['active'], fields['pair'],
        fields['pair_valid'], history=history)


def _compare(actual, expected):
    for name in ('count', 'particle_region', 'component_id', 'mass', 'center', 'momentum', 'surface_weight'):
        assert_array_equal(actual[name], expected[name], err_msg=name)
    for name in ('particle_id', 'mass', 'component_id', 'next_id'):
        assert_array_equal(getattr(actual['history'], name), getattr(expected['history'], name), err_msg=name)


def test_component_tracking_query():
    sim = _sim()
    first = sim.query('sph_component_tracking')
    _compare(first, _expected(sim, None))
    assert first['count'].min() >= 1
    sim.step()
    second = sim.query('sph_component_tracking', history=first['history'])
    _compare(second, _expected(sim, first['history']))
