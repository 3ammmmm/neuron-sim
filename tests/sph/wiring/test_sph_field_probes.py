"""The query ``sph_field_probes`` against the operator on the frame the step left."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from neuron_sim.sph.wiring._frame import frame
from tests.sph.wiring.test_sph_heat_transport import _sim

PROBES = np.array([[.0625, 0., 0.], [.25, .0625, 0.], [2., 2., 2.]], np.float32)


def test_field_probes_query():
    sim = _sim()
    sim.step()
    actual = sim.query('sph_field_probes', probe_pos=PROBES, radius=.25)
    fields = frame(sim)
    probe_pos = np.broadcast_to(PROBES, (len(fields['pos']), *PROBES.shape))
    expected = ops.reference('sph_field_probes')(fields['pos'], fields['mass'], fields['density'], fields['valid'],
                                                 probe_pos, .25, vel=fields['vel'],
                                                 temperature=fields['temperature'])
    assert sorted(actual) == sorted(expected)
    for name, value in expected.items():
        assert_array_equal(actual[name], value, err_msg=name)
    assert expected['valid'][:, 0].all() and not expected['valid'][:, 2].any()
