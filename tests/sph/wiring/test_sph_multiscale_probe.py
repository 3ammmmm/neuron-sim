"""The query ``sph_multiscale_probe`` against the operator on the frame the step left."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from neuron_sim.sph.wiring._frame import frame
from tests.sph.wiring.test_sph_field_probes import PROBES
from tests.sph.wiring.test_sph_heat_transport import _sim


def test_multiscale_probe_query():
    sim = _sim()
    sim.step()
    fields = frame(sim)
    nenv, nparticle = fields['mass'].shape
    probe_pos = np.broadcast_to(PROBES, (nenv, *PROBES.shape))
    probe = ops.reference('sph_multiscale_probe')
    for name in ('temperature', 'vel', 'pressure'):
        actual = sim.query('sph_multiscale_probe', field=name, probe_pos=PROBES, radius=.25)
        values = fields[name]
        expected = probe(fields['pos'], fields['mass'], fields['density'], fields['valid'],
                         fields['smoothing_length'], values.reshape(nenv, nparticle, -1), probe_pos, .25)
        tail = values.shape[2:]
        assert_array_equal(actual['value'], expected['value'].reshape(nenv, len(PROBES), *tail), err_msg=name)
        assert_array_equal(actual['gradient'], expected['gradient'].reshape(nenv, len(PROBES), *tail, 3),
                           err_msg=name)
        for key in ('support', 'probe_valid'):
            assert_array_equal(actual[key], expected[key], err_msg=name)


def test_multiscale_probe_refuses_a_field_that_is_not_per_particle():
    import pytest

    sim = _sim()
    sim.step()
    for name in ('support', 'dt', 'count'):
        with pytest.raises(ValueError, match='must be per particle'):
            sim.query('sph_multiscale_probe', field=name, probe_pos=PROBES, radius=.25)
