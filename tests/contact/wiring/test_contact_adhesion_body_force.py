"""contact_adhesion_body_force as a query on a stepped box stack, against the post-constraint adhesion reference."""

import numpy as np
import pytest

from neuron_sim import ops
from tests.contact.wiring.test_contact_without_force_rows import solved, stack


def test_contact_adhesion_body_force_needs_a_kernel_device():
    with pytest.raises(ops.DeviceUnavailable):
        stack('reference').query('contact_adhesion_body_force')


@pytest.mark.simulator
@pytest.mark.parametrize('index', [0, 1], ids=['pyramidal', 'elliptic'])
def test_contact_adhesion_body_force_query(index):
    from tests.support import kernel_contract_checks as _testing

    sim = stack('sim', index)
    data = solved(sim, 'contact_cand', 'contact_friction', 'contact_geom', 'contact_frame', 'contact_pos',
                  'subtree_com', 'contact_adhesion')
    reference = ops.reference('postconstraint_adhesion')
    pulls = np.zeros_like(data.contact_adhesion)
    pulls[:, ::2] = .25
    for given, adhesion in ((None, data.contact_adhesion), (pulls, pulls)):
        arguments = {} if given is None else {'contact_adhesion': given}
        actual = sim.query('contact_adhesion_body_force', **arguments)
        want = reference(sim._model, data, adhesion)
        assert actual.shape == (2, sim._model.nbody, 6)
        _testing.assert_kernel_fields('rne_postconstraint', 'boxstack', {'cfrc_ext': actual}, {'cfrc_ext': want})
        np.testing.assert_array_equal(actual[:, 0], 0)
    assert np.any(want[:, 1:] != 0)
