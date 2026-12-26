"""double_contact_body_wrench as a query on a stepped box stack, against the post-constraint contact wrench."""

import numpy as np
import pytest

from neuron_sim import ops
from tests.contact.wiring.test_contact_without_force_rows import solved, stack


def test_double_contact_body_wrench_needs_a_kernel_device():
    with pytest.raises(ops.DeviceUnavailable):
        stack('reference').query('double_contact_body_wrench')


@pytest.mark.simulator
@pytest.mark.parametrize('index', [0, 1], ids=['pyramidal', 'elliptic'])
def test_double_contact_body_wrench_query(index):
    from tests.support import kernel_contract_checks as _testing

    sim = stack('sim', index)
    actual = sim.query('double_contact_body_wrench')
    data = solved(sim, 'contact_cand', 'contact_friction', 'contact_geom', 'contact_frame', 'contact_pos',
                  'subtree_com', 'contact_adhesion')
    want = ops.reference('postconstraint_adhesion')(sim._model, data, data.contact_adhesion)
    assert actual.shape == (2, sim._model.nbody, 6)
    _testing.assert_kernel_fields('rne_postconstraint', 'boxstack', {'cfrc_ext': actual}, {'cfrc_ext': want})
    np.testing.assert_array_equal(actual[:, 0], 0)
    loaded = np.any(want[..., 3:] != 0, axis=-1)
    assert np.any(loaded)
    assert np.all(np.sum(actual[..., 3:] * want[..., 3:], axis=-1)[loaded] > 0)
