"""Contact solref and solimp scattered into fixed slots, against the C records of each environment.
"""

import mujoco
import numpy as np
import pytest

from neuron_sim.contact.hfield.contact_group_slot_map import contact_group_slot_map
from neuron_sim.contact.slots.contact_slot_solver_params import scatter_contact_solver_params
from tests.support.cases.contact_slot_witness import build_witness


@pytest.fixture(params=[np.float32, np.float64])
def sources(request):
    dtype = request.param
    model, _, environments, _ = build_witness()
    model.geom_priority[1:] = 1
    model.geom_solref[1:] = np.array([[.012, .67], [.027, .84], [.049, 1.18]], dtype=dtype)
    model.geom_solimp[1:] = np.array([[.71, .84, .011, .21, 2], [.78, .89, .023, .43, 3],
                                      [.81, .96, .037, .65, 4]], dtype=dtype)
    for source in environments:
        mujoco.mj_forward(model, source)
        assert source.ncon == 2
    return environments, dtype


def check_frame(sources, dtype, slot_to_local):
    inverse, forward = contact_group_slot_map([source.ncon for source in sources], 4, [
        (0, np.array(slot_to_local), np.array([[0, 1], [0, 1]]))])
    packed = [np.stack([getattr(source.contact, field) for source in sources]).astype(dtype)
              for field in ('solref', 'solimp')]
    templates = [-np.arange(1, 1 + 2 * 4 * width, dtype=dtype).reshape(2, 4, width) for width in (2, 5)]
    for template in templates:
        template.setflags(write=False)
    result = scatter_contact_solver_params(*packed, forward, *templates)
    for field, actual, template in zip(('solref', 'solimp'), result, templates, strict=True):
        assert actual.dtype == dtype
        for env, source in enumerate(sources):
            for slot, record in enumerate(inverse[env]):
                expected = template[env, slot] if record < 0 else getattr(source.contact[record], field).astype(dtype)
                np.testing.assert_array_equal(actual[env, slot], expected, err_msg=f'{field} env={env} slot={slot}')


def test_sparse_slots(sources):
    environments, dtype = sources
    check_frame(environments, dtype, [[1, -1, 0, -1], [-1, 1, -1, 0]])


def test_frame_remap(sources):
    environments, dtype = sources
    check_frame(environments, dtype, [[1, -1, 0, -1], [-1, 1, -1, 0]])
    check_frame(environments, dtype, [[1, -1, -1, 0], [-1, 1, -1, 0]])


def test_dropped_records(sources):
    environments, dtype = sources
    check_frame(environments, dtype, [[-1, 1, -1, -1], [-1, -1, -1, -1]])
