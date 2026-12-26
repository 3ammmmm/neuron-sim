import mujoco
import numpy as np
import pytest

from tests.support import fixtures as testing
from neuron_sim.contact.hfield.contact_group_slot_map import contact_group_slot_map
from neuron_sim.contact.slots.contact_slot_solver_params import scatter_contact_solver_params
from neuron_sim.contact.slots.contact_solver_params_to_dense import contact_solver_params_to_dense
from tests.support.cases.contact_slot_witness import build_witness


@pytest.fixture(params=[np.float32, np.float64])
def contacts(request):
    dtype = request.param
    model, _, sources, _ = build_witness()
    model.geom_priority[1:] = 1
    model.geom_solref[1:] = np.array([[.012, .67], [.027, .84], [.049, 1.18]], dtype=dtype)
    model.geom_solimp[1:] = np.array([[.71, .84, .011, .21, 2], [.78, .89, .023, .43, 3],
                                      [.81, .96, .037, .65, 4]], dtype=dtype)
    for source in sources:
        mujoco.mj_forward(model, source)
        assert source.ncon == 2
    return sources, dtype


def check_frame(sources, dtype, layout, expected_rows):
    counts = [source.ncon for source in sources]
    nenv, nslot = layout.shape
    _, record_to_slot = contact_group_slot_map(counts, nslot, [
        (0, layout, np.tile(np.arange(2), (nenv, 1)))])
    packed = [np.stack([getattr(source.contact, field) for source in sources]).astype(dtype)
              for field in ('solref', 'solimp')]
    bases = [np.full((nenv, nslot, width), np.nan, dtype=dtype) for width in (2, 5)]
    slots = scatter_contact_solver_params(*packed, record_to_slot, *bases)
    result = contact_solver_params_to_dense(*slots, record_to_slot)
    for actual, source, rows in zip(result, sources, expected_rows, strict=True):
        expected = {'contact_' + field: getattr(source.contact, field)[rows] for field in ('solref', 'solimp')}
        testing.assert_fields(actual, expected, 'contact_assemble', dtype=dtype)


@pytest.mark.parametrize('nenv', [1, 2])
def test_current_frame(contacts, nenv):
    sources, dtype = contacts
    layout = np.array([[1, -1, 0, -1], [-1, 0, -1, 1]])
    for frame in (layout, layout[::-1]):
        check_frame(sources[:nenv], dtype, frame[:nenv], [slice(None)] * nenv)


def test_retained_rows(contacts):
    sources, dtype = contacts
    check_frame(sources, dtype, np.array([[-1], [-1]]), [[], []])
    check_frame(sources, dtype, np.array([[1], [-1]]), [[1], []])
