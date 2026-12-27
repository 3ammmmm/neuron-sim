"""The pyramid slot finish kernel against the reference finish with each pyramid row's solver parameters taken from
the fixed slot that owns it (efc_id)."""

import numpy as np
import pytest

from neuron_sim.constraint.contact_rows.constraint_contact_pyramidal import reference as pyramidal
from neuron_sim.constraint.contact_rows.constraint_contact_pyramidal.static import STAGES
from neuron_sim.constraint.core.constraint_assemble.reference import finish
from neuron_sim.runtime import loader
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.types import ConstraintType
from tests.support import fixtures as testing


def _reference(model, rows):
    env, row = np.nonzero(rows.efc_active & (rows.efc_type == ConstraintType.CONTACT_PYRAMIDAL))
    slot = rows.efc_id[env, row]
    solref, solimp = rows.efc_solref.copy(), rows.efc_solimp.copy()
    solref[env, row] = rows.contact_solref[env, slot]
    solimp[env, row] = rows.contact_solimp[env, slot]
    return finish(model, rows.replace(efc_solref=solref, efc_solimp=solimp))


def _rows(size):
    mjm = testing.model('boxstack')
    model = loader.put_model(mjm)
    data = loader.put_data(mjm, testing.staged(mjm, testing.states(mjm, size, 42), *STAGES), model, np.float32)
    layout = make_constraint_layout(model)
    data.efc_type[:] = layout.efc_type
    data.efc_id[:] = layout.efc_id
    return model, pyramidal.run(model, data)


def _check(kernel, model, rows):
    from tests.support import kernel_contract_checks as _testing

    with _testing.simulator_only():
        actual = kernel.simulate(rows)
    numpy_ref = _reference(model, rows)
    _testing.assert_kernel_fields('constraint_assemble', '*', {key: getattr(actual, key) for key in kernel.writes},
                                  {key: getattr(numpy_ref, key) for key in kernel.writes})
    return actual


def test_reference_takes_the_slot_parameters():
    model, rows = _rows(3)
    pyramid = rows.efc_active & (rows.efc_type == ConstraintType.CONTACT_PYRAMIDAL)
    assert pyramid.any()
    solimp = rows.contact_solimp.copy()
    solimp[..., :2] = .5, .6
    before, after = _reference(model, rows), _reference(model, rows.replace(contact_solimp=solimp))
    for key in ('efc_D', 'efc_aref'):
        np.testing.assert_array_equal(getattr(before, key)[~pyramid], getattr(after, key)[~pyramid])
    assert np.all(before.efc_D[pyramid] != after.efc_D[pyramid])


@pytest.mark.simulator
@pytest.mark.parametrize('size', [1, 7, 129])
def test_kernel_slot_finish(size):
    from neuron_sim.constraint.contact_rows import pyramid_slot_finish as kernel_module

    model, rows = _rows(size)
    pyramid = rows.efc_active & (rows.efc_type == ConstraintType.CONTACT_PYRAMIDAL)
    assert pyramid.any()
    kernel = kernel_module.build(model, G=2 if size > 128 else 1)
    before = _check(kernel, model, rows)
    solref, solimp = rows.contact_solref.copy(), rows.contact_solimp.copy()
    solref[:, ::2] = [.031, .9]
    solimp[:, 1::2] = [.6, .9, .002, .4, 3]
    after = _check(kernel, model, rows.replace(contact_solref=solref, contact_solimp=solimp))
    for key in kernel.writes:
        np.testing.assert_array_equal(getattr(before, key)[~pyramid], getattr(after, key)[~pyramid])
    assert np.any(before.efc_aref[pyramid] != after.efc_aref[pyramid])
    assert np.any(before.efc_D[pyramid] != after.efc_D[pyramid])
