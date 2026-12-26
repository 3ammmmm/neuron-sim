"""Generate pyramid rows from the slots imported from the C reference frame."""

import mujoco
import numpy as np
import pytest

from tests.support.contact.contact_import_env import contact_import_env
from tests.support import fixtures as testing
from neuron_sim.constraint.contact_rows.pyramid_slot_rows import pyramid_slot_rows
from neuron_sim.primitives.support.reference import jac
from neuron_sim.constraint.contact_rows.constraint_contact_pyramidal.reference import BINDING
from tests.constraint.contact_rows.test_pyramid_slot_rows import _model
from tests.support.contact.contact_import_env import _prepare


def _contact_axes(model, data):
    first, second = model.geom_bodyid[data.contact_geom[0]].T
    left = jac(model, data, data.contact_pos, first)
    right = jac(model, data, data.contact_pos, second)
    relative = (bjac - ajac for ajac, bjac in zip(left, right, strict=True))
    return np.concatenate([data.contact_frame @ part.swapaxes(-1, -2) for part in relative], axis=2)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('dims', [(6, 6, 6), (3, 3, 6)], ids=['same-group', 'mixed-dim'])
@pytest.mark.parametrize('hole', [False, True], ids=['full', 'middle-hole'])
def test_imported_pyramid_rows(monkeypatch, dtype, dims, hole):
    mjm = _model(dims)
    mjm.pair_friction[:] = np.array([.73, .42, .31, .24, .17]) * np.arange(1, 4)[:, None]
    mjm, source, model, data = _prepare(monkeypatch, mjm, dtype)
    pose = source.qpos.copy().reshape(3, 7)
    pose[:2, 2] = [.11, .5 if hole else .16]
    for height, quat in ((.19, (1, 0, 0, 0)), (.13, (.5, .5, .5, .5))):
        pose[-1, 2] = height
        pose[-1, 3:] = quat
        source.qpos[:] = pose.ravel().astype(dtype)
        mujoco.mj_forward(mjm, source)
        data.cdof[0] = source.cdof
        data.subtree_com[0] = source.subtree_com
        data, address, ids = contact_import_env(model, data, source)
        initial = np.full((1, source.nefc + 1, model.nv), -23, dtype)
        actual = pyramid_slot_rows(data.contact_dim, address, _contact_axes(model, data),
                                   data.contact_friction, initial)

        contact_rows = source.efc_type == mujoco.mjtConstraint.mjCNSTR_CONTACT_PYRAMIDAL
        packed = source.efc_id[contact_rows]
        slots = ids[0, contact_rows]
        assert address.shape == (1, 3) and source.ncon == 3 - hole
        assert np.all((slots >= 0) & (slots < 3))
        assert (address[0, 1] == -1) == hole
        assert bool(np.any(slots != packed)) == hole
        np.testing.assert_array_equal(mjm.pair_geom2[slots], source.contact.geom2[packed])
        np.testing.assert_array_equal(address[0, slots], source.contact.efc_address[packed])
        np.testing.assert_array_equal(ids[0, ~contact_rows], source.efc_id[~contact_rows])
        reference = source.efc_J.reshape(source.nefc, model.nv)
        testing.assert_fields({'efc_J': actual[0, :source.nefc][contact_rows]},
                              {'efc_J': reference[contact_rows]}, BINDING.segment, dtype=dtype)
        np.testing.assert_array_equal(actual[0, :source.nefc][~contact_rows], -23)
        np.testing.assert_array_equal(actual[0, -1], -23)
