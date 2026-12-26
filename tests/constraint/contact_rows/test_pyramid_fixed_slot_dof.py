import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.constraint.contact_rows.constraint_contact_pyramidal import reference as pyramidal
from neuron_sim.contact.core.contact_assemble import reference as contact_assemble
from neuron_sim.constraint.contact_rows.pyramid_row_pair.reference import pyramid_row_pair
from neuron_sim.primitives.support.reference import jac
from tests.support.cases.contact_slot_witness import build_witness
from tests.scenarios.test_contact_slot_row_owner import contact_row_owners


@pytest.fixture(params=[np.float32, np.float64], ids=['float32', 'float64'])
def witness(request):
    dtype = request.param
    mjm, _, sources, records = build_witness()
    mjm.jnt_axis[:] = np.asarray([3 / 7, 6 / 7, 2 / 7], dtype=dtype)
    mjm.geom_friction[:, 0] = dtype(.83)
    for source in sources:
        source.qpos[:] = source.qpos.astype(dtype)
        source.qvel[:] = source.qvel.astype(dtype)
        mujoco.mj_forward(mjm, source)
    model = loader.put_model(mjm).cast(dtype)
    data = loader.make_data(model, len(sources), dtype=dtype)
    fields = {name: np.stack([getattr(source, name) for source in sources]).astype(dtype).reshape(
        getattr(data, name).shape) for name in ('geom_xpos', 'geom_xmat', 'subtree_com', 'cdof')}
    data = contact_assemble.run(model, data.replace(**fields))
    return model, data, sources, records


def _slot_rows(model, data, env, slot, geom):
    point = data.contact_pos[:, slot:slot + 1]
    first, second = (jac(model, data, point, [body])[0][env, 0] for body in model.geom_bodyid[geom])
    directions = data.contact_frame[env, slot] @ (second - first).T
    return pyramid_row_pair(directions[0], directions[1:], data.contact_friction[env, slot, :2]).reshape(-1, model.nv)


def _compare(actual, expected, dtype):
    testing.assert_fields({'efc_J': actual}, {'efc_J': expected}, pyramidal.BINDING.segment, dtype=dtype)
    np.testing.assert_array_equal(np.sign(actual), np.sign(expected))


def test_fixed_slot_rows(witness):
    model, data, sources, records = witness
    result = pyramidal.run(model, data)
    for env, (source, candidates) in enumerate(zip(sources, records, strict=True)):
        owners = contact_row_owners(source, candidates)
        for record in candidates:
            slot, rows = record.slot, list(record.rows)
            active = record.contact is not None
            np.testing.assert_array_equal(result.efc_active[env, rows], active)
            if not active:
                assert data.contact_cand[env, slot] == -1
                np.testing.assert_array_equal(result.efc_J[env, rows], 0)
                continue
            geom = data.contact_geom[env, slot]
            np.testing.assert_array_equal(geom, source.contact[record.contact].geom)
            family = mujoco.mjtConstraint.mjCNSTR_CONTACT_PYRAMIDAL
            expected = np.stack([owners[slot, family, offset] for offset in range(len(rows))])
            assert expected.min() < 0 < expected.max()
            _compare(_slot_rows(model, data, env, slot, geom), expected, data.dtype)
            _compare(result.efc_J[env, rows], expected, data.dtype)


def test_reject_previous_environment_geom(witness):
    model, data, sources, records = witness
    previous, current = (np.flatnonzero(selected >= 0) for selected in data.contact_cand)
    assert previous[0] != current[0] and previous[1] == current[1]
    slot = current[0]
    expected = sources[1].efc_J.reshape(-1, model.nv)[list(records[1][slot].source_rows)]
    _compare(_slot_rows(model, data, 1, slot, data.contact_geom[1, slot]), expected, data.dtype)
    wrong = _slot_rows(model, data, 1, slot, data.contact_geom[0, previous[0]])
    with pytest.raises(AssertionError, match='efc_J'):
        _compare(wrong, expected, data.dtype)
