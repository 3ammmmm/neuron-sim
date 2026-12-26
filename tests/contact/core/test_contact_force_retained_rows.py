"""Contact forces of a capped frame: the payload of each kept C contact lands in its slot and decodes as in C."""

import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.contact.core.contact_force import contact_force
from neuron_sim.contact.hfield.contact_group_slot_map import contact_group_slot_map
from tests.contact.hfield.test_contact_group_slot_map import _group
from tests.contact.slots.test_contact_row_identity import _check_rows, _setup
from tests.contact.slots.test_mixed_group_forward_records import _frame
from tests.support.contact.contact_row_id_exchange import contact_row_id_exchange
from tests.support.contact.contact_row_identity import contact_row_identity
from tests.support.contact.fixed_contact_to_dense_record import CONTACT, _check_export, fixed_contact_to_dense_record


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('fixed,capped', [(1, 3), (3, 6)], ids=['normal-pyramid', 'pyramid-torque'])
@pytest.mark.parametrize('nenv', [1, 2])
def test_retained_force_payload(monkeypatch, dtype, fixed, capped, nenv):
    """Forces scattered to retained slots decode to the C contact forces of the kept records."""
    mjm, model, layout, candidate = _setup(monkeypatch, dtype, fixed, capped)
    from tests.support.mujoco_reference import metrics

    table = metrics.Tolerances.load()
    constraints = make_constraint_layout(model)
    capped_slots = np.flatnonzero(layout.contact_dim == capped)
    assert len(capped_slots) == 2
    data = loader.make_data(model, nenv, dtype)
    stationary = (1.08, 1.03, 1.18, 1.5, 1.10)
    previous = None
    for frame, moving in enumerate([(1.5, 1.18, 1.03, 1.08, 1.10), (1.5, 1.03, 1.10, 1.08, 1.10)]):
        sources, packed, candidates = _frame(mjm, model, [moving, stationary][:nenv], dtype, candidate)
        types = np.stack([source.efc_type for source in sources])
        ids = np.stack([source.efc_id for source in sources])
        forces = ((1 + np.arange(ids.size).reshape(ids.shape) + frame * ids.size) ** 2).astype(dtype)
        data, address, slots = contact_row_identity(data, layout, fixed, capped, candidates, packed, types, ids)
        groups = [_group(layout, sources, data, dim, fixed) for dim in (fixed, capped)]
        maps = contact_group_slot_map([source.ncon for source in sources], layout.ncon_max, groups)
        exported = fixed_contact_to_dense_record(data, address, *maps)
        restored = contact_row_id_exchange(types, slots, maps[0])
        data.efc_force.fill(0)
        data.efc_active.fill(False)
        contact = types >= CONTACT
        envs, rows = np.nonzero(contact & (slots >= 0))
        target = slots[envs, rows]
        dest = constraints.contact_efc_address[target] + (rows - address[envs, target])
        data.efc_force[envs, dest] = forces[envs, rows]
        data.efc_active[envs, dest] = True
        local = contact_force(model, data)
        assert local.dtype == dtype

        for env, source in enumerate(sources):
            _check_rows(source, data, env, slots[env])
            keep = _check_export(mjm, source, exported[env], capped, data.contact_geom[env, capped_slots],
                                 dtype, table)
            selected = contact[env] & np.isin(ids[env], keep)
            np.testing.assert_array_equal(restored[env, selected], ids[env, selected])
            np.testing.assert_array_equal(restored[env, contact[env] & ~selected], -1)
            if env == 0:
                if previous is None:
                    assert 0 not in keep
                else:
                    assert 0 in keep and not np.array_equal(previous, keep)
                previous = keep

            ordered = slots[env, exported[env]['efc_address']]
            np.testing.assert_array_equal(ordered, maps[1][env, keep])
            payload = [data.efc_force[env, (constraints.efc_type >= CONTACT) & (constraints.efc_id == slot)]
                       for slot in ordered]
            expected = forces[env, selected]
            np.testing.assert_array_equal(np.concatenate(payload), expected)
            if env == 0 and frame == 0:
                assert not np.array_equal(expected, forces[env, contact[env]][:len(expected)])
            result = metrics.check_contact_force(mjm, source, local[env, ordered], np.dtype(dtype).name,
                                                 ids=keep, efc_force=forces[env])
            assert result.ok, result.line()
