"""Contact body wrenches when fixed and capped contacts share a frame and some capped C contacts are dropped."""

import copy

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.contact.core.contact_force import contact_force
from neuron_sim.contact.hfield.contact_group_slot_map import contact_group_slot_map
from neuron_sim.solver.postconstraint.postconstraint_contact_wrench.reference import postconstraint_contact_wrench
from tests.contact.hfield.test_contact_group_slot_map import _group
from tests.contact.slots.test_contact_import_frame import FIELDS
from tests.contact.slots.test_contact_row_identity import _setup
from tests.contact.slots.test_mixed_group_forward_records import _frame
from tests.support import fixtures as testing
from tests.support.contact.contact_row_identity import contact_row_identity
from tests.support.contact.fixed_contact_to_dense_record import CONTACT, _check, fixed_contact_to_dense_record


def _reference(mjm, source, keep, forces, dtype):
    ref = copy.copy(source)
    ref.efc_force[:] = forces
    dropped = (ref.efc_type >= CONTACT) & ~np.isin(ref.efc_id, keep)
    ref.efc_force[dropped] = 0
    for field in (ref.contact.pos, ref.contact.frame, ref.contact.friction, ref.subtree_com):
        field[:] = field.astype(dtype)
    local = np.empty((len(keep), 6))
    for index, record in enumerate(keep):
        mujoco.mj_contactForce(mjm, ref, record, local[index])
    mujoco.mj_rnePostConstraint(mjm, ref)
    return local, ref.cfrc_ext.copy()


def _forces(model, data, sources, identities, forces):
    starts = make_constraint_layout(model).contact_efc_address
    data = data.replace(efc_force=np.zeros_like(data.efc_force), efc_active=np.zeros_like(data.efc_active))
    for env, source in enumerate(sources):
        rows = np.flatnonzero((source.efc_type >= CONTACT) & (identities[env] >= 0))
        offsets = rows - source.contact.efc_address[source.efc_id[rows]]
        dest = starts[identities[env, rows]] + offsets
        data.efc_force[env, dest] = forces[env, rows]
        data.efc_active[env, dest] = True
    local = contact_force(model, data)
    return local, postconstraint_contact_wrench(model, data, local)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('fixed,capped', [(1, 3), (3, 1)], ids=['fixed-first', 'capped-first'])
@pytest.mark.parametrize('nenv', [1, 2], ids=['single', 'mixed'])
def test_mixed_row_forces(monkeypatch, dtype, fixed, capped, nenv):
    """Body wrenches from the kept rows of mixed fixed and capped contacts match C with dropped rows zeroed."""
    mjm, model, layout, candidate = _setup(monkeypatch, dtype, fixed, capped)
    poses = [(1.5, 1.03, 1.18, 1.08, 1.10), (1.08, 1.18, 1.10, 1.5, 1.03)]
    sources, packed, candidates = _frame(mjm, model, poses[:nenv], dtype, candidate)
    snapshots = [{name: getattr(src.contact, name).copy() for name in FIELDS} for src in sources]
    retained = []
    for snapshot in snapshots:
        uncapped, = np.flatnonzero(snapshot['dim'] == fixed)
        group = np.flatnonzero(snapshot['dim'] == capped)
        assert len(group) == 3 and len(np.unique(snapshot['dist'])) == 4
        deepest = group[np.argsort(snapshot['dist'][group])[:2]]
        retained.append(np.sort(np.r_[uncapped, deepest]))

    data = loader.make_data(model, nenv, dtype)
    types = np.stack([src.efc_type for src in sources])
    ids = np.stack([src.efc_id for src in sources])
    data, address, identities = contact_row_identity(data, layout, fixed, capped, candidates, packed, types, ids)
    groups = [_group(layout, sources, data, dim, fixed) for dim in (fixed, capped)]
    maps = contact_group_slot_map([src.ncon for src in sources], layout.ncon_max, groups)
    exported = fixed_contact_to_dense_record(data, address, *maps)
    for env, records in enumerate(exported):
        _check(records, snapshots[env], retained[env], dtype)
        np.testing.assert_array_equal(data.contact_cand[env, layout.contact_dim == fixed] < 0,
                                      [env == 0, env != 0])
        data.subtree_com[env] = sources[env].subtree_com

    fixed_record, = np.flatnonzero(snapshots[0]['dim'] == fixed)
    body = mjm.geom_bodyid[snapshots[0]['geom'][fixed_record, 1]]
    if fixed < capped:
        wrong_geom = data.contact_geom[0, fixed_record, 1]
        assert wrong_geom >= 0 and mjm.geom_bodyid[wrong_geom] not in (0, body)
    forces = ((1 + np.arange(ids.size).reshape(ids.shape)) ** 2).astype(dtype)
    for changed in (False, True):
        if changed:
            forces[0, snapshots[0]['efc_address'][fixed_record]] += 8
        local, bodies = _forces(model, data, sources, identities, forces)
        for env, source in enumerate(sources):
            expected, wrench = _reference(mjm, source, retained[env], forces[env], dtype)
            testing.assert_fields({'cfrc_ext': bodies[env]}, {'cfrc_ext': wrench}, 'rne_postconstraint', dtype=dtype)
            np.testing.assert_array_equal(bodies[env, :, 3:], wrench[:, 3:])
            slots = identities[env, exported[env]['efc_address']]
            np.testing.assert_array_equal(slots, maps[1][env, retained[env]])
            np.testing.assert_array_equal(local[env, slots], expected)
            np.testing.assert_array_equal(local[env, data.contact_cand[env] < 0], 0)
            dropped = (types[env] >= CONTACT) & ~np.isin(ids[env], retained[env])
            np.testing.assert_array_equal(identities[env, dropped], -1)
        if not changed:
            baseline = bodies
        else:
            np.testing.assert_array_equal(np.argwhere(np.any(bodies != baseline, axis=-1)), [[0, body]])
