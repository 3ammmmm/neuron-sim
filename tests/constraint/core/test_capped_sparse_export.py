import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime.layout_contact import make_contact_layout
from tests.support.contact.contact_row_identity import contact_row_identity
from neuron_sim.constraint.contact_rows.constraint_contact_pyramidal import reference as constraint_contact_pyramidal
from neuron_sim.constraint.core.constraint_friction import reference as constraint_friction
from neuron_sim.contact.hfield.contact_group_slot_map import contact_group_slot_map
from tests.support.contact.fixed_contact_to_dense_record import CONTACT, _check_export, fixed_contact_to_dense_record
from neuron_sim.contact.slots.fixed_slot_force_span import fixed_slot_force_span
from tests.contact.hfield.test_contact_group_slot_map import _group
from tests.contact.slots.test_fixed_slot_force_span import _compact
from tests.contact.slots.test_mixed_width_slot_map_behaviour_3 import _contacts
from tests.contact.slots.test_mixed_group_forward_records import _frame

FIXED, CAPPED = 3, 6


def _scene(dtype):
    from tests.support.mujoco_reference import mjref

    bodies, pairs = [], []
    for index, dim in enumerate((FIXED, CAPPED, CAPPED, FIXED, CAPPED)):
        lateral = '<joint axis="1 0 0"/>' if index in (1, 4) else ''
        bodies.append(f'<body><joint frictionloss="{int(index in (0, 2))}"/>{lateral}'
                      f'<geom name="ball{index}" size=".25"/></body>')
        pairs.append(f'<pair geom1="base" geom2="ball{index}" condim="{dim}"/>')
    mjm = mujoco.MjModel.from_xml_string(f'''<mujoco><option jacobian="sparse" solver="CG"/>
        <default><joint type="slide" axis="0 0 1"/><geom contype="0" conaffinity="0"/></default>
        <custom><numeric name="max_contact_points" data="2"/></custom>
        <worldbody><geom name="base" size="1"/>{''.join(bodies)}</worldbody>
        <contact>{''.join(pairs)}</contact></mujoco>''')
    if dtype == np.float32:
        mjm = mjref.round_model_f32(mjm)
    assert mujoco.mj_isSparse(mjm)
    return mjm


def _reference(source, keep):
    contact = source.efc_type >= CONTACT
    np.testing.assert_array_equal(np.flatnonzero(~contact), [0, 1])
    selected = ~contact | np.isin(source.efc_id, keep)
    rows = np.flatnonzero(selected)
    offsets = [0]
    columns, values = [], []
    for row in rows:
        start = source.efc_J_rowadr[row]
        stop = start + source.efc_J_rownnz[row]
        columns.extend(source.efc_J_colind[start:stop])
        values.extend(source.efc_J[start:stop])
        offsets.append(len(columns))
    return rows, np.array(offsets), np.array(columns), np.array(values)


def _check_sparse(mjm, source, keep, data, env, constraints, ordered, spans, slots):
    dtype = data.dtype
    expected_rows, offsets, columns, values = _reference(source, keep)
    rows, intervals = _compact(source.efc_type, ordered, spans)
    np.testing.assert_array_equal(rows, expected_rows)
    np.testing.assert_array_equal(np.flatnonzero(slots >= 0), rows)
    fixed_rows = list(range(constraints.nf))
    for slot, (start, stop) in zip(ordered, intervals, strict=True):
        fixed_rows.extend(constraints.contact_efc_address[slot] + np.arange(stop - start))
    np.testing.assert_array_equal(np.sort(fixed_rows), np.flatnonzero(data.efc_active[env]))
    np.testing.assert_array_equal(constraints.efc_type[fixed_rows], source.efc_type[rows])
    np.testing.assert_array_equal(constraints.efc_id[fixed_rows], slots[rows])

    jacobian = data.efc_J[env, fixed_rows]
    structure = np.zeros_like(jacobian, dtype=bool)
    structure[np.arange(constraints.nf), constraints.efc_id[:constraints.nf]] = True
    for slot, (start, stop) in zip(ordered, intervals, strict=True):
        body = mjm.geom_bodyid[data.contact_geom[env, slot, 1]]
        structure[start:stop] = mjm.dof_bodyid == body
    assert not jacobian[~structure].any()
    rownnz = structure.sum(axis=1)
    rowadr = np.cumsum(rownnz) - rownnz
    _, colind = np.nonzero(structure)
    payload = jacobian[structure]
    np.testing.assert_array_equal(rowadr, offsets[:-1])
    np.testing.assert_array_equal(rownnz, np.diff(offsets))
    np.testing.assert_array_equal(colind, columns)
    assert rowadr[-1] + rownnz[-1] == len(payload) == offsets[-1]
    for segment, part in [('constraint_friction', slice(None, offsets[constraints.nf])),
                          ('constraint_contact_pyramidal', slice(offsets[constraints.nf], None))]:
        testing.assert_fields({'efc_J': payload[part]}, {'efc_J': values[part]}, segment, dtype=dtype)

    force = source.efc_force[rows].astype(dtype)
    actual = np.zeros(mjm.nv, dtype=dtype)
    for start, count, weight in zip(rowadr, rownnz, force, strict=True):
        block = slice(start, start + count)
        actual[colind[block]] += payload[block] * weight
    masked = np.zeros(source.nefc)
    masked[expected_rows] = source.efc_force[expected_rows]
    expected = np.empty(mjm.nv)
    mujoco.mj_mulJacTVec(mjm, source, expected, masked)

    def check(result):
        testing.assert_fields({'qfrc_constraint': result}, {'qfrc_constraint': expected},
                              'solve_cg@training', dtype=dtype)

    check(actual)
    if rows[-1] >= len(rows):
        prefix = source.efc_force.copy()
        prefix[len(rows):] = 0
        wrong = np.empty(mjm.nv)
        mujoco.mj_mulJacTVec(mjm, source, wrong, prefix)
        with pytest.raises(AssertionError, match='qfrc_constraint'):
            check(wrong.astype(dtype))


FIRST = (1.18, 1.03, 1.10)
MIDDLE = (1.10, 1.18, 1.03)
LAST = (1.10, 1.03, 1.18)
UNCUT = (1.10, 1.03, 1.50)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('frames', [(FIRST,), (MIDDLE,), (LAST,), ((1.03, 1.10, 1.10),),
                                    (UNCUT,), (FIRST, MIDDLE, LAST)],
                         ids=['first', 'middle', 'last', 'tie', 'uncut', 'swap'])
def test_sparse_export(monkeypatch, dtype, frames):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    mjm = _scene(dtype)
    model = loader.put_model(mjm).cast(dtype)
    layout = make_contact_layout(model)
    constraints = make_constraint_layout(model)
    candidate = {key: entries[0][1] for key, entries in layout.candidates.items()}
    nenv = 2 if len(frames) > 1 else 1
    data = loader.make_data(model, nenv, dtype)
    previous = None
    for moving in frames:
        poses = [(1.5, first, 0, second, 1.08, third, 0) for first, second, third in (moving, LAST)[:nenv]]
        sources, packed, points = _frame(mjm, model, poses, dtype, candidate)
        types = np.stack([source.efc_type for source in sources])
        ids = np.stack([source.efc_id for source in sources])
        data, address, slots = contact_row_identity(data, layout, FIXED, CAPPED, points, packed, types, ids)
        groups = [_group(layout, sources, data, dim, FIXED) for dim in (FIXED, CAPPED)]
        maps = contact_group_slot_map([source.ncon for source in sources], layout.ncon_max, groups)
        exports = fixed_contact_to_dense_record(data, address, *maps)
        spans = fixed_slot_force_span(data.contact_dim, address, data.contact_cand >= 0, model.opt.cone)
        for env, source in enumerate(sources):
            data.cdof[env] = source.cdof
            data.subtree_com[env] = source.subtree_com
        data = constraint_contact_pyramidal.run(model, constraint_friction.run(model, data))
        retained = []
        for env, (source, exported) in enumerate(zip(sources, exports, strict=True)):
            ordered = slots[env, exported['efc_address']]
            if moving == UNCUT:
                assert source.ncon == 3
                keep = np.arange(source.ncon)
                exported['contact_solreffriction'] = data.contact_solreffriction[env, ordered]
                _contacts(mjm, source, mjref.contacts(mjm, source), exported, dtype)
            else:
                geom = data.contact_geom[env, layout.contact_dim == CAPPED]
                keep = _check_export(mjm, source, exported, CAPPED, geom, dtype, metrics.Tolerances.load())
            np.testing.assert_array_equal(ordered, maps[1][env, keep])
            np.testing.assert_array_equal(maps[0][env, ordered], keep)
            if env == 0 and moving == FIRST:
                assert keep[0] > 0 and keep[-1] == source.ncon - 1
            _check_sparse(mjm, source, keep, data, env, constraints, ordered, spans[env], slots[env])
            retained.append(tuple(keep))
        if previous is not None:
            assert retained[0] != previous[0] and retained[1] == previous[1]
        previous = retained
