"""Compare fixed-slot tree forces with MuJoCo 4.1.0 mj_contactForce and mj_rnePostConstraint."""

import copy

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import flags, loader
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime.layout_contact import make_contact_layout
from tests.support.contact.contact_row_identity import contact_row_identity
from neuron_sim.constraint.contact_rows.constraint_contact_pyramidal import reference as constraint_contact_pyramidal
from neuron_sim.contact.core.contact_force import contact_force
from neuron_sim.contact.hfield.contact_group_slot_map import contact_group_slot_map
from tests.support.contact.fixed_contact_to_dense_record import CONTACT, _check_export, fixed_contact_to_dense_record
from neuron_sim.solver.postconstraint.postconstraint_contact_wrench.reference import postconstraint_contact_wrench
from neuron_sim.rigid.core.postconstraint_force_handoff import postconstraint_force_handoff
from tests.solver.core.test_capped_detect_only_force_reference import _check_contacts
from tests.contact.hfield.test_contact_group_slot_map import _group
from tests.contact.slots.test_mixed_width_slot_map_behaviour_3 import _contacts
from tests.contact.slots.test_mixed_group_forward_records import _frame


def _tree(fixed, capped, gap):
    leaves = ''.join(f'<body><joint type="slide" axis="{axis} 0 0"/>'
                     f'<geom name="ball{index}" size=".25" mass="1"/></body>'
                     for index, axis in enumerate((1, -1, 1, -1, -1)))
    pairs = ''.join(f'<pair geom1="base" geom2="ball{index}" condim="{dim}" friction="1 1 .5 .25 .25"/>'
                    for index, dim in enumerate((fixed, capped, capped, fixed, capped)))
    mjm = mujoco.MjModel.from_xml_string(f'''<mujoco><option gravity="0 0 0"/>
        <default><geom contype="0" conaffinity="0"/></default>
        <custom><numeric name="max_contact_points" data="2"/></custom>
        <worldbody><geom name="base" size="1"/><body name="parent">
        <joint type="slide" axis="1 0 0"/><inertial pos="0 0 0" mass="3" diaginertia="1 1 1"/>
        {leaves}</body></worldbody><contact>{pairs}</contact></mujoco>''')
    mjm.pair_margin[[1, 2, 4]] = .15625
    if gap:
        mjm.pair_margin[1] = .015625
        mjm.pair_gap[1] = .125
    return mjm


def _reference(mjm, source, keep):
    answer = copy.copy(source)
    removed = (source.efc_type >= CONTACT) & ~np.isin(source.efc_id, keep)
    answer.efc_force[removed] = 0
    mujoco.mj_rnePostConstraint(mjm, answer)
    return answer


def _compare(result, answer, *, reject=False):
    for field in ('cfrc_ext', 'cfrc_int'):
        actual = {field: getattr(result, field)}
        expected = {field: getattr(answer, field)[None]}
        if reject:
            with pytest.raises(AssertionError, match=field):
                testing.assert_fields(actual, expected, 'rne_postconstraint', dtype=result.dtype)
        else:
            testing.assert_fields(actual, expected, 'rne_postconstraint', dtype=result.dtype)


def _retained_frame(mjm, model, data, layout, candidate, fixed, capped, pose, case, table):
    dtype = data.dtype
    sources, packed, points = _frame(mjm, model, [pose], dtype, candidate)
    source, = sources
    for field in ('cdof', 'subtree_com', 'cinert', 'cvel'):
        getattr(data, field)[0] = getattr(source, field)
    data, address, slots = contact_row_identity(data, layout, fixed, capped, points, packed,
                                                source.efc_type[None], source.efc_id[None])
    groups = [_group(layout, sources, data, dim, fixed) for dim in (fixed, capped)]
    maps = contact_group_slot_map([source.ncon], layout.ncon_max, groups)
    exported, = fixed_contact_to_dense_record(data, address, *maps)
    reverse = maps[1][0]
    geom = data.contact_geom[0, layout.contact_dim == capped]
    assert len(geom) == 2
    if case == 'uncut':
        keep = np.arange(source.ncon)
        exported['contact_solreffriction'] = data.contact_solreffriction[0, reverse[keep]]
        _contacts(mjm, source, packed[0], exported, dtype)
    else:
        check = _check_contacts if case == 'gap' else _check_export
        keep = check(mjm, source, exported, capped, geom, dtype, table)
    np.testing.assert_array_equal(np.flatnonzero(reverse >= 0), keep)
    assert data.ncon[0] == len(keep) == 3
    data = constraint_contact_pyramidal.run(model, data)
    rows = np.flatnonzero((source.efc_type >= CONTACT) & (slots[0] >= 0))
    targets = slots[0, rows]
    starts = make_constraint_layout(model).contact_efc_address
    dest = starts[targets] + rows - address[0, targets]
    np.testing.assert_array_equal(np.sort(dest), np.flatnonzero(data.efc_active[0]))
    if case in ('swap', 'gap'):
        source.efc_force[:] = np.arange(1, source.nefc + 1) ** 2
        for record in source.contact:
            if record.efc_address >= 0:
                offset = 0 if record.geom[1] == mjm.geom('ball2').id else 2
                source.efc_force[record.efc_address + offset] += 2**16
    data.efc_force.fill(np.nan)
    data.efc_force[0, dest] = source.efc_force[rows]
    return source, data, keep, reverse


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('fixed,capped', [(3, 6), (6, 3)])
@pytest.mark.parametrize('case', ['swap', 'gap', 'solved', 'uncut'])
def test_capped_contact_tree(monkeypatch, dtype, fixed, capped, case):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    mjm = _tree(fixed, capped, case == 'gap')
    if dtype == np.float32:
        mjm = mjref.round_model_f32(mjm)
    model = loader.put_model(mjm).cast(dtype)
    layout = make_contact_layout(model)
    starts = make_constraint_layout(model).contact_efc_address
    candidate = {key: entries[0][1] for key, entries in layout.candidates.items()}
    data = loader.make_data(model, 1, dtype)
    table = metrics.Tolerances.load()
    parent = mjm.body('parent').id
    user = np.zeros_like(data.cfrc_ext)
    user[0, parent, :3] = (2, -4, 8)
    zero = np.zeros_like(user)
    frames = [(1.30, 1.36), (1.36, 1.32), (1.32, 1.32)] if case != 'uncut' else [(1.27, 1.5)]
    for step, (middle, outer) in enumerate(frames):
        pose = [0, 1.5, 1.29 if case == 'gap' else 1.125, middle, 1.08, outer]
        source, data, keep, reverse = _retained_frame(mjm, model, data, layout, candidate, fixed, capped,
                                                      pose, case, table)
        source.xfrc_applied[parent, 3:] = user[0, parent, :3]
        assert data.overflow_count[0, flags.counter_index('contact_overflow')] == (0 if case == 'uncut' else step + 1)
        local = contact_force(model, data)
        loaded = keep[source.contact.efc_address[keep] >= 0]
        check_force = metrics.check_contact_force(mjm, source, local[0, reverse[loaded]], np.dtype(dtype).name,
                                                  ids=loaded)
        assert check_force.ok, check_force.line()
        assert np.all(local[0, reverse[loaded], 0] > 0)
        np.testing.assert_array_equal(local[0, ~np.isin(np.arange(len(starts)), reverse[loaded])], 0)
        answer = _reference(mjm, source, keep)
        data.cacc[0] = answer.cacc
        contact = postconstraint_contact_wrench(model, data, local)
        data = postconstraint_force_handoff(model, data, contact, zero, zero, user)
        _compare(data, answer)
        np.testing.assert_array_equal(np.sign(data.cfrc_ext[0, :, 3]), np.sign(answer.cfrc_ext[:, 3]))
        if case in ('swap', 'gap'):
            np.testing.assert_array_equal(data.cfrc_int[0, :, 4:], answer.cfrc_int[:, 4:])
        if case == 'uncut':
            continue
        dropped = np.setdiff1d(np.arange(source.ncon), keep)
        leaf = mjm.geom_bodyid[source.contact.geom[dropped.item(), 1]]
        assert mjm.body_parentid[leaf] == parent and np.any(answer.cfrc_ext[parent])
        assert not np.any(contact[0, leaf])
        extra = _reference(mjm, source, dropped).cfrc_ext[None].astype(dtype) - user
        assert np.any(extra[0, leaf])
        if case == 'solved':
            continue
        _compare(postconstraint_force_handoff(model, data, contact + extra, zero, zero, user), answer, reject=True)
        geom = data.contact_geom[0, layout.contact_dim == capped]
        if step == 0:
            previous = data.efc_force.copy()
            old_geom = geom.copy()
        elif step == 1:
            changed = np.flatnonzero(np.any(geom != old_geom, axis=1)).item()
            slot = np.flatnonzero(layout.contact_dim == capped)[changed]
            start = starts[slot]
            span = slice(start, start + 2 * (capped - 1))
            stale = data.replace(efc_force=data.efc_force.copy())
            stale.efc_force[:, span] = previous[:, span]
            wrong = postconstraint_contact_wrench(model, stale, contact_force(model, stale))
            _compare(postconstraint_force_handoff(model, stale, wrong, zero, zero, user), answer, reject=True)
