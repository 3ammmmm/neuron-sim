"""Track compact pyramid rows across limit changes with permanent DOF friction."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.contact.slots.single_candidate_slot_map import single_candidate_slot_map
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.constraint.core.constraint_assemble import reference as constraint_assemble
from neuron_sim.contact.core.contact_assemble import reference as contact_assemble
from neuron_sim.contact.core.contact_force import contact_force
from tests.support.contact.contact_row_id_exchange import contact_row_id_exchange
from neuron_sim.contact.slots.fixed_slot_force_span import fixed_slot_force_span
from neuron_sim.constraint.contact_rows.pyramid_slot_rows import pyramid_slot_rows

FRICTION = mujoco.mjtConstraint.mjCNSTR_FRICTION_DOF
LIMIT = mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT
PYRAMID = mujoco.mjtConstraint.mjCNSTR_CONTACT_PYRAMIDAL
FIELDS = ('efc_J', 'efc_pos', 'efc_margin', 'efc_frictionloss', 'efc_D', 'efc_aref')
XML = '''<mujoco><option cone="pyramidal" jacobian="dense"/>
  <default><geom size=".25" mass="1" contype="1" conaffinity="2"/></default>
  <worldbody><geom type="plane" size="3 3 .1" contype="2" conaffinity="1"/>
    <body pos="-1 0 .5"><freejoint/><geom/></body>
    <body pos="1 0 .25"><freejoint/><geom/></body>
    <body><joint name="slider" type="slide" range="-.125 .125" frictionloss=".375"/>
      <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/></body>
  </worldbody></mujoco>'''


def _contacts(mjm, model, data, solved):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    refs = [mjref.contacts(mjm, state) for state in solved]
    replay = None
    if data.dtype == np.float32:
        replay = [metrics.replay32_source(mjm, state.geom_xpos, state.geom_xmat, ref)
                  for state, ref in zip(solved, refs, strict=True)]
    match = metrics.match_contacts(mjm, refs, loader.get_data(model, data), 'contact_assemble',
                                   metrics.Tolerances.load(), np.dtype(data.dtype).name, data.dtype, replay=replay)
    for result in match.results:
        assert result.ok, result.line()
    layout = make_contact_layout(model)
    geom = np.full((len(solved), layout.ncon_max, 2), -1, dtype=np.int32)
    for env, state in enumerate(solved):
        assert state.ncon == env + 1 and np.all(state.contact.dim == 3)
        geom[env, :state.ncon] = state.contact.geom
    slots, records = single_candidate_slot_map(layout, 3, geom, [state.ncon for state in solved])
    np.testing.assert_array_equal(data.contact_cand >= 0, records >= 0)
    for env, mapping in enumerate(match.slot_to_mj):
        assert mapping == {slot: record for slot, record in enumerate(records[env]) if record >= 0}
    return slots, records


def _check_rows(model, data, solved, enabled, slots, records):
    layout = make_constraint_layout(model)
    ids = contact_row_id_exchange(data.efc_type, data.efc_id, records)
    starts = np.full_like(records, -1)
    expected = np.full((*records.shape, 2), -1, dtype=np.int32)
    for env, state in enumerate(solved):
        friction = np.flatnonzero(state.efc_type == FRICTION)
        limit = np.flatnonzero(state.efc_type == LIMIT)
        assert friction.size == state.nf == 1 and state.efc_frictionloss[friction[0]] > 0
        assert limit.size == int(enabled[env])
        fixed = [layout.starts[FRICTION, state.efc_id[friction[0]]]]
        if limit.size:
            fixed.append(layout.starts[LIMIT, state.efc_id[limit[0]]] + int(state.qpos[-1] > 0))
        active = data.efc_active[env]
        kinds = data.efc_type[env, active]
        owners = data.efc_id[env, active]
        np.testing.assert_array_equal(kinds, state.efc_type)
        np.testing.assert_array_equal(ids[env, active], state.efc_id)
        for record, contact in enumerate(state.contact):
            slot = slots[env, record]
            rows = np.flatnonzero((state.efc_type == PYRAMID) & (state.efc_id == record))
            start = contact.efc_address
            stop = start + 2 * (contact.dim - 1)
            np.testing.assert_array_equal(rows, np.arange(start, stop))
            expected[env, slot] = start, stop
            actual = np.flatnonzero((kinds == PYRAMID) & (owners == slot))
            np.testing.assert_array_equal(actual, rows)
            starts[env, slot] = actual[0]
            fixed.extend(layout.contact_efc_address[slot] + np.arange(rows.size))
        np.testing.assert_array_equal(np.flatnonzero(active), fixed)
        got = {name: getattr(data, name)[env, fixed] for name in FIELDS}
        want = {name: getattr(state, name) for name in FIELDS}
        want['efc_J'] = state.efc_J.reshape(state.nefc, model.nv)
        testing.assert_fields(got, want, 'constraint_assemble', dtype=data.dtype)
    spans = fixed_slot_force_span(data.contact_dim, starts, data.contact_cand >= 0, model.opt.cone)
    np.testing.assert_array_equal(spans, expected)
    return spans


def _check_pairs(mjm, data, solved, slots, spans):
    axes = np.zeros((*data.contact_dim.shape, 3, mjm.nv), dtype=data.dtype)
    linear = np.empty((3, mjm.nv))
    for env, state in enumerate(solved):
        for record, contact in enumerate(state.contact):
            assert mjm.geom_bodyid[contact.geom1] == 0
            mujoco.mj_jac(mjm, state, linear, None, contact.pos, mjm.geom_bodyid[contact.geom2])
            axes[env, slots[env, record]] = contact.frame.reshape(3, 3) @ linear
    initial = np.full_like(data.efc_J, np.nan)
    pairs = pyramid_slot_rows(data.contact_dim, spans[..., 0], axes, data.contact_friction, initial)
    for env, state in enumerate(solved):
        rows = np.flatnonzero(state.efc_type == PYRAMID)
        want = state.efc_J.reshape(state.nefc, mjm.nv)[rows]
        testing.assert_fields({'efc_J': pairs[env, rows]}, {'efc_J': want},
                              'constraint_contact_pyramidal', dtype=data.dtype)
        assert np.isnan(np.delete(pairs[env], rows, axis=0)).all()


def _decode(model, data, solved, spans):
    address = make_constraint_layout(model).contact_efc_address
    forces = np.full_like(data.efc_force, np.nan)
    for env, slot in zip(*np.nonzero(spans[..., 0] >= 0), strict=True):
        start, stop = spans[env, slot]
        dest = address[slot]
        forces[env, dest:dest + stop - start] = solved[env].efc_force[start:stop]
    return contact_force(model, data.replace(efc_force=forces))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('excursion', [-.173, .173], ids=['lower', 'upper'])
@pytest.mark.parametrize('nenv', [1, 2], ids=['single', 'mixed'])
def test_friction_limit_pyramid(monkeypatch, dtype, excursion, nenv):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    mjm = mujoco.MjModel.from_xml_string(XML)
    if dtype == np.float32:
        mjm = mjref.round_model_f32(mjm)
    model = loader.put_model(mjm).cast(dtype)
    sources = [mujoco.MjData(mjm) for _ in range(nenv)]
    for env, source in enumerate(sources):
        source.qpos[[2, 9]] = np.array([.228 if env else .5, .239], dtype=dtype)
        source.qvel[[1, 6, -1]] = np.array([5.1, -8.3, .37], dtype=dtype)

    previous = None
    for phase in (False, True, False):
        enabled = [phase, not phase][:nenv]
        for source, on in zip(sources, enabled, strict=True):
            source.qpos[-1] = dtype(excursion if on else 0.)
        before = testing.staged(mjm, sources, 'mj_fwdKinematics')
        assert all(state.ncon == state.nefc == 0 for state in before)
        inputs = loader.put_data(mjm, before, model, dtype)
        data = constraint_assemble.run(model, contact_assemble.run(model, inputs))
        solved = testing.staged(mjm, sources, 'mj_forward')
        slots, records = _contacts(mjm, model, data, solved)
        spans = _check_rows(model, data, solved, enabled, slots, records)
        _check_pairs(mjm, data, solved, slots, spans)
        for state in solved:
            state.efc_force[:] = state.efc_force.astype(dtype)
        wrench = _decode(model, data, solved, spans)
        assert wrench.dtype == dtype
        np.testing.assert_array_equal(wrench[records < 0], 0)
        for env, state in enumerate(solved):
            actual = wrench[env, slots[env, :state.ncon]]
            check = metrics.check_contact_force(mjm, state, actual, np.dtype(dtype).name)
            assert check.ok, check.line()
            expected = np.empty((state.ncon, 6))
            for record in range(state.ncon):
                mujoco.mj_contactForce(mjm, state, record, expected[record])
            assert np.all(expected[:, 0] > 0) and np.all(np.any(expected[:, 1:3] != 0, axis=1))
            testing.assert_fields({'efc_force': actual}, {'efc_force': expected}, 'forward', dtype=dtype)
            if dtype == np.float64:
                np.testing.assert_array_equal(actual, expected)
        if previous is not None:
            old_records, old_spans = previous
            np.testing.assert_array_equal(records, old_records)
            stale = spans.copy()
            for env, on in enumerate(enabled):
                live = records[env] >= 0
                np.testing.assert_array_equal(spans[env, live], old_spans[env, live] + (1 if on else -1))
                if on:
                    stale[env] = old_spans[env]
            wrong = _decode(model, data, solved, stale)
            for env, on in enumerate(enabled):
                if on:
                    assert np.isfinite(wrong[env]).all()
                    assert not metrics.check_contact_force(mjm, solved[env], wrong[env, slots[env, 0:1]],
                                                           np.dtype(dtype).name, ids=[0]).ok
        previous = records, spans
