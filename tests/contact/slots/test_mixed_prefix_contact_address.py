# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_util.c (MuJoCo 4.1.0).
# Changes: test mixed-prefix force spans.
"""Track a plane–sphere contact through successive changes of the compact row prefix."""

import mujoco
import numpy as np
import pytest

from tests.support import fixtures as testing
from neuron_sim.contact.slots.single_candidate_slot_map import single_candidate_slot_map
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.runtime.loader import put_data, put_model
from neuron_sim.constraint.contact_rows.constraint_contact_pyramidal.static import STAGES
from neuron_sim.contact.core.contact_compact import reference as _contact_compact
from neuron_sim.constraint.contact_rows.constraint_contact_pyramidal import reference as constraint_contact_pyramidal
from neuron_sim.constraint.core.constraint_equality_connect import reference as constraint_equality_connect
from neuron_sim.constraint.core.constraint_limit_joint import reference as constraint_limit_joint
from neuron_sim.contact.core.contact_force import contact_force
from tests.support.contact.contact_row_id_exchange import contact_row_id_exchange
from neuron_sim.contact.slots.fixed_slot_force_span import fixed_slot_force_span
from neuron_sim.contact.slots.scatter_contact_row_address import scatter_contact_row_address

KINDS = mujoco.mjtConstraint
XML = '''<mujoco><option cone="pyramidal" jacobian="dense"/>
  <default><geom size=".25" mass="1" contype="0" conaffinity="1"/></default>
  <worldbody><geom name="floor" type="plane" size="4 4 .125" contype="1" conaffinity="0"/>
    <body name="left" pos="-1 0 .25"><freejoint name="left"/><geom/></body>
    <body pos="0 0 .25"><freejoint name="ball"/><geom name="sphere"/></body>
    <body pos="1 0 .25"><freejoint name="right"/><geom/></body>
    <body><joint name="slider" type="slide" range="-.125 .125"/>
      <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/></body>
  </worldbody><equality><connect body1="left" anchor="0 0 0"/></equality></mujoco>'''


def _state(mjm, enabled, velocity, dtype):
    source = mujoco.MjData(mjm)
    for name, raised in [('left', velocity > 0), ('right', velocity < 0)]:
        source.joint(name).qpos[2] = dtype(.75 if raised else .245)
    source.joint('ball').qpos[2] = dtype(.239)
    source.joint('ball').qvel[0] = dtype(velocity)
    source.joint('slider').qpos[0] = dtype(.173 if enabled else 0.)
    return source


def _check_rows(mjm, source, data, env, ids, records, spans, forces, expected):
    active = data.efc_active[env]
    np.testing.assert_array_equal(data.efc_type[env, active], source.efc_type)
    np.testing.assert_array_equal(ids[env, active], source.efc_id)
    pyramid = KINDS.mjCNSTR_CONTACT_PYRAMIDAL
    for slot in np.flatnonzero(data.contact_cand[env] >= 0):
        record, = np.flatnonzero(np.all(source.contact.geom == data.contact_geom[env, slot], axis=1))
        assert records[env, slot] == record
        dest = active & (data.efc_type[env] == pyramid) & (data.efc_id[env] == slot)
        start, stop = spans[env, slot]
        assert start == source.contact[record].efc_address
        rows = np.arange(start, stop)
        np.testing.assert_array_equal(rows, np.flatnonzero(dest[active]))
        np.testing.assert_array_equal(rows, np.flatnonzero((source.efc_type == pyramid) & (source.efc_id == record)))
        forces[env, dest] = source.efc_force[start:stop]
        mujoco.mj_contactForce(mjm, source, record, expected[env, slot])


@pytest.mark.parametrize('reverse', [False, True], ids=['off-first', 'on-first'])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_mixed_prefix_contact_address(dtype, reverse):
    mjm = mujoco.MjModel.from_xml_string(XML)
    model = put_model(mjm).cast(dtype)
    layout = make_contact_layout(model)
    pair = [mjm.geom('floor').id, mjm.geom('sphere').id]
    previous = None
    for phase in (False, True, False):
        batch = [(phase, 8.3), (not phase, -4.7)]
        if reverse:
            batch.reverse()
        sources = [_state(mjm, enabled, velocity, dtype) for enabled, velocity in batch]
        before = testing.staged(mjm, sources, *STAGES)
        assert all(frame.nefc == 0 and frame.ncon == 2 for frame in before)
        data = _contact_compact.compact(model, put_data(mjm, before, model, dtype))
        for family in (constraint_equality_connect, constraint_limit_joint, constraint_contact_pyramidal):
            data = family.run(model, data)

        for source in sources:
            mujoco.mj_forward(mjm, source)
            assert source.ncon == 2 and np.all(source.contact.dim == 3)
        geom = np.stack([source.contact.geom for source in sources])
        _, slot_to_record = single_candidate_slot_map(layout, 3, geom, [source.ncon for source in sources])
        valid = data.contact_cand >= 0
        np.testing.assert_array_equal(slot_to_record >= 0, valid)
        target = np.all(data.contact_geom == pair, axis=-1) & valid
        slot, = np.flatnonzero(target[0])
        np.testing.assert_array_equal(target[0], target[1])
        assert len(set(slot_to_record[:, slot])) == 2
        dense = np.stack([source.contact.efc_address for source in sources])
        addresses = scatter_contact_row_address(dense, slot_to_record)
        spans = fixed_slot_force_span(data.contact_dim, addresses, valid, model.opt.cone)
        ids = contact_row_id_exchange(data.efc_type, data.efc_id, slot_to_record)
        forces = np.full_like(data.efc_force, np.nan)
        expected = np.zeros((*valid.shape, 6))
        for env, source in enumerate(sources):
            assert np.count_nonzero(source.efc_type == KINDS.mjCNSTR_EQUALITY) == 3
            assert np.count_nonzero(source.efc_type == KINDS.mjCNSTR_LIMIT_JOINT) == int(batch[env][0])
            source.efc_force[:] = source.efc_force.astype(dtype)
            _check_rows(mjm, source, data, env, ids, slot_to_record, spans, forces, expected)
            if previous is not None:
                old_slot, old_spans = previous
                assert old_slot == slot
                old_start, old_stop = old_spans[env, slot]
                stale = slice(old_start, old_stop)
                assert old_start != spans[env, slot, 0]
                assert (old_stop > source.nefc or np.any(source.efc_type[stale] != KINDS.mjCNSTR_CONTACT_PYRAMIDAL)
                        or np.any(source.efc_id[stale] != slot_to_record[env, slot]))
            assert expected[env, slot, 0] > 0 and np.any(expected[env, slot, 1:3] != 0)

        actual = contact_force(model, data.replace(efc_force=forces))
        testing.assert_fields({'efc_force': actual}, {'efc_force': expected}, 'forward', dtype=dtype)
        if dtype == np.float64:
            np.testing.assert_array_equal(actual, expected)
        previous = slot, spans
