# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_constraint.c (MuJoCo 4.1.0).
"""MuJoCo 4.1.0 engine_core_constraint.c frictionless rows."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.contact.core.contact_assemble import reference as contact_assemble
from neuron_sim.constraint.contact_rows.frictionless_slot_row import frictionless_slot_row


def _sources(dtype, margin):
    bodies = ''.join(f'''
      <body pos="0 {pair} 0"><joint type="hinge" axis="0 1 0"/>
        <geom name="left{pair}" pos="0 0 .125"/></body>
      <body pos=".375 {pair} .25"><joint type="slide" axis="1 0 0"/>
        <geom name="right{pair}"/></body>''' for pair in range(2))
    pairs = ''.join(f'<pair geom1="left{pair}" geom2="right{pair}" condim="1" margin="{value}"/>'
                    for pair, value in enumerate((.015625, margin)))
    mjm = mujoco.MjModel.from_xml_string(f'''<mujoco><option jacobian="dense"/>
      <default><geom size=".25" contype="0" conaffinity="0"/></default>
      <worldbody>{bodies}</worldbody><contact>{pairs}</contact></mujoco>''')
    sources = []
    for env in range(2):
        source = mujoco.MjData(mjm)
        qpos = np.linspace(.013, .047 + env * .013, mjm.nq, dtype=dtype)
        if env == 0:
            qpos[1] += .5
        source.qpos[:] = qpos
        mujoco.mj_forward(mjm, source)
        sources.append(source)
    return mjm, sources


@pytest.fixture(scope='module', params=[np.float32, np.float64])
def witness(request):
    dtype = request.param
    mjm, sources = _sources(dtype, .03125)
    model = loader.put_model(mjm).cast(dtype)
    data = loader.make_data(model, 2, dtype).replace(**{
        field: np.stack([getattr(source, field) for source in sources]).astype(dtype)
        for field in ('cdof', 'subtree_com', 'geom_xpos')},
        geom_xmat=np.stack([source.geom_xmat for source in sources]).astype(dtype).reshape(2, -1, 3, 3))
    data = contact_assemble.run(model, data)
    np.testing.assert_array_equal(data.contact_cand, [[-1, 1], [0, 1]])
    return mjm, sources, model, data


def _check(mjm, sources, model, data, slots):
    fields = ('efc_J', 'efc_pos', 'efc_margin')
    got = dict(zip(fields, frictionless_slot_row(model, data, slots), strict=True))
    for env, (slot, source) in enumerate(zip(slots, sources, strict=True)):
        geom = (mjm.pair_geom1[slot], mjm.pair_geom2[slot])
        np.testing.assert_array_equal(data.contact_geom[env, slot], geom)
        contact_id, = np.flatnonzero(np.all(source.contact.geom == geom, axis=1))
        contact = source.contact[contact_id]
        address = contact.efc_address
        assert contact.dim == 1 and 0 <= address < source.nefc
        assert source.efc_type[address] == mujoco.mjtConstraint.mjCNSTR_CONTACT_FRICTIONLESS
        assert source.efc_id[address] == contact_id
        want = {field: getattr(source, field).reshape(source.nefc, -1)[address] if field == 'efc_J'
                else getattr(source, field)[address] for field in fields}
        np.testing.assert_array_equal(np.flatnonzero(got['efc_J'][env]), np.flatnonzero(want['efc_J']))
        for field, values in got.items():
            assert values.dtype == data.dtype and values[env].shape == want[field].shape
        testing.assert_fields({field: values[env] for field, values in got.items()}, want,
                              'constraint_contact_frictionless', dtype=data.dtype)
    return got


def test_change_source_slot(witness):
    fixed = _check(*witness, [1, 1])
    switched = _check(*witness, [1, 0])
    for field in fixed:
        np.testing.assert_array_equal(fixed[field][0], switched[field][0])
        assert np.any(fixed[field][1] != switched[field][1])


def test_change_margin_only(witness):
    _, _, model, data = witness
    slots = [1, 1]
    before = _check(*witness, slots)
    mjm, sources = _sources(data.dtype, .0625)
    margin = data.contact_includemargin.copy()
    margin[:, 1] = .0625
    after = _check(mjm, sources, model, data.replace(contact_includemargin=margin), slots)
    for field in ('efc_J', 'efc_pos'):
        np.testing.assert_array_equal(after[field], before[field])
    assert np.all(after['efc_margin'] != before['efc_margin'])
