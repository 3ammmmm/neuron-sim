# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_constraint.c (MuJoCo 4.1.0).
"""MuJoCo 4.1.0 engine_core_constraint.c frictionless rows."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.primitives.support import reference as _support
from neuron_sim.contact.core.contact_assemble import reference as contact_assemble
from neuron_sim.constraint.contact_rows.frictionless_normal_row import frictionless_normal_row


@pytest.fixture(scope='module', params=[np.float32, np.float64])
def witness(request):
    dtype = request.param
    bodies = ''.join(f'''
      <body pos="0 {pair} 0"><joint type="hinge" axis="0 1 0"/>
        <geom name="left{pair}" pos="0 0 .125"/></body>
      <body pos=".375 {pair} .25"><joint type="slide" axis="1 0 0"/>
        <geom name="right{pair}"/></body>''' for pair in range(3))
    pairs = ''.join(f'<pair geom1="left{pair}" geom2="right{pair}" condim="1"/>' for pair in range(3))
    mjm = mujoco.MjModel.from_xml_string(f'''<mujoco><option jacobian="dense"/>
      <default><geom size=".25" contype="0" conaffinity="0"/></default>
      <worldbody>{bodies}</worldbody><contact>{pairs}</contact></mujoco>''')
    model = loader.put_model(mjm).cast(dtype)
    sources = []
    for hole in range(2):
        source = mujoco.MjData(mjm)
        qpos = np.linspace(.013, .047, mjm.nq, dtype=dtype)
        qpos[2 * hole + 1] += .5
        source.qpos[:] = qpos
        mujoco.mj_forward(mjm, source)
        sources.append(source)
    data = loader.make_data(model, len(sources), dtype).replace(
        geom_xpos=np.asarray([source.geom_xpos for source in sources], dtype=dtype),
        geom_xmat=np.asarray([source.geom_xmat for source in sources], dtype=dtype).reshape(2, -1, 3, 3))
    result = contact_assemble.run(model, data)
    assert result.contact_cand.shape == (2, 3)
    return mjm, model, sources, result


def _c_rows(mjm, source):
    slots = {pair: slot for slot, pair in enumerate(zip(mjm.pair_geom1, mjm.pair_geom2, strict=True))}
    assert source.ncon == source.nefc == 2
    rows = {}
    for address, (kind, contact_id) in enumerate(zip(source.efc_type, source.efc_id, strict=True)):
        assert kind == mujoco.mjtConstraint.mjCNSTR_CONTACT_FRICTIONLESS
        contact = source.contact[contact_id]
        assert contact.dim == 1 and contact.efc_address == address
        rows[slots[tuple(contact.geom)]] = source.efc_J.reshape(-1, mjm.nv)[address]
    assert len(rows) == source.nefc
    return rows


def _slot_rows(model, result, source, env, slots, geom_slots):
    data = loader.make_data(model, 1, result.dtype).replace(
        cdof=source.cdof[None].astype(result.dtype), subtree_com=source.subtree_com[None].astype(result.dtype))
    bodies = model.geom_bodyid[result.contact_geom[env, geom_slots]]
    point = result.contact_pos[env, slots][None]
    jacp1, jacp2 = (_support.jac(model, data, point, side)[0][0] for side in bodies.T)
    return frictionless_normal_row(jacp1, jacp2, result.contact_frame[env, slots, 0])


@pytest.mark.parametrize('env', [0, 1])
def test_fixed_slot_columns(witness, env):
    mjm, model, sources, result = witness
    rows = _c_rows(mjm, sources[env])
    slots = np.flatnonzero(result.contact_cand[env] >= 0)
    assert set(slots) == rows.keys() == set(range(3)) - {env}
    got = _slot_rows(model, result, sources[env], env, slots, slots)
    want = np.stack([rows[slot] for slot in slots])
    np.testing.assert_array_equal(got != 0, want != 0, err_msg='DOF columns')
    testing.assert_fields({'efc_J': got}, {'efc_J': want}, 'constraint_contact_frictionless', dtype=result.dtype)


@pytest.mark.parametrize('env', [0, 1])
def test_compact_geom_lookup_changes_columns(witness, env):
    mjm, model, sources, result = witness
    source = sources[env]
    rows = _c_rows(mjm, source)
    slots = np.array(list(rows))
    compact = source.efc_id
    wrong = _slot_rows(model, result, source, env, slots, compact)
    want = np.stack(list(rows.values()))
    np.testing.assert_array_equal(np.any((wrong != 0) != (want != 0), axis=1), slots != compact)
    assert np.any(slots != compact)
