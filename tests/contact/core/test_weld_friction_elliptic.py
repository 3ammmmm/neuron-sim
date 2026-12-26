import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.constraint.core.constraint_assemble import reference as constraint_assemble
from neuron_sim.contact.core.contact_assemble import reference as contact_assemble
from neuron_sim.contact.core.contact_force import contact_force

EQUALITY = mujoco.mjtConstraint.mjCNSTR_EQUALITY
DOF = mujoco.mjtConstraint.mjCNSTR_FRICTION_DOF
ELLIPTIC = mujoco.mjtConstraint.mjCNSTR_CONTACT_ELLIPTIC


def _scene(dim, loss):
    return mujoco.MjModel.from_xml_string(f'''<mujoco>
      <option cone="elliptic" jacobian="dense" impratio="2"/>
      <default><geom contype="0" conaffinity="0"/></default>
      <worldbody>
        <geom name="floor" type="plane" size="2 2 .125"/>
        <body name="held" pos="-.5 0 .25"><freejoint/><geom name="left" size=".25" mass="1"/></body>
        <body pos=".5 0 .25"><freejoint/><geom name="right" size=".25" mass="1"/></body>
        <body><joint type="slide" frictionloss="{loss}"/>
          <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/></body>
      </worldbody>
      <equality><weld body1="held" anchor="-.5 0 .25"/></equality>
      <contact>
        <pair geom1="floor" geom2="left" condim="{dim}" friction="1 1 .25 .125 .0625"
              solreffriction=".03125 1" solimp=".75 .875 .01"/>
        <pair geom1="floor" geom2="right" condim="6" friction="1 1 .125 .0625 .125"
              solreffriction=".015625 1" solimp=".8 .9375 .02"/>
      </contact></mujoco>''')


def _check_rows(data, env, source, mapping, addresses, loss):
    prefix = np.flatnonzero(source.efc_type != ELLIPTIC)
    np.testing.assert_array_equal(prefix, np.arange(source.ne + source.nf))
    assert source.ne == 6 and source.nf == int(loss > 0)
    np.testing.assert_array_equal(source.efc_type[prefix], [EQUALITY] * 6 + [DOF] * source.nf)
    active = np.flatnonzero(data.efc_active[env])
    np.testing.assert_array_equal(data.efc_type[env, active], source.efc_type)
    np.testing.assert_array_equal(data.efc_id[env, active[prefix]], source.efc_id[prefix])
    jacobian = source.efc_J.reshape(source.nefc, -1)
    fields = ('efc_D', 'efc_aref', 'efc_frictionloss', 'efc_pos', 'efc_margin')
    reference = {name: getattr(source, name) for name in fields}
    reference['efc_J'] = jacobian
    testing.assert_fields({name: getattr(data, name)[env, active] for name in reference},
                          reference, 'constraint_assemble', dtype=data.dtype)
    cursor = prefix.size
    for slot in sorted(mapping, key=mapping.get):
        index = mapping[slot]
        contact = source.contact[index]
        owned = np.flatnonzero((source.efc_type == ELLIPTIC) & (source.efc_id == index))
        assert contact.efc_address == cursor and contact.dim == data.contact_dim[env, slot]
        np.testing.assert_array_equal(owned, np.arange(cursor, cursor + contact.dim))
        cursor += contact.dim
        rows = active[owned]
        np.testing.assert_array_equal(rows, addresses[slot] + np.arange(contact.dim))
        np.testing.assert_array_equal(data.efc_id[env, rows], slot)
        want = {name: getattr(source, name)[owned] for name in ('efc_pos', 'efc_margin', 'efc_frictionloss')}
        want['efc_J'] = jacobian[owned]
        got = {name: getattr(data, name)[env, rows] for name in want}
        testing.assert_fields(got, want, 'constraint_contact_elliptic', dtype=data.dtype)
        assert np.all(np.any(jacobian[owned[3:]] != 0, axis=1))
        for name, value in (('efc_solref', contact.solreffriction), ('efc_solimp', contact.solimp)):
            expected = np.broadcast_to(value.astype(data.dtype), (contact.dim - 3, value.size))
            np.testing.assert_array_equal(getattr(data, name)[env, rows[3:]], expected)
    assert cursor == source.nefc


def _run(dim, loss, dtype, nenv, baseline=None):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    mjm = _scene(dim, loss)
    if dtype == np.float32:
        mjm = mjref.round_model_f32(mjm)
    model = loader.put_model(mjm).cast(dtype)
    sources = []
    for left, right in ((.213, .231), (.4, .231), (.4, .4))[:nenv]:
        state = mujoco.MjData(mjm)
        state.qpos[[2, 9]] = np.array([left, right], dtype=dtype)
        if right < .25:
            state.qvel[:] = np.array([.17, -.23, -.12, .31, -.53, .67,
                                      -.37, .51, -.14, -.29, .73, -.43, .27], dtype=dtype)
        sources.append(state)
    before = testing.staged(mjm, sources, 'mj_fwdKinematics')
    assert all(state.nefc == state.ncon == 0 for state in before)
    inputs = loader.put_data(mjm, before, model, dtype)
    data = constraint_assemble.run(model, contact_assemble.run(model, inputs))
    solved = testing.staged(mjm, sources, 'mj_forward')
    assert [state.ncon for state in solved] == [2, 1, 0][:nenv]
    assert list(solved[0].contact.dim) == [dim, 6]
    refs = [mjref.contacts(mjm, state) for state in solved]
    replay = [metrics.replay32_source(mjm, state.geom_xpos, state.geom_xmat, ref)
              for state, ref in zip(solved, refs, strict=True)] if dtype == np.float32 else None
    level = np.dtype(dtype).name
    match = metrics.match_contacts(mjm, refs, loader.get_data(model, data), 'contact_assemble',
                                   metrics.Tolerances.load(), level, dtype, replay=replay)
    for result in match.results:
        assert result.ok, result.line()

    addresses = make_constraint_layout(model).contact_efc_address
    forces = np.full_like(data.efc_force, np.nan)
    for env, source in enumerate(solved):
        mapping = match.slot_to_mj[env]
        assert set(mapping) == set(np.flatnonzero(data.contact_cand[env] >= 0))
        assert sorted(mapping.values()) == list(range(source.ncon))
        _check_rows(data, env, source, mapping, addresses, loss)
        forces[env, data.efc_active[env]] = source.efc_force
    wrench = contact_force(model, data.replace(efc_force=forces))
    np.testing.assert_array_equal(wrench[data.contact_cand < 0], 0)
    for env, source in enumerate(solved):
        for slot, index in match.slot_to_mj[env].items():
            expected = np.empty(6)
            mujoco.mj_contactForce(mjm, source, index, expected)
            width = source.contact[index].dim
            assert np.all(expected[3:width] != 0)
            actual = wrench[env, slot]
            testing.assert_fields({'efc_force': actual}, {'efc_force': expected}, 'forward', dtype=dtype)
            check = metrics.check_contact_force(mjm, source, actual[None], level, ids=[index])
            assert check.ok, check.line()
            np.testing.assert_array_equal(actual[:width], forces[env, addresses[slot]:addresses[slot] + width])
            np.testing.assert_array_equal(actual[width:], 0)
            if baseline is not None:
                previous, current = baseline[env].contact[index], source.contact[index]
                np.testing.assert_array_equal(previous.geom, current.geom)
                np.testing.assert_array_equal(previous.pos, current.pos)
                stale = previous.efc_address
                assert stale + 3 == current.efc_address + 2
                wrong = actual.copy()
                wrong[3:width] = source.efc_force[stale + 3:stale + width]
                assert not metrics.check_contact_force(mjm, source, wrong[None], level, ids=[index]).ok
    return solved


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [1, 3])
@pytest.mark.parametrize('dim', [4, 6])
def test_weld_friction_elliptic(monkeypatch, dtype, nenv, dim):
    without = _run(dim, 0, dtype, nenv)
    _run(dim, .25, dtype, nenv, baseline=without)
