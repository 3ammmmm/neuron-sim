"""Track elliptic torque rows across changes in the friction-loss prefix."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.constraint.core.constraint_assemble import reference as constraint_assemble
from neuron_sim.contact.core.contact_assemble import reference as contact_assemble
from neuron_sim.contact.core.contact_force import contact_force
from neuron_sim.contact.slots.fixed_slot_force_span import fixed_slot_force_span

DOF = int(mujoco.mjtConstraint.mjCNSTR_FRICTION_DOF)
TENDON = int(mujoco.mjtConstraint.mjCNSTR_FRICTION_TENDON)
ELLIPTIC = int(mujoco.mjtConstraint.mjCNSTR_CONTACT_ELLIPTIC)


def _scene(dim, dof, tendon):
    return mujoco.MjModel.from_xml_string(f'''<mujoco><option cone="elliptic" jacobian="dense"/>
      <default><geom condim="{dim}" friction="1 .25 .125" contype="1" conaffinity="2"/></default>
      <worldbody><geom type="plane" size="2 2 .125" contype="2" conaffinity="1"/>
        <body pos="-.5 0 .25"><freejoint/><geom name="target" size=".25" mass="1"/></body>
        <body pos=".5 0 .25"><freejoint/><geom size=".25" mass="1" condim="6"/></body>
        <body pos="0 0 1"><joint name="x" type="slide" axis="1 0 0"/>
          <joint name="y" type="slide" axis="0 1 0" frictionloss="{dof}"/>
          <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/></body>
      </worldbody><tendon><fixed frictionloss="{tendon}">
        <joint joint="x" coef="2"/><joint joint="y" coef="-1"/></fixed></tendon></mujoco>''')


def _check_rows(data, env, source, mapping):
    active = data.efc_active[env]
    kinds = data.efc_type[env, active]
    owners = data.efc_id[env, active].copy()
    np.testing.assert_array_equal(kinds, source.efc_type)
    prefix = np.count_nonzero(np.isin(kinds, (DOF, TENDON)))
    assert prefix == source.nf
    assert np.all(kinds[prefix:] == ELLIPTIC)
    owners[prefix:] = [mapping[slot] for slot in owners[prefix:]]
    np.testing.assert_array_equal(owners, source.efc_id)
    fields = ('efc_J', 'efc_pos', 'efc_margin', 'efc_frictionloss', 'efc_D', 'efc_aref')
    got = {name: getattr(data, name)[env, active] for name in fields}
    want = {name: getattr(source, name) for name in fields}
    want['efc_J'] = source.efc_J.reshape(source.nefc, source.qvel.size)
    testing.assert_fields(got, want, 'constraint_assemble', dtype=data.dtype)
    return prefix


def _check_wrench(mjm, source, index, rows, wrench, dtype):
    from tests.support.mujoco_reference import metrics

    expected = np.empty(6)
    mujoco.mj_contactForce(mjm, source, index, expected)
    dim = source.contact[index].dim
    np.testing.assert_array_equal(wrench[:3], rows[:3])
    np.testing.assert_array_equal(wrench[3:dim], rows[3:])
    np.testing.assert_array_equal(wrench[dim:], 0)
    testing.assert_fields({'efc_force': wrench}, {'efc_force': expected}, 'forward', dtype=dtype)
    check = metrics.check_contact_force(mjm, source, wrench[None], np.dtype(dtype).name, ids=[index])
    assert check.ok, check.line()
    if dtype == np.float64:
        np.testing.assert_array_equal(wrench, expected)
    if dim == 3:
        np.testing.assert_array_equal(expected[3:], 0)
    else:
        assert np.all(expected[3:dim] != 0)
        for tangent in rows[1:3]:
            wrong = wrench.copy()
            wrong[3] = tangent
            assert not metrics.check_contact_force(mjm, source, wrong[None], np.dtype(dtype).name, ids=[index]).ok


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('nenv', [1, 3])
@pytest.mark.parametrize('dim', [3, 4, 6])
@pytest.mark.parametrize(('dof', 'tendon'), [(0, 0), (.25, 0), (0, .5), (.25, .5)],
                         ids=['none', 'dof', 'tendon', 'both'])
def test_elliptic_torque(monkeypatch, dtype, nenv, dim, dof, tendon):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    mjm = _scene(dim, dof, tendon)
    if dtype == np.float32:
        mjm = mjref.round_model_f32(mjm)
    model = loader.put_model(mjm).cast(dtype)
    sources = []
    heights = ((.213, .231), (.4, .231), (.4, .4))
    for first, second in heights[:nenv]:
        source = mujoco.MjData(mjm)
        source.qpos[[2, 9]] = np.array([first, second], dtype=dtype)
        if second < .25:
            source.qvel[:] = np.array([.17, -.23, -.12, .31, -.53, .67,
                                       -.37, .51, -.14, -.29, .73, -.43, .27, -.11], dtype=dtype)
        sources.append(source)
    before = testing.staged(mjm, sources, 'mj_fwdKinematics')
    assert all(state.nefc == state.ncon == 0 for state in before)
    inputs = loader.put_data(mjm, before, model, dtype)
    data = constraint_assemble.run(model, contact_assemble.run(model, inputs))
    solved = testing.staged(mjm, sources, 'mj_forward')
    assert [state.ncon for state in solved] == [2, 1, 0][:nenv]
    refs = [mjref.contacts(mjm, state) for state in solved]
    replay = [metrics.replay32_source(mjm, state.geom_xpos, state.geom_xmat, ref)
              for state, ref in zip(solved, refs, strict=True)] if dtype == np.float32 else None
    level = np.dtype(dtype).name
    match = metrics.match_contacts(mjm, refs, loader.get_data(model, data), 'contact_assemble',
                                   metrics.Tolerances.load(), level, dtype, replay=replay)
    for result in match.results:
        assert result.ok, result.line()

    forces = np.full_like(data.efc_force, np.nan)
    for env, source in enumerate(solved):
        source.efc_force[:] = source.efc_force.astype(dtype)
        forces[env, data.efc_active[env]] = source.efc_force
    wrench = contact_force(model, data.replace(efc_force=forces))
    valid = data.contact_cand >= 0
    address = np.broadcast_to(make_constraint_layout(model).contact_efc_address, valid.shape)
    spans = fixed_slot_force_span(data.contact_dim, address, valid, model.opt.cone)
    np.testing.assert_array_equal(spans[~valid], -1)
    np.testing.assert_array_equal(wrench[~valid], 0)
    for env, source in enumerate(solved):
        mapping = match.slot_to_mj[env]
        assert set(mapping) == set(np.flatnonzero(valid[env]))
        assert sorted(mapping.values()) == list(range(source.ncon))
        start = _check_rows(data, env, source, mapping)
        assert np.count_nonzero(source.efc_type == DOF) == (dof > 0)
        assert np.count_nonzero(source.efc_type == TENDON) == (tendon > 0)
        active = np.flatnonzero(data.efc_active[env])
        compact = forces[env, active]
        for slot in sorted(mapping, key=mapping.get):
            index = mapping[slot]
            contact = source.contact[index]
            expected_dim = dim if mjm.geom('target').id in contact.geom else 6
            assert data.contact_dim[env, slot] == contact.dim == expected_dim
            assert start == contact.efc_address
            stop = start + int(data.contact_dim[env, slot])
            owned = (source.efc_type == ELLIPTIC) & (source.efc_id == index)
            np.testing.assert_array_equal(np.flatnonzero(owned), np.arange(start, stop))
            np.testing.assert_array_equal(active[start:stop], np.arange(*spans[env, slot]))
            _check_wrench(mjm, source, index, compact[start:stop], wrench[env, slot], dtype)
            start = stop
        assert start == source.nefc
