"""Compare compact non-contact rows with MuJoCo C as the equality prefix changes."""

from dataclasses import fields
from itertools import product

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.launcher import run_segment

XML = '''<mujoco>
  <option jacobian="dense"/>
  <default><geom size=".25" mass="2" contype="0" conaffinity="0"/></default>
  <worldbody>
    <body name="link"><joint type="slide" axis="2 1 -2"/><geom/></body>
    <body name="plate">
      <joint type="slide" axis="1 -2 2"/><joint axis="2 2 1"/><geom/>
    </body>
    <body>
      <joint name="pull" type="slide" axis="1 0 0" frictionloss=".375"/>
      <joint name="stop" type="slide" axis="0 1 0" range="-.5 .5" margin=".0625"
             solreflimit="-96 -8" solimplimit=".625 .875 1"/><geom/>
    </body>
  </worldbody>
  <equality>
    <connect body1="link" anchor=".125 0 0" solimp=".7 .9 1"/>
    <weld body1="plate" anchor="0 .25 0" torquescale=".75" solref="-64 -4"/>
  </equality>
  <tendon>
    <fixed name="drag" frictionloss=".25" solreffriction="-32 -6">
      <joint joint="stop" coef="1.5"/>
    </fixed>
    <fixed name="cable" range="-1 1" margin=".125" solreflimit="-80 -12" solimplimit=".5 .875 1">
      <joint joint="pull" coef="-2"/>
    </fixed>
  </tendon>
</mujoco>'''

CASES = tuple(product((False, True), repeat=4))
KINDS = mujoco.mjtConstraint
JOINT = int(KINDS.mjCNSTR_LIMIT_JOINT)
TENDON = int(KINDS.mjCNSTR_LIMIT_TENDON)
FIELDS = ('efc_type', 'efc_id', 'efc_J', 'efc_pos', 'efc_margin', 'efc_frictionloss', 'efc_D', 'efc_aref')


def _frame(mjm, model, dtype, cases, previous=None):
    sources = []
    for connect, weld, joint, tendon in cases:
        state = mujoco.MjData(mjm)
        state.eq_active[:] = (connect, weld)
        state.qpos[:] = (.125, -.25, .375, .75 if tendon else .125, .625 if joint else -.25)
        state.qvel[:] = (.25, -.375, .5, -.625, .875)
        if previous is not None:
            state.qvel[:] *= -1
        sources.append(state)
    prepared = testing.staged(mjm, sources, 'mj_fwdKinematics', 'mj_makeM', 'mj_factorM', 'mj_collision')
    assert all(state.ncon == state.nefc == 0 for state in prepared)
    data = loader.put_data(mjm, prepared, model, dtype)
    if previous is not None:
        data = previous.replace(**{field.name: getattr(data, field.name) for field in fields(data)
                                   if not field.name.startswith('efc_')})
    refs = testing.staged(mjm, prepared, 'mj_makeConstraint', 'mj_projectConstraint', 'mj_referenceConstraint')
    result = run_segment(model, data, 'constraint_assemble', device='reference')
    assert result.dtype == dtype
    return result, refs


def _check(mjm, result, env, ref, case):
    connect, weld, joint, tendon = case
    assert ref.ncon == 0 and ref.ne == 3 * connect + 6 * weld
    keys = list(zip(ref.efc_type, ref.efc_id, strict=True))
    equality = int(KINDS.mjCNSTR_EQUALITY)
    expected = [(equality, 0)] * (3 * connect) + [(equality, 1)] * (6 * weld)
    expected.extend([(int(KINDS.mjCNSTR_FRICTION_DOF), mjm.joint('pull').dofadr[0]),
                     (int(KINDS.mjCNSTR_FRICTION_TENDON), mjm.tendon('drag').id)])
    if joint:
        expected.append((JOINT, mjm.joint('stop').id))
    if tendon:
        expected.append((TENDON, mjm.tendon('cable').id))
    assert keys == expected

    active = [connect] * 3 + [weld] * 6 + [True, True, False, joint, tendon, False]
    np.testing.assert_array_equal(result.efc_active[env], active)
    slots = np.flatnonzero(result.efc_active[env])
    got = {name: getattr(result, name)[env, slots] for name in FIELDS}
    got['efc_vel'] = got['efc_J'] @ result.qvel[env]
    want = {name: getattr(ref, name) for name in (*FIELDS, 'efc_vel')}
    want['efc_J'] = ref.efc_J.reshape(ref.nefc, mjm.nv)
    for kind in (JOINT, TENDON):
        addresses = np.flatnonzero(ref.efc_type == kind)
        np.testing.assert_array_equal(np.flatnonzero(got['efc_type'] == kind), addresses)
        np.testing.assert_array_equal(got['efc_id'][addresses], ref.efc_id[addresses])
    for name, kind in [('drag', KINDS.mjCNSTR_FRICTION_TENDON), ('cable', TENDON)]:
        obj = mjm.tendon(name).id
        rows = np.flatnonzero((got['efc_type'] == int(kind)) & (got['efc_id'] == obj))
        assert (rows[0] if rows.size else -1) == ref.tendon_efcadr[obj]
    testing.assert_fields(got, want, 'constraint_assemble', 'constraints', result.dtype)


@pytest.fixture(scope='module', params=[np.float64, np.float32])
def batch(request):
    mjm = mujoco.MjModel.from_xml_string(XML)
    model = loader.put_model(mjm).cast(request.param)
    result, refs = _frame(mjm, model, request.param, CASES)
    assert {ref.ne for ref in refs} == {0, 3, 6, 9}
    return mjm, result, refs


@pytest.mark.parametrize('env', range(len(CASES)), ids=lambda env: f'{env:04b}')
def test_variable_prefix_batch(batch, env):
    mjm, result, refs = batch
    _check(mjm, result, env, refs[env], CASES[env])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_relocate_surviving_limit(dtype):
    mjm = mujoco.MjModel.from_xml_string(XML)
    model = loader.put_model(mjm).cast(dtype)
    first = [(True, True, True, True)] * 2
    second = [(True, False, True, False), (False, True, False, True)]
    previous, before = _frame(mjm, model, dtype, first)
    for env, case in enumerate(first):
        _check(mjm, previous, env, before[env], case)
    result, after = _frame(mjm, model, dtype, second, previous)
    for env, kind in enumerate((JOINT, TENDON)):
        old, = np.flatnonzero(before[env].efc_type == kind)
        new, = np.flatnonzero(after[env].efc_type == kind)
        assert new < after[env].nefc <= old
        _check(mjm, result, env, after[env], second[env])
