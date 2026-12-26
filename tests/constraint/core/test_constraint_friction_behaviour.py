"""Compare one non-contact assembly with same-frame MuJoCo constraint rows."""

from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.launcher import run_segment
from neuron_sim.constraint.core.constraint_assemble import reference as constraint_assemble
from neuron_sim.constraint.core.constraint_friction import reference as constraint_friction

XML = '''<mujoco>
  <option jacobian="dense"/>
  <default><geom size=".125" mass="1" contype="0" conaffinity="0"/></default>
  <worldbody>
    <body name="link"><joint type="slide" axis="1 2 -3"/><geom/></body>
    <body name="plate">
      <joint type="slide" axis="2 -3 1"/><joint type="hinge" axis="3 1 2"/><geom/>
    </body>
    <body>
      <joint type="slide" axis="1 0 0" frictionloss=".25"/>
      <joint type="slide" axis="0 1 0" name="pull"/><geom/>
    </body>
  </worldbody>
  <tendon><fixed frictionloss=".5" solreffriction="-20 -8">
    <joint joint="pull" coef="-2"/>
  </fixed></tendon>
  <equality>
    <weld body1="plate" anchor=".25 0 0" torquescale=".5" solimp=".6 .9 1"/>
    <connect body1="link" anchor="0 0 0" solimp=".7 .95 1"/>
  </equality>
</mujoco>'''

KINDS = mujoco.mjtConstraint
GROUPS = {
    'connect': (KINDS.mjCNSTR_EQUALITY, 1, 3),
    'weld': (KINDS.mjCNSTR_EQUALITY, 0, 6),
    'dof': (KINDS.mjCNSTR_FRICTION_DOF, 3, 1),
    'tendon': (KINDS.mjCNSTR_FRICTION_TENDON, 0, 1),
}
FIELDS = ('efc_J', 'efc_pos', 'efc_vel', 'efc_frictionloss', 'efc_D', 'efc_aref')


def _reference(state):
    assert state.ncon == 0 and state.nefc == 11
    rows = []
    for kind, obj, width in GROUPS.values():
        indices = np.flatnonzero((state.efc_type == kind) & (state.efc_id == obj))
        assert len(indices) == width
        np.testing.assert_array_equal(indices, indices[0] + np.arange(width))
        rows.extend(indices)
    fields = {name: getattr(state, name) for name in (*FIELDS, 'efc_type', 'efc_id')}
    fields['efc_J'] = state.efc_J.reshape(state.nefc, -1)
    return {name: values[rows] for name, values in fields.items()}


def _check(mjm, sources, dtype):
    model = loader.put_model(mjm).cast(dtype)
    prepared = testing.staged(mjm, sources, 'mj_fwdKinematics', 'mj_makeM', 'mj_factorM', 'mj_collision')
    assert all(state.ncon == state.nefc == 0 for state in prepared)
    data = loader.put_data(mjm, prepared, model, dtype)
    assert not data.efc_active.any()
    solved = testing.staged(mjm, prepared, 'mj_makeConstraint', 'mj_projectConstraint', 'mj_referenceConstraint')
    references = [_reference(state) for state in solved]
    expected = {name: np.stack([ref[name] for ref in references]) for name in references[0]}

    with (patch.object(constraint_friction, 'run', wraps=constraint_friction.run) as friction,
          patch.object(constraint_assemble, 'finish', wraps=constraint_assemble.finish) as finish):
        result = run_segment(model, data, 'constraint_assemble', device='reference')
    assert friction.call_count == 1
    assert finish.call_count == 1
    active = np.ones_like(expected['efc_type'], dtype=bool)
    np.testing.assert_array_equal(finish.call_args.args[1].efc_active, active)
    np.testing.assert_array_equal(result.efc_active, active)
    actual = {name: getattr(result, name) for name in expected if name != 'efc_vel'}
    actual['efc_vel'] = (result.efc_J @ data.qvel[..., None])[..., 0]
    testing.assert_fields(actual, expected, 'constraint_assemble', 'constraints', dtype)
    return expected, actual


def _frame(mjm, dtype):
    state = mujoco.MjData(mjm)
    state.qpos[:] = np.array([.125, -.25, .375, 0, 0], dtype=dtype)
    state.qvel[:] = np.array([-.5, .25, .75, -.375, .625], dtype=dtype)
    return state


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('moving', [False, True], ids=['rest', 'moving'])
def test_shared_finish(dtype, moving):
    mjm = mujoco.MjModel.from_xml_string(XML)
    state = _frame(mjm, dtype)
    if not moving:
        state.qvel.fill(0)
    reference, _ = _check(mjm, [state], dtype)
    assert np.all((reference['efc_vel'] != 0) == moving)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('family,field,index', [
    ('connect', 'qpos', 0), ('weld', 'qpos', 1), ('dof', 'qvel', 3), ('tendon', 'qvel', 4),
])
def test_isolated_change(dtype, family, field, index):
    mjm = mujoco.MjModel.from_xml_string(XML)
    baseline, changed = _frame(mjm, dtype), _frame(mjm, dtype)
    getattr(changed, field)[index] += .75
    reference, actual = _check(mjm, [baseline, changed], dtype)
    kind, obj, _ = GROUPS[family]
    target = (reference['efc_type'][0] == kind) & (reference['efc_id'][0] == obj)
    witnesses = ('efc_pos', 'efc_D', 'efc_aref') if field == 'qpos' else ('efc_vel', 'efc_aref')
    for fields in (reference, actual):
        for name in FIELDS:
            before, after = fields[name]
            np.testing.assert_array_equal(before[~target], after[~target])
            if name in witnesses:
                assert np.any(before[target] != after[target]), name
