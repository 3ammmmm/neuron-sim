"""Check compact friction addresses across holes in the static equality layout."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.launcher import run_segment


WIDTHS = (3, 6, 1, 1)
KINDS = mujoco.mjtConstraint
FIELDS = ('efc_type', 'efc_id', 'efc_pos', 'efc_margin', 'efc_frictionloss', 'efc_D', 'efc_aref')


@pytest.fixture(scope='module', params=['dense', 'sparse'])
def mjm(request):
    return mujoco.MjModel.from_xml_string(f'''<mujoco>
      <option jacobian="{request.param}"/>
      <default><geom size=".25" mass="1" contype="0" conaffinity="0"/></default>
      <worldbody>
        <body name="link"><joint type="slide" axis="1 2 -3"/><geom/></body>
        <body name="plate"><joint type="slide" axis="2 -3 1"/>
          <joint type="hinge" axis="3 1 2"/><geom/></body>
        <body><joint name="driver" type="slide"/><geom/></body>
        <body><joint name="follower" type="slide" frictionloss=".25"/><geom/></body>
        <body><joint name="pull" type="slide"/><geom/></body>
        <body><joint name="return" type="slide"/><geom/></body>
      </worldbody>
      <tendon>
        <fixed name="left"><joint joint="pull" coef="2"/></fixed>
        <fixed name="right" frictionloss=".625" solreffriction="-20 -8">
          <joint joint="return" coef="-.5"/><joint joint="pull" coef="1"/>
        </fixed>
      </tendon>
      <equality>
        <connect body1="link" anchor="0 0 0"/>
        <weld body1="plate" anchor=".25 0 0" torquescale=".5"/>
        <joint joint1="driver" joint2="follower" polycoef="-.5 .75 -.25 0 0"/>
        <tendon tendon1="left" tendon2="right" polycoef=".25 -1 .5 0 0"/>
      </equality>
    </mujoco>''')


def _reference(mjm, state):
    assert state.ncon == 0 and state.nf == 2 and state.nefc == state.ne + 2
    expected = {name: getattr(state, name) for name in (*FIELDS, 'efc_vel')}
    if mujoco.mj_isSparse(mjm):
        jacobian = np.empty((state.nefc, mjm.nv))
        mujoco.mju_sparse2dense(jacobian, state.efc_J, state.efc_J_rownnz,
                                state.efc_J_rowadr, state.efc_J_colind)
    else:
        jacobian = state.efc_J.reshape(state.nefc, mjm.nv)
    expected['efc_J'] = jacobian
    addresses = []
    for kind, obj in ((KINDS.mjCNSTR_FRICTION_DOF, mjm.joint('follower').dofadr[0]),
                      (KINDS.mjCNSTR_FRICTION_TENDON, mjm.tendon('right').id)):
        row, = np.flatnonzero((state.efc_type == kind) & (state.efc_id == obj))
        assert state.efc_frictionloss[row] > 0
        addresses.append(row)
    np.testing.assert_array_equal(addresses, [state.ne, state.ne + 1])
    return expected, np.array(addresses)


def _check_batch(mjm, dtype, masks, *, vary_velocity=False):
    sources = []
    for env, mask in enumerate(masks):
        state = mujoco.MjData(mjm)
        state.eq_active[:] = mask
        state.qpos[:] = [.125, -.25, .375, .125, -.25, -.125, .5]
        state.qvel[:] = [-.5, .25, .75, .25, -.5, .75, .125]
        if vary_velocity:
            state.qvel *= env + 1
        sources.append(state)
    prepared = testing.staged(mjm, sources, 'mj_fwdKinematics', 'mj_makeM', 'mj_factorM', 'mj_collision')
    assert all(state.nefc == state.ncon == 0 for state in prepared)
    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, prepared, model, dtype)
    assert not data.efc_active.any()
    solved = testing.staged(mjm, prepared, 'mj_makeConstraint', 'mj_projectConstraint', 'mj_referenceConstraint')
    references = [_reference(mjm, state) for state in solved]
    result = run_segment(model, data, 'constraint_assemble', device='reference')
    measured = []
    for env, (expected, addresses) in enumerate(references):
        active = np.r_[np.repeat(masks[env], WIDTHS), True, True]
        np.testing.assert_array_equal(result.efc_active[env], active)
        actual = {name: getattr(result, name)[env, active] for name in (*FIELDS, 'efc_J')}
        actual['efc_vel'] = actual['efc_J'] @ data.qvel[env]
        rows = np.flatnonzero(actual['efc_type'] != KINDS.mjCNSTR_EQUALITY)
        np.testing.assert_array_equal(rows, addresses)
        measured.append(rows)
        testing.assert_fields(actual, expected, 'constraint_assemble', 'constraints', dtype)
    return np.stack(measured)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('index', range(4), ids=['connect', 'weld', 'joint', 'tendon'])
def test_toggle_equality(mjm, dtype, index):
    single = np.arange(4) == index
    masks = [np.zeros(4, bool), single, ~single, np.ones(4, bool)]
    off, only, others, full = _check_batch(mjm, dtype, masks)
    np.testing.assert_array_equal(only - off, WIDTHS[index])
    np.testing.assert_array_equal(full - others, WIDTHS[index])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_swap_equality_masks(mjm, dtype):
    masks = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [1, 0, 0, 1],
                      [0, 1, 1, 0], [1, 1, 0, 0], [0, 0, 1, 1]], dtype=bool)
    before = _check_batch(mjm, dtype, masks, vary_velocity=True)
    order = [1, 0, 3, 2, 5, 4]
    after = _check_batch(mjm, dtype, masks[order], vary_velocity=True)
    np.testing.assert_array_equal(after, before[order])
