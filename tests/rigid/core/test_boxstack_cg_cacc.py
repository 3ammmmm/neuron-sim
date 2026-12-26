"""Compare whole-tree cacc at the second boxstack CG return, before Euler."""

import mujoco
import numpy as np
import pytest

from neuron_sim.rigid.core.post_cacc_from_motion import post_cacc_from_motion
from tests.support.cases.cases import rebuild
from tests.runtime.test_boxstack_cg_step import CG, RECIPE, TABLE, metrics, mjref
from tests.contact.core.test_boxstack_second_contact_force import handoff  # noqa: F401


@pytest.fixture(scope='module')
def second_step(handoff):  # noqa: F811
    model, _, current, _, _ = handoff
    original, _ = rebuild(RECIPE)
    mjm = mjref.with_options(original, CG.variants['validation'])
    if current.dtype == np.float32:
        mjm = mjref.round_model_f32(mjm)
    return model, current, mjm


def c_reference(mjm, current, qacc):
    source = mujoco.MjData(mjm)
    source.qpos[:] = current.qpos[0]
    source.qvel[:] = current.qvel[0]
    mujoco.mj_fwdPosition(mjm, source)
    mujoco.mj_fwdVelocity(mjm, source)
    source.cdof[:] = current.cdof[0]
    source.cdof_dot[:] = current.cdof_dot[0]
    source.qacc[:] = qacc[0]
    mujoco.mj_rnePostConstraint(mjm, source)
    assert not source.warning.number.any()
    return source.cacc.copy()


@pytest.mark.parametrize('field', ['qacc', 'qacc_smooth'])
def test_second_step_cacc(second_step, field):
    model, current, mjm = second_step
    entry = current if field == 'qacc' else current.replace(qacc=current.qacc_smooth)
    actual = post_cacc_from_motion(model, entry.cdof, entry.cdof_dot, entry.qvel, entry.qacc)
    expected = c_reference(mjm, current, getattr(current, field))
    assert actual.dtype == current.dtype and actual.shape == (1, mjm.nbody, 6)
    limits = TABLE.lookup('rne_postconstraint', 'cacc', current.dtype.name)
    for body in range(mjm.nbody):
        check = metrics.check_array(f'cacc[{body}]', actual[0, body], expected[body], *limits, current.dtype)
        assert check.ok, check.line()

    if field == 'qacc_smooth':
        solved = c_reference(mjm, current, current.qacc)
        assert any(not metrics.check_array('cacc', actual[0, body], solved[body], *limits, current.dtype).ok
                   for body in np.flatnonzero(mjm.body_dofnum)), 'qacc_smooth passed on all moving bodies'
