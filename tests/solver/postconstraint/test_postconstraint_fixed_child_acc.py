import mujoco
import numpy as np
import pytest

from neuron_sim.runtime.loader import put_model
from neuron_sim.solver.postconstraint.postconstraint_fixed_child_acc import postconstraint_fixed_child_acc
from tests.support.fixtures import assert_fields, states


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('nenv', [1, 7])
def test_fixed_chain_against_c(nenv, dtype):
    mjm = mujoco.MjModel.from_xml_string('''
      <mujoco><compiler fusestatic="false"/><option gravity="0 0 0"/>
        <default><geom size=".1" mass="1" contype="0" conaffinity="0"/></default>
        <worldbody><body name="parent"><freejoint/><geom/>
          <body name="branch" pos="1 0 0"><joint/><geom/></body>
          <body name="fixed" pos="0 2 -1" euler="30 0 45"><geom/>
            <body name="tip" pos="1 -1 0"><geom/></body>
          </body></body></worldbody></mujoco>''')
    model = put_model(mjm)
    parent, branch, fixed, tip = (mjm.body(name).id for name in ('parent', 'branch', 'fixed', 'tip'))
    assert model.body_parentid[fixed] == parent and model.body_parentid[tip] == fixed
    assert model.body_dofnum[fixed] == model.body_dofnum[tip] == 0

    reference = []
    rng = np.random.default_rng(43)
    for data in states(mjm, nenv, seed=19):
        mujoco.mj_forward(mjm, data)
        data.qacc[:] = rng.normal(size=mjm.nv)
        mujoco.mj_rnePostConstraint(mjm, data)
        reference.append(data.cacc.copy())
    expected = np.stack(reference)
    assert np.all(expected[:, parent] != 0)
    assert np.any(expected[:, branch] != expected[:, parent])
    given = expected.astype(dtype)
    given[:, [fixed, tip]] = np.nan
    given.setflags(write=False)
    actual = postconstraint_fixed_child_acc(model, given)
    assert_fields({'cacc': actual}, {'cacc': expected}, 'rne_postconstraint', dtype=dtype)
