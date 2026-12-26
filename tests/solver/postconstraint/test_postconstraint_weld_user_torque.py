import copy

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.solver.postconstraint.equality_body_force import equality_body_force


@pytest.fixture(scope="module")
def weld_cases():
    mjm = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
        <body name="left"><freejoint/><geom size=".125"/></body>
        <body name="right" pos="2 0 0"><freejoint/><geom size=".125"/></body>
        </worldbody><equality><weld body1="left" body2="right" torquescale="2"/></equality></mujoco>''')
    pose = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, pose)
    assert pose.ncon == 0 and pose.ne == pose.nefc == 6
    body = mjm.body("right").id
    weld, user, both = (copy.copy(pose) for _ in range(3))
    both.efc_force[:] = (1, 2, 3, -4, 5, -6)
    both.xfrc_applied[body, 3:] = (8, -2, 1)
    weld.efc_force[:] = both.efc_force
    user.efc_force[:] = 0
    user.xfrc_applied[:] = both.xfrc_applied

    inputs = [weld, user, both]
    outputs = testing.staged(mjm, inputs, "mj_rnePostConstraint")
    want = np.stack([out.cfrc_ext for out in outputs])
    weld_x, user_x, both_x = want[:, body, 0]
    assert weld_x * user_x > 0 and both_x == weld_x + user_x
    return mjm, inputs, body, want


@pytest.mark.parametrize("case", [0, 1, 2], ids=["weld", "user", "both"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_weld_user_torque(weld_cases, dtype, case):
    mjm, inputs, body, want = weld_cases
    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, [inputs[case]], model, dtype)
    got = equality_body_force(model, data.efc_force, data.xpos, data.xquat, data.subtree_com)
    got[:, :, :3] += data.xfrc_applied[:, :, 3:]
    testing.assert_fields({"cfrc_ext": got}, {"cfrc_ext": want[case:case + 1]}, "rne_postconstraint", dtype=dtype)
    np.testing.assert_array_equal(got[0, body, 0], want[case, body, 0])
