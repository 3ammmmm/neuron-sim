from dataclasses import replace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime.loader import put_model
from tests.support.fixtures import assert_fields
from neuron_sim.rigid.core.post_cacc_from_motion import post_cacc_from_motion
from tests.support.cases.postconstraint_acc_cases import integration_state, make_cases, prepare_case

_TREE = """
<mujoco><worldbody>
  <body><joint axis="0 1 0"/><geom size=".1"/>
    <body pos="0 0 -.4"><geom size=".1"/>
      <body pos=".2 0 0"><joint axis="1 0 0"/><geom size=".1"/>
        <body pos="0 .3 0"><geom size=".1"/></body>
      </body>
    </body>
    <body pos=".4 0 0"><joint type="slide"/><geom size=".1"/></body>
  </body>
</worldbody></mujoco>
"""


def compare(mjm, cases, dtype):
    sources = [prepare_case(mjm, case) for case in cases]
    fields = {name: np.stack([getattr(source, name) for source in sources], dtype=dtype)
              for name in ("cdof", "cdof_dot", "qvel", "qacc")}
    actual = post_cacc_from_motion(put_model(mjm), **fields)
    assert_fields({"cacc": actual}, {"cacc": np.stack([case.cacc for case in cases])},
                  "rne_postconstraint", dtype=dtype)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("change", ["qacc", "qvel", "gravity", "disabled_gravity"])
def test_fixed_pose(change, dtype):
    mjm = mujoco.MjModel.from_xml_string(_TREE)
    source = mujoco.MjData(mjm)
    source.qpos[:] = [.3, -.4, .15]
    source.qvel[:] = [.8, -.5, .2]
    base, accelerated = make_cases(mjm, source, 0, 3.25)
    if change == "qacc":
        compare(mjm, [base, accelerated], dtype)
        return

    if change == "qvel":
        source.qvel[:] = 0
    elif change == "gravity":
        mjm.opt.gravity[:] = [1.5, -2, 0]
    else:
        mjm.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_GRAVITY
    changed = replace(base, integration=integration_state(mjm, source))
    reference = prepare_case(mjm, changed)
    mujoco.mj_rnePostConstraint(mjm, reference)
    changed = replace(changed, cacc=reference.cacc.copy())
    assert np.any(changed.cacc != base.cacc)
    compare(mjm, [changed, base] if change == "qvel" else [changed], dtype)
