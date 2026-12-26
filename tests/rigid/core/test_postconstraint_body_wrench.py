import mujoco
import numpy as np
import pytest

from tests.support import fixtures as testing
from neuron_sim.rigid.core.postconstraint_body_wrench import postconstraint_body_wrench


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("cases", [
    ("zero",), ("acceleration",), ("motion",), ("external",),
    ("all", "external", "zero", "motion", "all", "acceleration", "all"),
], ids=["zero", "acceleration", "motion", "external", "mixed"])
def test_leaf_wrench(dtype, cases):
    mjm = testing.model("pendula")
    mjm.opt.gravity[:] = 0
    free_joint = np.flatnonzero(mjm.jnt_type == mujoco.mjtJoint.mjJNT_FREE)[0]
    body = mjm.jnt_bodyid[free_joint]
    assert body not in mjm.body_parentid and mjm.body_dofnum[body] == 6
    start = mjm.body_dofadr[body]
    sources = testing.states(mjm, len(cases), seed=35)
    rng = np.random.default_rng(1035)
    for case, source in zip(cases, sources, strict=True):
        source.qvel[:] = 0
        if case == "motion":
            source.qvel[start + 3:start + 6] = rng.normal(size=3)
        elif case == "all":
            source.qvel[start:start + 6] = rng.normal(size=6)
        if case not in ("external", "all"):
            source.xfrc_applied[:] = 0

    prepared = testing.staged(mjm, sources, "mj_fwdPosition", "mj_fwdVelocity")
    for case, source in zip(cases, prepared, strict=True):
        source.qacc[:] = 0
        if case in ("acceleration", "all"):
            source.qacc[start:start + 6] = rng.normal(size=6)
    result = testing.staged(mjm, prepared, "mj_rnePostConstraint")
    for case, data in zip(cases, result, strict=True):
        assert np.any(data.cacc[body]) == (case in ("acceleration", "all"))
        assert np.any(data.cvel[body]) == (case in ("motion", "all"))
        assert np.any(data.cfrc_ext[body]) == (case in ("external", "all"))
        if case == "motion":
            assert np.any(data.cfrc_int[body])

    def batch(field):
        return np.stack([getattr(data, field)[body] for data in result])

    inputs = [batch(field).astype(dtype) for field in ("cinert", "cvel", "cacc", "cfrc_ext")]
    actual = postconstraint_body_wrench(*inputs)
    testing.assert_fields({"cfrc_int": actual}, {"cfrc_int": batch("cfrc_int")},
                          "rne_postconstraint", "pendula", dtype)
