import numpy as np
import pytest

from tests.support import fixtures as testing
from neuron_sim.runtime.loader import put_model
from neuron_sim.rigid.core.postconstraint_dof_acc import postconstraint_dof_acc


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("case", ["rest", "velocity", "one_dof", "mixed"])
def test_local_acceleration(dtype, case):
    mjm = testing.model("pendula")
    sources = testing.states(mjm, 7 if case == "mixed" else 1, seed=41)
    for source in sources:
        if case in ("rest", "one_dof"):
            source.qvel[:] = 0
        source.qvel[:] = source.qvel.astype(dtype)

    prepared = testing.staged(mjm, sources, "mj_fwdPosition", "mj_fwdVelocity")
    joint = mjm.joint("joint8")
    rng = np.random.default_rng(42)
    for source in prepared:
        source.qacc[:] = 0
        if case == "one_dof":
            source.qacc[joint.dofadr] = 3
        elif case == "mixed":
            source.qacc[:] = rng.normal(size=mjm.nv).astype(dtype)
        source.cdof[:] = source.cdof.astype(dtype)
        source.cdof_dot[:] = source.cdof_dot.astype(dtype)

    snapshots = testing.staged(mjm, prepared, "mj_rnePostConstraint")
    cacc = np.stack([source.cacc for source in snapshots])
    parent = cacc[:, mjm.body_parentid]
    difference = cacc - parent
    moving = np.any(difference != 0, axis=(0, 2))
    if case == "rest":
        assert not moving.any()
    elif case == "one_dof":
        np.testing.assert_array_equal(np.flatnonzero(moving), joint.bodyid)
    elif case == "velocity":
        assert moving.any()

    inputs = [np.stack([getattr(source, field) for source in prepared]).astype(dtype)
              for field in ("cdof", "cdof_dot", "qvel", "qacc")]
    local = postconstraint_dof_acc(put_model(mjm), *inputs)
    testing.assert_fields({"cacc": local}, {"cacc": difference}, "rne_postconstraint", "pendula", dtype)
    reconstructed = parent.astype(dtype) + local
    testing.assert_fields({"cacc": reconstructed}, {"cacc": cacc}, "rne_postconstraint", "pendula", dtype)
