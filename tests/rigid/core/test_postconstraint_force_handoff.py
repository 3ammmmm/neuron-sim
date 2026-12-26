"""Replay solved body loads at fixed motion; C receives equivalent body-COM loads."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.rigid.core.postconstraint_force_handoff import postconstraint_force_handoff
from tests.solver.postconstraint.test_postconstraint_two_roots import _TREE


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("nenv", [1, 2])
@pytest.mark.parametrize("removed", [None, "tendon", "user"], ids=["baseline", "leaf", "nonleaf"])
def test_force_handoff(dtype, nenv, removed, monkeypatch):
    from tests.support.mujoco_reference import metrics

    mjm = mujoco.MjModel.from_xml_string(_TREE)
    model = loader.put_model(mjm).cast(dtype)
    root, leaf, other = (mjm.body(name).id for name in ("left", "left_tip", "right_tip"))
    states = []
    for env in range(nenv):
        state = mujoco.MjData(mjm)
        state.qvel[:] = env * .5
        mujoco.mj_forward(mjm, state)
        state.qacc[:] = .25
        states.append(state)
    data = loader.make_data(model, nenv, dtype).replace(
        cinert=np.stack([state.cinert for state in states], dtype=dtype),
        cvel=np.stack([state.cvel for state in states], dtype=dtype),
    )
    loads = (("contact", leaf, (1, -2, 0, 2, 1, 0)), ("equality", other, (8, 3, -4, 1, 0, 2)),
             ("tendon", leaf, (-512, 64, 0, 0, -8, 4)), ("user", root, (256, -32, 0, 4, 0, 0)))
    bounds = metrics.Tolerances.load().for_model("*")

    def frame(previous, omitted):
        ports = {name: np.zeros_like(data.cfrc_ext) for name, _, _ in loads}
        for env, state in enumerate(states):
            state.xfrc_applied[:] = 0
            for name, body, wrench in loads:
                if name != omitted:
                    torque, force = np.split(np.array(wrench) * (-1) ** env, 2)
                    ports[name][env, body] = np.r_[torque, force]
                    arm = state.subtree_com[mjm.body_rootid[body]] - state.xipos[body]
                    state.xfrc_applied[body, :3] += force
                    state.xfrc_applied[body, 3:] += torque + np.cross(arm, force)
        answers = testing.staged(mjm, states, "mj_rnePostConstraint")
        current = previous.replace(cacc=np.stack([answer.cacc for answer in answers], dtype=dtype))
        result = postconstraint_force_handoff(model, current, **ports)
        for field in ("cfrc_ext", "cfrc_int"):
            expected = np.stack([getattr(answer, field) for answer in answers])
            actual = getattr(result, field)
            assert actual.shape == expected.shape
            for body in range(model.nbody):
                check = metrics.check_array(f"{field}[{body}]", actual[:, body], expected[:, body],
                                            *bounds.lookup("rne_postconstraint", field, np.dtype(dtype).name), dtype)
                assert check.ok, check.line()
            np.testing.assert_array_equal(actual[..., :2], expected[..., :2])
        return result

    baseline = frame(data, None)
    if removed is not None:
        after = frame(baseline, removed)
        _, body, wrench = next(load for load in loads if load[0] == removed)
        removed_wrench = np.array(wrench) * (-1) ** np.arange(nenv)[:, None]
        ext_delta = np.zeros_like(baseline.cfrc_ext)
        ext_delta[:, body] = -removed_wrench
        np.testing.assert_array_equal(after.cfrc_ext - baseline.cfrc_ext, ext_delta)
        delta = np.zeros_like(baseline.cfrc_int)
        while True:
            delta[:, body] = removed_wrench
            if body == 0:
                break
            body = model.body_parentid[body]
        np.testing.assert_array_equal(after.cfrc_int - baseline.cfrc_int, delta)
