"""One unconstrained spring step, with refreshed smooth RK4 derivatives."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import launcher, loader
from tests.support import fixtures as testing
from neuron_sim.rigid.integrators import rk4_final_state as _rk4_final_state, rk4_smooth_stages as _rk4_smooth_stages
from tests.rigid.integrators.test_rk4_stage_refresh_fixture import XML


def _spring(qvel):
    model = mujoco.MjModel.from_xml_string(XML)
    assert model.opt.integrator == mujoco.mjtIntegrator.mjINT_RK4
    data = mujoco.MjData(model)
    data.qpos[:] = 0.25
    data.qvel[:] = qvel
    data.time = 0.75
    return model, data


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("qvel", [0.0, 1.0], ids=["released", "moving"])
def test_no_contact_rk4_step(qvel, dtype):
    source_model, source = _spring(qvel)
    model = loader.put_model(source_model).cast(dtype)
    initial = loader.put_data(source_model, [source], model, dtype=dtype)

    calls = 0

    def forward(model, state):
        nonlocal calls
        calls += 1
        return launcher.run_plan(model, state, device="reference", nstep=0)

    derivatives = _rk4_smooth_stages.run(model, initial, forward=forward)
    assert calls == len(derivatives) == 4
    result = _rk4_final_state.run(model, initial, derivatives)
    result = result.replace(time=result.time + dtype(model.opt.timestep))

    reference_model, reference = _spring(qvel)
    mujoco.mj_step(reference_model, reference)
    assert reference.ncon == reference.nefc == 0 and not reference.warning.number.any()
    expected = {name: np.asarray(getattr(reference, name))[None] for name in ("qpos", "qvel", "time")}
    testing.assert_fields({name: getattr(result, name) for name in expected}, expected, "integrate_rk4", dtype=dtype)

    if qvel != 0:
        frozen = _rk4_final_state.run(model, initial, derivatives[:1] * 4)
        with pytest.raises(AssertionError, match=r"^qvel: "):
            testing.assert_fields({"qvel": frozen.qvel}, {"qvel": expected["qvel"]}, "integrate_rk4", dtype=dtype)
