"""Acceleration consumes this frame's muscle force in the same Context."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.rigid.core.acceleration import reference as acceleration
from neuron_sim.actuation.core.actuation import reference as actuation
from tests.rigid.core.test_acceleration_behaviour import OUTPUTS, fused
from tests.constraint.core.test_efc_jac import compile_program

MODEL = 'muscle_replay'
XML = """<mujoco model="muscle_replay"><worldbody><body>
  <joint type="slide" name="slider"/><geom size=".05"/>
  </body></worldbody><actuator><muscle joint="slider" force="12" lengthrange="0 1"/>
  </actuator></mujoco>"""


@pytest.mark.parametrize('backend', [pytest.param('nki', marks=pytest.mark.simulator),
                                     pytest.param('compiled', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('nenv', [1, 2, 129])
def test_current_muscle_force(nenv, backend, tmp_path):
    from tests.support import kernel_contract_checks as _testing

    mjm = mujoco.MjModel.from_xml_string(XML)
    previous = mujoco.MjData(mjm)
    previous.qpos[:] = .5
    previous.ctrl[:] = .5
    previous.act[:] = .25
    mujoco.mj_fwdPosition(mjm, previous)
    mujoco.mj_fwdVelocity(mjm, previous)
    mujoco.mj_fwdActuation(mjm, previous)
    model = loader.put_model(mjm).cast(np.float32)
    data = loader.put_data(mjm, [previous] * nenv, model, np.float32)
    data.act[-1] = .75

    expected = acceleration.run(model, actuation.run(model, data))
    stale = acceleration.run(model, data)
    for name, segment in [('qfrc_actuator', 'actuation'), ('qacc_smooth', 'acceleration')]:
        old, current = getattr(stale, name), getattr(expected, name)
        with pytest.raises(AssertionError, match=f'^{name}:'):
            testing.assert_fields({name: old[-1:]}, {name: current[-1:]}, segment, MODEL, np.float32)
        if nenv > 1:
            testing.assert_fields({name: old[:-1]}, {name: current[:-1]}, segment, MODEL, np.float32)

    golden = testing.staged(mjm, [previous] * nenv)
    for state, activation in zip(golden, data.act, strict=True):
        state.act[:] = activation
        mujoco.mj_fwdActuation(mjm, state)
        mujoco.mj_fwdAcceleration(mjm, state)

    program = fused(model, data, (nenv + 127) // 128)
    args, = program.batches(data)
    if backend == 'nki':
        with _testing.simulator_only():
            tiles = program.simulate_batch(*args)
    else:
        tiles, _, _ = compile_program(program, args, tmp_path)
    for name, tile in zip(OUTPUTS, tiles, strict=True):
        got = {name: tile.reshape(-1, model.nv)[:nenv]}
        segment = 'actuation' if name == 'qfrc_actuator' else 'acceleration'
        _testing.assert_kernel_fields(segment, MODEL, got, {name: getattr(expected, name)})
        testing.assert_fields(got, {name: np.stack([getattr(state, name) for state in golden])},
                              segment, MODEL, np.float32)
