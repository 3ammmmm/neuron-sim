"""Interleaved sensor writes across two consecutive states."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.sensors.core.sensor_acc_frame import reference as sensor_acc_frame
from neuron_sim.sensors.core.sensor_acc_scalar import reference as sensor_acc_scalar
from neuron_sim.sensors.core.sensor_pos_frame import reference as sensor_pos_frame
from neuron_sim.sensors.core.sensor_pos_scalar import reference as sensor_pos_scalar
from neuron_sim.sensors.core.sensor_vel_frame import reference as sensor_vel_frame
from neuron_sim.sensors.core.sensor_vel_scalar import reference as sensor_vel_scalar

STAGES = {
    'pos': (mujoco.mjtStage.mjSTAGE_POS, mujoco.mj_sensorPos, sensor_pos_scalar, sensor_pos_frame),
    'vel': (mujoco.mjtStage.mjSTAGE_VEL, mujoco.mj_sensorVel, sensor_vel_scalar, sensor_vel_frame),
    'acc': (mujoco.mjtStage.mjSTAGE_ACC, mujoco.mj_sensorAcc, sensor_acc_scalar, sensor_acc_frame),
}
CHANNELS = (
    ('acc', '<force name="limited_force" site="tip" cutoff=".5"/>'),
    ('pos', '<jointpos name="limited_pos" joint="slide" cutoff=".25"/>'),
    ('vel', '<velocimeter name="velocity" site="tip"/>'),
    ('acc', '<actuatorfrc name="load" actuator="drive"/>'),
    ('pos', '<framequat objtype="site" objname="tip"/>'),
    ('vel', '<jointvel name="limited_vel" joint="slide" cutoff=".5"/>'),
    ('acc', '<torque site="tip" cutoff=".125"/>'),
    ('pos', '<framepos objtype="site" objname="tip" cutoff=".375"/>'),
    ('vel', '<velocimeter name="limited_velocity" site="tip" cutoff=".25"/>'),
    ('acc', '<force name="force" site="tip"/>'),
    ('pos', '<jointpos name="pos" joint="slide"/>'),
    ('vel', '<jointvel name="vel" joint="slide"/>'),
    ('acc', '<actuatorfrc name="limited_load" actuator="drive" cutoff=".75"/>'),
    ('pos', '<framexaxis objtype="site" objname="tip"/>'),
    ('vel', '<gyro site="tip"/>'),
)


def _model(empty, reverse):
    channels = reversed(CHANNELS) if reverse else CHANNELS
    sensors = ''.join(xml for stage, xml in channels if stage != empty)
    mjm = mujoco.MjModel.from_xml_string(f"""
    <mujoco>
      <option gravity="0 0 0"/>
      <worldbody>
        <body>
          <joint name="slide" type="slide" axis="1 0 0"/>
          <joint type="hinge" axis="0 0 1"/>
          <inertial pos="0 0 0" mass="2" diaginertia="1 1 1"/>
          <site name="tip" pos=".125 -.25 .375" euler="20 -35 50"/>
        </body>
      </worldbody>
      <actuator><motor name="drive" joint="slide"/></actuator>
      <sensor>{sensors}</sensor>
    </mujoco>""")
    unit_types = [mujoco.mjtSensor.mjSENS_FRAMEQUAT, mujoco.mjtSensor.mjSENS_FRAMEXAXIS]
    mjm.sensor_cutoff[np.isin(mjm.sensor_type, unit_types)] = .125
    return mjm


def _owners(mjm):
    stage = np.zeros(mjm.nsensordata, dtype=int)
    scalar = np.zeros(mjm.nsensordata, dtype=bool)
    for index, (start, width) in enumerate(zip(mjm.sensor_adr, mjm.sensor_dim, strict=True)):
        slots = slice(start, start + width)
        assert 0 <= start < start + width <= stage.size and not stage[slots].any()
        stage[slots] = mjm.sensor_needstage[index]
        scalar[slots] = width == 1
    assert np.all(stage > 0)
    return stage, scalar


def _check(actual, before, expected, mask, segment):
    assert actual.shape == before.shape and actual.dtype == before.dtype
    np.testing.assert_array_equal(actual[:, ~mask], before[:, ~mask], err_msg=segment)
    if mask.any():
        testing.assert_fields({'sensordata': actual[:, mask]}, {'sensordata': expected[:, mask]},
                              segment, dtype=before.dtype)


def _trace(mjm, dtype, nenv, change, empty=None):
    model = loader.put_model(mjm).cast(dtype)
    owner, scalar = _owners(mjm)
    states = [mujoco.MjData(mjm) for _ in range(nenv)]
    sweep = (0, .125, -.125, .5, -.5, 2, -2, .25, -.25, .375, -.375)
    for env, state in enumerate(states):
        scale = 1 if nenv == 1 else sweep[env % len(sweep)] * (1 + (env // len(sweep)) / 16)
        state.qpos[:] = scale, scale / 4
        state.qvel[:] = -scale, scale / 2
        state.ctrl[:] = 2 * scale
    snapshot = 1000 + np.arange(nenv * mjm.nsensordata, dtype=dtype).reshape(nenv, -1)
    reference = snapshot.astype(np.float64)
    history = []
    for epoch in range(2):
        for state in states:
            if epoch:
                getattr(state, change)[:] *= -1
            mujoco.mj_forward(mjm, state)
            mujoco.mj_rnePostConstraint(mjm, state)
            mujoco.mj_subtreeVel(mjm, state)
        for state, row in zip(states, reference, strict=True):
            state.sensordata[:] = row
        data = loader.put_data(mjm, states, model, dtype=dtype).replace(sensordata=snapshot.copy())
        for name, (stage, compute, first, second) in STAGES.items():
            active = owner == stage
            assert active.any() == (name != empty)
            if active.any():
                assert np.any(np.diff(np.flatnonzero(active)) > 1)
            for state in states:
                compute(mjm, state)
            expected = np.stack([state.sensordata for state in states])
            np.testing.assert_array_equal(expected[:, ~active], reference[:, ~active])
            if not epoch:
                assert np.all(expected[:, active] != reference[:, active])
            for module, mask in ((first, active & scalar), (second, active & ~scalar)):
                before = data.sensordata.copy()
                result = module.run(model, data)
                np.testing.assert_array_equal(data.sensordata, before)
                _check(result.sensordata, before, expected, mask, module.BINDING.segment)
                data = result
            _check(data.sensordata, snapshot, expected, active, f'sensor_{name}')
            snapshot = data.sensordata.copy()
            reference = expected
            history.append(snapshot)
    return history


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('change', ['qvel', 'ctrl'])
@pytest.mark.parametrize('reverse', [False, True])
def test_interleaved_stage_writes(dtype, nenv, change, reverse):
    mjm = _model(None, reverse)
    history = _trace(mjm, dtype, nenv, change)
    changed = 'vel' if change == 'qvel' else 'load'
    address = mjm.sensor(changed).adr[0]
    assert np.any(history[2][:, address] != 0)
    np.testing.assert_array_equal(history[5][:, address], -history[2][:, address])
    np.testing.assert_array_equal(history[3], history[2])
    if change == 'ctrl':
        np.testing.assert_array_equal(history[4], history[3])
    if nenv > 1:
        for name in ('pos', 'vel', 'load', 'velocity', 'force'):
            raw = mjm.sensor(name)
            limited = mjm.sensor('limited_' + name)
            values = history[2][:, raw.adr[0]:raw.adr[0] + raw.dim[0]]
            clipped = history[2][:, limited.adr[0]:limited.adr[0] + limited.dim[0]]
            limit = limited.cutoff[0]
            assert values.min() < -limit and values.max() > limit
            assert np.any((abs(values) > 0) & (abs(values) < limit))
            np.testing.assert_array_equal(values[0], 0)
            np.testing.assert_array_equal(clipped, np.clip(values, -limit, limit))


@pytest.mark.parametrize('empty', STAGES)
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_empty_stage_preserves_buffer(empty, dtype):
    _trace(_model(empty, False), dtype, 7, 'qvel', empty)


@pytest.mark.parametrize('fault', ['offset', 'clear_future', 'broadcast', 'wrong_stage'])
def test_reject_bad_stage_write(monkeypatch, fault):
    mjm = _model(None, False)
    run = sensor_pos_scalar.run
    address = mjm.sensor('pos').adr[0]
    future = mjm.sensor('vel').adr[0]

    def faulty_run(model, data):
        result = run(model, data)
        values = result.sensordata.copy()
        if fault == 'offset':
            values[:, address:address + 2] = values[:, address:address + 2][:, ::-1]
        elif fault == 'clear_future':
            values[:, future] = 0
        elif fault == 'broadcast':
            values[-1, address] = values[0, address]
        else:
            values[:, future] = data.qvel[:, 0]
        return result.replace(sensordata=values)

    monkeypatch.setattr(sensor_pos_scalar, 'run', faulty_run)
    with pytest.raises(AssertionError, match='sensor_pos_scalar|sensordata'):
        _trace(mjm, np.float32, 129, 'ctrl')
