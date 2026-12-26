"""Gathered contact sensor records against MuJoCo C sensor readings for both reductions.
"""

import mujoco
import numpy as np
import pytest

from neuron_sim.contact.core.contact_force import contact_force
from neuron_sim.contact.slots.sensor_contact_match.reference import match
from neuron_sim.runtime.loader import put_data, put_model
from neuron_sim.sensors.contact.sensor_contact_gather import gather
from neuron_sim.sensors.contact.sensor_contact_maxforce.reference import select
from neuron_sim.sensors.contact.sensor_contact_mindist.reference import mindist
from neuron_sim.sensors.core.sensor.static import table
from neuron_sim.types import SensorType
from tests.sensors.contact.test_sensor_contact_maxforce import _state
from tests.support.fixtures import assert_fields


def _model(reduction):
    fields = 'found force torque dist pos'
    return mujoco.MjModel.from_xml_string(f'''
      <mujoco><option cone="elliptic"/><default><geom condim="6"/></default>
      <worldbody><geom name="ground" type="plane" size="3 3 .1"/>
        <body pos="0 0 .125"><joint type="slide"/><geom name="ball0" size=".25"/></body>
        <body pos="1 0 .1875"><joint type="slide"/><geom name="ball1" size=".25"/></body>
      </worldbody><sensor>
        <contact geom1="ground" reduce="{reduction}" data="{fields}"/>
        <contact geom1="ground" geom2="ball1" reduce="{reduction}" data="{fields}"/>
        <contact geom1="ground" num="2" data="{fields}"/>
      </sensor></mujoco>''')


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('reduction', ['mindist', 'maxforce'])
def test_c_records(dtype, reduction):
    mjm = _model(reduction)
    model = put_model(mjm)
    cases = ('base', 'swap', 'tie', 'missing')
    states = [_state(mjm, 'elliptic', dtype, case) for case in cases]
    for case, state in zip(cases, states, strict=True):
        if case == 'base':
            state.contact.dist[:] = state.contact.dist[::-1].copy()
        elif case == 'tie':
            state.contact.dist[:] = [-.125, -.125 - 2**-32]
        state.contact.dist[:] = state.contact.dist.astype(dtype)
        state.contact.pos[:] = state.contact.pos.astype(dtype)
        mujoco.mj_sensorAcc(mjm, state)

    data = put_data(mjm, states, model, dtype)
    matched = match(table(model, (SensorType.CONTACT,)), data.contact_geom, data.contact_cand >= 0)[:, :2]
    wrench = contact_force(model, data)
    if reduction == 'mindist':
        valid, index = mindist(matched, data.contact_dist)
    else:
        index, valid = select(matched, wrench)
    dist, pos, force, torque = gather(valid, index, data.contact_dist, data.contact_pos,
                                      wrench[..., :3], wrench[..., 3:])
    reading = np.concatenate((matched.sum(-1, keepdims=True).astype(dtype), force, torque, dist[..., None], pos), -1)
    for env, (case, state) in enumerate(zip(cases, states, strict=True)):
        expected = state.sensordata.reshape(4, -1)[:2].copy()
        candidates = state.sensordata.reshape(4, -1)[2:]
        if case == 'base':
            for field in (slice(1, 4), slice(4, 7), 7, slice(8, 11)):
                assert np.any(candidates[0, field] != candidates[1, field])
        if case == 'tie' and dtype == np.float32:
            keys = candidates[:, 7] if reduction == 'mindist' else (candidates[:, 1:4] ** 2).sum(axis=-1)
            assert keys[0] == keys[1]
            expected[0] = candidates[np.argmin(abs(candidates[:, 8] - reading[env, 0, 8]))]
        assert_fields({'sensordata': reading[env], 'valid': valid[env]},
                      {'sensordata': expected, 'valid': expected[:, 0] > 0}, 'sensor_acc', dtype=dtype)


def test_invalid_indices():
    field = np.arange(1, 13, dtype=np.int32).reshape(2, 3, 2)
    valid = np.array([[True, False, False], [False, True, True]])
    index = np.array([[2, 0, -1], [99, 1, 0]])
    result, = gather(valid, index, field)
    np.testing.assert_array_equal(result, [[[5, 6], [0, 0], [0, 0]], [[0, 0], [9, 10], [7, 8]]])
    assert result.dtype == field.dtype


@pytest.mark.parametrize('shape', [(7, 3, 0), (0, 3, 4), (7, 0, 4)])
def test_empty_axes(shape):
    env, sensors, slots = shape
    valid = np.zeros((env, sensors), bool)
    result, = gather(valid, np.full(valid.shape, -1), np.empty((env, slots, 3, 3), np.float32))
    np.testing.assert_array_equal(result, np.zeros((env, sensors, 3, 3), np.float32), strict=True)
