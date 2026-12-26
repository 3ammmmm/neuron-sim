# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_sensor.c (MuJoCo 4.1.0).
# Changes: paired local-force witness.

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime.loader import put_data, put_model
from tests.support.fixtures import assert_fields
from neuron_sim.sensors.core.sensor.static import table
from neuron_sim.contact.core.contact_force import contact_force
from neuron_sim.sensors.contact.contact_sensor_flip.reference import flip
from neuron_sim.sensors.core.sensor.reference import put
from neuron_sim.sensors.contact.sensor_contact_gather import gather
from neuron_sim.contact.slots.sensor_contact_match.reference import match
from neuron_sim.types import SensorType


def write_pair(model, data):
    sensors = table(model, (SensorType.CONTACT,))
    matched = match(sensors, data.contact_geom, data.contact_cand >= 0)
    assert np.all(matched.sum(axis=-1) <= 1)
    source = matched.argmax(axis=-1)
    reverse = np.take_along_axis(flip(sensors, data.contact_geom, matched), source[..., None], axis=-1)
    force, axes = gather(matched.any(axis=-1), source, contact_force(model, data)[..., :3],
                         data.contact_frame[..., :2, :])
    force[..., 2:] = np.where(reverse, -force[..., 2:], force[..., 2:])
    axes = np.where(reverse[..., None], -axes, axes)
    records = np.concatenate((force, axes.reshape(*source.shape, 6)), axis=-1)
    return put(data, sensors, records.reshape(data.nenv, -1))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('axis,cone', [('0 0 1', 'pyramidal'), ('.3 .4 1', 'pyramidal'), ('-.4 .3 1', 'elliptic')])
def test_reversed_pair(axis, cone, dtype):
    mjm = mujoco.MjModel.from_xml_string(f'''
    <mujoco><option cone="{cone}"/><worldbody>
      <geom name="other" pos="0 0 1" size=".1"/>
      <geom name="floor" type="plane" size="2 2 .1" zaxis="{axis}"/>
      <body><freejoint/><geom name="ball" size=".1"/></body>
    </worldbody><sensor>
      <contact name="reverse" geom1="ball" geom2="floor" data="force normal tangent"/>
      <user name="neighbor" dim="4"/>
      <contact name="forward" geom1="floor" geom2="ball" data="force normal tangent"/>
    </sensor></mujoco>''')
    normal = np.fromstring(axis, sep=' ')
    loaded = .099 * normal / np.linalg.norm(normal)
    states = []
    for position, load in [(loaded, -35), ([0, 0, 1.199], -22), ([0, 0, 2], -11), (loaded, -9)]:
        state = mujoco.MjData(mjm)
        state.qpos[:3] = np.asarray(position, dtype=dtype)
        state.qfrc_applied[:3] = np.array([3.123, -2.456, load], dtype=dtype)
        mujoco.mj_forward(mjm, state)
        state.contact.frame[:] = state.contact.frame.astype(dtype)
        state.efc_force[:] = state.efc_force.astype(dtype)
        mujoco.mj_sensorAcc(mjm, state)
        states.append(state)
    assert [state.ncon for state in states] == [1, 1, 0, 1]
    assert mjm.geom('other').id in states[1].contact[0].geom

    model = put_model(mjm)
    data = put_data(mjm, states, model, dtype)
    sentinel = 1000 + np.arange(data.sensordata.size, dtype=dtype).reshape(data.sensordata.shape)
    data = data.replace(sensordata=sentinel.copy())
    result = write_pair(model, data)
    for name in ('forward', 'reverse', 'neighbor'):
        sensor = mjm.sensor(name).id
        start = mjm.sensor_adr[sensor]
        interval = slice(start, start + mjm.sensor_dim[sensor])
        actual = result.sensordata[:, interval]
        if name == 'neighbor':
            np.testing.assert_array_equal(actual, sentinel[:, interval])
        else:
            expected = np.stack([state.sensordata[interval] for state in states])
            assert np.all(expected[[0, 3], :3] != 0) and expected[0, 0] != expected[3, 0]
            np.testing.assert_array_equal(expected[1:3], 0)
            assert_fields({'sensordata': actual}, {'sensordata': expected}, 'sensor_acc', dtype=dtype)
    np.testing.assert_array_equal(data.sensordata, sentinel)
