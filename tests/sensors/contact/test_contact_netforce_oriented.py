"""Oriented net contact force of matched contacts against single-pair readings and the MuJoCo C sensor.
"""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime.loader import put_data, put_model
from tests.support.fixtures import assert_fields
from neuron_sim.sensors.core.sensor.static import table
from neuron_sim.sensors.contact.contact_netforce_oriented import oriented_netforce
from neuron_sim.contact.slots.sensor_contact_match.reference import match
from neuron_sim.types import SensorType
from tests.contact.core.test_contact_sensor_force_witness import selected_readings

GEOMS = {
    'floor': '<geom name="floor" type="plane" size="3 3 .1"/>',
    'slope': '<geom name="slope" type="box" size="2 2 .1" pos="-.08 0 -.06" zaxis=".8 0 .6"/>',
    'ball': '<body pos="0 0 .19"><freejoint/><geom name="ball" size=".2"/></body>',
    'other': '<body pos="3 0 .09"><freejoint/><geom name="other" size=".1"/></body>',
}


def snapshot(names, sensor, dtype, separated):
    world = ''.join(GEOMS[name] for name in names)
    model = mujoco.MjModel.from_xml_string(f'<mujoco><option cone="elliptic"/><worldbody>{world}</worldbody>'
                                           f'<sensor>{sensor}</sensor></mujoco>')
    state = mujoco.MjData(model)
    if separated:
        state.qpos[2] = 2
    mujoco.mj_forward(model, state)
    frames = state.contact.frame.reshape(-1, 3, 3).astype(dtype)
    state.contact.frame[:] = frames.reshape(-1, 9)
    forces = np.zeros((state.ncon, 6), dtype=dtype)
    for slot, contact in enumerate(state.contact):
        assert contact.dim == 3 and contact.efc_address >= 0
        pair = {model.geom(int(geom)).name for geom in contact.geom}
        forces[slot, :3] = [4.17 if 'other' in pair else 2.17 + ('slope' in pair), -.31, .47]
        state.efc_force[contact.efc_address:contact.efc_address + 3] = forces[slot, :3]
    mujoco.mj_sensorAcc(model, state)
    return model, state, frames, forces


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('separated', [False, True], ids=['mixed', 'no_match'])
def test_oriented_readings(dtype, separated):
    model, state, frames, forces = snapshot(GEOMS, '<contact name="net" geom1="ball" reduce="netforce" data="force"/>',
                                            dtype, separated)
    sensors = table(put_model(model), (SensorType.CONTACT,))
    geom = state.contact.geom.copy()
    assert state.ncon == (1 if separated else 3)

    singles = []
    for name in ('floor', 'slope'):
        witness = f'<contact geom1="ball" geom2="{name}" data="force normal tangent"/>'
        mjm, single, _, _ = snapshot((name, 'ball'), witness, dtype, separated)
        assert single.ncon == int(not separated)
        numpy_ref = put_model(mjm)
        reading = selected_readings(mjm, numpy_ref, put_data(mjm, [single], numpy_ref, dtype))
        assert_fields({'sensordata': reading}, {'sensordata': single.sensordata[None]}, 'sensor_acc', dtype=dtype)
        local, normal, tangent = reading.reshape(3, 3)
        singles.append(local @ np.stack([normal, tangent, np.cross(normal, tangent)]))
    if not separated:
        np.testing.assert_array_equal((geom == model.geom('ball').id).sum(axis=0), [1, 1])
        assert np.any(np.cross(*singles))

    slots = np.arange(state.ncon)
    order = np.stack([slots, slots[::-1]])
    selected = match(sensors, geom[order], np.ones_like(order, dtype=bool))
    np.testing.assert_array_equal(selected.sum(axis=2), 0 if separated else 2)
    actual = oriented_netforce(sensors, geom[order], selected, frames[order], forces[order])
    np.testing.assert_array_equal(actual[0], actual[1])
    for reference in (np.sum(singles, axis=0), state.sensor('net').data):
        assert_fields({'sensordata': actual}, {'sensordata': np.broadcast_to(reference, (2, 1, 3))},
                      'sensor_acc', dtype=dtype)
