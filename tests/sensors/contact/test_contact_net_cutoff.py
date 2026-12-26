import mujoco
import numpy as np
import pytest

from neuron_sim.runtime.loader import put_data, put_model
from tests.support.fixtures import assert_fields
from neuron_sim.contact.core.contact_force import contact_force
from neuron_sim.sensors.contact.contact_netforce_oriented import oriented_netforce
from neuron_sim.sensors.core.sensor.reference import run_family
from neuron_sim.contact.slots.sensor_contact_match.reference import match
from neuron_sim.types import SensorType


def net_readings(model, data, sensors):
    selected = match(sensors, data.contact_geom, data.contact_cand >= 0)
    force = oriented_netforce(sensors, data.contact_geom, selected, data.contact_frame, contact_force(model, data))
    return force.reshape(data.nenv, -1)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('cancel', [True, False], ids=['cancel', 'add'])
def test_net_cutoff(dtype, cancel):
    cutoff = 4
    box_z = .3125 if cancel else -.0625
    mjm = mujoco.MjModel.from_xml_string(f"""
        <mujoco>
          <option cone="elliptic"/>
          <worldbody>
            <geom type="plane" size="1 1 .125"/>
            <geom type="box" size="1 1 .0625" pos="0 0 {box_z}"/>
            <body pos="0 0 .125"><freejoint/><geom name="ball" size=".15625"/></body>
          </worldbody>
          <sensor>
            <contact name="raw" geom1="ball" reduce="netforce" data="force" cutoff="0"/>
            <contact name="positive" geom1="ball" reduce="netforce" data="force" cutoff="{cutoff}"/>
          </sensor>
        </mujoco>""")

    sources = []
    for load in ((2.17,) if cancel else (2.17, 3.41)):
        state = mujoco.MjData(mjm)
        mujoco.mj_forward(mjm, state)
        assert state.ncon == 2
        np.testing.assert_array_equal((state.contact.geom == mjm.geom('ball').id).sum(axis=0), [1, 1])
        state.contact.frame[:] = state.contact.frame.astype(dtype)
        for contact in state.contact:
            address = contact.efc_address
            assert address >= 0 and contact.dim == 3
            state.efc_force[address:address + 3] = np.array([load, 0, 0], dtype=dtype)
        mujoco.mj_sensorAcc(mjm, state)
        raw = state.sensor('raw').data
        if cancel:
            np.testing.assert_array_equal(raw, 0)
        else:
            assert np.abs(raw[2]) > cutoff
        np.testing.assert_array_equal(state.sensor('positive').data, raw)
        sources.append(state)

    model = put_model(mjm)
    data = put_data(mjm, sources, model, dtype)
    data = data.replace(sensordata=np.full_like(data.sensordata, np.nan))
    result = run_family(model, data, 3, {SensorType.CONTACT: net_readings})
    expected = np.stack([source.sensordata for source in sources])
    assert_fields({'sensordata': result.sensordata}, {'sensordata': expected},
                  'sensor_acc', dtype=dtype)
