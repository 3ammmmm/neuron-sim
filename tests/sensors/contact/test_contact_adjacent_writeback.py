import mujoco
import numpy as np
import pytest

from neuron_sim.runtime.loader import put_data, put_model
from tests.support.fixtures import assert_fields
from neuron_sim.sensors.contact.contact_netforce_writeback import reference as contact_netforce_writeback
from tests.support.sensors import contact_unreduced_force_writeback

XML = '''<mujoco><worldbody>
  <geom name="floor" type="plane" size="4 4 .125"/>
  <body pos="-1 0 .1875"><freejoint/><geom size=".25"/></body>
  <body pos="1 0 .21875"><freejoint/><geom size=".25"/></body>
</worldbody><sensor><clock/>{sensors}<clock/></sensor></mujoco>'''


def _interval(model, name):
    sensor = model.sensor(name).id
    start = model.sensor_adr[sensor]
    return slice(start, start + model.sensor_dim[sensor])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('first', ['none', 'netforce'])
def test_adjacent_writeback(first, dtype):
    records = '<contact name="records" geom1="floor" data="force" reduce="none" num="2"/>'
    net = '<contact name="net" geom1="floor" data="force" reduce="netforce"/>'
    mjm = mujoco.MjModel.from_xml_string(XML.format(sensors=records + net if first == 'none' else net + records))
    rows, total = _interval(mjm, 'records'), _interval(mjm, 'net')
    left, right = (rows, total) if first == 'none' else (total, rows)
    assert left.stop == right.start
    model = put_model(mjm).cast(dtype)
    state = mujoco.MjData(mjm)
    previous = (31 + np.arange(mjm.nsensordata, dtype=dtype))[None, :]
    state.sensordata[:] = previous[0]
    state.qvel[:2] = np.array([.21, -.34], dtype=dtype)
    state.qvel[6:8] = np.array([.47, -.12], dtype=dtype)

    for height, count in ((.1875, 2), (.75, 1)):
        state.qpos[2] = dtype(height)
        mujoco.mj_forwardSkip(mjm, state, mujoco.mjtStage.mjSTAGE_NONE, 1)
        contacts = state.contact
        floor = mjm.geom('floor').id
        assert np.count_nonzero(np.any(contacts.geom == floor, axis=1)) == count
        assert np.all(contacts.efc_address >= 0)
        contacts.frame[:] = contacts.frame.astype(dtype)
        contacts.friction[:] = contacts.friction.astype(dtype)
        state.efc_force[:] = state.efc_force.astype(dtype)
        mujoco.mj_sensorAcc(mjm, state)
        expected = state.sensordata.copy()[None, :]
        assert np.all(expected[0, total] != 0)
        reference_rows = expected[0, rows].reshape(2, 3)
        assert np.all(reference_rows[:count, 0] > 0)
        np.testing.assert_array_equal(reference_rows[count:], 0)

        previous.setflags(write=False)
        frame = put_data(mjm, [state], model, dtype).replace(sensordata=previous)
        frame = contact_netforce_writeback.run(model, frame)
        np.testing.assert_array_equal(frame.sensordata[:, :total.start], previous[:, :total.start])
        np.testing.assert_array_equal(frame.sensordata[:, total.stop:], previous[:, total.stop:])
        previous = contact_unreduced_force_writeback.run(model, frame).sensordata
        assert_fields({'sensordata': previous}, {'sensordata': expected}, 'sensor_acc', dtype=dtype)
