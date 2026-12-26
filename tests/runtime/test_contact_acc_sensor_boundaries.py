import mujoco
import numpy as np
import pytest

from neuron_sim.runtime.launcher import run_segment
from neuron_sim.runtime.loader import put_data, put_model
from tests.support.fixtures import assert_fields
from tests.support.sensors import contact_unreduced_force_writeback

SENSORS = {
    'contact': '<contact name="contact" geom1="floor" data="force" reduce="none" num="2"/>',
    'joint': '<jointactuatorfrc name="joint" joint="drive"/>',
    'frame': '<frameangacc name="frame" objtype="body" objname="rotor"/>',
}
WRITERS = {
    'joint': 'sensor_acc_scalar',
    'frame': 'sensor_acc_frame',
    'contact': contact_unreduced_force_writeback.run,
}


def _model(order):
    sensors = ''.join(SENSORS[name] for name in order.split('-'))
    return mujoco.MjModel.from_xml_string(f'''<mujoco>
      <worldbody>
        <geom name="floor" type="plane" size="4 4 .125"/>
        <geom type="sphere" pos="0 0 1" size=".25"/>
        <body pos="-1 0 .1875"><freejoint/><geom size=".25"/></body>
        <body pos="1 0 .21875"><freejoint/><geom size=".25"/></body>
        <body pos="0 0 1.4375"><freejoint/><geom size=".25"/></body>
        <body name="rotor" pos="2 0 1">
          <joint name="drive" axis="1 2 2"/><geom size=".125" mass="1"/>
        </body>
      </worldbody>
      <actuator><motor joint="drive" gear="2"/></actuator>
      <sensor>{sensors}</sensor>
    </mujoco>''')


def _interval(mjm, name):
    sensor = mjm.sensor(name).id
    start = mjm.sensor_adr[sensor]
    return slice(start, start + mjm.sensor_dim[sensor])


def _solve(mjm, state, dtype, count, control):
    state.qpos[[2, 9]] = np.array([.19 if count == 2 else .75, .22 if count else .75], dtype=dtype)
    state.qvel[[0, 1, 6, 7]] = np.array([.21, -.34, -.47, .12], dtype=dtype)
    state.ctrl[:] = dtype(control)
    mujoco.mj_forwardSkip(mjm, state, mujoco.mjtStage.mjSTAGE_NONE, 1)
    contacts = state.contact
    assert state.ncon == count + 1
    assert np.count_nonzero(np.any(contacts.geom == mjm.geom('floor').id, axis=1)) == count
    assert np.all(contacts.efc_address >= 0)
    for field in (contacts.frame, contacts.friction, state.efc_force, state.qfrc_actuator):
        field[:] = field.astype(dtype)
    mujoco.mj_rnePostConstraint(mjm, state)
    state.cacc[:] = state.cacc.astype(dtype)
    mujoco.mj_sensorAcc(mjm, state)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('order', ['contact-joint-frame', 'joint-contact-frame',
                                   'frame-contact-joint', 'joint-frame-contact'])
def test_contact_acc_boundaries(order, dtype):
    mjm = _model(order)
    model = put_model(mjm).cast(dtype)
    intervals = {name: _interval(mjm, name) for name in WRITERS}
    states = [mujoco.MjData(mjm) for _ in range(2)]
    previous = -np.arange(1, 1 + len(states) * mjm.nsensordata, dtype=dtype).reshape(len(states), -1)

    for counts, control in [((2, 2), .31), ((1, 0), -.53)]:
        for env, state in enumerate(states):
            _solve(mjm, state, dtype, counts[env], control * (env + 1))
        expected = np.stack([state.sensordata for state in states])
        for name in ('joint', 'frame'):
            assert np.all(expected[:, intervals[name]] != 0)
        previous.setflags(write=False)
        frame = put_data(mjm, states, model, dtype).replace(sensordata=previous)
        for name, segment in WRITERS.items():
            before = frame.sensordata.copy()
            if callable(segment):
                frame = segment(model, frame)
            else:
                frame = run_segment(model, frame, segment, device='reference')
            protected = np.ones(mjm.nsensordata, dtype=bool)
            protected[intervals[name]] = False
            np.testing.assert_array_equal(frame.sensordata[:, protected], before[:, protected])

        previous = frame.sensordata
        for env, count in enumerate(counts):
            records = expected[env, intervals['contact']].reshape(2, 3)
            assert np.all(records[:count] != 0)
            np.testing.assert_array_equal(records[count:], 0)
            np.testing.assert_array_equal(previous[env, intervals['contact']][3 * count:], 0)
        assert_fields({'sensordata': previous}, {'sensordata': expected}, 'sensor_acc', dtype=dtype)
