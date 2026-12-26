import mujoco
import numpy as np
import pytest

from neuron_sim.runtime.loader import put_data, put_model
from tests.support.fixtures import assert_fields
from tests.support.sensors.contact_unreduced_force_writeback import run

XML = '''<mujoco><option cone="{cone}"/>
  <default><geom size=".25" contype="0" conaffinity="1" friction=".73 .05 .01"/></default>
  <worldbody><geom name="floor" type="plane" size="4 4 .1" contype="1" conaffinity="0"/>
    <body pos="-1 0 .18"><freejoint/><geom condim="4"/></body>
    <body pos="0 0 .7"><freejoint/><geom/></body>
    <body pos="1 0 .21"><freejoint/><geom name="ball"/></body>
  </worldbody><sensor>
    <clock/>
    <contact name="wide" geom1="floor" data="force" num="3" reduce="none"/>
    <contact geom1="floor" data="dist"/>
    <contact name="short" geom1="floor" data="force" num="1" reduce="none"/>
    <contact name="reverse" geom1="ball" geom2="floor" data="force" num="2" reduce="none"/>
    <clock/>
  </sensor></mujoco>'''


@pytest.fixture(scope='module', params=[np.float64, np.float32])
def dtype(request):
    return request.param


@pytest.fixture(scope='module', params=['elliptic', 'pyramidal'])
def frames(request, dtype):
    mjm = mujoco.MjModel.from_xml_string(XML.format(cone=request.param))
    model = put_model(mjm).cast(dtype)
    states = [mujoco.MjData(mjm) for _ in range(2)]
    seed = 101 + np.arange(2 * mjm.nsensordata, dtype=dtype).reshape(2, -1)
    previous = seed.copy()
    for env, state in enumerate(states):
        state.sensordata[:] = seed[env]
        state.qvel[::6] = np.array([.31, 0, -.71], dtype=dtype) + env
    outputs = []
    references = []
    for step in range(4):
        for env, state in enumerate(states):
            if step != 1:
                state.qpos[2] = dtype(.6 if not env and step == 3 else .18)
                state.qpos[16] = dtype(.6 if not env and step >= 2 else .21)
                mujoco.mj_forwardSkip(mjm, state, mujoco.mjtStage.mjSTAGE_NONE, 1)
            elif not env:
                assert state.ncon == 2
                state.efc_force[state.contact.efc_address[1]] += 63.7
            state.efc_force[:] = state.efc_force.astype(dtype)
            for contact in state.contact:
                contact.friction[:] = contact.friction.astype(dtype)
            mujoco.mj_sensorAcc(mjm, state)
        previous.flags.writeable = False
        data = put_data(mjm, states, model, dtype).replace(sensordata=previous)
        previous = run(model, data).sensordata
        assert previous.dtype == dtype
        references.append(np.stack([state.sensordata for state in states]))
        outputs.append(previous)
    return mjm, np.stack(outputs), np.stack(references), seed


def _records(frames, name):
    mjm, outputs, _, _ = frames
    sensor = mjm.sensor(name).id
    start, width = mjm.sensor_adr[sensor], mjm.sensor_dim[sensor]
    return outputs[..., start:start + width].reshape(*outputs.shape[:2], -1, 3)


def test_complete_sensordata(frames, dtype):
    _, outputs, references, _ = frames
    assert_fields({'sensordata': outputs}, {'sensordata': references}, 'sensor_acc', dtype=dtype)


def test_capacity_and_independent_rows(frames):
    wide = _records(frames, 'wide')
    short = _records(frames, 'short')
    np.testing.assert_array_equal(short, wide[:, :, :1])
    assert not np.array_equal(wide[0, 0, 0], wide[0, 0, 1])
    changed = np.any(wide[0] != wide[1], axis=-1)
    np.testing.assert_array_equal(changed, [[False, True, False], [False, False, False]])


def test_endpoint_order(frames):
    second = _records(frames, 'wide')[0, :, 1]
    assert np.all(second[:, 2] != 0)
    np.testing.assert_array_equal(_records(frames, 'reverse')[0, :, 0], second * [1, 1, -1])


def test_next_frame_refresh(frames):
    wide = _records(frames, 'wide')
    assert np.all(wide[1, :, 1, 0] > 0)
    assert wide[2, 0, 0, 0] > 0
    np.testing.assert_array_equal(wide[2, 0, 1:], 0)
    np.testing.assert_array_equal(wide[3, 0], 0)
    assert np.all(wide[2:, 1, 1, 0] > 0)


def test_unchanged_neighbors(frames):
    mjm, outputs, _, seed = frames
    untouched = np.ones(mjm.nsensordata, dtype=bool)
    for name in ('wide', 'short', 'reverse'):
        sensor = mjm.sensor(name).id
        start = mjm.sensor_adr[sensor]
        untouched[start:start + mjm.sensor_dim[sensor]] = False
    for frame in outputs:
        np.testing.assert_array_equal(frame[:, untouched], seed[:, untouched])
