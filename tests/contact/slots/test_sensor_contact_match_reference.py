import mujoco
import numpy as np
import pytest

from neuron_sim.contact.slots.sensor_contact_match.reference import match
from neuron_sim.runtime.loader import put_model
from neuron_sim.sensors.core.sensor.static import table
from neuron_sim.types import SensorType
from tests.support.fixtures import assert_fields, staged


@pytest.fixture
def scene():
    source = mujoco.MjModel.from_xml_string('''
    <mujoco><worldbody>
      <geom name="floor" type="plane" size="3 3 .1"/>
      <body pos="-1 0 .19"><joint type="slide" axis="0 0 1"/><geom name="box" type="box" size=".2 .2 .2"/></body>
      <body pos="1 0 .19"><joint type="slide" axis="0 0 1"/><geom name="ball" size=".2"/></body>
    </worldbody><sensor>
      <contact data="found" geom1="floor" geom2="box"/>
      <contact data="found" geom1="ball" geom2="floor"/>
      <contact data="found" geom1="box" geom2="ball"/>
      <contact data="found" geom1="floor" geom2="floor"/>
      <contact data="found" geom1="box"/>
      <contact data="found" geom2="ball"/>
      <contact data="found"/>
    </sensor></mujoco>''')
    return source, table(put_model(source), (SensorType.CONTACT,))


@pytest.mark.parametrize('heights', [((0, 0),), ((1, 1),), ((1, 0), (0, 1), (1, 1), (0, 0))])
def test_c_counts(scene, heights):
    source, sensors = scene
    inputs = [mujoco.MjData(source) for _ in heights]
    for state, offsets in zip(inputs, heights, strict=True):
        state.qpos[:] = offsets
    states = staged(source, inputs, 'mj_forward')
    geom = np.empty((len(states), 5, 2), dtype=np.int32)
    geom[:] = (source.geom('floor').id, source.geom('box').id)
    valid = np.zeros(geom.shape[:2], dtype=bool)
    for env, state in enumerate(states):
        slots = np.roll([2, 4, 0, 1, 3], env)[:state.ncon]
        geom[env, slots] = state.contact.geom
        valid[env, slots] = True

    mask = match(sensors, geom, valid)
    assert mask.dtype == np.bool_
    assert mask.shape == (len(states), source.nsensor, 5)
    found = np.stack([state.sensordata[sensors.sensor_adr] for state in states])
    np.testing.assert_array_equal(mask.sum(axis=-1), found)
    for env, offsets in enumerate(heights):
        np.testing.assert_array_equal(found[env, :3], [4 * (offsets[0] == 0), int(offsets[1] == 0), 0])
    box = valid & (geom == source.geom('box').id).any(axis=-1)
    ball = valid & (geom == source.geom('ball').id).any(axis=-1)
    neither = np.zeros_like(valid)
    want = np.stack((box, ball, neither, neither, box, ball, valid), axis=1)
    assert_fields({'mask': mask}, {'mask': want}, 'sensor_contact_match')


@pytest.mark.parametrize('shape', [(0, 5), (7, 0)])
def test_empty_axes(scene, shape):
    source, sensors = scene
    mask = match(sensors, np.empty((*shape, 2), dtype=np.int32), np.zeros(shape, dtype=bool))
    assert mask.shape == (shape[0], source.nsensor, shape[1])


def test_source_geoms(scene):
    """With a geom_source table the ids are compared by source geom: a sensor on the ball finds its other piece."""
    _, sensors = scene
    geom_source = np.array([0, 1, 2, 2], np.int32)  # model geom 3 is a second piece of the ball (2)
    pairs = np.array([[[3, 0], [0, 2], [1, 3], [0, 1], [3, 3]]], np.int32)
    valid = np.array([[True, True, True, True, False]])
    with_pieces = match(sensors, pairs, valid, geom_source)
    np.testing.assert_array_equal(with_pieces, match(sensors, geom_source[pairs], valid))
    plain = match(sensors, pairs, valid)
    # rows 1 and 2 are the ball-floor and box-ball sensors
    np.testing.assert_array_equal(with_pieces[0, 1:3], [[1, 1, 0, 0, 0], [0, 0, 1, 0, 0]])
    np.testing.assert_array_equal(plain[0, 1:3], [[0, 1, 0, 0, 0], [0, 0, 0, 0, 0]])
