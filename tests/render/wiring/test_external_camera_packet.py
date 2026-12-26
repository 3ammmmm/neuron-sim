"""external_camera_packet as a tool: view and projection matrices of the model's cameras at the current poses."""

import dataclasses

import numpy as np

from neuron_sim import ops
from neuron_sim.sim import Sim

XML = """<mujoco><option timestep="0.01" gravity="0 0 0"/><worldbody>
  <light name="spot" type="spot" pos="0 0 3" dir="0 0 -1" cutoff="40" intensity="5" range="10"/>
  <light name="sun" type="directional" dir="0 0 -1" intensity="1"/>
  <light name="bulb" type="point" pos="1 1 2" intensity="3" range="4"/>
  <camera name="front" pos="0 -3 1" xyaxes="1 0 0 0 .316 .949" resolution="16 12" fovy="60"/>
  <camera name="top" pos="0 0 4" resolution="16 12" fovy="45"/>
  <geom name="floor" type="plane" size="4 4 .1"/>
  <body name="box" pos="0 0 .5"><freejoint/><geom name="crate" type="box" size=".2 .2 .2"/></body>
  <body name="ball" pos=".6 .3 .8"><freejoint/><geom name="sphere" size=".15"/></body>
</worldbody></mujoco>"""
NEAR, FAR = .05, 20.


def stepped(nenv=3, *options):
    sim = Sim(XML, nenv, 'reference', np.float32)
    if options:
        sim.attach(*options)
    qvel = sim.read('qvel')['qvel']
    sim.write(qvel=np.random.default_rng(3).uniform(-.5, .5, qvel.shape).astype(np.float32))
    sim.step()
    return sim


def same(actual, expected):
    if expected is None:
        assert actual is None
    elif dataclasses.is_dataclass(expected):
        assert type(actual) is type(expected)
        for field in dataclasses.fields(expected):
            same(getattr(actual, field.name), getattr(expected, field.name))
    elif isinstance(expected, tuple):
        assert type(actual) is type(expected)
        for value, target in zip(actual, expected, strict=True):
            same(value, target)
    else:
        np.testing.assert_array_equal(actual, expected, strict=True)


def test_external_camera_packet_tool():
    sim = stepped()
    packet = sim.tool('external_camera_packet', near=NEAR, far=FAR)
    poses = sim.read('cam_xpos', 'cam_xmat')
    focal = 12 / (2 * np.tan(np.deg2rad(sim._model.cam_fovy) / 2))
    lens = np.stack((focal, focal, np.full(2, 8.), np.full(2, 6.)), axis=-1).astype(np.float32)
    np.testing.assert_allclose(lens[:, 0], [6 / np.tan(np.pi / 6), 6 / np.tan(np.pi / 8)], rtol=1e-6)
    expected = ops.reference('external_camera_packet')(
        poses['cam_xpos'], poses['cam_xmat'], np.broadcast_to(lens, (3, 2, 4)),
        np.broadcast_to(np.array([0, 0, 16, 12], np.float32), (3, 2, 4)), NEAR, FAR,
        orthographic=np.zeros((3, 2), bool), reverse_z=np.asarray(False))
    same(packet, expected)
    assert packet.valid.all()
