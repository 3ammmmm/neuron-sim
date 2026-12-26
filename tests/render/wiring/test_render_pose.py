"""render_pose as a tool: the current world poses of a stepped simulation, with their names."""

from types import SimpleNamespace

import numpy as np

from neuron_sim import ops, render
from neuron_sim.sim import Sim

XML = """<mujoco><option timestep="0.01" gravity="0 0 0"/><worldbody>
  <camera name="overview" pos="0 -3 1.5" xyaxes="1 0 0 0 .45 .9" resolution="8 6"/>
  <body name="box" pos="0 0 .5"><freejoint/><geom name="crate" type="box" size=".1 .2 .1"/></body>
  <body name="ball" pos=".4 .1 .8" quat=".9 .1 .3 .2"><freejoint/><geom name="sphere" size=".1"/>
    <camera name="mounted" pos=".2 0 0" quat=".7 .1 -.7 .1" resolution="8 6"/></body>
</worldbody></mujoco>"""
FIELDS = ('xpos', 'xmat', 'geom_xpos', 'geom_xmat', 'cam_xpos', 'cam_xmat')


def moving(nenv=3, device='reference', dtype=np.float32):
    sim = Sim(XML, nenv, device, dtype)
    qvel = sim.read('qvel')['qvel']
    sim.write(qvel=np.random.default_rng(7).uniform(-1, 1, qvel.shape).astype(dtype))
    return sim


def test_render_pose_tool():
    sim = moving()
    sim.step()
    frame = sim.tool('render_pose')
    expected = ops.locate('render_pose', 'host').export_render_pose(
        sim._model, SimpleNamespace(**sim.read(*FIELDS)))
    assert frame.body_names == ('world', 'box', 'ball')
    assert frame.geom_names == ('crate', 'sphere')
    assert frame.cam_names == ('overview', 'mounted')
    for name in FIELDS:
        np.testing.assert_array_equal(getattr(frame, name), getattr(expected, name), strict=True)
        np.testing.assert_array_equal(getattr(frame, name), getattr(render.export_pose(sim), name), strict=True)
