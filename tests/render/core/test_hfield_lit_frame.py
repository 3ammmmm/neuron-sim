"""Height-field scenes with cameras: the lit frame and the shadow step draw the terrain after attaching.

Attaching step items replaces the Sim's Model, so the terrain render table is built on whatever Model
instance the frame is rendered from, not only on the one the loader returned.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.render.solver import Options
from neuron_sim.sim import Sim

SCENE = """<mujoco>
  <option gravity="0 0 0" timestep="0.01"><flag contact="disable"/></option>
  <asset><hfield name="hill" nrow="3" ncol="3" size="2 2 .2 .1"/></asset>
  <worldbody>
    <light name="sun" type="directional" dir=".1 .05 -1" diffuse=".6 .6 .6" specular="0 0 0"/>
    <camera name="top" pos="0 0 3" resolution="16 12" fovy="60"/>
    <geom name="ground" type="hfield" hfield="hill" rgba=".3 .6 .3 1"/>
    <body pos="0 0 1">
      <joint type="slide" axis="1 0 0"/>
      <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
      <geom name="blocker" type="box" size=".2 .2 .05" rgba=".8 .3 .2 1"/>
    </body>
  </worldbody>
</mujoco>"""
GROUND, BLOCKER = 0, 1


def attached(**options):
    sim = Sim(SCENE, nenv=2)
    sim.write(qvel=np.array([[.2], [.5]], dtype=np.float32))
    sim.attach(Options(**options))
    return sim


def test_lit_frame_draws_terrain():
    sim = attached(lighting=True)
    sim.step()
    geomid = sim.read('raster_geomid')['raster_geomid']
    assert np.any(geomid == GROUND)
    assert np.any(geomid == BLOCKER)


def test_shadow_step_draws_terrain():
    sim = attached(shadows=True)
    sim.step()
    frame = ops.reference('raster')(sim._model, sim._data)
    assert np.any(frame.raster_geomid == GROUND)
