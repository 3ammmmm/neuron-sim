"""Cascaded shadow maps with one diverged environment: the others are still fitted and shaded.

The sun and one camera ride a hinged body, so a NaN qpos gives that environment a NaN light direction and a
NaN camera pose. The step must not raise; the finite environment matches a one-environment run and the
diverged one keeps the ray-traced visibility of the sun.
"""

import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from neuron_sim.render.solver import Options
from neuron_sim.sim import Sim
from tests.render.wiring.test_cascade_shadow import BIAS, SPLITS
from tests.render.wiring.test_shadow_depth_pass import SIZE, frame

SCENE = """<mujoco>
  <option gravity="0 0 0" timestep="0.01"><flag contact="disable"/></option>
  <worldbody>
    <camera name="high" pos="0 -2.5 2.5" xyaxes="1 0 0 0 .7 .7" resolution="16 12" fovy="60"/>
    <geom name="ground" type="box" size="2 2 .05" pos="0 0 -.05" rgba=".7 .7 .7 1"/>
    <body pos="0 0 1">
      <joint type="slide" axis="1 0 0"/>
      <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
      <geom name="blocker" type="box" size=".3 .3 .05" rgba=".8 .3 .2 1"/>
    </body>
    <body pos="0 0 3">
      <joint type="hinge" axis="0 0 1"/>
      <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
      <light name="sun" type="directional" dir=".1 .05 -1" diffuse=".6 .6 .6" specular="0 0 0"/>
      <camera name="side" pos="2.5 0 -1.5" xyaxes="0 1 0 -.5 0 .87" resolution="16 12" fovy="60"/>
    </body>
  </worldbody>
</mujoco>"""
SUN = 0
FITS = {'frustum': {'overlap': .2}, 'stable': {}, 'union': {}}


def _sim(nenv, fit):
    sim = Sim(SCENE, nenv=nenv)
    sim.write(qvel=np.tile(np.array([[.3, 0.]], np.float32), (nenv, 1)))
    sim.attach(Options(shadows=True, shadow_size=SIZE, shadow_map='cascade', shadow_bias=(BIAS, 0., 0.),
                       cascade={'splits': SPLITS, 'fit': fit, **FITS[fit]}))
    return sim


def _visibility(sim):
    return sim.solver('render').read('shadow_visibility')['shadow_visibility']


@pytest.mark.parametrize('fit', sorted(FITS))
def test_cascade_with_a_diverged_environment(fit):
    sim, single = _sim(2, fit), _sim(1, fit)
    sim.write(env_ids=[1], qpos=np.full((1, 2), np.nan, np.float32))
    for _ in range(2):
        sim.step()
        single.step()
        ray = frame(sim)
        assert not np.isfinite(ray.data.light_xdir[1, SUN]).all()
        assert np.isfinite(ray.data.light_xdir[0, SUN]).all()
        got = _visibility(sim)
        equal(got[:1], _visibility(single))
        equal(got[1, ..., SUN], ray.visibility[1, ..., SUN])
