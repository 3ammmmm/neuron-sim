"""Shadow maps switched on in the shadow step: the scene's light-space depth maps come from shadow_depth_pass."""

import numpy as np
from numpy.testing import assert_array_equal as equal

from neuron_sim import ops
from neuron_sim.render.solver import Options
from neuron_sim.render.wiring import shadow_maps
from neuron_sim.sim import Sim

SCENE = """<mujoco>
  <option gravity="0 0 0" timestep="0.01"><flag contact="disable"/></option>
  <worldbody>
    <light name="sun" type="directional" dir=".1 .05 -1" diffuse=".6 .6 .6" specular="0 0 0"/>
    <light name="spot" type="spot" pos=".3 -.2 3" dir="0 0 -1" cutoff="50" diffuse=".5 .4 .3" specular="0 0 0"/>
    <light name="lamp" type="point" pos="-.4 .3 2.5" diffuse=".3 .4 .5" specular="0 0 0"/>
    <camera name="high" pos="0 -2.5 2.5" xyaxes="1 0 0 0 .7 .7" resolution="16 12" fovy="60"/>
    <camera name="side" pos="2.5 0 1.5" xyaxes="0 1 0 -.5 0 .87" resolution="16 12" fovy="60"/>
    <geom name="ground" type="box" size="2 2 .05" pos="0 0 -.05" rgba=".7 .7 .7 1"/>
    <body pos="0 0 1">
      <joint type="slide" axis="1 0 0"/>
      <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
      <geom name="blocker" type="box" size=".3 .3 .05" rgba=".8 .3 .2 1"/>
    </body>
  </worldbody>
</mujoco>"""
SUN, SPOT, LAMP = 0, 1, 2
SIZE = 32


def attached(nenv=2, **options):
    """A two-camera Sim whose blocker slides, with hard shadows and ``options`` attached."""
    sim = Sim(SCENE, nenv=nenv)
    sim.write(qvel=np.linspace(.2, .6, nenv, dtype=np.float32)[:, None])
    sim.attach(Options(shadows=True, shadow_size=SIZE, **options))
    return sim


def frame(sim):
    """The ray-traced shadow frame of the current state, as the shadow step computes it."""
    from neuron_sim.rigid.core.com_pos import reference as com_pos
    from neuron_sim.rigid.core.kinematics import reference as kinematics
    from neuron_sim.render.lighting.render_shadow_step import reference as render_shadow_step

    data = sim._data
    model = sim._model.cast(data.dtype)  # the step runs each stage on the model in the data's precision
    return render_shadow_step.run(model, com_pos.run(model, kinematics.run(model, data)))


def scene(sim, ray):
    """The model in the frame's precision, the world triangles and the points the maps hold."""
    dtype = ray.position.dtype
    model = sim._model.cast(dtype)
    tri = shadow_maps.triangles(model, ray.data, dtype)
    return model, tri, shadow_maps.map_points(tri, ray)


def single_maps(sim, ray, lights):
    """Matrices and depth maps (E,L,...) of directional and spot lights, rendered by shadow_depth_pass."""
    model, tri, points = scene(sim, ray)
    view, projection, near, far = shadow_maps.light_views(model, ray.data, np.asarray(lights), points)
    dtype = tri.dtype
    maps = ops.reference('shadow_depth_pass')(
        tri, view.astype(dtype), projection.astype(dtype), near.astype(dtype), far.astype(dtype),
        np.ones(tri.shape[:2], bool), SIZE, SIZE)
    return (projection @ view).astype(dtype), maps


def published(sim):
    return sim.solver('render').read('shadow_visibility', 'shadow_ray_geomid')


def check(sim, ray, slots, fraction):
    """The map lights hold ``fraction > 0``; the other lights and every blocker id are the ray pass's."""
    state = published(sim)
    others = [slot for slot in range(ray.visibility.shape[-1]) if slot not in slots]
    equal(state['shadow_visibility'][..., slots], fraction > 0)
    equal(state['shadow_visibility'][..., others], ray.visibility[..., others])
    equal(state['shadow_ray_geomid'], ray.ray_geomid)


def test_shadow_depth_pass_maps():
    sim = attached(shadow_map='filter', shadow_bias=(.002, 0., 0.))
    for _ in range(2):
        sim.step()
        ray = frame(sim)
        matrix, maps = single_maps(sim, ray, (SUN, SPOT))
        assert maps.valid.any(axis=(-2, -1)).all()
        expected = ops.reference('shadow_filter')(ray.position, matrix, maps.depth, .002, ray.valid).visibility
        assert np.any(expected[..., 0] == 0) and np.any(expected[..., 0] == 1)
        check(sim, ray, [SUN, SPOT], expected)
