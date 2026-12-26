"""Render poses and shadows next to a centre-of-mass pass: cameras and lights that track a centre of mass
(TRACKCOM, TARGETBODYCOM) follow the drawn (randomize) or overridden (rigid body_override) body records at the
endpoint, as ``sim.forward`` does, on every device."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

import neuron_sim as ns
from neuron_sim import randomize, render
from neuron_sim.render.export import step_pose_export
from neuron_sim.render.lighting import step_shadow
from neuron_sim.render.lighting.render_shadow_step import reference as render_shadow_step
from neuron_sim.runtime import plan
from neuron_sim.sim import Sim

# A two-link arm over a floor. The camera follows the subtree centre of mass of the arm (trackcom) and looks
# down at the floor; the spot light aims at the same centre of mass (targetbodycom).
MODEL = """
<mujoco>
  <option timestep="0.01" integrator="Euler"><flag constraint="disable" contact="disable"/></option>
  <worldbody>
    <geom name="floor" type="box" size="2 2 0.05" pos="0 0 -0.05"/>
    <light name="spot" mode="targetbodycom" target="upper" pos="0 -1 3" castshadow="true"/>
    <body name="upper" pos="0 0 1">
      <joint name="shoulder" type="hinge" axis="0 1 0"/>
      <geom type="capsule" fromto="0 0 0 0.4 0 0" size="0.04" mass="1"/>
      <camera name="follow" mode="trackcom" pos="0.2 0 2" fovy="60" resolution="8 6"/>
      <body name="lower" pos="0.4 0 0">
        <joint name="elbow" type="hinge" axis="0 1 0"/>
        <geom type="capsule" fromto="0 0 0 0.4 0 0" size="0.04" mass="1"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""

NENV = 4
DEVICES = ("cpu", pytest.param("simulator", marks=pytest.mark.simulator),
           pytest.param("trainium", marks=pytest.mark.chip))
TOLERANCE = dict(rtol=1e-4, atol=1e-5)
RECORDS = ("randomize_body_mass", "randomize_body_ipos", "randomize_body_inertia")


def _draw():
    return randomize.Options(mass=(0.5, 2.0), com=(-0.05, 0.05), seed=7)


def _randomized(device, **fields):
    return Sim(MODEL, NENV, device, options=[_draw(), render.Options(**fields)])


def _published_camera(sim):
    """The published world position of the camera, the only object of ``poses=[("cam", 0)]``."""
    return np.asarray(sim.solver("render").read("pose_render_xpos")["pose_render_xpos"])[:, 0]


def _forward_camera(sim):
    sim.forward()
    return np.asarray(sim.read("cam_xpos")["cam_xpos"])[:, 0]


def _plain(sim):
    """A Sim of the model's own body records at the current state of ``sim``, after forward."""
    plain = Sim(MODEL, NENV, "cpu")
    plain.write(**{name: np.asarray(value, plain.dtype) for name, value in sim.read("qpos", "qvel").items()})
    plain.forward()
    return plain


@pytest.mark.parametrize("device", DEVICES)
def test_poses_track_the_drawn_centre_of_mass(device):
    sim = _randomized(device, poses=[("cam", 0)])
    sim.step(5)
    published = _published_camera(sim)
    assert_allclose(published, _forward_camera(sim), **TOLERANCE)
    # The drawn masses and centres of mass move the subtree centre of mass, so the model's own records place
    # the camera elsewhere: the comparison above tells the two apart.
    static = np.asarray(_plain(sim).read("cam_xpos")["cam_xpos"])[:, 0]
    assert not np.allclose(published, static, **TOLERANCE)


@pytest.mark.parametrize("device", ("cpu", pytest.param("simulator", marks=pytest.mark.simulator)))
def test_poses_track_the_overridden_centre_of_mass(device):
    sim = Sim(MODEL, NENV, device, options=[ns.rigid.Options(body_override=True),
                                            render.Options(poses=[("cam", 0)])])
    randomize.inertia(sim, mass=(0.5, 2.0), com=(-0.05, 0.05), seed=3)
    sim.step(5)
    published = _published_camera(sim)
    assert_allclose(published, _forward_camera(sim), **TOLERANCE)
    static = np.asarray(_plain(sim).read("cam_xpos")["cam_xpos"])[:, 0]
    assert not np.allclose(published, static, **TOLERANCE)


def test_a_render_reset_publishes_frame_zero_with_the_new_draw():
    sim = _randomized("cpu", poses=[("cam", 0)])
    sim.step(3)
    sim.solver("render").reset([1])
    published = _published_camera(sim)
    assert_allclose(published[1], _forward_camera(sim)[1], **TOLERANCE)


@pytest.mark.parametrize("device", ("cpu", pytest.param("simulator", marks=pytest.mark.simulator)))
def test_shadows_pose_camera_and_light_from_the_drawn_records(device):
    sim = _randomized(device, poses=[("cam", 0)], shadows=True)
    sim.step(3)
    state = sim.solver("render").read("shadow_position", "shadow_visibility", "shadow_geomid")
    sim.forward()
    expected = render_shadow_step.run(sim._model, sim._data)
    assert_allclose(state["shadow_position"], expected.position, **TOLERANCE)
    assert_array_equal(state["shadow_geomid"], expected.data.raster_geomid)
    assert_array_equal(state["shadow_visibility"], expected.visibility)
    plain = _plain(sim)
    static = render_shadow_step.run(plain._model, plain._data)
    assert not np.allclose(state["shadow_position"], static.position, **TOLERANCE)


def test_items_declare_their_own_segments_next_to_a_centre_of_mass_pass():
    sim = _randomized("cpu", poses=[("cam", 0)], shadows=True)
    binding = step_pose_export.declared(sim._model)
    assert binding.segment == "step_pose_export_randomize_com_entry"
    assert set(RECORDS) <= set(binding.reads)
    assert binding.writes == step_pose_export.BINDING.writes
    shadow = next(item for item in plan.declarations(sim._model)
                  if isinstance(item, plan.StepExtension) and item.binding.writes == step_shadow.BINDING.writes)
    assert shadow.binding.segment == "step_shadow_randomize_com_entry"
    assert set(RECORDS) <= set(shadow.binding.reads)
    assert "randomize_com_entry" in shadow.binding.calls and "com_pos" not in shadow.binding.calls
    sim.step()
    segments = [step["segment"] for step in sim.last_run()["steps"]]
    assert binding.segment in segments and shadow.binding.segment in segments

    plain = Sim(MODEL, NENV, "cpu", options=[render.Options(poses=[("cam", 0)], shadows=True)])
    assert step_pose_export.declared(plain._model) == step_pose_export.BINDING
    assert step_shadow.SHADOW in plan.declarations(plain._model)


@pytest.mark.simulator
def test_resident_pose_export_runs_the_drawn_centre_of_mass_pass():
    sim = Sim(MODEL, NENV, "simulator", options=[_draw()])
    com = plan.com_pass(plan.declarations(sim._model)).binding
    items, _, _ = step_pose_export._resident_items(sim._model, NENV, [("cam", 0)], com)
    segments = [item.binding.segment for item in items]
    assert "pose_refresh_randomize_com_entry" in segments and "pose_refresh_com_pos" not in segments
    leaf = items[segments.index("pose_refresh_randomize_com_entry")]
    assert set(RECORDS) <= set(leaf.binding.reads)
    camera = items[segments.index("pose_refresh_camlight")]
    assert "pose_refresh_subtree_com" in camera.binding.reads
    assert "pose_refresh_subtree_com" in leaf.binding.writes
    names = [spec.name for item in items for spec in item.state]
    assert len(names) == len(set(names))
    # kinematics and the centre-of-mass pass both write xipos; each keeps a field of its own
    assert {"pose_refresh_xipos", "pose_refresh_randomize_com_entry_xipos"} <= set(names)
    kernel = step_pose_export._com_leaf(leaf.binding, com, sim._model)
    assert (kernel.segment, kernel.reads, kernel.writes) == (leaf.binding.segment, leaf.binding.reads,
                                                             leaf.binding.writes)
    assert set(kernel.input_names) <= set(leaf.binding.reads)


@pytest.mark.simulator
def test_resident_shadows_run_the_drawn_centre_of_mass_pass():
    from neuron_sim.render.lighting import shadow_resident

    sim = Sim(MODEL, NENV, "simulator", options=[_draw()])
    com = plan.com_pass(plan.declarations(sim._model)).binding
    frame = shadow_resident.build(sim._model, rows=NENV, com=com)
    segments = [leaf.kernel.segment for leaf in frame.steps]
    assert "randomize_com_entry" in segments and "com_pos" not in segments
    assert set(RECORDS) <= set(frame.inputs)
    default = shadow_resident.build(sim._model, rows=NENV)
    assert "com_pos" in [leaf.kernel.segment for leaf in default.steps]
    assert not set(RECORDS) & set(default.inputs)


def test_the_host_shadow_form_runs_the_centre_of_mass_pass():
    items = plan.declarations(Sim(MODEL, NENV, "cpu", options=[_draw()])._model)
    item = step_shadow.declare(items, host=True)
    assert item.binding.segment == "step_shadow_randomize_com_entry"
    assert item.implementation.host and item.implementation.binding == item.binding
    assert item.implementation.run.__self__.com == plan.com_pass(items).binding
    assert step_shadow.declare(()) is step_shadow.SHADOW
    assert step_shadow.declare((), host=True).implementation.run is step_shadow.run
