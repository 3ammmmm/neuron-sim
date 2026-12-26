"""Scene cameras and lights: handles, one resolution per scene, rendering, moving a camera, light types."""

# Written against the code as it is: neuron_sim/scene.py and neuron_sim/camera.py. Where the code differs
# from the design: Scene.add_camera takes resolution=None, which means the resolution of the scene's earlier
# cameras (320x240 for the first one); after build, Scene.camera and Scene.cameras also cover the cameras
# that came with robot files.

import mujoco
import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim.camera import look_at
from neuron_sim.errors import NotBuiltError, SceneError

DEVICES = ["cpu", pytest.param("simulator", marks=pytest.mark.simulator)]

# A robot file with one camera that has a resolution and one that has none.
TWO_CAMERAS = """<mujoco model="rig">
  <worldbody>
    <body name="frame" pos="0 0 1">
      <geom type="box" size="0.05 0.05 0.05"/>
      <camera name="sized" pos="0 -1 0" xyaxes="1 0 0 0 0 1" resolution="32 24"/>
      <camera name="plain" pos="0 1 0" xyaxes="-1 0 0 0 0 1"/>
    </body>
  </worldbody>
</mujoco>"""


def scene_with_camera(resolution=(32, 24)):
    """A plane, a box at the origin and a camera looking at the box from -Y."""
    scene = ns.Scene(gravity=(0, 0, 0))
    scene.add_plane(rgba=(0.3, 0.6, 0.3, 1))
    scene.add_box((0.4, 0.4, 0.4), pos=(0, 0, 0.2), rgba=(0.9, 0.2, 0.1, 1))
    scene.add_light()
    eye = scene.add_camera("eye", pos=(0, -2, 1.5), lookat=(0, 0, 0.2), fov=60.0, resolution=resolution)
    return scene, eye


# ------------------------------------------------------------------------------------------------ handles

def test_add_camera_returns_the_sim_handle():
    scene, eye = scene_with_camera()
    assert not eye.bound
    assert eye.name == "eye"
    assert eye.resolution == (32, 24)
    assert eye.fov == 60.0
    assert scene.camera("eye") is eye
    with pytest.raises(NotBuiltError):
        eye.render()
    sim = scene.build()
    assert sim.camera("eye") is eye
    assert scene.camera("eye") is eye
    assert eye.bound and eye.sim is sim
    assert eye.movable
    assert eye.resolution == (32, 24)
    assert eye.fov == pytest.approx(60.0)
    assert "eye/mount" in sim.names("body")
    assert sim.mjmodel.nmocap == 1


def test_the_camera_starts_where_it_was_added():
    scene, eye = scene_with_camera()
    scene.build(nenv=2)
    pos, quat = eye.get_pose()
    np.testing.assert_allclose(pos, np.tile((0, -2, 1.5), (2, 1)), atol=1e-5)
    np.testing.assert_allclose(quat, np.tile(look_at((0, -2, 1.5), (0, 0, 0.2)), (2, 1)), atol=1e-5)


def test_a_second_camera_with_another_resolution_raises():
    scene, _ = scene_with_camera()
    with pytest.raises(SceneError, match="32x24"):
        scene.add_camera("top", pos=(0, 0, 3), resolution=(64, 48))
    top = scene.add_camera("top", pos=(0, 0, 3), lookat=(0, 0, 0))
    assert top.resolution == (32, 24)
    assert scene.cameras() == ("eye", "top")
    model = scene.build().mjmodel
    np.testing.assert_array_equal(model.cam_resolution, [[32, 24], [32, 24]])


def test_the_first_camera_defaults_to_320_by_240():
    scene = ns.Scene()
    camera = scene.add_camera()
    assert camera.name == "camera"
    assert camera.resolution == (320, 240)
    np.testing.assert_array_equal(scene.build().mjmodel.cam_resolution, [[320, 240]])


@pytest.mark.parametrize("kwargs, match", [
    ({"pos": (1, 1, 1), "lookat": (1, 1, 1)}, "camera pose"),
    ({"fov": 0}, "fov"),
    ({"fov": 200}, "fov"),
    ({"resolution": (0, 10)}, "resolution"),
    ({"resolution": (32.5, 24)}, "resolution"),
    ({"resolution": (32,)}, "resolution"),
    ({"pos": (1, 2)}, "pos"),
])
def test_bad_camera_arguments_raise_scene_error(kwargs, match):
    with pytest.raises(SceneError, match=match):
        ns.Scene().add_camera(**kwargs)


def test_the_humanoids_cameras_take_the_scene_resolution():
    scene = ns.Scene()
    scene.add_robot("humanoid")
    scene.add_camera(pos=(3, 0, 1.5), lookat=(0, 0, 1), resolution=(48, 32))
    assert scene.cameras() == ("camera",)
    sim = scene.build()
    model = sim.mjmodel
    assert model.ncam == 4
    np.testing.assert_array_equal(model.cam_resolution, np.tile((48, 32), (4, 1)))
    assert set(scene.cameras()) == {"camera", "humanoid/back", "humanoid/side", "humanoid/egocentric"}
    assert scene.camera("humanoid/side") is sim.camera("humanoid/side")
    assert scene.camera("humanoid/side").resolution == (48, 32)


def test_file_cameras_with_two_resolutions_raise_at_build():
    scene = ns.Scene()
    scene.add_robot(TWO_CAMERAS)
    with pytest.raises(SceneError, match="one resolution"):
        scene.build()


def test_a_scene_camera_gives_file_cameras_without_a_resolution_its_own():
    scene = ns.Scene()
    scene.add_robot(TWO_CAMERAS)
    scene.add_camera(pos=(2, 0, 1), lookat=(0, 0, 1), resolution=(32, 24))
    model = scene.build().mjmodel
    np.testing.assert_array_equal(model.cam_resolution, np.tile((32, 24), (3, 1)))


# ------------------------------------------------------------------------------------------------ images

@pytest.mark.parametrize("device", DEVICES)
def test_render_gives_uint8_images_per_environment(device):
    scene, eye = scene_with_camera()
    sim = scene.build(nenv=2, device=device)
    images = eye.render(rgb=True, depth=True, segmentation=True)
    assert set(images) == {"rgb", "depth", "segmentation"}
    assert images["rgb"].dtype == np.uint8
    assert images["rgb"].shape == (2, 24, 32, 3)
    assert images["depth"].shape == (2, 24, 32)
    assert images["segmentation"].shape == (2, 24, 32)
    box = sim.names("geom").index("box")
    assert images["segmentation"][0, 12, 16] == box
    assert images["depth"][0, 12, 16] > 0
    np.testing.assert_array_equal(images["rgb"][0], images["rgb"][1])
    assert images["rgb"].max() > 0


def test_render_selects_environments():
    scene, eye = scene_with_camera()
    scene.build(nenv=3)
    assert eye.render(env_ids=[2])["rgb"].shape == (1, 24, 32, 3)


def test_published_reads_the_lit_frame_of_a_scene_camera():
    scene, eye = scene_with_camera()
    scene.add_options(ns.render.Options(lighting=True))
    with pytest.raises(NotBuiltError):
        eye.published()
    sim = scene.build(nenv=2)
    sim.step()
    images = eye.published(segmentation=True, env_ids=[1])
    assert images["rgb"].shape == (1, 24, 32, 3) and images["rgb"].dtype == np.uint8
    published = sim.read("raster_rgb", "raster_geomid", env_ids=[1])
    np.testing.assert_array_equal(images["rgb"], ns.to_rgb8(published["raster_rgb"][:, eye.index]))
    np.testing.assert_array_equal(images["segmentation"], published["raster_geomid"][:, eye.index])
    assert images["segmentation"][0, 12, 16] == sim.names("geom").index("box")


# ------------------------------------------------------------------------------------------------ poses

def test_set_pose_then_forward_moves_the_camera():
    scene, eye = scene_with_camera()
    sim = scene.build(nenv=2)
    before = sim.read("cam_xpos")["cam_xpos"][:, eye.index].copy()
    eye.set_pose(pos=(1.0, -1.0, 2.0), lookat=(0, 0, 0))
    sim.forward()
    after = sim.read("cam_xpos")["cam_xpos"][:, eye.index]
    np.testing.assert_allclose(after, np.tile((1.0, -1.0, 2.0), (2, 1)), atol=1e-5)
    assert not np.allclose(before, after)
    _, quat = eye.get_pose()
    np.testing.assert_allclose(quat[0], look_at((1.0, -1.0, 2.0), (0, 0, 0)), atol=1e-5)


def test_set_pose_moves_only_the_selected_environments():
    scene, eye = scene_with_camera()
    sim = scene.build(nenv=2)
    eye.set_pose(pos=(0.5, -1.5, 1.0), env_ids=[1])
    sim.forward()
    pos, _ = eye.get_pose()
    np.testing.assert_allclose(pos[0], (0, -2, 1.5), atol=1e-5)
    np.testing.assert_allclose(pos[1], (0.5, -1.5, 1.0), atol=1e-5)


# ------------------------------------------------------------------------------------------------ lights

@pytest.mark.parametrize("kind, value", [
    ("directional", mujoco.mjtLightType.mjLIGHT_DIRECTIONAL),
    ("point", mujoco.mjtLightType.mjLIGHT_POINT),
    ("spot", mujoco.mjtLightType.mjLIGHT_SPOT),
    ("Spot", mujoco.mjtLightType.mjLIGHT_SPOT),
])
def test_each_light_type_compiles(kind, value):
    scene = ns.Scene()
    scene.add_plane()
    assert scene.add_light(type=kind, pos=(0, 0, 2), direction=(0, 0, -2), castshadow=False) == "light"
    model = scene.build().mjmodel
    assert model.nlight == 1
    assert int(model.light_type[0]) == int(value)
    np.testing.assert_allclose(model.light_dir[0], (0, 0, -1))
    assert model.light_castshadow[0] == 0


@pytest.mark.parametrize("kwargs, match", [
    ({"type": "area"}, "light type"),
    ({"type": None}, "light type"),
    ({"direction": (0, 0, 0)}, "direction"),
    ({"diffuse": (1, 1)}, "diffuse"),
])
def test_bad_light_arguments_raise_scene_error(kwargs, match):
    with pytest.raises(SceneError, match=match):
        ns.Scene().add_light(**kwargs)
