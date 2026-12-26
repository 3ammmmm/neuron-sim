"""Scene builder: shapes, model options, names, build rules, Options, equivalence with MJCF text, warm-up."""

# Written against the code as it is: neuron_sim/scene.py, sim.py, entity.py and camera.py. Where the code
# differs from the design: Scene.add_camera takes resolution=None (the scene's resolution, else 320x240);
# the named top-level bodies of a Scene source are entities of the scene; a source's keyframes are dropped
# with a warning only when the added entities make MuJoCo refuse them.

import warnings

import mujoco
import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim.errors import DeviceError, InvalidTypeError, NotBuiltError, SceneError, UnknownNameError

DEVICES = ["cpu", pytest.param("simulator", marks=pytest.mark.simulator)]

# The scene plane_and_box() builds, written by hand.
PLANE_AND_BOX = """<mujoco>
  <worldbody>
    <geom name="ground" type="plane" size="0 0 0.05" rgba="0.8 0.8 0.8 1"/>
    <body name="box" pos="0 0 0.15">
      <freejoint name="box"/>
      <geom name="box" type="box" size="0.1 0.1 0.1"/>
    </body>
  </worldbody>
</mujoco>"""

WITH_KEYFRAME = """<mujoco model="stand">
  <worldbody>
    <geom name="floor" type="plane" size="0 0 0.05"/>
    <body name="crate" pos="0 0 0.5">
      <freejoint/>
      <geom type="box" size="0.1 0.1 0.1"/>
    </body>
  </worldbody>
  <keyframe><key name="high" qpos="0 0 2 1 0 0 0"/></keyframe>
</mujoco>"""


def plane_and_box(**kwargs):
    """A ground plane and a 0.2 m box released 0.05 m above it."""
    scene = ns.Scene(**kwargs)
    scene.add_plane()
    box = scene.add_box((0.2, 0.2, 0.2), pos=(0, 0, 0.15))
    return scene, box


def geom_id(model, name):
    return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)


# ------------------------------------------------------------------------------------------------ physics

@pytest.mark.parametrize("device", DEVICES)
def test_box_comes_to_rest_on_the_plane(device):
    scene, box = plane_and_box()
    sim = scene.build(nenv=2, device=device)
    sim.step(300)
    pos = box.get_pos()
    assert pos.shape == (2, 3)
    np.testing.assert_allclose(pos[:, 2], 0.1, atol=1e-2)
    np.testing.assert_allclose(pos[:, :2], 0.0, atol=1e-2)


def test_dt_gravity_and_integrator_reach_the_model():
    scene, _ = plane_and_box(dt=0.004, gravity=(0, 0, -5), integrator="RK4")
    sim = scene.build()
    assert sim.timestep == pytest.approx(0.004)
    assert sim.mjmodel.opt.timestep == pytest.approx(0.004)
    np.testing.assert_allclose(sim.mjmodel.opt.gravity, (0, 0, -5))
    assert sim.mjmodel.opt.integrator == mujoco.mjtIntegrator.mjINT_RK4


@pytest.mark.parametrize("integrator", ["euler", "Euler", "implicitfast"])
def test_known_integrators_are_accepted(integrator):
    scene, _ = plane_and_box(integrator=integrator)
    expected = {"euler": mujoco.mjtIntegrator.mjINT_EULER, "implicitfast": mujoco.mjtIntegrator.mjINT_IMPLICITFAST}
    assert scene.build().mjmodel.opt.integrator == expected[integrator.lower()]


@pytest.mark.parametrize("integrator", ["implicit", "verlet", 3])
def test_bad_integrator_raises_scene_error(integrator):
    with pytest.raises(SceneError, match="integrator"):
        ns.Scene(integrator=integrator)


@pytest.mark.parametrize("kwargs, match", [
    ({"dt": 0}, "dt"), ({"dt": -0.01}, "dt"), ({"dt": float("nan")}, "dt"),
    ({"gravity": (0, -9.81)}, "gravity"), ({"gravity": (0, 0, float("inf"))}, "gravity"),
])
def test_bad_model_options_raise_scene_error(kwargs, match):
    with pytest.raises(SceneError, match=match):
        ns.Scene(**kwargs)


def test_scene_errors_are_value_errors():
    with pytest.raises(ValueError):
        ns.Scene(dt=0)


def test_source_timestep_zero_is_refused_at_build():
    scene = ns.Scene(PLANE_AND_BOX.replace("<mujoco>", '<mujoco><option timestep="0"/>'))
    with pytest.raises(SceneError, match="time step") as caught:
        scene.build()
    assert isinstance(caught.value, ValueError)
    assert not scene.built


@pytest.mark.parametrize("timestep", [0.0, -0.01, float("inf"), float("nan")])
def test_spec_timestep_that_is_not_positive_and_finite_is_refused_at_build(timestep):
    scene, _ = plane_and_box()
    scene.spec.option.timestep = timestep
    with pytest.raises(SceneError, match="time step"):
        scene.build()


def test_build_dtype_none_is_the_float32_default():
    scene, _ = plane_and_box()
    assert scene.build(dtype=None).dtype == np.dtype(np.float32)


def test_build_dtype_numpy_does_not_understand_is_a_type_error():
    scene, _ = plane_and_box()
    with pytest.raises(InvalidTypeError, match="dtype must be float32 or float64"):
        scene.build(dtype="foo")


@pytest.mark.parametrize("built", [False, True])
def test_entity_name_that_is_not_a_string_is_a_type_error(built):
    scene, _ = plane_and_box()
    if built:
        scene.build()
    with pytest.raises(InvalidTypeError, match="entity name must be a string"):
        scene.entity(["box"])


@pytest.mark.parametrize("built", [False, True])
@pytest.mark.parametrize("name", [None, ["eye"], 3])
def test_camera_name_that_is_not_a_string_is_a_type_error(built, name):
    scene, _ = plane_and_box()
    if built:
        scene.build()
    with pytest.raises(InvalidTypeError, match="camera name must be a string") as caught:
        scene.camera(name)
    assert isinstance(caught.value, TypeError)


# ------------------------------------------------------------------------------------------------ names

def test_default_names_count_up():
    scene = ns.Scene()
    first = scene.add_box((0.1, 0.1, 0.1))
    second = scene.add_box((0.1, 0.1, 0.1), pos=(1, 0, 0))
    assert (first.name, second.name) == ("box", "box_1")
    assert scene.add_sphere(0.1, pos=(2, 0, 0)).name == "sphere"
    assert scene.add_capsule(0.05, 0.2, pos=(3, 0, 0)).name == "capsule"
    assert scene.add_cylinder(0.05, 0.2, pos=(4, 0, 0)).name == "cylinder"
    assert scene.add_plane() == "ground"
    assert scene.add_plane() == "ground_1"
    assert scene.add_light() == "light"
    assert scene.add_camera().name == "camera"
    assert scene.entities() == ("box", "box_1", "sphere", "capsule", "cylinder")
    assert scene.cameras() == ("camera",)


def test_names_share_one_namespace():
    scene = ns.Scene()
    scene.add_box((0.1, 0.1, 0.1), name="thing")
    for add in (lambda: scene.add_light(name="thing"), lambda: scene.add_plane(name="thing"),
                lambda: scene.add_camera("thing"), lambda: scene.add_sphere(0.1, name="thing")):
        with pytest.raises(SceneError, match="already used"):
            add()


@pytest.mark.parametrize("name", ["a/b", "/", "robot/"])
def test_a_name_with_a_slash_raises(name):
    with pytest.raises(SceneError, match="'/'"):
        ns.Scene().add_box((0.1, 0.1, 0.1), name=name)


@pytest.mark.parametrize("name", ["", 7])
def test_a_name_must_be_a_non_empty_string(name):
    with pytest.raises(SceneError, match="non-empty string"):
        ns.Scene().add_sphere(0.1, name=name)


def test_source_names_are_reserved_and_its_bodies_are_entities():
    scene = ns.Scene(PLANE_AND_BOX)
    assert scene.entities() == ("box",)
    extra = scene.add_box((0.1, 0.1, 0.1), pos=(1, 0, 1))
    assert extra.name == "box_1"
    assert scene.add_plane() == "ground_1"
    sim = scene.build()
    assert sim.entities() == ("box", "box_1")
    assert sim.entity("box") is scene.entity("box")
    assert sim.entity("box").is_free


# ------------------------------------------------------------------------------------------------ build rules

def test_add_after_build_raises():
    scene, _ = plane_and_box()
    scene.build()
    for add in (lambda: scene.add_box((0.1, 0.1, 0.1)), lambda: scene.add_sphere(0.1),
                lambda: scene.add_capsule(0.1, 0.1), lambda: scene.add_cylinder(0.1, 0.1),
                lambda: scene.add_plane(), lambda: scene.add_light(), lambda: scene.add_camera(),
                lambda: scene.add_robot(PLANE_AND_BOX, name="again"),
                lambda: scene.add_mesh(ns.assets.model_path("convex/meshes/tetrahedron.stl")),
                lambda: scene.add_options(ns.render.Options(lighting=True))):
        with pytest.raises(SceneError, match="already built"):
            add()
    with pytest.raises(SceneError, match="already built"):
        _ = scene.spec


def test_build_twice_raises():
    scene, _ = plane_and_box()
    sim = scene.build()
    with pytest.raises(SceneError, match="already built"):
        scene.build()
    assert scene.sim is sim
    assert scene.built


def test_handles_need_a_build():
    scene, box = plane_and_box()
    assert not scene.built
    assert not box.bound
    with pytest.raises(NotBuiltError):
        _ = scene.sim
    with pytest.raises(NotBuiltError):
        scene.step()
    with pytest.raises(NotBuiltError):
        box.get_pos()
    assert "not built" in repr(scene)


def test_a_failed_build_can_be_retried():
    scene, box = plane_and_box()
    with pytest.raises(DeviceError):
        scene.build(device="gpu")
    assert not scene.built
    sim = scene.build(device="cpu")
    assert sim.device == "cpu"
    assert box.bound


def test_warmup_must_be_a_bool():
    scene, _ = plane_and_box()
    with pytest.raises(InvalidTypeError):
        scene.build(warmup="yes")


def test_to_xml_contains_the_names():
    scene, _ = plane_and_box()
    scene.add_light(name="sun")
    scene.add_camera("eye", pos=(1, 1, 1))
    xml = scene.to_xml()
    for name in ("ground", "box", "sun", "eye", "eye/mount"):
        assert f'name="{name}"' in xml


def test_repr_names_entities_and_state():
    scene, _ = plane_and_box()
    text = repr(scene)
    assert text.startswith("Scene(") and "'box'" in text and "not built" in text
    scene.build(nenv=2)
    assert "built: Sim(nenv=2" in repr(scene)


# ------------------------------------------------------------------------------------------------ Options

def _lit_scene():
    scene, _ = plane_and_box()
    scene.add_light()
    scene.add_camera(pos=(1.5, -1.5, 1.0), lookat=(0, 0, 0.1), resolution=(16, 12))
    return scene


def test_options_given_to_the_scene_reach_the_sim():
    scene = ns.Scene(options=[ns.render.Options(lighting=True)])
    scene.add_plane()
    scene.add_box((0.2, 0.2, 0.2), pos=(0, 0, 0.15))
    scene.add_light()
    scene.add_camera(pos=(1.5, -1.5, 1.0), lookat=(0, 0, 0.1), resolution=(16, 12))
    sim = scene.build()
    assert sim.solver("render") is not None


def test_add_options_reaches_the_sim():
    scene = _lit_scene()
    scene.add_options(ns.render.Options(lighting=True))
    sim = scene.build()
    assert sim.solver("render") is not None
    assert "options=1" in repr(scene)


# ------------------------------------------------------------------------------------------------ handles

def test_sim_entity_is_the_returned_handle():
    scene, box = plane_and_box()
    sim = scene.build()
    assert sim.entity("box") is box
    assert scene.entity("box") is box
    assert sim.entities() == ("box",)
    assert box.bound and box.sim is sim
    assert box.is_free and box.n_dofs == 6


def test_unknown_entity_lists_the_names():
    scene, _ = plane_and_box()
    with pytest.raises(UnknownNameError, match="box"):
        scene.entity("boxx")
    scene.build()
    with pytest.raises(KeyError):
        scene.entity("nothing")


# ------------------------------------------------------------------------------------------------ equivalence

def test_scene_matches_the_same_model_written_as_mjcf():
    scene, _ = plane_and_box()
    built = scene.build(nenv=3)
    plain = ns.Sim(PLANE_AND_BOX, nenv=3, device="cpu")
    plain.forward()
    for name in ("body_pos", "body_quat", "body_mass", "geom_size", "geom_type", "jnt_type", "qpos0"):
        np.testing.assert_array_equal(getattr(built.mjmodel, name), getattr(plain.mjmodel, name), err_msg=name)
    built.step(50)
    plain.step(50)
    np.testing.assert_array_equal(built.read("qpos")["qpos"], plain.read("qpos")["qpos"])
    np.testing.assert_array_equal(built.read("qvel")["qvel"], plain.read("qvel")["qvel"])


# ------------------------------------------------------------------------------------------------ shapes

def test_add_mesh_builds_a_mesh_geom():
    scene = ns.Scene()
    scene.add_plane()
    tet = scene.add_mesh(ns.assets.model_path("convex/meshes/tetrahedron.stl"), scale=0.4, pos=(0, 0, 0.5))
    assert tet.name == "tetrahedron"
    sim = scene.build()
    model = sim.mjmodel
    assert model.ngeom == 2
    assert model.nmesh == 1
    assert model.geom_type[geom_id(model, "tetrahedron")] == mujoco.mjtGeom.mjGEOM_MESH
    np.testing.assert_allclose(model.mesh_scale[0], (0.4, 0.4, 0.4))
    sim.step(20)
    assert np.all(np.isfinite(sim.read("qpos")["qpos"]))


def test_add_mesh_takes_a_scale_per_axis_and_a_name():
    scene = ns.Scene()
    scene.add_mesh(ns.assets.model_path("convex/meshes/pyramid.stl"), scale=(0.2, 0.3, 0.4), name="roof",
                   fixed=True)
    model = scene.build().mjmodel
    np.testing.assert_allclose(model.mesh_scale[0], (0.2, 0.3, 0.4))
    assert model.njnt == 0
    assert geom_id(model, "roof") >= 0


def test_add_mesh_refuses_other_formats(tmp_path):
    path = tmp_path / "shape.ply"
    path.write_text("ply\nformat ascii 1.0\nend_header\n")
    with pytest.raises(SceneError, match=r"\.obj"):
        ns.Scene().add_mesh(path)


def test_add_mesh_needs_an_existing_file(tmp_path):
    with pytest.raises(SceneError, match="no mesh file"):
        ns.Scene().add_mesh(tmp_path / "missing.stl")


def test_capsule_and_cylinder_sizes_reach_the_model():
    scene = ns.Scene()
    scene.add_capsule(0.05, 0.3, pos=(0, 0, 1))
    scene.add_cylinder(0.04, 0.2, pos=(1, 0, 1))
    scene.add_sphere(0.07, pos=(2, 0, 1))
    model = scene.build().mjmodel
    np.testing.assert_allclose(model.geom_size[geom_id(model, "capsule")], (0.05, 0.15, 0.0))
    np.testing.assert_allclose(model.geom_size[geom_id(model, "cylinder")], (0.04, 0.1, 0.0))
    np.testing.assert_allclose(model.geom_size[geom_id(model, "sphere")][0], 0.07)
    assert model.geom_type[geom_id(model, "capsule")] == mujoco.mjtGeom.mjGEOM_CAPSULE
    assert model.geom_type[geom_id(model, "cylinder")] == mujoco.mjtGeom.mjGEOM_CYLINDER


def test_box_size_is_full_edge_length_and_mass_is_kept():
    scene = ns.Scene()
    scene.add_box((0.2, 0.4, 0.6), mass=2.5, rgba=(1, 0, 0, 1), friction=0.5)
    model = scene.build().mjmodel
    box = geom_id(model, "box")
    np.testing.assert_allclose(model.geom_size[box], (0.1, 0.2, 0.3))
    np.testing.assert_allclose(model.body_mass[model.geom_bodyid[box]], 2.5)
    np.testing.assert_allclose(model.geom_rgba[box], (1, 0, 0, 1))
    assert model.geom_friction[box][0] == pytest.approx(0.5)


def test_a_fixed_box_has_no_joint():
    scene = ns.Scene()
    scene.add_plane()
    post = scene.add_box((0.2, 0.2, 1.0), pos=(0, 0, 0.5), fixed=True)
    sim = scene.build()
    assert sim.mjmodel.njnt == 0
    assert sim.mjmodel.nq == 0
    assert not post.is_free and post.n_dofs == 0
    np.testing.assert_allclose(post.get_pos(), [[0, 0, 0.5]], atol=1e-6)


@pytest.mark.parametrize("call, match", [
    (lambda scene: scene.add_box((0.1, 0.1)), "size"),
    (lambda scene: scene.add_box((0.1, -0.1, 0.1)), "size"),
    (lambda scene: scene.add_sphere(0), "radius"),
    (lambda scene: scene.add_capsule(0.1, -1), "length"),
    (lambda scene: scene.add_box((0.1, 0.1, 0.1), quat=(0, 0, 0, 0)), "quat"),
    (lambda scene: scene.add_box((0.1, 0.1, 0.1), mass=1, density=1000), "mass or density"),
    (lambda scene: scene.add_box((0.1, 0.1, 0.1), rgba=(2, 0, 0, 1)), "rgba"),
    (lambda scene: scene.add_plane(size=(1, 1, 0)), "spacing"),
])
def test_bad_shape_arguments_raise_scene_error(call, match):
    with pytest.raises(SceneError, match=match):
        call(ns.Scene())


# ------------------------------------------------------------------------------------------------ sources

def test_source_keyframes_are_kept_without_additions():
    sim = ns.Scene(WITH_KEYFRAME).build()
    assert sim.mjmodel.nkey == 1
    sim.reset(keyframe=0)
    np.testing.assert_allclose(sim.read("qpos")["qpos"][0, :3], (0, 0, 2))


def test_source_with_keyframes_builds_after_additions():
    scene = ns.Scene(WITH_KEYFRAME)
    scene.add_sphere(0.1, pos=(1, 0, 1))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sim = scene.build()
    assert sim.mjmodel.nq == 14
    assert scene.entities() == ("crate", "sphere")


def test_unknown_source_lists_the_shipped_models():
    with pytest.raises(SceneError, match="humanoid"):
        ns.Scene("no_such_model")


def test_a_bad_source_type_is_a_type_error():
    with pytest.raises(TypeError):
        ns.Scene(42)


def test_a_spec_source_is_copied():
    spec = mujoco.MjSpec.from_string(PLANE_AND_BOX)
    scene = ns.Scene(spec)
    scene.add_sphere(0.1, pos=(1, 0, 1))
    assert len(spec.bodies) == 2                  # the world body and the box: the sphere went to the copy
    assert scene.build().mjmodel.nbody == 3


# ------------------------------------------------------------------------------------------------ warm-up

def test_build_leaves_time_at_zero_without_warmup():
    scene, _ = plane_and_box()
    sim = scene.build(nenv=2)
    np.testing.assert_array_equal(sim.read("time")["time"], 0)
    np.testing.assert_array_equal(sim.read("qpos")["qpos"], np.tile(sim.mjmodel.qpos0, (2, 1)).astype(np.float32))


def test_warmup_on_cpu_leaves_the_state_as_it_was():
    plain = plane_and_box()[0].build(nenv=2)
    warmed = plane_and_box()[0].build(nenv=2, warmup=True)
    for name in ("qpos", "qvel", "time"):
        np.testing.assert_array_equal(warmed.read(name)[name], plain.read(name)[name], err_msg=name)
    plain.step(20)
    warmed.step(20)
    np.testing.assert_array_equal(warmed.read("qpos")["qpos"], plain.read("qpos")["qpos"])


@pytest.mark.chip
def test_build_on_trainium():
    scene, box = plane_and_box()
    sim = scene.build(nenv=2, device="trainium")
    assert sim.device == "trainium"
    np.testing.assert_array_equal(sim.read("time")["time"], 0)
    sim.step(300)
    np.testing.assert_allclose(box.get_pos()[:, 2], 0.1, atol=2e-2)


# ------------------------------------------------------------------------------------------------ model options

def _mesh_scene(**kwargs):
    scene = ns.Scene(**kwargs)
    scene.add_plane()
    scene.add_mesh(ns.assets.model_path("convex/meshes/tetrahedron.stl"), scale=0.4, pos=(0, 0, 0.5))
    return scene


@pytest.mark.parametrize("through", ["constructor", "add_options"])
def test_nonconvex_option_builds_the_model_from_the_scene(through):
    pytest.importorskip("scipy")
    option = ns.contact.Options(nonconvex=True)
    if through == "constructor":
        scene = _mesh_scene(options=[option])
    else:
        scene = _mesh_scene()
        scene.add_options(option)
    sim = scene.build(nenv=2)
    assert "geom_source" in sim._model.arrays          # the option built the engine model
    assert sim.mjmodel is not None and sim.mjmodel.ngeom == 2  # the model the scene compiled
    tet = sim.entity("tetrahedron")
    assert tet.is_free
    sim.step(20)
    assert np.all(np.isfinite(sim.read("qpos")["qpos"]))


PGS_SOURCE = """<mujoco><option solver="PGS"/><worldbody/></mujoco>"""


@pytest.mark.parametrize("nonconvex", [False, True])
def test_an_unsupported_model_raises_the_same_error_with_or_without_nonconvex(nonconvex):
    from neuron_sim.errors import UnsupportedModelError

    if nonconvex:
        pytest.importorskip("scipy")
    scene = ns.Scene(PGS_SOURCE, options=[ns.contact.Options(nonconvex=nonconvex)])
    scene.add_plane()
    scene.add_mesh(ns.assets.model_path("convex/meshes/tetrahedron.stl"), scale=0.4, pos=(0, 0, 0.5))
    with pytest.raises(UnsupportedModelError, match="Newton") as caught:
        scene.build(warmup=False)
    assert isinstance(caught.value, NotImplementedError)


def test_integrator_override_applies_when_nonconvex_builds_the_scene():
    """A rigid integrator override loads an implicit scene with contact nonconvex, as it does without it."""
    pytest.importorskip("scipy")
    from neuron_sim.types import IntegratorType

    source = """<mujoco><option integrator="implicit"/><worldbody/></mujoco>"""
    options = [ns.rigid.Options(integrator="implicitfast"), ns.contact.Options(nonconvex=True)]
    scene = ns.Scene(source, options=options)
    scene.add_plane()
    scene.add_mesh(ns.assets.model_path("convex/meshes/tetrahedron.stl"), scale=0.4, pos=(0, 0, 0.5))
    sim = scene.build(nenv=2, warmup=False)
    assert "geom_source" in sim._model.arrays
    assert sim._model.opt.integrator == IntegratorType.IMPLICITFAST
    assert sim.mjmodel.opt.integrator == IntegratorType.IMPLICIT  # the scene's model keeps its own


def test_contact_options_without_nonconvex_keep_the_compiled_model():
    scene = _mesh_scene(options=[ns.contact.Options()])
    sim = scene.build()
    assert "geom_source" not in sim._model.arrays
    assert sim.mjmodel.ngeom == 2


# ------------------------------------------------------------------------------------------------ static bodies

FUSED_SOURCE = """<mujoco model="fused">
  <compiler fusestatic="true"/>
  <worldbody>
    <geom name="floor" type="plane" size="0 0 0.05"/>
    <body name="pedestal" pos="0 0 0.1">
      <geom type="box" size="0.1 0.1 0.1"/>
    </body>
  </worldbody>
</mujoco>"""


def test_static_bodies_stay_when_the_source_fuses_them():
    scene = ns.Scene(FUSED_SOURCE)
    wall = scene.add_box((0.1, 1.0, 0.5), pos=(1, 0, 0.25), fixed=True, name="wall")
    scene.add_robot(TWO_LINK_FIXED, name="twolink", fixed_base=True)
    sim = scene.build()
    names = sim.names("body")
    for body in ("pedestal", "wall", "twolink/base"):
        assert body in names, body
    assert sim.entity("pedestal").bound
    assert wall.bound and not wall.is_free


TWO_LINK_FIXED = """<mujoco model="twolink">
  <worldbody>
    <body name="base" pos="0 0 0.5">
      <geom type="box" size="0.05 0.05 0.05" mass="1"/>
      <body name="upper">
        <joint name="shoulder" axis="0 1 0"/>
        <geom type="capsule" fromto="0 0 0 0.3 0 0" size="0.02" mass="0.5"/>
      </body>
    </body>
  </worldbody>
</mujoco>"""


# ------------------------------------------------------------------------------------------------ warm-up refusals

WITH_USERDATA = """<mujoco model="userdata">
  <size nuserdata="2"/>
  <worldbody>
    <body name="ball" pos="0 0 1">
      <freejoint/>
      <geom size="0.1"/>
    </body>
  </worldbody>
</mujoco>"""


def test_warmup_is_skipped_with_a_warning_for_userdata():
    scene = ns.Scene(WITH_USERDATA)
    with pytest.warns(UserWarning, match="skipped the warm-up") as caught:
        sim = scene.build(nenv=2, warmup=True)
    skipped = [item for item in caught if "skipped the warm-up" in str(item.message)]
    assert skipped[0].filename == __file__             # the warning points at the build call, not the package
    np.testing.assert_array_equal(sim.read("time")["time"], 0)
    sim.step(2)
    assert np.all(sim.read("time")["time"] > 0)
