"""Scene.add_terrain: kinds, Terrain objects and arrays as height fields; names, errors and resting bodies.

flat_spot, stairs_terrain and stairs_scene are shared with the chip test of the terrain; keep their names
and behaviour.
"""

import mujoco
import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim.errors import SceneError, UnknownNameError, UnsupportedModelError

# Stairs along +x: treads 0.5 m deep, risers 0.08 m high, sampled every 0.05 m.
STAIRS = dict(size=(3.0, 2.0), horizontal_scale=0.05, step_width=0.5, step_height=0.08)
PLACE = (0.2, -0.1, 0.05)          # where the terrain's centre is put in the scene
RADIUS = 0.05
HALF = 0.05                        # half edge of the resting box
DROP = 0.03                        # start this far above the resting height
STEPS = 400                        # 0.8 s at the default 2 ms step
REST = 5e-3


def stairs_terrain():
    """The stairs terrain of the resting tests (seed 0)."""
    return ns.terrain.generate("stairs", **STAIRS)


def flat_spot(terrain, clearance, near):
    """Terrain-centred ``(x, y)`` of the sample nearest ``near`` whose surroundings are level.

    Every sample within ``clearance`` metres (plus one sample spacing) along x and y has the same height,
    so a body of that half width resting there touches one flat patch of the height field.
    """
    h = terrain.horizontal_scale
    k = int(np.ceil(clearance / h)) + 1
    windows = np.lib.stride_tricks.sliding_window_view(terrain.heights, (2 * k + 1, 2 * k + 1))
    level = windows.max(axis=(-2, -1)) - windows.min(axis=(-2, -1)) <= 1e-12
    rows, cols = np.nonzero(level)
    xs, ys = terrain.xs[cols + k], terrain.ys[rows + k]
    best = int(np.argmin((xs - near[0]) ** 2 + (ys - near[1]) ** 2))
    return float(xs[best]), float(ys[best])



def stairs_scene(spots, *, shape="sphere"):
    """A scene with the stairs terrain at PLACE and one body dropped over each terrain-centred spot.

    Returns ``(scene, bodies, rest)`` where ``rest[k]`` is the world height body ``k`` should come to rest
    at: the terrain height under it plus its half height.
    """
    terrain = stairs_terrain()
    scene = ns.Scene()
    scene.add_terrain(terrain, pos=PLACE)
    bodies, rest = [], []
    for k, (x, y) in enumerate(spots):
        lift = RADIUS if shape == "sphere" else HALF
        height = PLACE[2] + float(terrain.height_at(x, y)) + lift
        start = (PLACE[0] + x, PLACE[1] + y, height + DROP)
        if shape == "sphere":
            bodies.append(scene.add_sphere(RADIUS, name=f"ball{k}", pos=start))
        else:
            bodies.append(scene.add_box((2 * HALF,) * 3, name=f"crate{k}", pos=start))
        rest.append(height)
    return scene, bodies, np.asarray(rest)


def _hfield(model, name):
    """The geom id and the height field id of the height-field geom ``name``."""
    geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
    assert geom >= 0
    assert model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_HFIELD
    return geom, int(model.geom_dataid[geom])


def _check_hfield(model, name, terrain, pos=(0.0, 0.0, 0.0), base=1.0):
    """The compiled height field ``name`` is the terrain's, placed at ``pos``."""
    geom, field = _hfield(model, name)
    expected = ns.terrain.hfield_arrays(terrain, base=base)
    assert model.hfield_nrow[field] == expected.nrow == terrain.shape[0]
    assert model.hfield_ncol[field] == expected.ncol == terrain.shape[1]
    np.testing.assert_allclose(model.hfield_size[field], expected.size, rtol=1e-6, atol=1e-9)
    start = int(model.hfield_adr[field])
    data = model.hfield_data[start:start + expected.nrow * expected.ncol]
    np.testing.assert_allclose(data, expected.data, atol=1e-6)
    np.testing.assert_allclose(model.geom_pos[geom], np.add(pos, (0.0, 0.0, expected.offset)), atol=1e-6)


# ------------------------------------------------------------------------------------------- what is added


@pytest.mark.parametrize("kind", ns.terrain.KINDS)
def test_kind_name_adds_the_generated_terrain(kind):
    arguments = dict(size=(2.0, 1.5), horizontal_scale=0.1, difficulty=0.5, seed=3)
    scene = ns.Scene()
    assert scene.add_terrain(kind, **arguments) == "terrain"
    sim = scene.build(nenv=1, device="cpu")
    assert sim.mjmodel.nhfield == 1
    _check_hfield(sim.mjmodel, "terrain", ns.terrain.generate(kind, **arguments))


def test_default_terrain_is_flat_eight_metres():
    scene = ns.Scene()
    assert scene.add_terrain() == "terrain"
    model = scene.build().mjmodel
    _check_hfield(model, "terrain", ns.terrain.generate("flat", size=(8.0, 8.0), horizontal_scale=0.1))
    assert (model.hfield_nrow[0], model.hfield_ncol[0]) == (81, 81)


def test_kind_parameters_reach_the_generator():
    scene = ns.Scene()
    scene.add_terrain("stairs", size=(2.0, 1.0), horizontal_scale=0.05, step_width=0.4, step_height=0.12, seed=None)
    model = scene.build().mjmodel
    _check_hfield(model, "terrain", ns.terrain.generate("stairs", size=(2.0, 1.0), horizontal_scale=0.05,
                                                        step_width=0.4, step_height=0.12))


def test_terrain_object_from_grid():
    terrain = ns.terrain.grid(("flat", "wave", "pyramid_stairs"), levels=2, tile_size=(2.0, 2.0),
                              horizontal_scale=0.1, seed=7)
    scene = ns.Scene()
    assert scene.add_terrain(terrain, name="field", pos=(1.0, -2.0, 0.3), base=0.5) == "field"
    model = scene.build().mjmodel
    _check_hfield(model, "field", terrain, pos=(1.0, -2.0, 0.3), base=0.5)


def test_height_array_with_horizontal_scale():
    heights = np.outer(np.linspace(0.0, 0.2, 11), np.ones(21))        # 11 rows along y, 21 columns along x
    scene = ns.Scene()
    assert scene.add_terrain(heights, horizontal_scale=0.1) == "terrain"
    model = scene.build().mjmodel
    _check_hfield(model, "terrain", ns.terrain.from_heights(heights, 0.1))
    np.testing.assert_allclose(model.hfield_size[0], [1.0, 0.5, 0.2, 1.0], rtol=1e-6)


def test_default_names_count_up():
    scene = ns.Scene()
    assert scene.add_terrain("flat", size=(1.0, 1.0)) == "terrain"
    assert scene.add_terrain("wave", size=(1.0, 1.0), pos=(3.0, 0.0, 0.0)) == "terrain_1"
    assert scene.add_terrain("slope", size=(1.0, 1.0), name="hill", pos=(-3.0, 0.0, 0.0)) == "hill"
    model = scene.build().mjmodel
    assert model.nhfield == 3
    for name in ("terrain", "terrain_1", "hill"):
        _hfield(model, name)


def test_friction_sets_the_terrain_geom():
    scene = ns.Scene()
    scene.add_terrain("flat", size=(1.0, 1.0))
    scene.add_terrain("flat", size=(1.0, 1.0), name="grippy", pos=(3.0, 0.0, 0.0), friction=0.8)
    scene.add_terrain("flat", size=(1.0, 1.0), name="full", pos=(-3.0, 0.0, 0.0), friction=(0.6, 0.01, 0.002))
    model = scene.build().mjmodel

    def friction(name):
        return model.geom_friction[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)]

    plain = friction("terrain")
    np.testing.assert_allclose(friction("grippy"), [0.8, plain[1], plain[2]])
    np.testing.assert_allclose(friction("full"), [0.6, 0.01, 0.002])


@pytest.mark.parametrize("bad", [-0.5, (1.0, -0.1, 0.0), (1.0, 0.1), float("nan"), "rough"])
def test_bad_friction_is_refused_and_changes_nothing(bad):
    scene = ns.Scene()
    with pytest.raises(SceneError):
        scene.add_terrain("flat", size=(1.0, 1.0), friction=bad)
    assert scene.add_terrain("flat", size=(1.0, 1.0)) == "terrain"
    assert scene.build().mjmodel.nhfield == 1


def test_to_xml_has_a_height_field():
    scene = ns.Scene()
    scene.add_terrain("wave", size=(1.0, 1.0), horizontal_scale=0.1)
    text = scene.to_xml()
    assert "<hfield" in text
    assert 'type="hfield"' in text
    assert 'name="terrain"' in text


# ---------------------------------------------------------------------------------------------------- errors


def test_array_needs_horizontal_scale():
    scene = ns.Scene()
    with pytest.raises(SceneError):
        scene.add_terrain(np.zeros((5, 5)))
    assert scene.add_terrain(np.zeros((5, 5)), horizontal_scale=0.1) == "terrain"


@pytest.mark.parametrize("extra", [{"size": (2.0, 2.0)}, {"difficulty": 0.5}, {"step_height": 0.1}])
def test_generator_arguments_with_a_terrain_are_refused(extra):
    scene = ns.Scene()
    with pytest.raises(SceneError):
        scene.add_terrain(stairs_terrain(), **extra)
    with pytest.raises(SceneError):
        scene.add_terrain(np.zeros((5, 5)), horizontal_scale=0.1, **extra)


@pytest.mark.parametrize("base", [0.0, -1.0, float("nan")])
def test_bad_base_is_refused(base):
    with pytest.raises(SceneError):
        ns.Scene().add_terrain("flat", size=(1.0, 1.0), base=base)


def test_bad_names_are_refused():
    scene = ns.Scene()
    scene.add_plane()
    with pytest.raises(SceneError):
        scene.add_terrain("flat", size=(1.0, 1.0), name="ground")
    with pytest.raises(SceneError):
        scene.add_terrain("flat", size=(1.0, 1.0), name="a/b")


def test_unknown_kind_is_refused():
    with pytest.raises((SceneError, UnknownNameError)):
        ns.Scene().add_terrain("lava")


def test_after_build_is_refused():
    scene = ns.Scene()
    scene.add_terrain("flat", size=(1.0, 1.0))
    scene.build()
    with pytest.raises(SceneError):
        scene.add_terrain("flat", size=(1.0, 1.0))


# ----------------------------------------------------------------------------------- shapes the build refuses

SHAPE_XML = """<mujoco><worldbody><body name="probe" pos="0 0 0.4"><freejoint/>
  <geom type="{kind}" size="{size}" contype="{bits}" conaffinity="{bits}"/>
</body></worldbody></mujoco>"""
SIZES = {"ellipsoid": "0.05 0.04 0.03", "cylinder": "0.05 0.03"}


@pytest.mark.parametrize("kind", ["ellipsoid", "cylinder"])
def test_ellipsoid_and_cylinder_touching_a_terrain_are_refused_at_build(kind):
    assert ns.terrain.contact_shapes()[kind] == ()
    scene = ns.Scene()
    scene.add_terrain("flat", size=(1.0, 1.0))
    scene.add_robot(SHAPE_XML.format(kind=kind, size=SIZES[kind], bits=1), name="probe")
    with pytest.raises(UnsupportedModelError) as caught:
        scene.build(device="cpu")
    assert isinstance(caught.value, NotImplementedError)


@pytest.mark.parametrize("kind", ["ellipsoid", "cylinder"])
def test_ellipsoid_and_cylinder_without_contact_bits_build(kind):
    scene = ns.Scene()
    scene.add_terrain("flat", size=(1.0, 1.0))
    scene.add_robot(SHAPE_XML.format(kind=kind, size=SIZES[kind], bits=0), name="probe")
    assert scene.build(device="cpu").mjmodel.nhfield == 1


# ------------------------------------------------------------------------------------------ bodies at rest


def _settle(scene, bodies, device):
    sim = scene.build(nenv=2, device=device)
    start = np.stack([body.get_pos() for body in bodies], axis=1)
    sim.step(STEPS)
    pos = np.stack([body.get_pos() for body in bodies], axis=1)
    vel = np.stack([body.get_vel() for body in bodies], axis=1)
    return start, pos, vel


def _check_rest(start, pos, vel, rest):
    np.testing.assert_allclose(pos[..., 2], np.broadcast_to(rest, pos.shape[:2]), atol=REST)
    np.testing.assert_allclose(pos[..., :2], start[..., :2], atol=1e-2)
    assert np.all(np.linalg.norm(vel, axis=-1) < 2e-2)


def test_flat_spot_is_off_centre_and_raised():
    terrain = stairs_terrain()
    x, y = flat_spot(terrain, RADIUS, near=(0.6, -0.4))
    assert abs(x) > 0.3 and abs(y) > 0.2
    assert terrain.height_at(x, y) >= STAIRS["step_height"]


def test_sphere_rests_on_the_stairs_cpu():
    spot = flat_spot(stairs_terrain(), RADIUS, near=(0.6, -0.4))
    scene, bodies, rest = stairs_scene([spot])
    _check_rest(*_settle(scene, bodies, "cpu"), rest)


def test_box_rests_on_the_stairs_cpu():
    spot = flat_spot(stairs_terrain(), HALF * np.sqrt(2.0), near=(-0.4, 0.5))
    scene, bodies, rest = stairs_scene([spot], shape="box")
    start, pos, vel = _settle(scene, bodies, "cpu")
    _check_rest(start, pos, vel, rest)
    np.testing.assert_allclose(np.abs(bodies[0].get_quat()[:, 0]), 1.0, atol=1e-3)


@pytest.mark.simulator
def test_sphere_rests_on_the_stairs_simulator():
    spot = flat_spot(stairs_terrain(), RADIUS, near=(0.6, -0.4))
    scene, bodies, rest = stairs_scene([spot])
    _check_rest(*_settle(scene, bodies, "simulator"), rest)
