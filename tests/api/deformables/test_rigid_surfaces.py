"""Rigid surfaces: the geom table of a compiled model, signed distances, surface samples and body frames."""

from math import pi, sqrt

import mujoco
import numpy as np
import pytest

from neuron_sim import errors
from neuron_sim.deformables import rigid_surfaces
from neuron_sim.deformables.rigid_surfaces import RigidGeom, sample_geom, scan, signed_distance, to_body_frame

XML = """<mujoco>
  <option timestep="0.002" integrator="Euler" gravity="0 0 -9.81"/>
  <asset>
    <mesh name="tetra" vertex="0 0 0  .2 0 0  0 .2 0  0 0 .2"/>
  </asset>
  <worldbody>
    <geom name="floor" type="plane" size="2 2 .1" friction=".7 .005 .0001"/>
    <body name="crate" pos="0 0 .5" quat=".9238795 0 .3826834 0">
      <freejoint name="crate_free"/>
      <geom name="crate_box" type="box" size=".1 .2 .3" friction=".4 .005 .0001"/>
    </body>
    <body name="post" pos="1 0 .2">
      <geom name="ball" type="sphere" size=".15"/>
      <body name="post_tip" pos="0 0 .3">
        <geom name="tip" type="capsule" size=".05 .1"/>
      </body>
    </body>
    <body name="arm" pos="-1 0 .5">
      <joint name="hinge" type="hinge" axis="0 1 0" limited="true" range="-1 1"/>
      <geom name="drum" type="cylinder" size=".1 .2" euler="90 0 0"/>
      <body name="hand" pos="0 0 .4">
        <geom name="shell" type="mesh" mesh="tetra"/>
      </body>
    </body>
    <body name="target" mocap="true" pos="0 1 1">
      <geom name="ghost" type="sphere" size=".05" contype="0" conaffinity="0"/>
    </body>
  </worldbody>
</mujoco>"""

ROOTS = {"crate": ("crate",), "arm": ("arm",)}


@pytest.fixture(scope="module")
def model():
    return mujoco.MjModel.from_xml_string(XML)


@pytest.fixture(scope="module")
def scene(model):
    return scan(model, ROOTS)


def _by_name(items):
    return {item.name: item for item in items}


def _ids(model, kind):
    count = {"body": model.nbody, "geom": model.ngeom}[kind]
    lookup = getattr(model, kind)
    return {lookup(index).name: index for index in range(count)}


def _geom(kind, size, pos=(0.0, 0.0, 0.0), rot=None):
    """A geom record built by hand, for distance and sampling checks without a model."""
    size = np.zeros(3) if size is None else np.resize(np.asarray(size, dtype=np.float64), 3)
    return RigidGeom(geom=0, body=0, name=kind, type=kind, size=size, pos=np.asarray(pos, dtype=np.float64),
                     rot=np.eye(3) if rot is None else np.asarray(rot, dtype=np.float64), friction=1.0,
                     collides=True, static=True)


def _random_rotation(seed):
    q, r = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
    q = q * np.sign(np.diag(r))
    if np.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return q


def _ellipsoid_area(radii, n=400):
    """Surface area of an ellipsoid by the midpoint rule on its angle parametrisation."""
    a, b, c = radii
    theta = (np.arange(n) + 0.5) * pi / n
    phi = (np.arange(2 * n) + 0.5) * pi / n
    t, p = np.meshgrid(theta, phi, indexing="ij")
    d_theta = np.stack([a * np.cos(t) * np.cos(p), b * np.cos(t) * np.sin(p), -c * np.sin(t)], axis=-1)
    d_phi = np.stack([-a * np.sin(t) * np.sin(p), b * np.sin(t) * np.cos(p), np.zeros_like(t)], axis=-1)
    return float(np.linalg.norm(np.cross(d_theta, d_phi), axis=-1).sum() * (pi / n) ** 2)


# ------------------------------------------------------------------------------------------------ scan


def test_operator_lists_every_public_name():
    assert rigid_surfaces.OPERATOR.name == "rigid_surfaces"
    assert rigid_surfaces.OPERATOR.host == ("GEOM_TYPES", "RigidGeom", "RigidBody", "RigidScene", "scan",
                                            "signed_distance", "sample_geom", "to_body_frame")


def test_scan_reads_geom_types(scene, model):
    geoms = _by_name(scene.geoms)
    assert {name: geoms[name].type for name in ("floor", "crate_box", "ball", "tip", "drum", "shell")} == {
        "floor": "plane", "crate_box": "box", "ball": "sphere", "tip": "capsule", "drum": "cylinder",
        "shell": "mesh"}
    assert len(scene.geoms) == model.ngeom and len(scene.bodies) == model.nbody
    assert all(geom.geom == index for index, geom in enumerate(scene.geoms))
    assert all(body.body == index for index, body in enumerate(scene.bodies))
    assert geoms["floor"].friction == pytest.approx(0.7)
    assert geoms["crate_box"].friction == pytest.approx(0.4)
    np.testing.assert_allclose(geoms["crate_box"].size, [0.1, 0.2, 0.3])
    assert geoms["crate_box"].body == _ids(model, "body")["crate"]
    assert geoms["floor"].body == 0
    assert not geoms["ghost"].collides
    assert all(geoms[name].collides for name in ("floor", "crate_box", "ball", "tip", "drum", "shell"))


def test_scan_static_free_and_mocap_flags(scene):
    bodies = _by_name(scene.bodies)
    assert scene.bodies[0].static and not scene.bodies[0].free
    assert bodies["crate"].free and not bodies["crate"].static
    assert bodies["post"].static and bodies["post_tip"].static
    assert not bodies["arm"].static and not bodies["arm"].free
    assert not bodies["hand"].static and not bodies["hand"].free
    assert bodies["target"].mocap and not bodies["target"].static
    assert not any(bodies[name].mocap for name in ("crate", "post", "arm", "hand"))
    assert bodies["post_tip"].root == bodies["post"].body
    assert bodies["hand"].root == bodies["arm"].body
    assert bodies["crate"].mass > 0.0

    geoms = _by_name(scene.geoms)
    assert {name for name, geom in geoms.items() if geom.static} == {"floor", "ball", "tip"}


def test_scan_marks_bodies_driven_by_a_mocap_body():
    """A mocap body and the bodies hanging from it with no joint move only with it; a joint ends the chain."""
    model = mujoco.MjModel.from_xml_string("""<mujoco><worldbody>
      <body name="grip" mocap="true" pos="0 0 1"><geom size=".05" mass=".1"/>
        <body name="palm" pos="0 0 -.1"><geom size=".05" mass=".1"/>
          <body name="finger" pos="0 0 -.1"><geom size=".02" mass=".05"/></body>
          <body name="thumb" pos=".1 0 0"><joint type="hinge"/><geom size=".02" mass=".05"/>
            <body name="nail" pos="0 0 -.05"><geom size=".01" mass=".01"/></body></body>
        </body>
      </body>
      <body name="crate" pos="1 0 1"><freejoint/><geom size=".1" mass="1"/></body>
      <body name="post" pos="2 0 0"><geom size=".1"/></body>
    </worldbody></mujoco>""")
    bodies = _by_name(scan(model).bodies)
    assert {name for name, body in bodies.items() if body.mocap_driven} == {"grip", "palm", "finger"}
    assert not scan(model).bodies[0].mocap_driven
    assert bodies["grip"].mocap and not bodies["palm"].mocap and not bodies["palm"].static


def test_scan_reads_settings(scene):
    assert scene.integrator == "euler"
    assert scene.timestep == pytest.approx(0.002)
    np.testing.assert_allclose(scene.gravity, [0.0, 0.0, -9.81])
    assert (scene.nmocap, scene.na, scene.nv, scene.neq, scene.njnt_limited) == (1, 0, 7, 0, 1)


def test_scan_poses_match_the_initial_configuration(scene, model):
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    for geom in scene.geoms:
        np.testing.assert_allclose(geom.pos, data.geom_xpos[geom.geom], atol=1e-12)
        np.testing.assert_allclose(geom.rot, data.geom_xmat[geom.geom].reshape(3, 3), atol=1e-12)
    for body in scene.bodies:
        np.testing.assert_allclose(body.xpos, data.xpos[body.body], atol=1e-12)
        np.testing.assert_allclose(body.xquat, data.xquat[body.body], atol=1e-12)
    crate = _by_name(scene.bodies)["crate"]
    np.testing.assert_allclose(crate.xpos, [0.0, 0.0, 0.5], atol=1e-12)
    np.testing.assert_allclose(_by_name(scene.geoms)["ball"].pos, [1.0, 0.0, 0.2], atol=1e-12)


def test_scan_records_are_read_only(scene):
    geom = scene.geoms[0]
    with pytest.raises(ValueError):
        geom.pos[0] = 1.0
    with pytest.raises(AttributeError):
        geom.friction = 0.0
    with pytest.raises(TypeError):
        scene.entities["new"] = (1,)


def test_scan_entity_subtrees(scene, model):
    ids = _ids(model, "body")
    assert dict(scene.entities) == {"crate": (ids["crate"],), "arm": tuple(sorted((ids["arm"], ids["hand"])))}
    assert scan(model).entities == {}
    single = scan(model, {"post": "post"})
    assert single.entities["post"] == tuple(sorted((ids["post"], ids["post_tip"])))


def test_scan_refuses_unknown_roots_and_non_models(model):
    with pytest.raises(errors.SceneError, match="nowhere"):
        scan(model, {"lost": ("nowhere",)})
    with pytest.raises(errors.SceneError, match="world body"):
        scan(model, {"ground": ("world",)})
    with pytest.raises(errors.InvalidTypeError):
        scan(XML)


def test_geoms_of_selections(scene):
    names = lambda geoms: {geom.name for geom in geoms}  # noqa: E731
    assert scene.geoms_of(None) == ()
    assert names(scene.geoms_of("all")) == {"crate_box", "ball", "tip", "drum", "shell"}
    assert names(scene.geoms_of(["arm"])) == {"drum", "shell"}
    assert names(scene.geoms_of("crate")) == {"crate_box"}
    assert names(scene.geoms_of(["post"])) == {"ball"}                   # a body name selects that body only
    assert names(scene.geoms_of(["crate", "post_tip"])) == {"crate_box", "tip"}
    assert names(scene.geoms_of(["target"])) == set()                    # the mocap geom does not collide
    order = [geom.geom for geom in scene.geoms_of("all")]
    assert order == sorted(order)
    with pytest.raises(errors.SceneError, match="nope"):
        scene.geoms_of(["crate", "nope"])
    with pytest.raises(errors.SceneError):
        scene.geoms_of([3])


def test_static_geoms(scene):
    assert {geom.name for geom in scene.static_geoms()} == {"floor", "ball", "tip"}


# ------------------------------------------------------------------------------------- signed distance


def _check(geom, points, distance, closest, normal):
    d, c, n = signed_distance(geom, points)
    np.testing.assert_allclose(d, distance, atol=1e-12)
    np.testing.assert_allclose(c, closest, atol=1e-12)
    np.testing.assert_allclose(n, normal, atol=1e-12)


def test_distance_plane(scene):
    floor = _by_name(scene.geoms)["floor"]
    _check(floor, [[0.3, -0.2, 0.5], [0.0, 0.0, -0.2]], [0.5, -0.2], [[0.3, -0.2, 0.0], [0.0, 0.0, 0.0]],
           [[0.0, 0.0, 1.0]] * 2)
    # A plane turned so that its normal is +x, through (1, 0, 0).
    wall = _geom("plane", None, pos=(1.0, 0.0, 0.0), rot=[[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
    _check(wall, [[3.0, 1.0, 2.0], [0.5, 0.0, 0.0]], [2.0, -0.5], [[1.0, 1.0, 2.0], [1.0, 0.0, 0.0]],
           [[1.0, 0.0, 0.0]] * 2)


def test_distance_sphere():
    ball = _geom("sphere", 0.5, pos=(1.0, 2.0, 3.0))
    _check(ball, [[1.0, 2.0, 4.0], [1.2, 2.0, 3.0]], [0.5, -0.3], [[1.0, 2.0, 3.5], [1.5, 2.0, 3.0]],
           [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
    d, c, n = signed_distance(ball, [1.0, 2.0, 3.0])                     # the centre: a fixed direction
    assert d.shape == (1,) and d[0] == pytest.approx(-0.5)
    np.testing.assert_allclose(np.linalg.norm(n, axis=1), 1.0)


def test_distance_scanned_sphere(scene):
    ball = _by_name(scene.geoms)["ball"]
    _check(ball, [[1.0, 0.0, 0.5]], [0.15], [[1.0, 0.0, 0.35]], [[0.0, 0.0, 1.0]])


def test_distance_capsule():
    tip = _geom("capsule", (0.1, 0.2))
    _check(tip, [[0.5, 0.0, 0.1], [0.0, 0.0, 0.5]], [0.4, 0.2], [[0.1, 0.0, 0.1], [0.0, 0.0, 0.3]],
           [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    d, c, n = signed_distance(tip, [[0.0, 0.05, -0.25]])
    offset = np.array([0.0, 0.05, -0.05])
    assert d[0] == pytest.approx(np.linalg.norm(offset) - 0.1)
    np.testing.assert_allclose(n[0], offset / np.linalg.norm(offset), atol=1e-12)
    np.testing.assert_allclose(c[0], [0.0, 0.0, -0.2] + 0.1 * offset / np.linalg.norm(offset), atol=1e-12)


def test_distance_box():
    box = _geom("box", (0.1, 0.2, 0.3))
    s = 1.0 / sqrt(2.0)
    _check(box,
           [[0.5, 0.0, 0.0], [0.2, 0.3, 0.0], [0.05, 0.0, 0.0], [0.0, 0.0, -0.25]],
           [0.4, sqrt(0.02), -0.05, -0.05],
           [[0.1, 0.0, 0.0], [0.1, 0.2, 0.0], [0.1, 0.0, 0.0], [0.0, 0.0, -0.3]],
           [[1.0, 0.0, 0.0], [s, s, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
    # Turned a quarter turn about z and lifted: local x is world y.
    turned = _geom("box", (0.1, 0.2, 0.3), pos=(0.0, 0.0, 1.0),
                   rot=[[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    _check(turned, [[0.0, 0.5, 1.0]], [0.4], [[0.0, 0.1, 1.0]], [[0.0, 1.0, 0.0]])


def test_distance_cylinder():
    drum = _geom("cylinder", (0.1, 0.2))
    _check(drum,
           [[0.3, 0.0, 0.0], [0.0, 0.0, 0.5], [0.4, 0.0, 0.6], [0.08, 0.0, 0.0], [0.0, 0.0, 0.19]],
           [0.2, 0.3, 0.5, -0.02, -0.01],
           [[0.1, 0.0, 0.0], [0.0, 0.0, 0.2], [0.1, 0.0, 0.2], [0.1, 0.0, 0.0], [0.0, 0.0, 0.2]],
           [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.6, 0.0, 0.8], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])


def test_distance_ellipsoid_on_axes_and_surface():
    egg = _geom("ellipsoid", (0.1, 0.2, 0.3))
    _check(egg, [[0.0, 0.0, 0.5], [0.05, 0.0, 0.0]], [0.2, -0.05], [[0.0, 0.0, 0.3], [0.1, 0.0, 0.0]],
           [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
    t = np.linspace(0.1, 6.0, 7)
    surface = np.stack([0.1 * np.cos(t), 0.2 * np.sin(t), np.zeros_like(t)], axis=1)
    d, c, n = signed_distance(egg, surface)
    np.testing.assert_allclose(d, 0.0, atol=1e-12)
    np.testing.assert_allclose(c, surface, atol=1e-12)
    gradient = surface / np.array([0.1, 0.2, 0.3]) ** 2
    np.testing.assert_allclose(n, gradient / np.linalg.norm(gradient, axis=1, keepdims=True), atol=1e-12)
    # Equal radii: the same as a sphere.
    round_egg = _geom("ellipsoid", (0.2, 0.2, 0.2))
    points = np.random.default_rng(3).normal(size=(20, 3)) * 0.3
    for got, want in zip(signed_distance(round_egg, points), signed_distance(_geom("sphere", 0.2), points), strict=False):
        np.testing.assert_allclose(got, want, atol=1e-12)


@pytest.mark.parametrize("kind,size", [("sphere", 0.3), ("capsule", (0.1, 0.25)), ("box", (0.1, 0.2, 0.3)),
                                       ("cylinder", (0.15, 0.2))])
def test_distance_identities_on_turned_geoms(kind, size):
    """For exact types: point = closest + distance * normal, closest lies on the surface, normals are unit."""
    geom = _geom(kind, size, pos=(0.3, -0.2, 0.7), rot=_random_rotation(len(kind)))
    points = geom.pos + np.random.default_rng(7).uniform(-0.6, 0.6, size=(400, 3))
    d, c, n = signed_distance(geom, points)
    np.testing.assert_allclose(np.linalg.norm(n, axis=1), 1.0, atol=1e-12)
    np.testing.assert_allclose(points, c + d[:, None] * n, atol=1e-12)
    np.testing.assert_allclose(signed_distance(geom, c)[0], 0.0, atol=1e-12)
    assert (d < 0).any() and (d > 0).any()


@pytest.mark.parametrize("kind,size", [("sphere", 0.3), ("capsule", (0.1, 0.25)), ("box", (0.1, 0.2, 0.3)),
                                       ("cylinder", (0.15, 0.2))])
def test_distance_matches_the_nearest_surface_sample(kind, size):
    geom = _geom(kind, size, rot=_random_rotation(11))
    spacing = 0.01
    surface, _, _ = sample_geom(geom, spacing)
    points = np.random.default_rng(5).uniform(-0.5, 0.5, size=(50, 3))
    d, _, _ = signed_distance(geom, points)
    nearest = np.linalg.norm(points[:, None, :] - surface[None, :, :], axis=-1).min(axis=1)
    assert (np.abs(nearest - np.abs(d)) < spacing).all()


def test_mesh_hfield_and_sdf_are_refused(scene):
    shell = _by_name(scene.geoms)["shell"]
    with pytest.raises(errors.SceneError, match="mesh geoms are not used for deformable contact"):
        signed_distance(shell, [[0.0, 0.0, 0.0]])
    with pytest.raises(errors.SceneError, match="primitive collision geom"):
        sample_geom(shell, 0.05)
    for kind in ("hfield", "sdf"):
        with pytest.raises(errors.SceneError, match=f"{kind} geoms are not used"):
            signed_distance(_geom(kind, (1.0, 1.0, 1.0)), [[0.0, 0.0, 0.0]])


def test_distance_refuses_bad_points():
    ball = _geom("sphere", 0.5)
    with pytest.raises(errors.SceneError):
        signed_distance(ball, [[0.0, 0.0]])
    with pytest.raises(errors.SceneError):
        signed_distance(ball, [[0.0, np.nan, 0.0]])


# ---------------------------------------------------------------------------------------- surface samples


@pytest.mark.parametrize("kind,size,area,rtol", [
    ("sphere", 0.3, 4.0 * pi * 0.09, 1e-12),
    ("capsule", (0.1, 0.25), 4.0 * pi * 0.01 + 4.0 * pi * 0.1 * 0.25, 1e-12),
    ("cylinder", (0.15, 0.2), 2.0 * pi * 0.0225 + 4.0 * pi * 0.15 * 0.2, 1e-12),
    ("box", (0.1, 0.2, 0.3), 8.0 * (0.02 + 0.06 + 0.03), 1e-12),
    ("ellipsoid", (0.1, 0.2, 0.3), _ellipsoid_area((0.1, 0.2, 0.3)), 1e-2),
])
def test_sample_areas_add_up(kind, size, area, rtol):
    geom = _geom(kind, size, pos=(0.5, 0.1, -0.2), rot=_random_rotation(2))
    points, normals, areas = sample_geom(geom, 0.02)
    assert points.shape == normals.shape == (len(areas), 3)
    assert areas.sum() == pytest.approx(area, rel=rtol)
    assert (areas > 0).all()
    assert len(areas) >= 0.5 * area / 0.02**2
    np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.0, atol=1e-12)
    d, _, n = signed_distance(geom, points)
    np.testing.assert_allclose(d, 0.0, atol=1e-12)
    np.testing.assert_allclose(normals, n, atol=1e-9)


def test_sample_ellipsoid_area_converges():
    egg = _geom("ellipsoid", (0.1, 0.2, 0.3))
    exact = _ellipsoid_area((0.1, 0.2, 0.3))
    coarse = abs(sample_geom(egg, 0.05)[2].sum() - exact)
    fine = abs(sample_geom(egg, 0.01)[2].sum() - exact)
    assert fine < coarse or fine < 1e-6 * exact


def test_sample_scanned_geoms_lie_on_their_surfaces(scene):
    geoms = _by_name(scene.geoms)
    for name in ("crate_box", "ball", "tip", "drum"):
        points, normals, _ = sample_geom(geoms[name], 0.02)
        d, _, n = signed_distance(geoms[name], points)
        np.testing.assert_allclose(d, 0.0, atol=1e-12)
        np.testing.assert_allclose(normals, n, atol=1e-9)


def test_sample_plane_inside_bounds(scene):
    floor = _by_name(scene.geoms)["floor"]
    lower, upper = np.array([-1.0, -1.0, -0.5]), np.array([1.0, 2.0, 0.5])
    points, normals, areas = sample_geom(floor, 0.1, bounds=(lower, upper))
    assert areas.sum() == pytest.approx(6.0, rel=1e-9)
    np.testing.assert_allclose(points[:, 2], 0.0, atol=1e-12)
    assert ((points >= lower) & (points <= upper)).all()
    np.testing.assert_allclose(normals, np.tile([0.0, 0.0, 1.0], (len(points), 1)))
    # Tilted by 45 degrees about x: the cut through the cube [-1, 1]^3 is a 2 by 2 sqrt(2) rectangle.
    c = 1.0 / sqrt(2.0)
    tilted = _geom("plane", None, rot=[[1.0, 0.0, 0.0], [0.0, c, -c], [0.0, c, c]])
    points, normals, areas = sample_geom(tilted, 0.02, bounds=((-1.0, -1.0, -1.0), (1.0, 1.0, 1.0)))
    assert areas.sum() == pytest.approx(4.0 * sqrt(2.0), rel=3e-2)
    np.testing.assert_allclose(signed_distance(tilted, points)[0], 0.0, atol=1e-12)
    np.testing.assert_allclose(normals, np.tile([0.0, -c, c], (len(points), 1)), atol=1e-12)


def test_sample_plane_needs_bounds_and_may_miss_them(scene):
    floor = _by_name(scene.geoms)["floor"]
    with pytest.raises(errors.SceneError, match="bounds"):
        sample_geom(floor, 0.1)
    with pytest.raises(errors.SceneError, match="lower < upper"):
        sample_geom(floor, 0.1, bounds=((0.0, 0.0, 0.0), (1.0, 0.0, 1.0)))
    points, normals, areas = sample_geom(floor, 0.1, bounds=((-1.0, -1.0, 1.0), (1.0, 1.0, 2.0)))
    assert points.shape == (0, 3) and normals.shape == (0, 3) and areas.shape == (0,)


def test_sample_refuses_bad_spacing():
    ball = _geom("sphere", 0.5)
    for spacing in (0.0, -0.1, np.inf, "x"):
        with pytest.raises(errors.SceneError, match="spacing"):
            sample_geom(ball, spacing)
    with pytest.raises(errors.SceneError, match="larger"):
        sample_geom(ball, 1e-5)


# ------------------------------------------------------------------------------------------- body frames


def test_to_body_frame_round_trip(scene, model):
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    crate = _by_name(scene.bodies)["crate"]
    rotation = data.xmat[crate.body].reshape(3, 3)
    world = np.random.default_rng(1).normal(size=(30, 3))
    local = to_body_frame(crate, world)
    np.testing.assert_allclose(local @ rotation.T + crate.xpos, world, atol=1e-12)
    box = _by_name(scene.geoms)["crate_box"]
    np.testing.assert_allclose(to_body_frame(crate, box.pos)[0], model.geom_pos[box.geom], atol=1e-12)
    assert to_body_frame(crate, [0.0, 0.0, 0.0]).shape == (1, 3)
    np.testing.assert_allclose(to_body_frame(scene.bodies[0], world), world, atol=1e-12)
