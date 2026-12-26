"""PBD builder: rows and rest values, masses, the shared plan, attachments to rigid bodies and short cpu steps."""

import mujoco
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from neuron_sim.coupling import solver as coupling
from neuron_sim.deformables import build_pbd, samplers, shapes
from neuron_sim.deformables.bodies import BuildContext, DeformableBody, SliceView, select
from neuron_sim.deformables.materials import PbdCloth, PbdElastic, PbdParticles
from neuron_sim.deformables.rigid_surfaces import scan
from neuron_sim.errors import SceneError
from neuron_sim.pbd import solver as pbd
from neuron_sim.sim import Sim

XML = """<mujoco>
  <option timestep="0.002" integrator="{integrator}" gravity="0 0 -9.81"/>
  <worldbody>
    <geom name="floor" type="plane" size="2 2 .1"/>
    <body name="post" pos="0 0 1">
      <geom name="post_box" type="box" size=".05 .05 .05"/>
      <body name="tip" pos="0 0 .1">
        <geom name="tip_ball" type="sphere" size=".02"/>
      </body>
    </body>
    <body name="crate" pos="1 0 1">
      <freejoint name="crate_free"/>
      <geom name="crate_box" type="box" size=".1 .1 .1" mass="2"/>
    </body>
    <body name="arm" pos="-1 0 1">
      <joint name="hinge" type="hinge" axis="0 1 0"/>
      <geom name="arm_box" type="box" size=".1 .1 .1"/>
    </body>
    <body name="lever" pos="0 1 1">
      <freejoint name="lever_free"/>
      <geom name="lever_box" type="box" size=".05 .05 .05" pos=".2 0 0"/>
    </body>
  </worldbody>
</mujoco>"""
EULER = XML.format(integrator="Euler")
CARRIER = """<mujoco>
  <option timestep="0.002" integrator="Euler" gravity="0 0 -9.81"/>
  <worldbody>
    <body name="post" pos="0 0 1">
      <geom name="post_box" type="box" size=".05 .05 .05"/>
    </body>
    <body name="cart" pos="1 0 1">
      <freejoint name="cart_free"/>
      <geom name="cart_box" type="box" size=".1 .1 .1" mass="2"/>
      <body name="handle" pos="0 0 .2">
        <geom name="handle_ball" type="sphere" size=".03" mass="1"/>
      </body>
    </body>
  </worldbody>
</mujoco>"""
NENV = 2


def context(nenv=NENV, dtype=np.float32, device="reference", xml=EULER):
    """A build context read from the compiled ``xml``."""
    model = mujoco.MjModel.from_xml_string(xml)
    rigid = scan(model)
    return BuildContext(mjmodel=model, rigid=rigid, nenv=nenv, device=device, dtype=np.dtype(dtype),
                        timestep=rigid.timestep, gravity=np.asarray(rigid.gravity), integrator=rigid.integrator)


def body(name, material, source, *, index=0, pos=(0.0, 0.0, 0.0), resolution=None, pin=None, attach=(),
         velocity=(0.0, 0.0, 0.0)):
    """A PBD body as ``Scene.add_deformable`` makes it."""
    geometry = build_pbd.make_geometry(source, material, shapes.Placement(pos=pos), resolution=resolution,
                                       sampler="grid", seed=0, options=build_pbd.OPTIONS)
    mask = None if pin is None else select(pin, geometry.points, "pin")
    ties = tuple((select(selector, geometry.points, f"attach to {target!r}"), target) for selector, target in attach)
    return DeformableBody("pbd", name, index, geometry, material, velocity=np.asarray(velocity, dtype=np.float64),
                          pin=mask, attach=ties)


def lengths(points, pairs):
    return np.linalg.norm(points[pairs[:, 0]] - points[pairs[:, 1]], axis=1)


def two_corners(points):
    """The two corners of the +y side of a sheet centred on the origin."""
    return (points[:, 1] > points[:, 1].max() - 1e-9) & (np.abs(points[:, 0]) > np.abs(points[:, 0]).max() - 1e-9)


# ------------------------------------------------------------------------------------------------ contract

def test_module_contract():
    assert build_pbd.KIND == "pbd"
    assert build_pbd.MATERIALS == (PbdElastic, PbdCloth, PbdParticles)
    assert build_pbd.SOURCES == ("shape", "mesh", "file", "tets", "points")
    assert dict(build_pbd.OPTIONS) == {"tetrahedralizer": "voxel"}
    cube = body("cube", PbdElastic(), ("shape", shapes.Box((1.0, 1.0, 1.0))), resolution=0.5)
    assert build_pbd.numerics([cube], context()) == {}


def test_no_bodies_build_nothing():
    built = build_pbd.build([], context())
    assert built.options == () and dict(built.views) == {} and not built.coupled


# ------------------------------------------------------------------------------------------------ rows

def test_tet_cube_rows_are_its_edges():
    cube = body("cube", PbdElastic(), ("shape", shapes.Box((1.0, 1.0, 1.0))), resolution=0.5)
    geometry = cube.geometry
    assert isinstance(geometry, samplers.TetMesh)
    # 2 x 2 x 2 cubes, each split into 6 tetrahedra: 27 nodes, 48 tetrahedra and 98 unique edges.
    assert geometry.points.shape == (27, 3) and geometry.tets.shape == (48, 4) and geometry.edges.shape == (98, 2)
    built = build_pbd.build([cube], context())
    options, = built.options
    assert isinstance(options, pbd.Options) and not built.coupled
    plan = options.plan
    assert plan.mode == "compliant" and plan.iterations == 10 and plan.substeps == 1
    assert len(plan.node_id) == 27 and len(plan.distance) == 98 and plan.angle == () and plan.area == ()
    assert_array_equal(np.asarray(plan.distance), geometry.edges)
    ids, rest, compliance, valid = options.families["distance"]
    assert set(options.families) == {"distance"}
    assert_array_equal(ids, np.arange(98))
    assert rest.shape == (NENV, 98) and rest.dtype == np.float32
    assert_allclose(rest[0], lengths(geometry.points, geometry.edges), rtol=1e-6)
    assert_allclose(rest[1], rest[0])
    assert_allclose(compliance, 1e-6)
    assert valid.all()


def test_tet_cube_mass_is_density_times_volume():
    cube = body("cube", PbdElastic(density=500.0), ("shape", shapes.Box((1.0, 1.0, 1.0))), resolution=0.5)
    options, = build_pbd.build([cube], context(dtype=np.float64)).options
    assert options.inv_mass.dtype == np.float64 and options.inv_mass.shape == (NENV, 27)
    assert_allclose(np.sum(1.0 / options.inv_mass[0]), 500.0, rtol=1e-12)
    assert np.all(options.inv_mass > 0)                          # every node belongs to a tetrahedron


def test_cloth_sheet_rows():
    # A 2 m x 1 m sheet at 1 m: 2 x 1 cells, 6 vertices, 4 triangles, 9 edges of which 3 are interior.
    sheet = body("sheet", PbdCloth(), ("shape", shapes.Sheet((2.0, 1.0))), resolution=1.0)
    geometry = sheet.geometry
    assert isinstance(geometry, samplers.Surface)
    assert geometry.points.shape == (6, 3) and geometry.faces.shape == (4, 3) and geometry.edges.shape == (9, 2)
    options, = build_pbd.build([sheet], context()).options
    plan = options.plan
    assert plan.mode == "mixed" and plan.iterations == 0 and plan.angle == ()
    assert plan.schedule == ((("distance",), ("area",)),) * 10
    assert len(plan.distance) == 9 + 3 and len(plan.area) == 4
    rows = np.asarray(plan.distance)
    assert_array_equal(rows[:9], geometry.edges)
    _, rest, compliance, _ = options.families["distance"]
    assert_allclose(rest[0, :9], lengths(geometry.points, geometry.edges), rtol=1e-6)
    # Bending rows join the two corners opposite each interior edge: two across the diagonals (sqrt 2 m)
    # and one across the middle edge (2 m). None of them is a mesh edge.
    bend = rows[9:]
    assert not {tuple(pair) for pair in np.sort(bend, axis=1).tolist()} & {tuple(edge) for edge in
                                                                           geometry.edges.tolist()}
    assert_allclose(np.sort(rest[0, 9:]), [np.sqrt(2.0), np.sqrt(2.0), 2.0], rtol=1e-6)
    assert_allclose(rest[0, 9:], lengths(geometry.points, bend), rtol=1e-6)
    assert_allclose(compliance[0, :9], 1e-7)
    assert_allclose(compliance[0, 9:], 1e-4)
    _, area, area_compliance, _ = options.families["area"]
    assert_allclose(area[0], 0.5, rtol=1e-6)
    assert_allclose(area_compliance, 1e-6)
    assert_allclose(np.sum(1.0 / options.inv_mass[0]), 0.2 * 2.0, rtol=1e-6)


def test_cloth_rounds_follow_the_material():
    sheet = body("sheet", PbdCloth(iterations=3), ("shape", shapes.Sheet((1.0, 1.0))), resolution=0.5)
    options, = build_pbd.build([sheet], context()).options
    assert len(options.plan.schedule) == 3


def test_particles_have_no_rows():
    grains = body("grains", PbdParticles(density=1000.0), ("shape", shapes.Box((0.2, 0.2, 0.2))), resolution=0.1)
    assert isinstance(grains.geometry, samplers.Particles) and grains.count == 8
    options, = build_pbd.build([grains], context()).options
    plan = options.plan
    assert plan.mode == "distance" and plan.iterations == 0
    assert plan.distance == () and plan.angle == () and plan.area == ()
    assert dict(options.families) == {}
    assert_allclose(options.inv_mass, 1.0, rtol=1e-6)            # 1000 kg/m^3 x (0.1 m)^3


def test_tetrahedral_file(tmp_path):
    (tmp_path / "one.node").write_text("4 3 0 0\n0 0 0 0\n1 1 0 0\n2 0 1 0\n3 0 0 1\n")
    (tmp_path / "one.ele").write_text("1 4 0\n0 0 1 2 3\n")
    solid = body("solid", PbdElastic(), ("file", str(tmp_path / "one.node")), pos=(0.0, 0.0, 2.0))
    assert solid.count == 4
    assert_allclose(solid.geometry.points[:, 2].min(), 2.0)
    options, = build_pbd.build([solid], context()).options
    assert len(options.plan.distance) == 6
    assert_allclose(np.sum(1.0 / options.inv_mass[0]), 1000.0 / 6.0, rtol=1e-6)


def test_default_resolution_comes_from_the_shape_size():
    box = shapes.Box((0.3, 0.4, 0.5))
    default = build_pbd.make_geometry(("shape", box), PbdElastic(), shapes.Placement(), resolution=None,
                                      sampler="grid", seed=0, options={})
    explicit = samplers.tetrahedralize(box, 0.3 / 6)
    assert default.points.shape == explicit.points.shape
    grains = build_pbd.make_geometry(("shape", box), PbdParticles(), shapes.Placement(), resolution=None,
                                     sampler="grid", seed=0, options={})
    assert grains.points.shape == samplers.sample_particles(box, 0.3 / 10).points.shape
    sheet = shapes.Sheet((1.0, 0.5))
    cloth = build_pbd.make_geometry(("shape", sheet), PbdCloth(), shapes.Placement(), resolution=None,
                                    sampler="grid", seed=0, options={})
    assert cloth.points.shape == samplers.surface_mesh(sheet, 1.0 / 20).points.shape


def test_resolution_is_a_world_spacing_under_a_scale():
    box = shapes.Box((0.2, 0.2, 0.2))
    placement = shapes.Placement(scale=2.0)
    solid = build_pbd.make_geometry(("shape", box), PbdElastic(), placement, resolution=0.1, sampler="grid",
                                    seed=0, options={})
    local = samplers.tetrahedralize(box, 0.05)
    assert_allclose(solid.points, 2.0 * local.points)
    assert_array_equal(solid.tets, local.tets)
    grains = build_pbd.make_geometry(("shape", box), PbdParticles(), placement, resolution=0.05, sampler="grid",
                                     seed=0, options={})
    assert grains.spacing == pytest.approx(0.05)
    assert_allclose(grains.points, 2.0 * samplers.sample_particles(box, 0.025).points)
    sheet = shapes.Sheet((0.4, 0.2))
    cloth = build_pbd.make_geometry(("shape", sheet), PbdCloth(), placement, resolution=0.2, sampler="grid",
                                    seed=0, options={})
    local = samplers.surface_mesh(sheet, 0.1)
    assert_allclose(cloth.points, 2.0 * local.points)
    assert_array_equal(cloth.faces, local.faces)

@pytest.mark.parametrize("material, source, match", [
    (PbdCloth(), ("file", "beam.msh"), "only PbdElastic"),
    (PbdParticles(), ("file", "beam.msh"), "only PbdElastic"),
    (PbdElastic(), ("shape", shapes.Sheet((1.0, 1.0))), "a Sheet is a surface"),
    (PbdParticles(), ("shape", shapes.Polyline.line((0, 0, 0), (1, 0, 0))), "a Polyline is a path"),
    (PbdCloth(), ("shape", shapes.Polyline.line((0, 0, 0), (1, 0, 0))), "a Polyline is a path"),
    (PbdElastic(), ("volume", shapes.Box((1.0, 1.0, 1.0))), "unknown source"),
    (PbdElastic(), "box", "source must be"),
])
def test_make_geometry_refusals(material, source, match):
    with pytest.raises(SceneError, match=match):
        build_pbd.make_geometry(source, material, shapes.Placement(), resolution=0.5, sampler="grid", seed=0,
                                options={})


def test_tet_arrays_keep_their_node_numbering():
    nodes = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [5, 5, 5]]
    with pytest.raises(SceneError, match=r"belong to no tetrahedron \(nodes 4\)"):
        build_pbd.make_geometry(("tets", (nodes, [[0, 1, 2, 3]])), PbdElastic(), shapes.Placement(),
                                resolution=None, sampler="grid", seed=0, options={})


@pytest.mark.parametrize("resolution", [0.0, -0.1, float("nan"), "fine"])
def test_make_geometry_refuses_a_bad_resolution(resolution):
    with pytest.raises(SceneError, match="resolution"):
        build_pbd.make_geometry(("shape", shapes.Box((1.0, 1.0, 1.0))), PbdElastic(), shapes.Placement(),
                                resolution=resolution, sampler="grid", seed=0, options={})


def test_make_geometry_refuses_another_material():
    from neuron_sim.deformables.materials import FemElastic

    with pytest.raises(SceneError, match="pbd bodies take"):
        build_pbd.make_geometry(("shape", shapes.Box((1.0, 1.0, 1.0))), FemElastic(), shapes.Placement(),
                                resolution=0.5, sampler="grid", seed=0, options={})


# ------------------------------------------------------------------------------------------------ nodes

def test_pinned_nodes_have_zero_inverse_mass_and_start_at_rest():
    sheet = body("sheet", PbdCloth(), ("shape", shapes.Sheet((1.0, 1.0))), resolution=0.25, pin=two_corners,
                 velocity=(0.0, 0.0, -1.0))
    options, = build_pbd.build([sheet], context()).options
    pinned = sheet.pin
    assert pinned.sum() == 2
    assert np.all(options.inv_mass[:, pinned] == 0)
    assert np.all(options.inv_mass[:, ~pinned] > 0)
    assert np.all(options.velocity[:, pinned] == 0)
    assert_allclose(options.velocity[:, ~pinned], np.broadcast_to([0.0, 0.0, -1.0], options.velocity[:, ~pinned].shape))
    assert_allclose(options.acceleration, np.broadcast_to([0.0, 0.0, -9.81], options.acceleration.shape), rtol=1e-6)
    assert options.valid.all() and options.valid.shape == (NENV, sheet.count)
    assert_allclose(options.position[1], sheet.geometry.points, rtol=1e-6)


def test_bodies_own_contiguous_slices():
    first = body("first", PbdParticles(), ("shape", shapes.Box((0.2, 0.2, 0.2))), resolution=0.1, index=0)
    second = body("second", PbdParticles(), ("shape", shapes.Box((0.2, 0.2, 0.4))), resolution=0.1, index=1,
                  pos=(1.0, 0.0, 0.0))
    built = build_pbd.build([second, first], context())
    options, = built.options
    assert options.position.shape == (NENV, 8 + 16, 3)
    views = built.views
    assert isinstance(views["first"], SliceView) and views["first"].topic == "pbd"
    assert_array_equal(views["first"].index[:, -1], np.arange(8))
    assert_array_equal(views["second"].index[:, -1], np.arange(8, 24))
    assert views["second"].write == "state" and views["second"].stored["position"] == "pbd_position"


def test_particles_take_the_mode_of_the_other_bodies():
    sheet = body("sheet", PbdCloth(iterations=4), ("shape", shapes.Sheet((1.0, 1.0))), resolution=0.5, index=0)
    grains = body("grains", PbdParticles(), ("shape", shapes.Box((0.2, 0.2, 0.2))), resolution=0.1, index=1)
    options, = build_pbd.build([sheet, grains], context()).options
    assert options.plan.mode == "mixed" and len(options.plan.schedule) == 4
    assert len(options.plan.node_id) == sheet.count + grains.count
    assert np.asarray(options.plan.distance).max() < sheet.count


# ------------------------------------------------------------------------------------------------ one plan

def test_mode_mismatch_is_refused():
    cube = body("cube", PbdElastic(), ("shape", shapes.Box((1.0, 1.0, 1.0))), resolution=0.5, index=0)
    sheet = body("sheet", PbdCloth(), ("shape", shapes.Sheet((1.0, 1.0))), resolution=0.5, index=1)
    with pytest.raises(SceneError, match="must share one mode"):
        build_pbd.build([cube, sheet], context())
    rigid = body("rigid", PbdElastic(mode="distance"), ("shape", shapes.Box((1.0, 1.0, 1.0))), resolution=0.5,
                 index=1)
    with pytest.raises(SceneError, match="must share one mode"):
        build_pbd.build([cube, rigid], context())


def test_iteration_mismatch_is_refused():
    cube = body("cube", PbdElastic(iterations=10), ("shape", shapes.Box((1.0, 1.0, 1.0))), resolution=0.5)
    other = body("other", PbdElastic(iterations=5), ("shape", shapes.Box((1.0, 1.0, 1.0))), resolution=0.5,
                 index=1)
    with pytest.raises(SceneError, match="must share iterations and substeps"):
        build_pbd.build([cube, other], context())


def test_device_refusal_names_the_device():
    grains = body("grains", PbdParticles(), ("shape", shapes.Box((0.2, 0.2, 0.2))), resolution=0.1)
    with pytest.raises(SceneError, match="does not run on device"):
        build_pbd.build([grains], context(device="gpu"))


# ------------------------------------------------------------------------------------------------ attachments

def hanging(target="post", **keywords):
    """Eight particles below the post; the top four attached to ``target``."""
    return body("grains", PbdParticles(), ("shape", shapes.Box((0.2, 0.2, 0.2))), resolution=0.1,
                pos=(0.0, 0.0, 0.8), attach=[(lambda points: points[:, 2] > 0.8, target)], **keywords)


def test_attach_builds_the_pbd_rigid_link():
    grains = hanging()
    ctx = context()
    built = build_pbd.build([grains], ctx)
    assert built.coupled
    options, = built.options
    assert isinstance(options, coupling.Options) and options.topic == "coupling"
    link, = options.links
    assert link.pair == ("pbd", "rigid")
    arrays = link.arrays
    post = ctx.mjmodel.body("post").id
    assert tuple(arrays["bodies"]) == (post,) and arrays["rigid_id"].tolist() == [post]
    assert arrays["iterations"] == 1
    assert np.all(arrays["body_inv_mass"] == 0) and np.all(arrays["inv_inertia"] == 0)
    links = arrays["links"]
    top = np.flatnonzero(grains.geometry.points[:, 2] > 0.8)
    assert_array_equal(links["link_nodes"][:, 0], top)
    assert_array_equal(links["link_bodies"], np.full(4, post))
    assert links["local_anchor"].shape == (NENV, 4, 3) and links["local_anchor"].dtype == np.float32
    assert_allclose(links["local_anchor"][0], grains.geometry.points[top] - [0.0, 0.0, 1.0], atol=1e-6)
    assert np.all(links["compliance"] == 0) and links["constraint_valid"].all()
    assert links["weights"].shape == (NENV, 4, 1) and np.all(links["weights"] == 1)
    assert isinstance(arrays["plan"], pbd.Plan)
    view = built.views["grains"]
    assert view.topic == "coupling" and view.write == "state"


def test_attach_to_a_free_body_gives_its_mobility():
    ctx = context()
    built = build_pbd.build([hanging("crate")], ctx)
    arrays = built.options[0].links[0].arrays
    crate = ctx.mjmodel.body("crate")
    assert_allclose(arrays["body_inv_mass"], 0.5, rtol=1e-6)
    assert_allclose(arrays["inv_inertia"][0, 0], np.diag(1.0 / crate.inertia), rtol=1e-5)


@pytest.mark.parametrize("keywords, target, match", [
    (dict(dtype=np.float64), "post", "float32"),
    (dict(xml=XML.format(integrator="RK4")), "post", "Euler"),
    (dict(device="trn"), "post", "trainium"),
    ({}, "arm", "not a free joint"),
    ({}, "tip", "hangs from another body"),
    ({}, "lever", "centre of mass"),
    ({}, "nowhere", "no entity or body"),
    (dict(xml=CARRIER), "cart", "carries other bodies"),
])
def test_attach_refusals(keywords, target, match):
    with pytest.raises(SceneError, match=match):
        build_pbd.build([hanging(target)], context(**keywords))


# ------------------------------------------------------------------------------------------------ cpu steps

def cloth_sim():
    """A soft 0.3 m sheet at 0.5 m, pinned at the two corners of its +y side, in two cpu environments."""
    material = PbdCloth(areal_density=1.0, stretch_compliance=0.1, area_compliance=1.0, bend_compliance=1.0,
                        iterations=4)
    sheet = body("sheet", material, ("shape", shapes.Sheet((0.3, 0.3))), pos=(0.0, 0.0, 0.5), resolution=0.1,
                 pin=two_corners)
    built = build_pbd.build([sheet], context())
    sim = Sim(EULER, NENV, "cpu", np.float32, options=built.options)
    return sim, sheet, built.views["sheet"]


def test_sheet_pinned_at_two_corners_hangs_below_its_pins():
    sim, sheet, view = cloth_sim()
    ids = np.arange(NENV)
    start = view.positions(sim, ids)
    assert start.shape == (NENV, sheet.count, 3) and start.dtype == np.float32
    assert_allclose(start[0], sheet.geometry.points, atol=1e-6)
    sim.step(50)
    after = view.positions(sim, ids)
    pinned = sheet.pin
    assert np.isfinite(after).all()
    assert_allclose(after[:, pinned], start[:, pinned], atol=1e-6)
    assert np.all(view.velocities(sim, ids)[:, pinned] == 0)
    assert np.all(after[:, ~pinned, 2] < 0.5)
    far = sheet.geometry.points[:, 1] < sheet.geometry.points[:, 1].min() + 1e-9
    assert np.all(after[:, far, 2].mean(axis=1) < 0.5 - 0.01)
    assert_allclose(after[0], after[1], atol=1e-6)


def test_set_positions_changes_the_next_read():
    sim, sheet, view = cloth_sim()
    ids = np.arange(NENV)
    start = view.positions(sim, ids)
    moved = start[1:] + np.array([0.25, 0.0, 0.0], dtype=np.float32)
    view.set_positions(sim, moved, np.array([1]))
    read = view.positions(sim, ids)
    assert_allclose(read[1], moved[0])
    assert_allclose(read[0], start[0])
    view.set_velocities(sim, np.zeros((1, sheet.count, 3), np.float32), np.array([0]))
    sim.step()
    after = view.positions(sim, ids)
    assert_allclose(after[1, sheet.pin], moved[0, sheet.pin], atol=1e-6)
    assert_allclose(after[0, sheet.pin], start[0, sheet.pin], atol=1e-6)


def test_attached_particles_stay_at_their_anchors():
    grains = hanging()
    built = build_pbd.build([grains], context())
    sim = Sim(EULER, NENV, "cpu", np.float32, options=built.options)
    view = built.views["grains"]
    ids = np.arange(NENV)
    start = view.positions(sim, ids)
    sim.step(20)
    after = view.positions(sim, ids)
    top = grains.geometry.points[:, 2] > 0.8
    assert np.isfinite(after).all()
    assert_allclose(after[:, top], start[:, top], atol=1e-5)
    assert np.all(after[:, ~top, 2] < start[:, ~top, 2] - 1e-3)
