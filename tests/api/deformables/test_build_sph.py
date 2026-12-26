"""SPH builder: particles, the shared Config, container samples, boundary pairs, refusals and the sph-rigid link."""

import dataclasses

import mujoco
import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim.deformables import build_sph, rigid_surfaces
from neuron_sim.deformables.bodies import BuildContext, Built, DeformableBody, SliceView
from neuron_sim.deformables.materials import MpmElastic, SphLiquid
from neuron_sim.deformables.shapes import Box, Placement, Sheet
from neuron_sim.errors import SceneError

FLOOR = """<mujoco>
  <option timestep="0.001" integrator="Euler" gravity="0 0 -9.81"/>
  <worldbody>
    <geom name="floor" type="plane" size="1 1 .1"/>
  </worldbody>
</mujoco>"""

EMPTY = """<mujoco>
  <option timestep="0.001" integrator="Euler"/>
  <worldbody/>
</mujoco>"""

BALL = """<mujoco>
  <option timestep="0.001" integrator="Euler" gravity="0 0 -9.81">
    <flag contact="disable"/>
  </option>
  <worldbody>
    <geom name="floor" type="plane" size="1 1 .1"/>
    <body name="ball" pos="0 0 .45">
      <freejoint/>
      <inertial pos="0 0 0" mass="1" diaginertia="1e-3 1e-3 1e-3"/>
      <geom name="ball" type="sphere" size=".05"/>
    </body>
  </worldbody>
</mujoco>"""

TOUCHING = BALL.replace('<flag contact="disable"/>', "")

RK4 = BALL.replace('integrator="Euler"', 'integrator="RK4"')

CAMERA = BALL.replace("</worldbody>", """  <body name="eye" mocap="true" pos="1 0 1">
      <camera name="cam"/>
    </body>
  </worldbody>""")

HINGED = """<mujoco>
  <option timestep="0.001" integrator="Euler">
    <flag contact="disable"/>
  </option>
  <worldbody>
    <body name="arm" pos="0 0 .45">
      <freejoint/>
      <inertial pos="0 0 0" mass="1" diaginertia="1e-3 1e-3 1e-3"/>
      <geom type="sphere" size=".05"/>
      <body name="hand" pos=".1 0 0">
        <joint type="hinge" axis="0 1 0"/>
        <geom type="sphere" size=".03"/>
      </body>
    </body>
  </worldbody>
</mujoco>"""

DOMAIN = ((-0.3, -0.3, 0.0), (0.3, 0.3, 0.6))
SPACING = 0.05
FACE = 12 * 12                            # samples on one 0.6 m face at 0.05 m


def _context(xml, nenv=2, device="reference", dtype=np.float32, roots=None):
    model = mujoco.MjModel.from_xml_string(xml)
    rigid = rigid_surfaces.scan(model, roots or {})
    return BuildContext(mjmodel=model, rigid=rigid, nenv=nenv, device=device, dtype=np.dtype(dtype),
                        timestep=float(model.opt.timestep), gravity=np.array(model.opt.gravity),
                        integrator=rigid.integrator)


def _body(name="water", index=0, material=None, pos=(0.0, 0.0, 0.2), size=0.2, resolution=SPACING, couple=None,
          domain=DOMAIN, options=None, velocity=(0.0, 0.0, 0.0), pin=None):
    material = SphLiquid() if material is None else material
    options = {**build_sph.OPTIONS, **(options or {})}
    geometry = build_sph.make_geometry(("shape", Box((size, size, size))), material, Placement(pos=pos),
                                       resolution=resolution, sampler="grid", seed=0, options=options)
    return DeformableBody("sph", name, index, geometry, material, velocity=np.asarray(velocity), pin=pin,
                          couple=couple, domain=domain, options=options)


def _sph(built):
    options, = built.options
    assert options.topic == "sph"
    return options.config, options.state


# ------------------------------------------------------------------------------------------- contract

def test_module_contract():
    assert build_sph.KIND == "sph"
    assert build_sph.MATERIALS == (SphLiquid,)
    assert dict(build_sph.OPTIONS) == {"walls": "box", "smoothing": 2.0, "step": None}
    assert build_sph.SOURCES == ("shape", "mesh", "points")
    assert build_sph.numerics([_body()], _context(FLOOR)) == {}


# ------------------------------------------------------------------------------------------- geometry

def test_make_geometry_fills_a_box_on_the_grid():
    body = _body()
    points = body.geometry.points
    assert points.shape == (64, 3)
    assert body.geometry.spacing == pytest.approx(SPACING)
    np.testing.assert_allclose(body.geometry.volume, SPACING ** 3)
    np.testing.assert_allclose(points.mean(axis=0), (0.0, 0.0, 0.2), atol=1e-12)
    np.testing.assert_allclose(points.min(axis=0), (-0.075, -0.075, 0.125), atol=1e-12)


def test_make_geometry_default_resolution_is_a_tenth_of_the_shortest_side():
    geometry = build_sph.make_geometry(("shape", Box((0.2, 0.4, 0.2))), SphLiquid(), Placement(),
                                       resolution=None, sampler="grid", seed=0, options={})
    assert geometry.spacing == pytest.approx(0.02)
    assert geometry.points.shape == (10 * 20 * 10, 3)


def test_make_geometry_poisson_is_seeded():
    def sample(seed):
        return build_sph.make_geometry(("shape", Box((0.2, 0.2, 0.2))), SphLiquid(), Placement(), resolution=0.05,
                                       sampler="poisson", seed=seed, options={}).points

    np.testing.assert_array_equal(sample(3), sample(3))


@pytest.mark.parametrize("source, material, options, match", [
    (("shape", Sheet((1.0, 1.0))), SphLiquid(), {}, "solid shape"),
    (("file", "beam.msh"), SphLiquid(), {}, "file= is not accepted"),
    (("shape", Box((0.2, 0.2, 0.2))), MpmElastic(), {}, "material must be SphLiquid"),
    (("shape", Box((0.2, 0.2, 0.2))), SphLiquid(), {"walls": "glass"}, "walls must be"),
    (("shape", Box((0.2, 0.2, 0.2))), SphLiquid(), {"smoothing": 1.0}, "smoothing must be"),
    (("shape", Box((0.2, 0.2, 0.2))), SphLiquid(), {"colour": "blue"}, "unknown sph option"),
    (("shape", Box((0.2, 0.2, 0.2))), SphLiquid(), {"step": "sorted"}, "step must be"),
    (("shape", Box((0.2, 0.2, 0.2))), SphLiquid(), {"step": ["all-pairs"]}, "step must be"),
])
def test_make_geometry_refusals(source, material, options, match):
    with pytest.raises(SceneError, match=match):
        build_sph.make_geometry(source, material, Placement(), resolution=0.05, sampler="grid", seed=0,
                                options=options)


def test_make_geometry_refuses_a_bad_resolution():
    with pytest.raises(SceneError, match="resolution"):
        build_sph.make_geometry(("shape", Box((0.2, 0.2, 0.2))), SphLiquid(), Placement(), resolution=-1.0,
                                sampler="grid", seed=0, options={})


# ------------------------------------------------------------------------------------------- standalone

def test_config_sizes():
    body = _body()
    built = build_sph.build([body], _context(FLOOR))
    assert isinstance(built, Built) and not built.coupled and built.warmup
    config, _ = _sph(built)
    assert config.nparticle == 64
    assert config.nparam == 2
    # five faces of the box; the floor plane lies on the box floor and adds nothing
    assert config.nboundary == 5 * FACE
    assert config.nwall == 1
    assert config.nboundary_pair == 64 * 5 * FACE
    assert config.capacity == min(64 * 63 // 2, 64 * 64)
    assert config.cell_size == pytest.approx(2.0 * SPACING)
    assert config.origin == pytest.approx(DOMAIN[0])
    assert config.viscosity == 0.0


def test_particle_mass_force_and_inputs():
    material = SphLiquid(rest_density=1000.0, stiffness=50.0, viscosity=2e-3)
    body = _body(material=material, velocity=(0.5, 0.0, -0.25))
    _, state = _sph(build_sph.build([body], _context(FLOOR)))
    mass = 1000.0 * SPACING ** 3
    assert state.pos.shape == (2, 64, 3) and state.pos.dtype == np.float32
    np.testing.assert_allclose(state.mass, mass, rtol=1e-6)
    np.testing.assert_allclose(state.external_force, np.broadcast_to((0.0, 0.0, -9.81 * mass), (2, 64, 3)),
                               rtol=1e-6)
    np.testing.assert_allclose(state.pos, np.broadcast_to(body.geometry.points, (2, 64, 3)), atol=1e-7)
    np.testing.assert_allclose(state.vel, np.broadcast_to((0.5, 0.0, -0.25), (2, 64, 3)))
    np.testing.assert_allclose(state.material_params[..., 0], 1000.0)
    np.testing.assert_allclose(state.material_params[..., 1], 50.0)
    np.testing.assert_allclose(state.support, 2.0 * SPACING, rtol=1e-6)
    np.testing.assert_allclose(state.dt, 0.001, rtol=1e-6)
    assert state.valid.all()


def test_boundary_samples_and_pairs():
    config, state = _sph(build_sph.build([_body()], _context(FLOOR)))
    nboundary = config.nboundary
    lower, upper = (np.asarray(corner, dtype=np.float32) for corner in DOMAIN)
    samples = state.boundary_pos[0]
    assert state.boundary_valid.all()
    assert (state.wall_id == 0).all()
    np.testing.assert_allclose(state.wall_center, 0.0)
    np.testing.assert_allclose(state.boundary_mass, 1000.0 * SPACING ** 3, rtol=1e-5)
    on_face = np.isclose(samples, lower, atol=1e-6) | np.isclose(samples, upper, atol=1e-6)
    assert on_face.any(axis=1).all()
    assert not np.isclose(samples[:, 2], upper[2], atol=1e-6).any()      # the top is open
    assert np.isclose(samples[:, 2], lower[2], atol=1e-6).sum() == FACE  # one floor layer, no doubles
    pairs = state.boundary_pair[0]
    assert pairs.shape == (64 * nboundary, 2) and state.boundary_pair_valid.all()
    assert (pairs[:, 0] >= 0).all() and (pairs[:, 0] < 64).all()
    assert (pairs[:, 1] >= 0).all() and (pairs[:, 1] < nboundary).all()
    flat = pairs[:, 0].astype(np.int64) * nboundary + pairs[:, 1]
    np.testing.assert_array_equal(np.sort(flat), np.arange(64 * nboundary))
    np.testing.assert_array_equal(state.boundary_pair[1], pairs)


def test_walls_none_keeps_the_floor_plane():
    config, state = _sph(build_sph.build([_body(options={"walls": "none"})], _context(FLOOR)))
    assert config.nboundary == FACE
    np.testing.assert_allclose(state.boundary_pos[..., 2], 0.0, atol=1e-7)


def test_no_walls_and_no_geometry_gives_no_samples():
    config, _ = _sph(build_sph.build([_body(options={"walls": "none"})], _context(EMPTY)))
    assert (config.nboundary, config.nwall, config.nboundary_pair) == (0, 0, 0)


def test_default_domain_holds_the_body():
    body = _body(domain=None)
    config, state = _sph(build_sph.build([body], _context(EMPTY)))
    origin = np.asarray(config.origin)
    assert (body.geometry.points > origin).all()
    assert state.boundary_pos[0, :, 2].min() == pytest.approx(origin[2], abs=1e-6)


def test_two_bodies_share_one_config():
    first = _body("left", 0, SphLiquid(stiffness=10.0), pos=(-0.15, 0.0, 0.2))
    second = _body("right", 1, SphLiquid(rest_density=900.0, stiffness=20.0), pos=(0.15, 0.0, 0.2))
    built = build_sph.build([second, first], _context(EMPTY))
    config, state = _sph(built)
    assert config.nparticle == 128
    left, right = built.views["left"], built.views["right"]
    assert isinstance(left, SliceView) and left.topic == "sph" and left.write == "solver"
    assert (left.position_field, left.velocity_field) == ("pos", "vel")
    np.testing.assert_array_equal(left.index[:, -1], np.arange(64))
    np.testing.assert_array_equal(right.index[:, -1], np.arange(64, 128))
    np.testing.assert_allclose(state.material_params[:, :64, 1], 10.0)
    np.testing.assert_allclose(state.material_params[:, 64:], np.broadcast_to((900.0, 20.0), (2, 64, 2)))
    np.testing.assert_allclose(state.mass[:, 64:], 900.0 * SPACING ** 3, rtol=1e-6)
    np.testing.assert_array_equal(state.material_id[0], np.repeat([0, 1], 64))
    np.testing.assert_allclose(state.boundary_mass, 1000.0 * SPACING ** 3, rtol=1e-5)


def test_viscosity_disagreement_is_refused():
    first = _body("a", 0, SphLiquid(viscosity=0.0), pos=(-0.15, 0.0, 0.2))
    second = _body("b", 1, SphLiquid(viscosity=1e-3), pos=(0.15, 0.0, 0.2))
    with pytest.raises(SceneError, match="viscosity"):
        build_sph.build([first, second], _context(EMPTY))


def test_smoothing_disagreement_is_refused():
    first = _body("a", 0, pos=(-0.15, 0.0, 0.2))
    second = _body("b", 1, pos=(0.15, 0.0, 0.2), options={"smoothing": 3.0})
    with pytest.raises(SceneError, match="smoothing"):
        build_sph.build([first, second], _context(EMPTY))


def test_step_disagreement_is_refused():
    first = _body("a", 0, pos=(-0.15, 0.0, 0.2))
    second = _body("b", 1, pos=(0.15, 0.0, 0.2), options={"step": "cell-sorted"})
    with pytest.raises(SceneError, match="disagree on step"):
        build_sph.build([first, second], _context(EMPTY))


def test_pinned_particles_are_refused():
    body = _body(pin=np.ones(64, dtype=bool))
    with pytest.raises(SceneError, match="cannot be pinned"):
        build_sph.build([body], _context(EMPTY))


def test_particles_outside_the_domain_are_refused():
    body = _body(domain=((-0.3, -0.3, 0.15), (0.3, 0.3, 0.6)))
    with pytest.raises(SceneError, match="outside the domain"):
        build_sph.build([body], _context(EMPTY))


def test_many_boundary_pairs_warn():
    body = _body(resolution=0.02)
    with pytest.warns(UserWarning, match="boundary pairs"):
        config, _ = _sph(build_sph.build([body], _context(EMPTY, nenv=1)))
    assert config.nboundary_pair > 1_000_000


def test_cpu_step_keeps_the_liquid_in_the_box():
    body = _body(material=SphLiquid(stiffness=1.0), pos=(0.0, 0.0, 0.1))
    context = _context(FLOOR)
    built = build_sph.build([body], context)
    view = built.views["water"]
    sim = ns.Sim(context.mjmodel, nenv=2, device="cpu", options=built.options)
    ids = np.arange(2)
    np.testing.assert_allclose(view.positions(sim, ids), np.broadcast_to(body.geometry.points, (2, 64, 3)),
                               atol=1e-7)
    sim.step(10)
    positions = view.positions(sim, ids)
    assert positions.shape == (2, 64, 3) and np.isfinite(positions).all()
    assert (positions >= np.asarray(DOMAIN[0])).all() and (positions <= np.asarray(DOMAIN[1])).all()
    assert not np.allclose(positions, body.geometry.points)
    view.set_velocities(sim, np.zeros((2, 64, 3), np.float32), ids)
    np.testing.assert_array_equal(view.velocities(sim, ids), 0.0)


# ------------------------------------------------------------------------------------------- coupled

def test_mixed_coupling_is_refused():
    first = _body("a", 0, pos=(-0.15, 0.0, 0.2))
    second = _body("b", 1, pos=(0.15, 0.0, 0.2), couple="all")
    with pytest.raises(SceneError, match="do not couple"):
        build_sph.build([first, second], _context(BALL))


@pytest.mark.parametrize("xml, match", [
    (CAMERA, "mocap bodies 'eye'"),
    (HINGED, "bodies 'hand' are not a direct child of the world"),
    (TOUCHING, "rigid geoms can touch each other"),
    (RK4, "the integrator is 'rk4'"),
])
def test_coupled_refusals_list_what_the_link_needs(xml, match):
    with pytest.raises(SceneError, match=match) as error:
        build_sph.build([_body(couple="all")], _context(xml))
    assert "the Euler integrator" in str(error.value)
    assert "couple=None" in str(error.value)


def test_coupled_build():
    context = _context(BALL, roots={"ball": ("ball",)})
    built = build_sph.build([_body(couple=("ball",))], context)
    assert built.coupled
    options, = built.options
    assert options.topic == "coupling"
    link, = options.links
    assert link.pair == ("sph", "rigid")
    assert set(link.arrays) == {"config", "initial", "boundary_local", "wall_body_id"}
    config, state = link.arrays["config"], link.arrays["initial"]
    ball = next(geom for geom in context.rigid.geoms if geom.name == "ball")
    nball = len(rigid_surfaces.sample_geom(ball, SPACING)[0])
    assert config.nboundary == 5 * FACE + nball
    assert config.nwall == 2
    owners = link.arrays["wall_body_id"]
    assert owners.dtype == np.int32
    np.testing.assert_array_equal(owners, [[0, ball.body]] * 2)
    np.testing.assert_array_equal(state.wall_id[0], np.repeat([0, 1], [5 * FACE, nball]))
    local = link.arrays["boundary_local"]
    assert local.shape == (2, config.nboundary, 3) and local.dtype == np.float32
    np.testing.assert_array_equal(local[:, :5 * FACE], state.boundary_pos[:, :5 * FACE])
    np.testing.assert_allclose(np.linalg.norm(local[:, 5 * FACE:], axis=-1), 0.05, atol=1e-6)
    np.testing.assert_allclose(state.wall_center[:, 1], np.broadcast_to((0.0, 0.0, 0.45), (2, 3)), atol=1e-7)
    np.testing.assert_allclose(state.dt, 0.001, rtol=1e-6)
    view = built.views["water"]
    assert view.topic == "coupling" and view.write == "solver"


def test_coupled_cpu_step():
    context = _context(BALL, roots={"ball": ("ball",)})
    built = build_sph.build([_body(material=SphLiquid(stiffness=1.0), pos=(0.0, 0.0, 0.1), couple="all")],
                            context)
    sim = ns.Sim(context.mjmodel, nenv=2, device="cpu", options=built.options)
    sim.step()
    positions = built.views["water"].positions(sim, np.arange(2))
    assert positions.shape == (2, 64, 3) and np.isfinite(positions).all()
    assert np.isfinite(sim.read("qpos")["qpos"]).all()


# ------------------------------------------------------------------------------------------- device fit

PARTITION = 212_984                        # bytes of one SBUF partition (runtime.conv.CAPACITY)
SMALL_COLUMN = (0.04, 0.04, 0.04)          # the device scene of examples/sph/liquid_in_box.py
SMALL_BOX = ((-0.05, -0.02, 0.0), (0.05, 0.02, 0.06))
LARGEST = {"sim": 32, "trn": 31}           # most particles of a scene with no boundary samples per device


def _small_example_body():
    options = dict(build_sph.OPTIONS)
    pos = (SMALL_BOX[0][0] + SMALL_COLUMN[0] / 2, 0.0, SMALL_COLUMN[2] / 2)
    geometry = build_sph.make_geometry(("shape", Box(SMALL_COLUMN)), SphLiquid(), Placement(pos=pos),
                                       resolution=0.02, sampler="grid", seed=0, options=options)
    return DeformableBody("sph", "water", 0, geometry, SphLiquid(), velocity=np.zeros(3), couple=None,
                          domain=SMALL_BOX, options=options)


def _small_wide_need(dims):
    """A stand-in for ``build_sph._wide_need`` (which builds the NKI stage kernels): every stage fits."""
    return 1_000, 0


def _need(config, device="sim"):
    return build_sph._device_bytes(config.nparticle, config.nboundary, config.nwall, config.nboundary_pair,
                                   config.capacity, config.nparam, device)


def _points_body(count):
    """``count`` particles on a 0.02 m lattice (4 x 4 per layer) with no container, for the exact bound."""
    index = np.arange(count)
    points = np.stack([index % 4, (index // 4) % 4, index // 16], axis=1) * 0.02 + (-0.03, -0.03, 0.1)
    options = {**build_sph.OPTIONS, "walls": "none"}
    geometry = build_sph.make_geometry(("points", (points, 0.02)), SphLiquid(), Placement(), resolution=None,
                                       sampler=None, seed=0, options=options)
    return DeformableBody("sph", "water", 0, geometry, SphLiquid(), velocity=np.zeros(3), couple=None,
                          domain=DOMAIN, options=options)


def test_partition_matches_the_kernels():
    conv = pytest.importorskip("neuron_sim.runtime.conv")   # imports nki

    assert conv.CAPACITY == PARTITION == build_sph._PARTITION_BYTES


def test_device_bytes_counts_particles_pairs_and_boundary_pairs():
    # (bytes, instructions) of the step kernel of one environment, replayed tile by tile: sph_step_entry on the
    # simulator, sph_resident (the same step behind its packed ports) on trainium
    assert build_sph._device_need(1) == (584, 289)
    assert build_sph._device_need(1, device="trn") == (744, 407)
    # 3 particles (3 pairs), 2 samples, 1 wall, 6 boundary pairs, 3 cell-pair slots
    assert build_sph._device_need(3, 2, 1, 6, 3) == (3_532, 1_319)
    assert build_sph._device_need(3, 2, 1, 6, 3, device="trn") == (4_328, 1_448)
    # no boundary, every pair a cell-pair slot: the bound lies between 32 and 33 particles on the simulator and
    # between 31 and 32 on trainium
    assert build_sph._device_need(31, 0, 0, 0, 465) == (195_588, 475_345)
    assert build_sph._device_need(32, 0, 0, 0, 496) == (210_084, 537_688)
    assert build_sph._device_need(33, 0, 0, 0, 528) == (225_224, 606_072)
    assert build_sph._device_bytes(31, 0, 0, 0, 465, device="trn") == 208_936
    assert build_sph._device_bytes(32, 0, 0, 0, 496, device="trn") == 224_120
    assert build_sph._device_bytes(10, 50, 1, 500) < build_sph._device_bytes(11, 50, 1, 550)
    assert build_sph._device_bytes(10, 50, 1, 500) < build_sph._device_bytes(10, 60, 1, 600)
    assert build_sph._device_bytes(10, 50, 1, 500) < build_sph._device_bytes(10, 50, 1, 500, device="trn")


@pytest.mark.parametrize("device", ["sim", "trn"])
def test_largest_fit_is_the_exact_bound(device):
    largest = LARGEST[device]
    assert build_sph._largest_fit(0, 2.0, device) == largest
    assert build_sph._device_bytes(largest, 0, 0, 0, build_sph._capacity(largest, 2.0), device=device) <= PARTITION
    assert build_sph._device_bytes(largest + 1, 0, 0, 0, build_sph._capacity(largest + 1, 2.0),
                                   device=device) > PARTITION
    # with a container of 66 or 52 samples (one wall)
    assert build_sph._largest_fit(66, 2.0, device, 1) == {"sim": 13, "trn": 12}[device]
    assert build_sph._largest_fit(52, 2.0, device, 1) == {"sim": 15, "trn": 14}[device]


@pytest.mark.parametrize("device", ["sim", "trn"])
def test_device_builds_the_largest_scene_and_sorts_one_particle_more(device, monkeypatch):
    """The largest all-pairs scene keeps today's Config; one particle more takes the cell-sorted step."""
    monkeypatch.setattr(build_sph, "_wide_need", _small_wide_need)
    largest = LARGEST[device]
    config, _ = _sph(build_sph.build([_points_body(largest)], _context(EMPTY, device=device)))
    assert isinstance(config, ns.sph.Config) and (config.nparticle, config.nboundary) == (largest, 0)
    assert _need(config, device) <= PARTITION
    config, state = _sph(build_sph.build([_points_body(largest + 1)], _context(EMPTY, device=device)))
    assert isinstance(config, ns.sph.SortedConfig) and (config.nparticle, config.nboundary) == (largest + 1, 0)
    assert state.pos.shape == (2, largest + 1, 3)
    config, _ = _sph(build_sph.build([_points_body(largest + 1)], _context(EMPTY)))   # the reference path
    assert isinstance(config, ns.sph.Config)


def test_device_sorts_a_scene_over_the_instruction_limit(monkeypatch):
    """Over the instruction limit of the all-pairs kernel an uncoupled scene takes the cell-sorted step."""
    monkeypatch.setattr(build_sph, "_wide_need", _small_wide_need)
    body = _body(size=0.15, options={"walls": "none"})                      # 27 particles
    config, _ = _sph(build_sph.build([body], _context(EMPTY, device="sim")))
    assert isinstance(config, ns.sph.Config)
    need, instructions = build_sph._device_need(config.nparticle, config.nboundary, config.nwall,
                                                config.nboundary_pair, config.capacity, config.nparam)
    assert need <= PARTITION and instructions <= build_sph._INSTRUCTION_LIMIT
    monkeypatch.setattr(build_sph, "_INSTRUCTION_LIMIT", instructions - 1)
    config, _ = _sph(build_sph.build([body], _context(EMPTY, device="sim")))
    assert isinstance(config, ns.sph.SortedConfig) and config.nparticle == 27


@pytest.mark.parametrize("device, name", [("sim", "simulator"), ("trn", "trainium")])
def test_device_refuses_a_scene_that_cannot_fit(device, name):
    """A coupled scene keeps the all-pairs step (the link runs on it), so one too large for it is refused."""
    built = build_sph.build([_body(couple=("ball",))], _context(BALL, roots={"ball": ("ball",)}))
    config = built.options[0].links[0].arrays["config"]
    need = _need(config, device)
    assert need > PARTITION
    with pytest.raises(SceneError, match="one SBUF partition") as error:
        build_sph.build([_body(couple=("ball",))], _context(BALL, device=device, roots={"ball": ("ball",)}))
    message = str(error.value)
    assert "does not run with the sph-rigid link" in message
    assert f"on device {name!r}" in message
    assert "212,984 bytes" in message
    assert f"this scene needs {need:,} bytes per environment" in message
    assert f"{config.nparticle:,} particles ({config.nparticle * (config.nparticle - 1) // 2:,} particle pairs)" \
        in message
    assert f"{config.nboundary:,} boundary samples ({config.nboundary_pair:,} boundary pairs)" in message
    here = build_sph._largest_fit(config.nboundary, 2.0, device, config.nwall)
    alone = build_sph._largest_fit(0, 2.0, device)
    assert alone == LARGEST[device]
    assert f"at most {here:,} particles can fit; with no boundary samples at most {alone:,}" in message
    assert "walls='none'" in message and "coarser resolution=" in message and "device 'cpu'" in message


def test_device_sorted_path_keeps_no_boundary_pairs_to_warn_about(recwarn, monkeypatch):
    monkeypatch.setattr(build_sph, "_wide_need", _small_wide_need)
    config, _ = _sph(build_sph.build([_body(resolution=0.02)], _context(EMPTY, nenv=1, device="sim")))
    assert isinstance(config, ns.sph.SortedConfig) and config.nparticle == 1000
    assert not [warning for warning in recwarn if "boundary pairs" in str(warning.message)]


def test_device_refuses_a_coupled_scene_that_cannot_fit():
    context = _context(BALL, device="sim", roots={"ball": ("ball",)})
    with pytest.raises(SceneError, match="one SBUF partition"):
        build_sph.build([_body(couple=("ball",))], context)


def test_cpu_keeps_building_a_scene_too_large_for_a_device():
    config, _ = _sph(build_sph.build([_body()], _context(FLOOR, device="reference")))
    assert _need(config) > PARTITION
    assert config.nboundary_pair == 64 * 5 * FACE


def test_device_builds_a_scene_that_fits(monkeypatch):
    monkeypatch.setattr(build_sph, "_wide_need", _small_wide_need)
    body = _body(size=0.15, options={"walls": "none"})
    config, state = _sph(build_sph.build([body], _context(EMPTY, device="sim")))
    assert isinstance(config, ns.sph.Config)
    assert (config.nparticle, config.nboundary, config.nboundary_pair) == (27, 0, 0)
    assert _need(config) <= PARTITION
    assert state.pos.shape == (2, 27, 3)
    config, _ = _sph(build_sph.build([_body(options={"walls": "none"})], _context(EMPTY, device="sim")))
    assert isinstance(config, ns.sph.SortedConfig) and config.nparticle == 64   # 64 particles pass the bound


@pytest.mark.parametrize("device", ["sim", "trn"])
def test_the_device_scene_of_the_example_fits(device):
    config, _ = _sph(build_sph.build([_small_example_body()], _context(EMPTY, device=device)))
    assert (config.nparticle, config.nboundary, config.nwall) == (8, 52, 1)
    assert config.nboundary_pair == 8 * 52
    # the docstring of examples/sph/liquid_in_box.py quotes these sizes; they leave room under the partition
    assert _need(config, device) == {"sim": 98_940, "trn": 107_228}[device]
    assert _need(config, device) < 0.55 * PARTITION


def _kernel_need(config, device):
    """(bytes, instructions) the kernel build counts: ``sbuf_estimate`` and every non-DMA instruction."""
    if device == "sim":
        kernel = pytest.importorskip("neuron_sim.sph.core.sph_step_entry")._leaf(config, 1)
    else:
        leaf, = pytest.importorskip("neuron_sim.sph.core.sph_resident").build(config).steps
        kernel = leaf.kernel
    return kernel.sbuf_estimate, sum(count for name, count in kernel.instructions.items() if name != "DMA")


@pytest.mark.simulator
@pytest.mark.parametrize("device", ["sim", "trn"])
def test_device_need_is_what_the_kernel_build_counts(device):
    scenes = [([_small_example_body()], EMPTY), ([_points_body(LARGEST[device])], EMPTY),
              ([_body(size=0.15, options={"walls": "none"})], EMPTY), ([_points_body(5)], EMPTY)]
    for bodies, xml in scenes:
        config, _ = _sph(build_sph.build(bodies, _context(xml, device=device)))
        need = build_sph._device_need(config.nparticle, config.nboundary, config.nwall, config.nboundary_pair,
                                      config.capacity, config.nparam, device)
        assert need == _kernel_need(config, device), config


# ------------------------------------------------------------------------------------------- cell-sorted path

def test_sorted_dimensions_of_a_scene():
    """Sizes of the cell-sorted path (docs/design/device-scene-size.md, section 5.10): every sample a boundary
    particle, cells as wide as support plus skin over the domain box, lists sized for that radius."""
    from neuron_sim.sph.core.sph_sorted_step import static as sorted_step

    dims = build_sph._sorted_dimensions(1000, 500, 1, *DOMAIN, 2 * SPACING, SPACING)
    radius = 2 * SPACING + build_sph._SORTED_SKIN * SPACING
    assert (dims.nparticle, dims.nboundary, dims.nslot, dims.nwall) == (1000, 500, 1500, 1)
    assert dims.cell_size == pytest.approx(radius * (1 + sorted_step.CELL_MARGIN))
    assert dims.grid_shape == (5, 5, 5) and dims.origin == DOMAIN[0]
    assert dims.neighbors == sorted_step.neighbor_width(radius / SPACING) == 104
    assert not dims.pair_outputs
    assert build_sph._sorted_dimensions(1, 0, 0, *DOMAIN, 2 * SPACING, SPACING, True).pair_outputs


def test_sorted_bytes_count_every_field():
    dims = build_sph._sorted_dimensions(1000, 500, 1, *DOMAIN, 2 * SPACING, SPACING)
    # per slot: 10 vectors, 6 scalars, 2 material channels, 4 flags, 5 integers and the list; per environment: the
    # 126 cell starts, 7 scalars and 5 vectors per wall
    assert build_sph._sorted_bytes(dims) == 4 * (1500 * (47 + 104) + 126 + 7 + 15)
    paired = build_sph._sorted_dimensions(1000, 500, 1, *DOMAIN, 2 * SPACING, SPACING, pair_outputs=True)
    assert build_sph._sorted_bytes(paired) == build_sph._sorted_bytes(dims) + 4 * 1500 * 7 * 104


def test_pair_state_bytes_count_every_field_of_the_state():
    config, state = _sph(build_sph.build([_body()], _context(FLOOR, nenv=1)))
    arrays = [getattr(state, item.name) for item in dataclasses.fields(state) if item.name not in ("nenv", "dtype")]
    assert build_sph._pair_state_bytes(config.nparticle, config.nboundary, config.nwall, config.nboundary_pair,
                                       config.capacity, config.nparam, 4) == sum(array.nbytes for array in arrays)


def test_path_choice(monkeypatch):
    """Which step a scene takes (docs/design/device-scene-size.md, section 5.12): today's while it fits."""
    path, pairs, cells = build_sph._path, build_sph._ALL_PAIRS, build_sph._SORTED
    small = (432, 1390, 1, 432 * 1390, build_sph._capacity(432, 2.0))         # the cpu scene of the example
    large = (60_000, 15_500, 1, 60_000 * 15_500, build_sph._capacity(60_000, 2.0))
    assert path("reference", False, *small) == pairs
    assert path("reference", False, *large) == cells
    assert path("reference", True, *large) == pairs                        # the link runs on the all-pairs step
    for device in ("sim", "trn"):
        largest = LARGEST[device]
        assert path(device, False, largest, 0, 0, 0, build_sph._capacity(largest, 2.0)) == pairs
        assert path(device, False, largest + 1, 0, 0, 0, build_sph._capacity(largest + 1, 2.0)) == cells
        assert path(device, True, largest + 1, 0, 0, 0, build_sph._capacity(largest + 1, 2.0)) == pairs
        assert path(device, False, *small) == cells
    # cpu: the exact bound is the host bytes of the all-pairs state
    need = build_sph._pair_state_bytes(*small)
    monkeypatch.setattr(build_sph, "_HOST_PAIR_BYTES", need)
    assert path("reference", False, *small) == pairs
    monkeypatch.setattr(build_sph, "_HOST_PAIR_BYTES", need - 1)
    assert path("reference", False, *small) == cells


def test_path_bound_depends_on_the_real_dtype():
    """The cpu bound is in bytes: float64 reals make each pair larger, so the switch comes at fewer particles."""
    path, pairs, cells = build_sph._path, build_sph._ALL_PAIRS, build_sph._SORTED

    def sizes(count):
        return count, 0, 0, 0, build_sph._capacity(count, 2.0)

    assert path("reference", False, *sizes(2_500)) == pairs
    assert path("reference", False, *sizes(2_500), 8) == cells
    assert path("reference", False, *sizes(2_000), 8) == pairs
    assert path("reference", False, *sizes(3_000)) == cells
    assert build_sph._pair_state_bytes(*sizes(2_500), 2, 8) > build_sph._pair_state_bytes(*sizes(2_500), 2, 4)


def test_cpu_switch_to_the_sorted_step_warns(monkeypatch):
    """With step=None a cpu scene past the host bound takes the cell-sorted step and says so."""
    monkeypatch.setattr(build_sph, "_HOST_PAIR_BYTES", 0)
    with pytest.warns(UserWarning, match="runs on the cell-sorted step") as record:
        config, _ = _sph(build_sph.build([_body()], _context(FLOOR)))
    assert isinstance(config, ns.sph.SortedConfig)
    message = str(record[0].message)
    assert "step='all-pairs'" in message and "queries and tools do not run" in message
    assert "4-byte reals" in message


def test_step_option_forces_either_step(recwarn, monkeypatch):
    monkeypatch.setattr(build_sph, "_wide_need", _small_wide_need)
    monkeypatch.setattr(build_sph, "_HOST_PAIR_BYTES", 0)
    # cpu past the bound: step='all-pairs' keeps today's Config and does not warn
    config, _ = _sph(build_sph.build([_body(options={"step": "all-pairs"})], _context(FLOOR)))
    assert isinstance(config, ns.sph.Config)
    assert not [warning for warning in recwarn if "cell-sorted" in str(warning.message)]
    monkeypatch.setattr(build_sph, "_HOST_PAIR_BYTES", 256 * 1024 ** 2)
    # a small scene: step='cell-sorted' takes the cell-sorted step on cpu and on the simulator, without a warning
    small = {"walls": "none", "step": "cell-sorted"}
    config, _ = _sph(build_sph.build([_body(size=0.15, options=small)], _context(EMPTY)))
    assert isinstance(config, ns.sph.SortedConfig) and config.nparticle == 27
    config, _ = _sph(build_sph.build([_body(size=0.15, options=small)], _context(EMPTY, device="sim")))
    assert isinstance(config, ns.sph.SortedConfig) and config.nparticle == 27
    assert not [warning for warning in recwarn if "cell-sorted" in str(warning.message)]
    # a scene too large for the device's all-pairs kernel: step='all-pairs' is refused with the numbers
    with pytest.raises(SceneError, match="one SBUF partition") as error:
        build_sph.build([_body(options={"walls": "none", "step": "all-pairs"})], _context(EMPTY, device="sim"))
    assert "step=None" in str(error.value)


def test_cell_sorted_step_with_couple_is_refused():
    body = _body(couple=("ball",), options={"step": "cell-sorted"})
    with pytest.raises(SceneError, match="step='cell-sorted' does not run with the sph-rigid link"):
        build_sph.build([body], _context(BALL, roots={"ball": ("ball",)}))


def test_sorted_build_fills_the_state_as_the_all_pairs_build(monkeypatch):
    """The same scene on both paths: the particles, their inputs and the boundary samples agree exactly."""
    monkeypatch.setattr(build_sph, "_wide_need", _small_wide_need)
    pairs_config, pairs = _sph(build_sph.build([_body()], _context(FLOOR)))
    built = build_sph.build([_body()], _context(FLOOR, device="sim"))
    config, state = _sph(built)
    assert isinstance(pairs_config, ns.sph.Config) and isinstance(config, ns.sph.SortedConfig)
    lower, upper = build_sph._domain([_body()], 2 * SPACING)
    dims = build_sph._sorted_dimensions(64, 5 * FACE, 1, lower, upper, 2 * SPACING, SPACING)
    for name in ("nparticle", "nboundary", "nwall", "neighbors", "grid_shape", "origin", "cell_size", "nparam"):
        assert getattr(config, name) == getattr(dims, name), name
    assert config.viscosity == pairs_config.viscosity
    for name in ("pos", "vel", "mass", "material_params", "valid", "external_force", "boundary_pos", "boundary_mass",
                 "boundary_valid", "wall_center", "dt", "support"):
        np.testing.assert_array_equal(getattr(state, name), getattr(pairs, name), err_msg=name)
    np.testing.assert_array_equal(state.wall_id, pairs.wall_id.astype(np.int32))
    assert state.wall_id.dtype == np.int32
    np.testing.assert_allclose(state.skin, build_sph._SORTED_SKIN * SPACING, rtol=1e-6)
    view = built.views["water"]
    assert (view.topic, view.write) == ("sph", "solver")


def test_sorted_build_refuses_what_the_device_cannot_hold(monkeypatch):
    monkeypatch.setattr(build_sph, "_wide_need", _small_wide_need)
    body = _body(options={"walls": "none"})                                 # 64 particles: the cell-sorted step
    config, _ = _sph(build_sph.build([body], _context(EMPTY, device="trn")))
    per_env = build_sph._sorted_bytes(config) + build_sph._wide_scratch_bytes(config)
    # HBM: exactly the environments that fit, and the message says how many
    monkeypatch.setattr(build_sph, "_HBM_BYTES", 2 * per_env)
    build_sph.build([body], _context(EMPTY, nenv=2, device="trn"))
    with pytest.raises(SceneError, match="device memory") as error:
        build_sph.build([body], _context(EMPTY, nenv=3, device="trn"))
    assert f"{per_env:,} bytes" in str(error.value) and "At most 2 environments" in str(error.value)
    monkeypatch.setattr(build_sph, "_HBM_BYTES", 12 * 1024 ** 3)
    # one SBUF partition per stage kernel: counted bytes over it, or the kernel build refusing
    monkeypatch.setattr(build_sph, "_wide_need", lambda dims: (PARTITION + 1, 0))
    with pytest.raises(SceneError, match=f"needs {PARTITION + 1:,} bytes in each SBUF partition"):
        build_sph.build([body], _context(EMPTY, device="sim"))

    def refuse(dims):
        raise ValueError("300000 bytes/partition exceeds 212984")

    monkeypatch.setattr(build_sph, "_wide_need", refuse)
    with pytest.raises(SceneError, match="300000 bytes/partition exceeds 212984"):
        build_sph.build([body], _context(EMPTY, device="sim"))
    build_sph.build([body], _context(EMPTY))                                  # cpu: all-pairs, no device wall


def test_sorted_build_refuses_a_grid_beyond_the_exact_keys(monkeypatch):
    monkeypatch.setattr(build_sph, "_wide_need", _small_wide_need)
    domain = ((-60.0, -60.0, 0.0), (60.0, 60.0, 60.0))                       # (120 / 0.125)^2 x 480 cells
    body = _body(options={"walls": "none"}, domain=domain)
    with pytest.raises(SceneError, match="the cell-sorted SPH step cannot hold this scene"):
        build_sph.build([body], _context(EMPTY, device="sim"))


def test_sorted_build_on_a_device_refuses_particles_of_different_mass(monkeypatch):
    monkeypatch.setattr(build_sph, "_wide_need", _small_wide_need)
    bodies = [_body("coarse", 0, pos=(-0.15, 0.0, 0.2), size=0.1, options={"walls": "none"}),
              _body("fine", 1, pos=(0.15, 0.0, 0.2), size=0.1, resolution=0.025, options={"walls": "none"})]
    with pytest.raises(SceneError, match="same particle mass"):
        build_sph.build(bodies, _context(FLOOR, device="sim"))
    config, _ = _sph(build_sph.build(bodies, _context(FLOOR)))              # cpu takes any force
    assert config.nparticle == 8 + 64


def test_sorted_build_on_a_device_refuses_poisson_bodies_of_one_material_and_resolution(monkeypatch):
    """One material and one resolution are not enough: a Poisson body's particle volume is its shape's volume over
    its particle count, so two such bodies of different size have different particle masses."""
    monkeypatch.setattr(build_sph, "_wide_need", _small_wide_need)
    options = {**build_sph.OPTIONS, "walls": "none", "step": "cell-sorted"}
    bodies = []
    for index, (name, x, size) in enumerate((("left", -0.15, 0.1), ("right", 0.15, 0.14))):
        geometry = build_sph.make_geometry(("shape", Box((size, size, size))), SphLiquid(),
                                           Placement(pos=(x, 0.0, 0.2)), resolution=0.025, sampler="poisson",
                                           seed=0, options=options)
        bodies.append(DeformableBody("sph", name, index, geometry, SphLiquid(), velocity=np.zeros(3),
                                     couple=None, domain=DOMAIN, options=options))
    volumes = [float(np.asarray(body.geometry.volume)[0]) for body in bodies]
    assert volumes[0] != volumes[1]
    with pytest.raises(SceneError, match="same volume per particle"):
        build_sph.build(bodies, _context(FLOOR, device="sim"))
    config, _ = _sph(build_sph.build(bodies, _context(FLOOR)))              # cpu takes any force
    assert isinstance(config, ns.sph.SortedConfig)


def test_sorted_sources_hold_the_initial_state_with_a_margin(monkeypatch):
    """``Config.sources``: None while the stage kernels' default holds twice the candidate blocks the initial state
    needs, else twice that, at most every block (and ``MAX_SOURCES``)."""
    from neuron_sim.sph.core.sph_sorted_step import reference as sorted_reference
    from neuron_sim.sph.core.sph_sorted_step import static as sorted_step
    from neuron_sim.sph.core.sph_wide_step import static as wide

    lower, upper = (0.0, 0.0, 0.0), (2.0, 1.0, 0.5)
    lattice = np.indices((40, 20, 5)).reshape(3, -1).T                         # 4,000 particles: 32 blocks of 128
    dims = build_sph._sorted_dimensions(len(lattice), 0, 0, lower, upper, 2 * SPACING, SPACING)
    config = ns.sph.SortedConfig(**{item.name: getattr(dims, item.name) for item in dataclasses.fields(dims)})
    state = ns.sph.sorted_state(config, 2)
    state.pos[:] = SPACING * (lattice + 0.5)
    lay = wide.layout(config)
    assert (lay.rows, lay.sources) == (32, wide.DEFAULT_SOURCES)
    # the real count of the initial state, from the host model of the ranges kernel
    slots = sorted_step.merge(state.pos[:1], state.vel[:1], state.mass[:1], state.valid[:1])
    _, key = sorted_step.sort(sorted_step.keys(slots["pos"], sorted_reference.active(slots), config))
    need = wide.sources_needed(lay, key[0])
    want = min(lay.rows, 2 * need)
    assert build_sph._sorted_sources(config, state) == (want if want > lay.sources else None)
    # the rule: the default while it holds twice the need, then twice the need, capped at every block
    for count, expected in ((10, None), (13, None), (14, 28), (20, 32), (90, 32)):
        monkeypatch.setattr(wide, "sources_needed", lambda lay, key, count=count: count)
        assert build_sph._sorted_sources(config, state) == expected, count
    few = dataclasses.replace(config, nparticle=27 * 128)                      # every block is a candidate already
    assert build_sph._sorted_sources(few, ns.sph.sorted_state(few, 1)) is None


def _sorted_scene(monkeypatch, device, nenv=2, resolution=0.025):
    """A 0.2 m block of liquid in the box on the cell-sorted path on ``device`` (``step="cell-sorted"``)."""
    body = _body(material=SphLiquid(stiffness=1.0), pos=(0.0, 0.0, 0.1), resolution=resolution,
                 options={"step": "cell-sorted"})
    context = _context(FLOOR, nenv=nenv, device=device)
    built = build_sph.build([body], context)
    assert isinstance(built.options[0].config, ns.sph.SortedConfig)
    return body, context, built


def test_cpu_sorted_step_keeps_the_liquid_in_the_box(monkeypatch):
    body, context, built = _sorted_scene(monkeypatch, "reference", resolution=SPACING)
    view = built.views["water"]
    sim = ns.Sim(context.mjmodel, nenv=2, device="cpu", options=built.options)
    ids = np.arange(2)
    np.testing.assert_allclose(view.positions(sim, ids), np.broadcast_to(body.geometry.points, (2, 64, 3)),
                               atol=1e-7)
    sim.step(10)
    positions = view.positions(sim, ids)
    assert positions.shape == (2, 64, 3) and np.isfinite(positions).all()
    assert (positions >= np.asarray(DOMAIN[0])).all() and (positions <= np.asarray(DOMAIN[1])).all()
    assert not np.allclose(positions, body.geometry.points)
    view.set_velocities(sim, np.zeros((2, 64, 3), np.float32), ids)
    np.testing.assert_array_equal(view.velocities(sim, ids), 0.0)


@pytest.mark.simulator
def test_simulator_sorted_step_of_a_large_liquid_matches_cpu(monkeypatch):
    """A liquid far beyond the all-pairs step (512 particles and 2,880 boundary particles, 27 blocks of 128 slots):
    the stage kernels in the simulator against the reference model on cpu, two steps."""
    body, context, built = _sorted_scene(monkeypatch, "sim", nenv=1)
    assert body.count == 512
    view = built.views["water"]
    sims = {device: ns.Sim(context.mjmodel, nenv=1, device=device, options=built.options)
            for device in ("cpu", "simulator")}
    for sim in sims.values():
        sim.step(2)
    ids = np.arange(1)
    cpu, simulator = sims["cpu"], sims["simulator"]
    np.testing.assert_allclose(view.positions(simulator, ids), view.positions(cpu, ids), rtol=0, atol=1e-6)
    np.testing.assert_allclose(view.velocities(simulator, ids), view.velocities(cpu, ids), rtol=1e-5, atol=1e-5)
    reference, kernels = cpu.solver("sph").read(), simulator.solver("sph").read()
    for name in ("order", "key", "start", "neighbor", "count", "degree", "overflow", "rebuild"):
        np.testing.assert_array_equal(kernels[name], reference[name], err_msg=name)
    for name in ("density", "boundary_density"):
        np.testing.assert_allclose(kernels[name], reference[name], rtol=1e-5, atol=1e-5, err_msg=name)
    # pressure = (density - rest) x stiffness (sph_pressure), so it carries the density's error times the stiffness
    # and is held to the density's tolerance through that slope. Against its own size it is not: p ~ 10 next to
    # rho ~ 1000, where one float32 step of density (6.1e-5) is already 6e-6 of the pressure.
    stiffness = reference["material_params"][..., 1]
    bound = stiffness * (1e-5 * np.abs(reference["density"]) + 1e-5)
    error = np.abs(kernels["pressure"].astype(np.float64) - reference["pressure"])
    assert (error <= bound).all(), ("pressure", float((error / bound).max()))
