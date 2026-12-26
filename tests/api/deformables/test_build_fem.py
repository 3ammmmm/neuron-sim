"""FEM builder: the setup tables of the tetrahedral step, geometry sources, refusals, a pinned beam that sags
on the cpu, and nodes attached to a rigid body through the fem-rigid link."""

import warnings
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from neuron_sim.deformables import build_fem, rigid_surfaces
from neuron_sim.deformables.bodies import BuildContext, DeferredOptions, DeformableBody, SliceView
from neuron_sim.deformables.build_fem import fem_mesh, fem_state, fem_tables
from neuron_sim.deformables.materials import FemElastic, FemPlastic, FemViscoelastic, bulk, lame
from neuron_sim.deformables.samplers import TetMesh, tetrahedralize
from neuron_sim.deformables.shapes import Box, Placement, Polyline, Sheet
from neuron_sim.errors import SceneError
from neuron_sim.fem.core import fem_step_state, step_fem
from neuron_sim.runtime import layout
from neuron_sim.sim import Sim

XML = """<mujoco>
  <option timestep="0.001" gravity="0 0 -9.81"/>
  <worldbody>
    <geom name="floor" type="plane" size="2 2 .1"/>
    <body name="crate" pos="0.25 0 0.5">
      <freejoint/>
      <geom name="crate_box" type="box" size=".05 .05 .05" mass="2"/>
    </body>
    <body name="post" pos="1 0 .2">
      <geom name="ball" type="sphere" size=".1"/>
    </body>
  </worldbody>
</mujoco>"""

STILL = """<mujoco>
  <option timestep="0.001"/>
  <worldbody><body name="block" pos="0 0 1"><geom type="box" size=".1 .1 .1"/></body></worldbody>
</mujoco>"""

ROOTS = {"crate": ("crate",)}

MSH = """$MeshFormat
2.2 0 8
$EndMeshFormat
$Nodes
5
1 0 0 0
2 1 0 0
3 0 1 0
4 0 0 1
5 1 1 1
$EndNodes
$Elements
2
1 4 2 0 1 1 2 3 4
2 4 2 0 1 2 3 4 5
$EndElements
"""


@pytest.fixture(scope="module")
def model():
    return mujoco.MjModel.from_xml_string(XML)


def _context(mjmodel, device="reference", nenv=2, dtype=np.float32, roots=None):
    rigid = rigid_surfaces.scan(mjmodel, ROOTS if roots is None else roots)
    return BuildContext(mjmodel, rigid, nenv, device, np.dtype(dtype), float(mjmodel.opt.timestep),
                        np.array(mjmodel.opt.gravity, dtype=np.float64), rigid.integrator)


def _beam(name="beam", index=0, material=None, pin=False, attach=None, pos=(0.0, 0.0, 0.5), velocity=(0, 0, 0)):
    """A 0.4 x 0.1 x 0.1 m beam along x at ``pos``, voxel tetrahedra of 0.05 m (81 nodes, 192 tetrahedra)."""
    material = material or FemElastic(youngs_modulus=2e5)
    geometry = build_fem.make_geometry(("shape", Box((0.4, 0.1, 0.1))), material, Placement(pos=pos),
                                       resolution=0.05, sampler="grid", seed=0, options={})
    x = geometry.points[:, 0]
    pinned = x <= x.min() + 1e-6 if pin else None
    attached = () if attach is None else ((x >= x.max() - 1e-6, attach),)
    return DeformableBody(kind="fem", name=name, index=index, geometry=geometry, material=material,
                          velocity=np.asarray(velocity, dtype=np.float64), pin=pinned, attach=attached)


def _two_tets():
    nodes = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]], dtype=np.float64)
    return nodes, np.array([[0, 1, 2, 3], [1, 2, 3, 4]])


# ------------------------------------------------------------------------------------------------ contract

def test_builder_contract():
    assert build_fem.KIND == "fem"
    assert build_fem.MATERIALS == (FemElastic, FemPlastic, FemViscoelastic)
    assert dict(build_fem.OPTIONS) == {"tetrahedralizer": "voxel"}
    assert build_fem.SOURCES == ("shape", "mesh", "file", "tets")
    assert build_fem.numerics([_beam()], None) == {}


# ------------------------------------------------------------------------------------------------ tables

@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_fem_state_zero_fill_is_the_step_test_expression(dtype):
    mesh = fem_mesh(*_two_tets(), FemElastic(), dtype=dtype)
    data = fem_state(mesh, 3, dtype)
    kinds = dict(real=dtype, int=np.int64, bool=bool)
    for spec in fem_step_state.FIELDS:
        expected = np.full((3, *layout.field_shapes(spec, mesh)[0]), spec.zero, kinds[spec.kind])
        value = getattr(data, spec.name)
        assert value.dtype == expected.dtype, spec.name
        assert_array_equal(value, expected, err_msg=spec.name)
    assert data.nenv == 3 and data.dtype == np.dtype(dtype)


def test_fem_state_copies_fields_and_refuses_unknown_ones():
    mesh = fem_mesh(*_two_tets(), FemElastic())
    data = fem_state(mesh, 2, np.float32, position=mesh.reference, fixed=[True, False, False, False, False],
                     dt=0.01)
    assert_array_equal(data.position, np.broadcast_to(mesh.reference, (2, 5, 3)))
    assert data.fixed[:, 0].all() and not data.fixed[:, 1:].any()
    assert_allclose(data.dt, 0.01, rtol=1e-6)
    assert not data.velocity.any()
    with pytest.raises(SceneError, match="unknown field"):
        fem_state(mesh, 2, np.float32, positions=mesh.reference)
    with pytest.raises(SceneError, match="does not fit"):
        fem_state(mesh, 2, np.float32, position=np.zeros((4, 3)))


def test_fem_mesh_material_rows_and_identities():
    elastic = FemElastic(youngs_modulus=1e6, poisson_ratio=0.25, bulk_damping=2.0, shear_damping=1.0)
    soft = FemElastic(youngs_modulus=1e4)
    mesh = fem_mesh(*_two_tets(), [elastic, soft], [1, 0], material_key=[7, 3], dtype=np.float64)
    assert (mesh.nnode, mesh.ntet, mesh.nmaterial) == (5, 2, 2)
    for spec in fem_step_state.MODEL_FIELDS:
        assert isinstance(getattr(mesh, spec.name), np.ndarray), spec.name
    assert_array_equal(mesh.node_id, np.arange(5))
    assert_array_equal(mesh.source_id, mesh.node_id)
    assert_array_equal(mesh.element_id, np.arange(2))
    assert_array_equal(mesh.material_id, [3, 7])
    stiff_lambda, stiff_mu = lame(1e6, 0.25)
    assert_allclose(mesh.lame_lambda[0], stiff_lambda)
    assert_allclose(mesh.lame_mu[0], stiff_mu)
    assert (mesh.bulk[0], mesh.shear[0], mesh.bulk[1], mesh.shear[1]) == (2.0, 1.0, 0.0, 0.0)
    assert not mesh.plastic.any() and not mesh.parameters.any()
    assert mesh.reference.dtype == np.float64 and mesh.parameters.shape == (2, 5)


def test_fem_mesh_history_rows():
    plastic = FemPlastic(youngs_modulus=1e5, poisson_ratio=0.3, yield_stress=2e4, hardening=10.0)
    viscous = FemViscoelastic(youngs_modulus=1e5, poisson_ratio=0.3, branch_youngs_modulus=5e4,
                              relaxation_time=0.2)
    mesh = fem_mesh(*_two_tets(), [plastic, viscous], [0, 1], dtype=np.float64)
    assert mesh.plastic.tolist() == [True, False]
    assert_allclose(mesh.parameters[0], [bulk(1e5, 0.3), lame(1e5, 0.3)[1], 2e4, 10.0, 0.0])
    assert_allclose(mesh.parameters[1], [*lame(1e5, 0.3), *lame(5e4, 0.3), 0.2])


def test_fem_mesh_refusals():
    with pytest.raises(SceneError, match="mix elastic and history"):
        fem_mesh(*_two_tets(), [FemElastic(), FemPlastic()], [0, 1])
    with pytest.raises(SceneError, match="material_index"):
        fem_mesh(*_two_tets(), [FemElastic(), FemElastic(youngs_modulus=2e5)])
    with pytest.raises(SceneError, match="outside"):
        fem_mesh(_two_tets()[0], [[0, 1, 2, 9]], FemElastic())
    with pytest.raises(SceneError, match="not a FEM material"):
        fem_mesh(*_two_tets(), [object()])


def test_fem_tables_on_a_voxel_beam():
    beam = tetrahedralize(Box((0.4, 0.1, 0.1)), 0.05)
    pinned = beam.points[:, 0] <= beam.points[:, 0].min() + 1e-9
    mesh, state = fem_tables(beam.points, beam.tets, FemElastic(density=800.0), nenv=3, fixed=pinned,
                             acceleration=(0.0, 0.0, -9.81), dt=1e-3)
    fem_step_state.validate(mesh, state)
    assert state.nenv == 3 and state.dtype == np.float32
    assert_array_equal(state.env_id, np.arange(3))
    assert_array_equal(state.position, np.broadcast_to(mesh.reference, state.position.shape))
    assert not state.velocity.any()
    assert_allclose(state.acceleration[..., 2], -9.81, rtol=1e-6)
    assert not state.acceleration[..., :2].any()
    assert_allclose(state.density, 800.0)
    assert state.valid.all()
    assert_allclose(state.dt, 1e-3, rtol=1e-6)
    assert_allclose(state.nodal_mass.sum(axis=1), 800.0 * 0.4 * 0.1 * 0.1, rtol=1e-5)
    assert pinned.sum() == 9
    assert_array_equal(state.fixed, np.broadcast_to(pinned, state.fixed.shape))
    assert np.all(state.inv_mass[:, pinned] == 0)
    assert_allclose(state.inv_mass[:, ~pinned], 1.0 / state.nodal_mass[:, ~pinned], rtol=1e-6)


def test_fem_tables_refusals():
    nodes, tets = _two_tets()
    with pytest.raises(SceneError, match="boolean"):
        fem_tables(nodes, tets, FemElastic(), fixed=[1, 0, 0, 0, 0])
    with pytest.raises(SceneError, match="dt must be positive"):
        fem_tables(nodes, tets, FemElastic(), dt=0.0)
    with pytest.raises(SceneError, match="step's check"):
        fem_tables(np.zeros((4, 3)), [[0, 1, 2, 3]], FemElastic())


# ------------------------------------------------------------------------------------------------ geometry

def test_make_geometry_from_a_shape_is_placed():
    local = tetrahedralize(Box((0.4, 0.1, 0.1)), 0.05)
    placed = build_fem.make_geometry(("shape", Box((0.4, 0.1, 0.1))), FemElastic(), Placement(pos=(1.0, 2.0, 3.0)),
                                     resolution=0.05, sampler="grid", seed=0, options={"tetrahedralizer": "voxel"})
    assert isinstance(placed, TetMesh)
    assert_allclose(placed.points, local.points + [1.0, 2.0, 3.0])
    assert_array_equal(placed.tets, local.tets)


def test_make_geometry_default_and_scaled_resolution():
    box = Box((0.6, 0.3, 0.3))
    default = build_fem.make_geometry(("shape", box), FemElastic(), Placement(), resolution=None, sampler=None,
                                      seed=0, options={})
    assert_array_equal(default.tets, tetrahedralize(box, 0.3 / 6).tets)
    scaled = build_fem.make_geometry(("shape", box), FemElastic(), Placement(scale=2.0), resolution=0.1,
                                     sampler="grid", seed=0, options={})
    local = tetrahedralize(box, 0.05)
    assert_allclose(scaled.points, 2.0 * local.points)
    assert_array_equal(scaled.tets, local.tets)


def test_make_geometry_reads_a_msh_file(tmp_path):
    path = tmp_path / "block.msh"
    path.write_text(MSH)
    record = build_fem.make_geometry(("file", path), FemElastic(), Placement(pos=(0.0, 0.0, 1.0)),
                                     resolution=None, sampler="grid", seed=0, options={})
    assert record.points.shape == (5, 3) and record.tets.shape == (2, 4)
    assert_allclose(record.points[:, 2].min(), 1.0)
    mesh, state = fem_tables(record.points, record.tets, FemElastic(density=1000.0))
    fem_step_state.validate(mesh, state)
    assert_allclose(state.nodal_mass.sum(), 1000.0 * (1 / 6 + 2 / 6), rtol=1e-5)
    with pytest.raises(SceneError, match="used as it is"):
        build_fem.make_geometry(("file", path), FemElastic(), Placement(), resolution=0.1, sampler="grid", seed=0,
                                options={})


def test_make_geometry_keeps_the_node_numbering_of_tet_arrays():
    kwargs = dict(resolution=None, sampler="grid", seed=0, options={})
    nodes, tets = [[0, 0, 0], [9, 9, 9], [1, 0, 0], [0, 1, 0], [0, 0, 1]], [[0, 2, 3, 4]]
    with pytest.raises(SceneError, match=r"belong to no tetrahedron \(nodes 1\)"):
        build_fem.make_geometry(("tets", (nodes, tets)), FemElastic(), Placement(), **kwargs)
    record = build_fem.make_geometry(("tets", (nodes[:1] + nodes[2:], [[0, 1, 2, 3]])), FemElastic(),
                                     Placement(pos=(0.0, 0.0, 1.0)), **kwargs)
    assert_allclose(record.points, np.asarray(nodes[:1] + nodes[2:], float) + (0.0, 0.0, 1.0))


def test_make_geometry_refusals():
    kwargs = dict(resolution=0.1, sampler="grid", seed=0, options={})
    with pytest.raises(SceneError, match="surface"):
        build_fem.make_geometry(("shape", Sheet((1.0, 1.0))), FemElastic(), Placement(), **kwargs)
    with pytest.raises(SceneError, match="cable"):
        build_fem.make_geometry(("shape", Polyline([[0, 0, 0], [1, 0, 0]])), FemElastic(), Placement(), **kwargs)
    with pytest.raises(SceneError, match="unknown source"):
        build_fem.make_geometry(("points", None), FemElastic(), Placement(), **kwargs)
    with pytest.raises(SceneError, match="tetrahedralizer"):
        build_fem.make_geometry(("shape", Box(0.2)), FemElastic(), Placement(), resolution=0.1, sampler="grid",
                                seed=0, options={"tetrahedralizer": "delaunay"})
    with pytest.raises(SceneError, match="sampler"):
        build_fem.make_geometry(("shape", Box(0.2)), FemElastic(), Placement(), resolution=0.1, sampler="poisson",
                                seed=0, options={})
    with pytest.raises(SceneError, match="resolution"):
        build_fem.make_geometry(("shape", Box(0.2)), FemElastic(), Placement(), resolution=-1.0, sampler="grid",
                                seed=0, options={})


# ------------------------------------------------------------------------------------------------ build

def test_build_two_bodies_share_one_mesh(model):
    first = _beam("first", 0)
    second = _beam("second", 1, pos=(0.0, 1.0, 0.5), velocity=(0.0, 0.0, 1.0))
    third = _beam("third", 2, material=FemElastic(youngs_modulus=3e5), pos=(0.0, -1.0, 0.5))
    built = build_fem.build([first, second, third], _context(model))
    assert not built.coupled and built.warmup
    option, = built.options
    assert option.topic == "fem" and option.history is False
    mesh, state = option.mesh, option.state
    fem_step_state.validate(mesh, state)
    assert mesh.nnode == first.count + second.count + third.count
    assert mesh.nmaterial == 2
    starts = np.cumsum([0, first.count, second.count])
    for body, start in zip((first, second, third), starts, strict=True):
        view = built.views[body.name]
        assert isinstance(view, SliceView) and view.topic == "fem"
        assert_array_equal(view.index[:, -1], start + np.arange(body.count))
        assert_allclose(mesh.reference[start:start + body.count], body.geometry.points, rtol=1e-6, atol=1e-7)
    block = slice(starts[1], starts[1] + second.count)
    assert_allclose(state.velocity[:, block, 2], 1.0)
    assert not state.velocity[:, :starts[1]].any()
    assert_allclose(state.acceleration[..., 2], -9.81, rtol=1e-6)
    assert_allclose(state.dt, model.opt.timestep, rtol=1e-6)


def test_build_pinned_nodes_start_at_rest(model):
    body = _beam(pin=True, velocity=(0.0, 0.0, 1.0))
    other = _beam("other", 1, pos=(0.0, 1.0, 0.5), velocity=(0.0, 0.0, 1.0))
    built = build_fem.build([body, other], _context(model))
    state = built.options[0].state
    assert body.pin.sum() == 9
    pinned = np.flatnonzero(body.pin)
    free = np.flatnonzero(~body.pin)
    assert_array_equal(state.fixed[:, pinned], True)
    assert_array_equal(state.velocity[:, pinned], 0)                    # a pinned node starts at rest
    assert_allclose(state.velocity[:, free, 2], 1.0)
    assert_allclose(state.velocity[:, body.count:, 2], 1.0)             # the unpinned body keeps its velocity


def test_build_refuses_elastic_and_history_bodies_together(model):
    with pytest.raises(SceneError, match="cannot mix"):
        build_fem.build([_beam("a", 0), _beam("b", 1, material=FemPlastic())], _context(model))


def test_history_materials_are_refused_on_trainium(model):
    context = _context(model, device="trn", nenv=1)
    for material in (FemPlastic(), FemViscoelastic()):
        with pytest.raises(SceneError, match="trainium"):
            build_fem.build([_beam(material=material)], context)


def test_elastic_builds_for_trainium_without_a_device(model):
    built = build_fem.build([_beam()], _context(model, device="trn", nenv=1))
    assert built.options[0].history is False


def test_history_build_on_cpu_warns_that_gravity_does_not_act(model):
    with pytest.warns(UserWarning, match="no body load"):
        built = build_fem.build([_beam(material=FemPlastic())], _context(model))
    assert built.options[0].history is True


def test_a_step_beyond_the_explicit_estimate_warns(model):
    with pytest.warns(UserWarning, match="unstable"):
        build_fem.build([_beam(material=FemElastic(youngs_modulus=1e10))], _context(model))


# One environment's step kernel (tables and temporaries) must fit one SBUF partition on the simulator and
# trainium. These tests only make BuildContexts for those devices; nothing is built or run on them, except in the
# simulator-marked test that builds (does not run) the kernels to compare their byte counts with the replay.

LARGEST_BAR = {"sim": 0.8, "trn": 1.15}  # longest 0.1 x 0.1 m bar at 0.05 m voxels that fits, m


def _bar(length):
    """A ``length`` x 0.1 x 0.1 m bar of 0.05 m voxels: 24 tetrahedra and 9 nodes per 0.05 m, plus 9 nodes."""
    material = FemElastic(youngs_modulus=2e5)
    geometry = build_fem.make_geometry(("shape", Box((length, 0.1, 0.1))), material, Placement(pos=(0.0, 0.0, 0.5)),
                                       resolution=0.05, sampler="grid", seed=0, options={})
    return DeformableBody(kind="fem", name="bar", index=0, geometry=geometry, material=material)


def _fine_beam(material=None):
    """The beam of ``_beam`` at a 0.025 m voxel edge (425 nodes, 1,536 tetrahedra), as examples/fem/beam.py
    makes it with ``--resolution 0.025``."""
    material = material or FemElastic(youngs_modulus=2e5)
    geometry = build_fem.make_geometry(("shape", Box((0.4, 0.1, 0.1))), material, Placement(pos=(0.0, 0.0, 0.5)),
                                       resolution=0.025, sampler="grid", seed=0, options={})
    return DeformableBody(kind="fem", name="beam", index=0, geometry=geometry, material=material)


def test_partition_size_is_the_kernel_capacity():
    conv = pytest.importorskip("neuron_sim.runtime.conv")        # needs the nki package
    assert build_fem._PARTITION_BYTES == conv.CAPACITY == 212984


@pytest.mark.parametrize("device", ["sim", "trn"])
def test_fine_beam_takes_the_wide_path_on_the_devices(model, device):
    body = _fine_beam()
    assert (len(body.geometry.tets), body.count) == (1536, 425)
    assert build_fem._step_bytes(1536, 425, device) == {"sim": 810_112, "trn": 571_392}[device]   # > one partition
    assert build_fem._wide_step_bytes(1536, 425) == 5_744                    # 12 element rows, 4 node rows
    assert build_fem._path_partitions(1536, 425, device) == 128
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                          # the explicit-step estimate may warn
        built = build_fem.build([body], _context(model, device=device, nenv=1))
    option, = built.options
    assert option.topic == "fem" and option.history is False and option.partitions == 128
    assert built.views["beam"].topic == "fem"
    assert step_fem._partitions(option.mesh, device) == 128      # step_fem.enable picks the same


@pytest.mark.parametrize("device", ["sim", "trn"])
def test_attached_mesh_beyond_one_partition_goes_wide_on_the_simulator_and_is_refused_on_trainium(model, device):
    fine = _fine_beam()
    x = fine.geometry.points[:, 0]
    body = DeformableBody(kind="fem", name="beam", index=0, geometry=fine.geometry, material=fine.material,
                          attach=((x >= x.max() - 1e-6, "crate"),))
    context = _context(model, device=device, nenv=1)
    if device == "sim":
        # the fem-rigid link at 128 partitions per environment (fem_rigid_step's wide path)
        assert build_fem._check_memory([body], context, attached=True) == 128
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")                      # the explicit-step estimate may warn
            built = build_fem.build([body], context)
        option, = built.options
        assert built.coupled and isinstance(option, DeferredOptions) and option.topic == "coupling"
        assert built.views["beam"].topic == "coupling"
        return
    with pytest.raises(SceneError) as caught:
        build_fem.build([body], context)
    message = str(caught.value)
    assert "on device 'trainium'" in message and "SBUF partition" in message and "212,984 bytes" in message
    assert "needs 571,392 bytes" in message and "1,536 tetrahedra and 425 nodes" in message
    assert "about 372 bytes per tetrahedron," in message
    assert "With 425 nodes at most 572 tetrahedra fit in one partition" in message
    assert "attach=" in message and "the wide path is not available on trainium" in message
    assert "one partition per environment" in message and "cannot yet mix the two layouts" in message
    assert "resolution" in message and "'simulator' or 'cpu'" in message


def test_attached_wide_scene_gives_the_link_128_partitions(model, monkeypatch):
    """The simulator build passes ``partitions=128`` to the fem-rigid link; attached here to a cpu Sim, which
    ignores the partitions (no kernel is built), so the wide exchange's bytes are not checked and the link runs the
    reference."""
    fine = _fine_beam()
    x = fine.geometry.points[:, 0]
    attached = x >= x.max() - 1e-6
    body = DeformableBody(kind="fem", name="beam", index=0, geometry=fine.geometry, material=fine.material,
                          attach=((attached, "crate"),))
    checked = []
    monkeypatch.setattr(build_fem, "_check_wide_links", lambda *args: checked.append(args))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                          # the explicit-step estimate may warn
        built = build_fem.build([body], _context(model, device="sim", nenv=1))
        sim = Sim(model, 1, "cpu", options=built.options)
    link, = built.options[0].real.links
    assert link.arrays["partitions"] == 128 and link.arrays["history"] is False
    assert checked == []                                         # only a simulator Sim checks the wide exchange
    assert link.arrays["declaration"].nlink == int(attached.sum())
    view = built.views["beam"]
    before = view.positions(sim, np.arange(1))
    for _ in range(5):
        sim.step()
    after = view.positions(sim, np.arange(1))
    assert np.isfinite(after).all() and np.any(after != before)


def test_wide_link_refusal_gives_the_links_and_bytes(model, monkeypatch):
    from neuron_sim.coupling.fem_rigid import fem_rigid_step

    declaration = SimpleNamespace(nlink=900)
    for need, figure in ((None, "more than 212,984"), (230_000, "230,000")):
        monkeypatch.setattr(fem_rigid_step, "_wide_link_bytes", lambda *args, need=need: need)
        with pytest.raises(SceneError) as caught:
            build_fem._check_wide_links(["beam"], SimpleNamespace(_model=None), None, declaration)
        message = str(caught.value)
        assert f"900 attached nodes need {figure} bytes in each SBUF partition on the wide path" in message
        assert "keeps every link in each of the 128 partitions" in message and "'cpu'" in message
    monkeypatch.setattr(fem_rigid_step, "_wide_link_bytes", lambda *args: 212_984)
    build_fem._check_wide_links(["beam"], SimpleNamespace(_model=None), None, declaration)     # fits: no refusal


def test_wide_commit_bytes_count_the_node_update_tiles(monkeypatch):
    """The commit kernel of the wide link (``fem_rigid_step._wide_nodal``): 116 bytes per element row, 104 per node
    row and the scatter's two 128-wide rows; it fits wherever the wide stages do for these meshes."""
    assert build_fem._wide_commit_bytes(1536, 425) == 116 * 12 + 104 * 4 + 1024 == 2_832
    assert build_fem._wide_commit_bytes(1409, 385) == build_fem._wide_commit_bytes(1536, 512)
    assert build_fem._wide_commit_bytes(52_728, 10_388) == 116 * 412 + 104 * 82 + 1024
    assert build_fem._wide_commit_bytes(52_728, 10_388) < build_fem._wide_step_bytes(52_728, 10_388)
    bodies = [SimpleNamespace(name="beam")]
    build_fem._check_wide_commit(bodies, 52_728, 10_388)                # fits: no refusal
    monkeypatch.setattr(build_fem, "_wide_commit_bytes", lambda *args: 230_000)
    with pytest.raises(SceneError) as caught:
        build_fem._check_wide_commit(bodies, 52_728, 10_388)
    message = str(caught.value)
    assert "the node update of the fem-rigid link (attach=) on it needs 230,000 bytes in each SBUF partition" \
        in message
    assert "more than 212,984" in message and "'cpu'" in message


@pytest.mark.parametrize("device", ["sim", "trn"])
def test_default_beam_fits_on_the_devices(model, device):
    body = _beam()                                               # 192 tetrahedra, 81 nodes
    assert build_fem._step_bytes(192, 81, device) == {"sim": 104_832, "trn": 71_424}[device]
    built = build_fem.build([body], _context(model, device=device, nenv=1))
    assert built.options[0].history is False


def test_step_bytes_count_the_kernels_tiles():
    # the simulator's fused kernel: 492 bytes per tetrahedron and 128 per node
    assert build_fem._step_bytes(192, 81) == 104_832 == 492 * 192 + 128 * 81       # the beam of examples/fem/beam.py
    assert build_fem._step_bytes(1536, 425) == 810_112 == 492 * 1536 + 128 * 425
    # trainium: the largest of the four fem_resident stage kernels, here the material stage (372 bytes per
    # tetrahedron); deform 164 T + 24 N, reduce 280 T + 72 N, advance 80 N
    assert build_fem._resident_stage_bytes(192, 81) == (33_432, 71_424, 59_592, 6_480)
    assert build_fem._step_bytes(192, 81, "trn") == 71_424 == 372 * 192
    assert build_fem._most_tets(81, "sim") == 411 and build_fem._most_tets(81, "trn") == 572
    # shapes that meet share slots: one tetrahedron and four nodes make (4 T, 3) and (N, 3) one kind
    assert build_fem._step_bytes(1, 4) == 956 < 492 + 128 * 4


@pytest.mark.parametrize("device", ["sim", "trn"])
def test_device_keeps_one_partition_just_under_and_goes_wide_just_over_the_bound(model, device):
    longest = LARGEST_BAR[device]
    under, over = _bar(longest), _bar(longest + 0.05)
    assert len(under.geometry.tets) == round(480 * longest) and len(over.geometry.tets) == round(480 * longest) + 24
    need = {"sim": (208_512, 221_472), "trn": (205_344, 214_272)}[device]
    counts = [(len(body.geometry.tets), body.count) for body in (under, over)]
    assert [build_fem._step_bytes(*count, device) for count in counts] == list(need)
    for body, partitions in ((under, 1), (over, 128)):
        context = _context(model, device=device, nenv=1)
        assert build_fem._check_memory([body], context) == partitions
        option, = build_fem.build([body], context).options
        assert option.partitions == (None if partitions == 1 else 128)     # today's Options when it fits
        assert step_fem._partitions(option.mesh, device) == partitions
    assert build_fem._check_memory([over], _context(model, nenv=1)) == 1    # the reference path
    option, = build_fem.build([over], _context(model, nenv=1)).options
    assert option.partitions is None and step_fem._partitions(option.mesh, "cpu") == 1


def test_wide_step_bytes_count_the_wide_stage_tiles():
    # deform, material, reduce, advance: reduce is the largest on a small mesh, material (372 bytes per element
    # row) on a large one
    # (the gather stages, deform and reduce, include the 512 bytes of the transpose identity)
    assert build_fem._wide_stage_bytes(1536, 425) == (4_352, 4_464, 5_744, 320)     # 12 and 4 rows
    assert build_fem._wide_step_bytes(1536, 425) == 5_744
    assert build_fem._wide_stage_bytes(52_728, 10_388) == (79_824, 153_264, 124_960, 6_560)    # 412 and 82 rows
    assert build_fem._wide_step_bytes(52_728, 10_388) == 153_264 == 372 * 412
    assert build_fem._wide_step_bytes(98_304, 18_785) == 285_696 == 372 * 768
    # the bytes change only with the rows of 128 elements and nodes
    assert build_fem._wide_step_bytes(1409, 425) == build_fem._wide_step_bytes(1536, 425)
    assert build_fem._wide_step_bytes(1537, 425) > build_fem._wide_step_bytes(1536, 425)
    # the bound: 572 element rows of 128 tetrahedra, until the node rows bind at about 86,000 nodes
    assert build_fem._wide_step_bytes(73_216, 18_785) == 212_784 <= build_fem._PARTITION_BYTES
    assert build_fem._wide_step_bytes(73_217, 18_785) == 213_156 > build_fem._PARTITION_BYTES
    assert build_fem._most_wide_tets(425) == build_fem._most_wide_tets(18_785) == 73_216 == 572 * 128
    assert build_fem._most_wide_tets(86_144) == 73_216 and build_fem._most_wide_tets(86_145) == 73_088
    assert build_fem._most_wide_tets(100_000) == 69_632
    assert build_fem._WIDE_IDENTITY == (512, 0, 512, 0)
    assert build_fem._WIDE_PARTITIONS == step_fem._WIDE_PARTITIONS == 128
    # the path: one partition, the wide path, or beyond it the streamed path (also 128 partitions)
    assert [build_fem._path_partitions(552, 117, device) for device in ("sim", "trn", "cpu")] == [128, 1, 1]
    assert [build_fem._path(552, 117, device) for device in ("sim", "trn", "cpu")] == ["wide", "one", "one"]
    assert build_fem._path_partitions(73_216, 18_785, "sim") == 128 and build_fem._path(73_216, 18_785, "sim") == "wide"
    assert build_fem._path_partitions(73_217, 18_785, "trn") == 128
    assert build_fem._path(73_217, 18_785, "trn") == build_fem._path(73_217, 18_785, "sim") == "stream"
    assert build_fem._path_partitions(73_217, 18_785, "cpu") == 1 and build_fem._path(73_217, 18_785, "cpu") == "one"
    assert build_fem._path(10_000_000, 2_000_000, "reference") == "one"


def _large_beam(resolution):
    """The beam of ``_beam`` at a finer voxel edge, as examples/fem/beam.py makes it with ``--large``."""
    material = FemElastic(youngs_modulus=2e5)
    geometry = build_fem.make_geometry(("shape", Box((0.4, 0.1, 0.1))), material, Placement(pos=(0.0, 0.0, 0.5)),
                                       resolution=resolution, sampler="grid", seed=0, options={})
    return DeformableBody(kind="fem", name="beam", index=0, geometry=geometry, material=material)


@pytest.mark.parametrize("device", ["sim", "trn", "reference"])
def test_large_example_beam_takes_the_wide_path_on_the_devices_only(model, device):
    body = _large_beam(0.4 / 52)                                 # 52 x 13 x 13 voxels
    assert (len(body.geometry.tets), body.count) == (52_728, 10_388)
    context = _context(model, device=device, nenv=1)
    partitions = 1 if device == "reference" else 128
    assert build_fem._check_memory([body], context) == partitions
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                          # the explicit-step estimate warns
        built = build_fem.build([body], context)
    assert built.views["beam"].topic == "fem"
    assert built.options[0].partitions == (None if device == "reference" else 128)


@pytest.mark.parametrize("device", ["sim", "trn"])
def test_mesh_beyond_the_wide_bound_streams_on_the_devices(model, device):
    """The 98,304-tetrahedron box is past the wide bound: it takes the streamed path, still 128 partitions per
    environment, with blocks whose five stage kernels fit one partition in the voxel mesher's order."""
    body = _large_beam(0.00625)                                  # 64 x 16 x 16 voxels
    assert (len(body.geometry.tets), body.count) == (98_304, 18_785)
    assert build_fem._step_bytes(98_304, 18_785, device) == {"sim": 50_770_048, "trn": 36_569_088}[device]
    assert build_fem._wide_step_bytes(98_304, 18_785) == 285_696 > build_fem._PARTITION_BYTES
    assert build_fem._path(98_304, 18_785, device) == "stream"
    blocks, stream, stages = build_fem._stream_choice(body.geometry.tets, body.count)
    assert blocks is not None and stream.blocks == blocks and len(stages) == 5
    assert (blocks.elements, blocks.nodes, blocks.rows) in build_fem._STREAM_TRIES and blocks.buffers in (1, 2)
    assert stages == build_fem._stream_plan_bytes(stream) and max(stages) <= build_fem._PARTITION_BYTES
    assert (stream.layout.tet_rows, stream.layout.node_rows) == (768, 147)
    # the mesher numbers neighbours close: each window is a small part of the mesh
    assert stream.elements.window < 147 and stream.nodes.window < 768
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                          # the explicit-step estimate warns
        assert build_fem._check_memory([body], _context(model, device=device, nenv=1)) == 128
        built = build_fem.build([body], _context(model, device=device, nenv=1))
    option, = built.options
    assert option.partitions == 128 and option.history is False
    assert step_fem._partitions(option.mesh, device) == 128      # step_fem.enable picks the same path
    assert step_fem._stream_blocks(option.mesh, 1) == step_fem._stream_blocks(option.mesh) == tuple(blocks)
    fine = _fine_beam().geometry                                 # its wide stages fit: no stream blocks
    assert step_fem._stream_blocks(fem_mesh(fine.points, fine.tets, FemElastic(youngs_modulus=2e5)), 1) is None


@pytest.mark.parametrize("device", ["sim", "trn"])
def test_streamed_environments_beyond_hbm_are_refused(model, device):
    """The streamed path keeps every environment's fields in the HBM of one NeuronCore: 84,465,152 bytes per
    environment of the 98,304-tetrahedron box (206 words per element slot, 46 per node slot, a row of env_id)
    and 19,660,800 of mesh tables, so 152 environments fit and 153 are refused, with the numbers."""
    body = _large_beam(0.00625)
    assert build_fem._stream_hbm_bytes(98_304, 18_785) == (84_465_152, 19_660_800)
    assert 84_465_152 == 4 * 128 * (768 * 206 + 147 * 46 + 1) and 19_660_800 == 4 * 128 * 768 * 50
    assert build_fem._HBM_BYTES == 12 * 1024 ** 3 and build_fem._stream_envs(98_304, 18_785) == 152
    assert build_fem._stream_hbm_text(98_304, 18_785, 152) is None
    assert 153 * 84_465_152 + 19_660_800 == 12_942_829_056
    assert build_fem._check_memory([body], SimpleNamespace(device=device, nenv=152)) == 128
    with pytest.raises(SceneError) as caught:
        build_fem._check_memory([body], SimpleNamespace(device=device, nenv=153))
    message = str(caught.value)
    need = build_fem._step_bytes(98_304, 18_785, device)
    assert f"needs {need:,} bytes" in message and "98,304 tetrahedra and 18,785 nodes" in message
    assert "With 18,785 nodes no mesh fits in one partition" in message
    assert "over the 128 partitions of a launch (768 rows of tetrahedra and 147 rows of nodes" in message
    assert "needs 285,696 bytes in each, also more than 212,984 (about 372 bytes per 128 tetrahedra)" in message
    assert "With 18,785 nodes at most 73,216 tetrahedra fit on the wide path" in message
    assert "the streamed path keeps 153 environments in device memory: 12,942,829,056 bytes" in message
    assert "(84,465,152 per environment and 19,660,800 of mesh tables)" in message
    assert "more than the 12,884,901,888 bytes of HBM of one NeuronCore (est.); at most 152 environments fit" in message
    assert "fewer environments" in message and "resolution" in message and "'cpu'" in message


@pytest.mark.simulator
def test_streamed_environments_beyond_hbm_are_refused_by_step_fem():
    """step_fem.enable refuses the environments test_streamed_environments_beyond_hbm_are_refused counts, before
    any kernel is built (the refusal is the kernel runtime's CapacityError)."""
    from neuron_sim.runtime.conv import CapacityError

    body = _large_beam(0.00625)
    mesh = SimpleNamespace(ntet=98_304, nnode=18_785, tets=body.geometry.tets)
    with pytest.raises(CapacityError, match="at most 152 environments fit"):
        step_fem._stream_blocks(mesh, 153)
    assert step_fem._stream_blocks(mesh, 152) == step_fem._stream_blocks(mesh)


@pytest.mark.parametrize("device", ["sim", "trn"])
def test_attached_mesh_beyond_the_wide_bound_is_refused_on_the_devices(device):
    """The fem-rigid link has the wide path but no streamed one: the 98,304-tetrahedron box with attached nodes is
    refused on both devices (trainium already for its link program), with the wide figures; cpu builds it."""
    body = _large_beam(0.00625)
    x = body.geometry.points[:, 0]
    body = DeformableBody(kind="fem", name="beam", index=0, geometry=body.geometry, material=body.material,
                          attach=((x >= x.max() - 1e-6, "crate"),))
    assert build_fem._path(98_304, 18_785, device) == "stream"
    with pytest.raises(SceneError) as caught:
        build_fem._check_memory([body], SimpleNamespace(device=device, nenv=1), attached=True)
    message = str(caught.value)
    assert "98,304 tetrahedra and 18,785 nodes" in message and "212,984" in message
    if device == "sim":
        assert "needs 285,696 bytes in each" in message
        assert "With 18,785 nodes at most 73,216 tetrahedra fit on the wide path" in message
        assert "has the wide path but not the streamed one" in message
        assert "fewer environments" not in message and "'cpu'" in message
    else:
        assert "the wide path is not available on trainium" in message
    assert build_fem._check_memory([body], SimpleNamespace(device="reference", nenv=1), attached=True) == 1


@pytest.mark.parametrize("device", ["sim", "trn"])
def test_streamed_mesh_in_a_scattered_order_is_refused(device, monkeypatch):
    """The streamed windows follow the mesh order: the box with its nodes numbered at random makes every group
    meet almost every row. With the partition held to 100,000 bytes (the box in the mesher's order still fits)
    no streamed blocks fit, and the refusal names the windows, the largest stage and its bytes."""
    from neuron_sim.fem.core import fem_stream_layout

    body = _large_beam(0.00625)
    tets = np.asarray(body.geometry.tets)
    monkeypatch.setattr(build_fem, "_PARTITION_BYTES", 100_000)
    assert build_fem._stream_choice(tets, body.count)[0] is not None
    shuffled = np.random.default_rng(0).permutation(body.count)[tets]
    blocks, stream, stages = build_fem._stream_choice(shuffled, body.count)
    assert blocks is None and stream.blocks == fem_stream_layout.Blocks(*build_fem._STREAM_TRIES[-1], 1, 0)
    assert stages == build_fem._stream_plan_bytes(stream, 1) and max(stages) > 100_000
    scattered = SimpleNamespace(name="box", geometry=SimpleNamespace(tets=shuffled), count=body.count, attach=())
    with pytest.raises(SceneError) as caught:
        build_fem._check_memory([scattered], SimpleNamespace(device=device, nenv=1))
    message = str(caught.value)
    largest = int(np.argmax(stages))
    assert (f"a group of 1 rows of tetrahedra meets {stream.elements.window:,} rows of nodes and a group of 1 rows "
            f"of nodes meets {stream.nodes.window:,} rows of tetrahedra") in message
    assert f"its largest stage ({build_fem._STREAM_STAGES[largest]}) needs {stages[largest]:,} bytes" in message
    assert "more than 100,000" in message and "neighbours get close numbers" in message
    assert "fewer environments" not in message


@pytest.mark.simulator
def test_streamed_mesh_in_a_scattered_order_is_refused_by_step_fem(monkeypatch):
    """step_fem refuses the scattered box of test_streamed_mesh_in_a_scattered_order_is_refused the same way (the
    refusal is the kernel runtime's CapacityError)."""
    from neuron_sim.runtime.conv import CapacityError

    body = _large_beam(0.00625)
    monkeypatch.setattr(build_fem, "_PARTITION_BYTES", 100_000)
    shuffled = np.random.default_rng(0).permutation(body.count)[np.asarray(body.geometry.tets)]
    with pytest.raises(CapacityError, match="neighbours get close numbers"):
        step_fem._stream_blocks(SimpleNamespace(ntet=98_304, nnode=body.count, tets=shuffled), 1)


def test_streamed_choice_falls_back_to_the_narrowest_windows(monkeypatch):
    """Wider windows cut the loop segments but cost SBUF: when they do not fit one partition the builder takes
    the narrowest windows (``Blocks.slack`` 0) before it refuses. With every window widened to its cap (no
    segment count is ever low enough) and the partition held to the bytes of the smallest blocks on the
    narrowest windows, the box still gets blocks, and they fit."""
    from neuron_sim.fem.core import fem_stream_layout

    monkeypatch.setattr(fem_stream_layout, "_LAYOUTS", {})
    monkeypatch.setattr(fem_stream_layout, "_PLANS", {})
    monkeypatch.setattr(fem_stream_layout, "_segment_limit", lambda groups: 0)
    assert build_fem._STREAM_SLACKS == (fem_stream_layout.DEFAULT_BLOCKS.slack, 0)
    body = _large_beam(0.00625)
    tets = np.asarray(body.geometry.tets)
    smallest = build_fem._STREAM_TRIES[-1]
    narrow = fem_stream_layout.mesh_plan(tets, body.count, fem_stream_layout.Blocks(*smallest, 1, 0))
    wide = fem_stream_layout.mesh_plan(tets, body.count, fem_stream_layout.Blocks(*smallest, 1))
    assert wide.nodes.window == min(768, narrow.nodes.window + fem_stream_layout.DEFAULT_BLOCKS.slack)
    assert wide.elements.window >= narrow.elements.window
    budget = max(build_fem._stream_plan_bytes(narrow, 1))
    assert max(build_fem._stream_plan_bytes(wide, 1)) > budget              # the default windows do not fit
    monkeypatch.setattr(build_fem, "_PARTITION_BYTES", budget)
    blocks, stream, stages = build_fem._stream_choice(tets, body.count)
    assert blocks is not None and stream.blocks == blocks and max(stages) <= budget
    assert stages == build_fem._stream_plan_bytes(stream)


@pytest.mark.parametrize("device", ["sim", "trn"])
def test_wide_refusal_counts_rows_of_128_nodes(device, monkeypatch):
    # made-up counts: 40,000 tetrahedra over 218,240 nodes, where the reduce stage binds, so one more row of 128
    # nodes adds bytes and the message gives them per 128 nodes; the device memory is held to 1 byte so that the
    # streamed path refuses its one environment as well
    ntet, nnode = 40_000, 218_240
    body = SimpleNamespace(name="blob", geometry=SimpleNamespace(tets=np.zeros((ntet, 4), np.int32)), count=nnode,
                           attach=())
    assert build_fem._wide_stage_bytes(ntet, nnode) == (100_560, 116_436, 213_700, 136_400)
    assert build_fem._path_partitions(ntet, nnode, device) == 128 and build_fem._path(ntet, nnode, device) == "stream"
    monkeypatch.setattr(build_fem, "_HBM_BYTES", 1)
    with pytest.raises(SceneError) as caught:
        build_fem._check_memory([body], SimpleNamespace(device=device))
    message = str(caught.value)
    assert "With 218,240 nodes no mesh fits in one partition" in message
    assert "(313 rows of tetrahedra and 1,705 rows of nodes in each partition) and needs 213,700 bytes" in message
    assert "also more than 212,984 (about 284 bytes per 128 tetrahedra and 72 per 128 nodes)" in message
    assert "per node" not in message.split("wide path")[1]
    assert "With 218,240 nodes at most 39,680 tetrahedra fit on the wide path" in message
    assert "the streamed path keeps 1 environments in device memory" in message
    assert "not even one environment fits" in message


def test_streamed_stage_bytes_do_not_grow_with_the_mesh():
    """The streamed kernels hold one group and its window: the bytes follow the blocks and windows, never the
    mesh; two buffers double the slots, not the transpose identity of the two gathering stages."""
    one = build_fem._stream_stage_bytes(4, 3, 64, 2, 9, 64, 1)
    two = build_fem._stream_stage_bytes(4, 3, 64, 2, 9, 64, 2)
    identity = build_fem._STREAM_IDENTITY
    assert identity == (512, 0, 512, 0, 0) and len(build_fem._STREAM_STAGES) == 5
    assert tuple(b - i for b, i in zip(two, identity, strict=True)) == tuple(
        2 * (a - i) for a, i in zip(one, identity, strict=True))
    assert (one[1], one[4]) == (build_fem._material_slots(64).bytes, build_fem._advance_slots(64).bytes)
    # material and advance per group are the wide stages' on a mesh of 64 element rows and 64 node rows
    wide = build_fem._wide_stage_bytes(64 * 128, 64 * 128)
    assert (one[1], one[4]) == (wide[1], wide[3])
    # wider windows cost more in the stages that read them, and nowhere else
    deform_window = build_fem._stream_stage_bytes(4, 30, 64, 2, 9, 64, 1)
    reduce_window = build_fem._stream_stage_bytes(4, 3, 64, 2, 90, 64, 1)
    assert deform_window[0] > one[0] and deform_window[2] > one[2] and deform_window[3] == one[3]
    assert reduce_window[3] > one[3] and reduce_window[:3] == one[:3] and reduce_window[4] == one[4]
    # the device memory: 824 bytes per element slot and 184 per node slot of one environment, 200 of tables
    assert build_fem._stream_hbm_bytes(1_000_000, 180_000) == (857_190_912, 200_012_800)
    assert build_fem._stream_envs(1_000_000, 180_000) == 14                 # a million tetrahedra, 14 environments
    assert build_fem._stream_hbm_bytes(1, 1) == (4 * 128 * (206 + 46 + 1), 4 * 128 * 50)


def test_streamed_words_are_the_fem_fields():
    """The HBM count's words per slot: every element and node field the state stores (the gradient scratch of the
    resident stages included) and the values the five stages hand on."""
    from math import prod

    sizes = {"corner": 4, "xyz": 3, "row": 3, "column": 3}
    stored = {"element": 18, "node": 0}                  # gradient and gradient_rate, shaped like strain
    for spec in fem_step_state.FIELDS:
        axes = fem_step_state.AXES[spec.name]
        if len(axes) >= 2 and axes[1] in stored:
            stored[axes[1]] += prod(sizes[axis] for axis in axes[2:])
    assert stored == {"element": 124, "node": 26}

    def words(*names):
        return sum(prod(sizes[axis] for axis in fem_step_state.AXES[name][2:]) for name in names)

    element = 18 + words("strain", "second_piola", "first_piola", "elastic_force", "viscous_force", "element_mass",
                         "element_load")
    node = words("inv_mass", "nodal_mass", "nodal_load", "internal_force", "total_force", "position", "velocity",
                 "reaction")
    assert (element, node) == (82, 20)
    assert build_fem._STREAM_ELEMENT_WORDS == stored["element"] + element == 206
    assert build_fem._STREAM_NODE_WORDS == stored["node"] + node == 46
    assert build_fem._STREAM_TABLE_WORDS == 3 * 4 + 9 + 13 + 4 + 12 == 50


def test_hand_made_options_keep_one_partition_unless_they_give_partitions(model):
    from neuron_sim.fem.solver import Options as FemOptions

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                          # the explicit-step estimate may warn
        built = build_fem.build([_fine_beam()], _context(model, device="sim", nenv=1))
    option, = built.options
    assert option.partitions == 128 and build_fem._step_bytes(1536, 425, "sim") > build_fem._PARTITION_BYTES
    base = Sim(model, 1, "cpu")
    # attach on the simulator without building a kernel: a mesh over one partition keeps P = 1 unless asked
    sim = SimpleNamespace(_device="sim", _model=base._model, _data=base._data)
    for partitions, expected in ((None, 1), (1, 1), (128, 128)):
        part = FemOptions(option.mesh, option.state, partitions=partitions).attach(sim)
        assert layout.partitions(part.prepare(sim._model)) == expected
    host = SimpleNamespace(_device="reference", _model=base._model, _data=base._data)
    part = FemOptions(option.mesh, option.state, partitions=128).attach(host)   # cpu ignores it
    assert layout.partitions(part.prepare(host._model)) == 1


def test_history_and_attached_scenes_that_fit_keep_one_partition(model):
    with pytest.warns(UserWarning, match="no body load"):
        built = build_fem.build([_beam(material=FemPlastic())], _context(model, device="sim", nenv=1))
    option, = built.options
    assert option.history is True and option.partitions is None
    assert step_fem._partitions(option.mesh, "sim", history=True) == 1     # history has no wide form
    context = _context(model, device="sim", nenv=1)
    assert build_fem._check_memory([_beam()], context, attached=True) == 1
    built = build_fem.build([_beam(attach="crate")], context)
    assert built.coupled and built.options[0].topic == "coupling"


@pytest.mark.simulator
def test_step_bytes_are_what_the_kernel_builds_count(model):
    fem_resident = pytest.importorskip("neuron_sim.fem.core.fem_resident")
    from neuron_sim.fem.core import fem_step_entry

    for body in (_beam(), _bar(0.3), _bar(0.1)):
        built = build_fem.build([body], _context(model, nenv=1))
        sim = Sim(model, 1, "cpu", options=built.options)
        count = len(body.geometry.tets), body.count
        # the kernel is built from the float32 model, as step_fem builds it for the simulator and trainium
        assert fem_step_entry.build(sim._model.cast(np.float32)).sbuf_estimate == build_fem._step_bytes(*count, "sim")
        stages = tuple(leaf.kernel.sbuf_estimate for leaf in fem_resident.build(sim._model).steps)
        assert stages == build_fem._resident_stage_bytes(*count)
        assert max(stages) == build_fem._step_bytes(*count, "trn")


@pytest.mark.simulator
def test_wide_stage_bytes_are_what_the_wide_kernel_builds_count(model):
    fem_resident = pytest.importorskip("neuron_sim.fem.core.fem_resident")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                          # the explicit-step estimate may warn
        for body in (_fine_beam(), _beam(), _bar(0.3)):
            built = build_fem.build([body], _context(model, nenv=1))
            sim = Sim(model, 1, "cpu", options=built.options)
            wide = fem_resident.build(layout.with_partitions(sim._model, build_fem._WIDE_PARTITIONS))
            count = len(body.geometry.tets), body.count
            # sbuf_peak: the slots the stage declares, plus the transpose identity where it gathers
            stages = tuple(leaf.kernel.sbuf_peak for leaf in wide.steps)
            assert stages == build_fem._wide_stage_bytes(*count)
            assert max(stages) == build_fem._wide_step_bytes(*count)
            slots = tuple(leaf.kernel.sbuf_estimate for leaf in wide.steps)
            assert tuple(a - b for a, b in zip(stages, slots, strict=True)) == build_fem._WIDE_IDENTITY


@pytest.mark.simulator
def test_wide_path_beam_follows_the_reference(model):
    fine = _fine_beam()
    x = fine.geometry.points[:, 0]
    body = DeformableBody(kind="fem", name="beam", index=0, geometry=fine.geometry, material=fine.material,
                          pin=x <= x.min() + 1e-6)
    envs = np.arange(2)
    sims, views = [], []
    for device, name in (("sim", "sim"), ("reference", "cpu")):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")                      # the explicit-step estimate may warn
            built = build_fem.build([body], _context(model, device=device, nenv=2))
        sims.append(Sim(model, 2, name, options=built.options))
        views.append(built.views["beam"])
    assert layout.partitions(sims[0]._model) == 128 and layout.partitions(sims[1]._model) == 1
    before = views[1].positions(sims[1], envs)
    for _ in range(20):
        for sim in sims:
            sim.step()
    wide, reference = (view.positions(sim, envs) for view, sim in zip(views, sims, strict=True))
    assert np.isfinite(wide).all()
    assert_array_equal(wide[:, body.pin], before[:, body.pin])
    # the node sums add in the matrix engine's order: float32 rounding, not bit for bit
    assert_allclose(wide, reference, rtol=0, atol=1e-5)
    assert np.abs(reference - before).max() > 1e-4               # the beam moved, so the comparison is not empty


@pytest.mark.simulator
def test_wide_attached_beam_follows_the_reference(model, monkeypatch):
    """The 1,536-tetrahedron beam attached to the crate: on the simulator the fem-rigid link runs at 128
    partitions per environment (the wide stages, the wide exchange, node update and sums), on cpu the reference;
    the mesh and the crate agree to float32 rounding of the node sums."""
    from neuron_sim.runtime import conv as _conv
    from tests.support.kernel_contract_checks import simulator_only

    seen = set()
    original = _conv.Kernel.simulate_batch

    def launch(kernel, *args):
        seen.add((kernel.segment, kernel.partitions))
        assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
        with simulator_only():
            return original(kernel, *args)

    monkeypatch.setattr(_conv.Kernel, "simulate_batch", launch)
    checked, check = [], build_fem._check_wide_links
    monkeypatch.setattr(build_fem, "_check_wide_links", lambda *args: (checked.append(args[1]._device), check(*args)))
    fine = _fine_beam()
    x = fine.geometry.points[:, 0]
    body = DeformableBody(kind="fem", name="beam", index=0, geometry=fine.geometry, material=fine.material,
                          attach=((x >= x.max() - 1e-6, "crate"),))
    envs = np.arange(2)
    sims, views = [], []
    for device, name in (("sim", "sim"), ("reference", "cpu")):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")                      # the explicit-step estimate may warn
            built = build_fem.build([body], _context(model, device=device, nenv=2))
        sims.append(Sim(model, 2, name, options=built.options))
        views.append(built.views["beam"])
    link, = built.options[0].real.links
    assert "partitions" not in link.arrays                       # cpu: today's link
    assert checked == ["sim"]                                    # the wide exchange's bytes, on the simulator only
    before = views[1].positions(sims[1], envs)
    for _ in range(10):
        for sim in sims:
            sim.step()
    wide, reference = (view.positions(sim, envs) for view, sim in zip(views, sims, strict=True))
    assert np.isfinite(wide).all()
    for segment in ("fem_deform", "fem_material", "fem_reduce", "fem_advance", "fem_rigid_exchange",
                    "fem_rigid_nodal", "fem_rigid_add"):
        assert (segment, 128) in seen, segment
    assert ("fem_rigid_add", 1) not in seen                      # every field sum on the wide layout
    assert_allclose(wide, reference, rtol=0, atol=1e-4)
    crate = [sim.read("qpos")["qpos"] for sim in sims]
    assert_allclose(crate[0], crate[1], rtol=0, atol=1e-4)
    assert np.abs(reference - before).max() > 1e-4               # the beam moved, so the comparison is not empty


def test_wide_options_run_the_reference_on_cpu(model):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                          # the explicit-step estimate may warn
        built = build_fem.build([_fine_beam()], _context(model, device="sim", nenv=1))
    assert built.options[0].partitions == 128
    sim = Sim(model, 1, "cpu", options=built.options)           # cpu ignores the partitions of the Options
    assert layout.partitions(sim._model) == 1
    sim.step()
    assert np.isfinite(built.views["beam"].positions(sim, np.arange(1))).all()


def test_large_mesh_is_not_size_checked_on_cpu(model):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                          # the explicit-step estimate may warn
        built = build_fem.build([_fine_beam()], _context(model, nenv=1))
    assert built.views["beam"].topic == "fem"


def test_history_mesh_beyond_one_partition_is_refused_on_the_simulator(model):
    # the simulator's history kernel loads 51 words per tetrahedron and 12 per node before its first operation
    assert build_fem._history_table_bytes(1536, 425) == 333_744 == 204 * 1536 + 48 * 425
    assert build_fem._history_table_bytes(192, 81) == 43_056
    with pytest.raises(SceneError) as caught:
        build_fem.build([_fine_beam(FemPlastic())], _context(model, device="sim", nenv=1))
    message = str(caught.value)
    assert "has no wide path" in message and "1,536 tetrahedra and 425 nodes" in message
    assert "need 333,744 bytes (204 per tetrahedron and 48 per node)" in message
    assert "with 425 nodes at most 944 tetrahedra could fit" in message
    assert "FemElastic" in message and "'cpu'" in message
    with pytest.warns(UserWarning, match="no body load"):          # cpu: the NumPy history advance, no limit
        built = build_fem.build([_fine_beam(FemPlastic())], _context(model, nenv=1))
    assert built.options[0].history is True


def test_cpu_step_pinned_beam_sags(model):
    body = _beam(pin=True)
    built = build_fem.build([body], _context(model, nenv=2))
    sim = Sim(model, 2, "cpu", options=built.options)
    view = built.views["beam"]
    envs = np.arange(2)
    before = view.positions(sim, envs)
    for _ in range(100):
        sim.step()
    after = view.positions(sim, envs)
    assert np.isfinite(after).all()
    assert_array_equal(after[:, body.pin], before[:, body.pin])
    tip = body.geometry.points[:, 0] >= body.geometry.points[:, 0].max() - 1e-6
    assert np.all(after[:, tip, 2].mean(axis=1) < before[:, tip, 2].mean(axis=1) - 1e-3)
    assert_allclose(after[0], after[1])


# ------------------------------------------------------------------------------------------------ attach

@pytest.mark.parametrize("roots", [None, {}])          # by entity name, then by body name
def test_attach_builds_the_fem_rigid_link(model, roots):
    body = _beam(attach="crate")
    attached = body.attach[0][0]
    built = build_fem.build([body], _context(model, nenv=1, roots=roots))
    assert built.coupled
    option, = built.options
    assert isinstance(option, DeferredOptions) and option.topic == "coupling"
    assert [link.pair for link in option.links] == [("fem", "rigid")]
    view = built.views["beam"]
    assert view.topic == "coupling"
    sim = Sim(model, 1, "cpu", options=built.options)
    link, = option.real.links
    declaration = link.arrays["declaration"]
    assert declaration.nlink == int(attached.sum())
    assert np.all(np.asarray(declaration.owner) >= 0)
    assert np.all(np.asarray(declaration.body_id) == model.body("crate").id)
    controls = link.arrays["controls"]
    assert controls.active.all() and np.all(controls.stiffness > 0) and np.all(controls.damping > 0)
    before = view.positions(sim, np.arange(1))
    for _ in range(20):
        sim.step()
    after = view.positions(sim, np.arange(1))
    assert np.isfinite(after).all() and np.any(after != before)
    gap = sim.solver("coupling").read("link_point_position", "link_anchor_position")
    assert np.abs(gap["link_point_position"] - gap["link_anchor_position"]).max() < 5e-3


def test_attach_binds_every_node_in_float64(model):
    body = _beam(attach="crate")
    built = build_fem.build([body], _context(model, nenv=1, dtype=np.float64))
    Sim(model, 1, "cpu", np.float64, options=built.options)
    link, = built.options[0].real.links
    declaration = link.arrays["declaration"]
    assert declaration.nlink == int(body.attach[0][0].sum())
    assert np.all(np.asarray(declaration.owner) >= 0)


def test_attach_refusals(model):
    context = _context(model, nenv=1)
    with pytest.raises(SceneError, match="fixed to the world"):
        build_fem.build([_beam(attach="post")], context)
    with pytest.raises(SceneError, match="unknown entity or body"):
        build_fem.build([_beam(attach="nothing")], context)
    body = _beam(attach="crate")
    overlap = DeformableBody(kind="fem", name="beam", index=0, geometry=body.geometry, material=body.material,
                             pin=body.attach[0][0], attach=body.attach)
    with pytest.raises(SceneError, match="both pinned and attached"):
        build_fem.build([overlap], context)
    still = mujoco.MjModel.from_xml_string(STILL)
    with pytest.raises(SceneError, match="no degree of freedom"):
        build_fem.build([_beam(attach="block")], _context(still, nenv=1, roots={}))


MOCAP = """<mujoco>
  <option timestep="0.001"/>
  <worldbody>
    <body name="crate" pos="0.25 0 0.5">
      <freejoint/>
      <geom type="box" size=".05 .05 .05" mass="2"/>
    </body>
    <body name="hand" mocap="true" pos="0.6 0 0.5">
      <geom type="sphere" size=".02" mass="0.1"/>
      <body name="grip" pos="0.05 0 0">
        <geom type="box" size=".02 .02 .02" mass="0.5"/>
      </body>
    </body>
  </worldbody>
</mujoco>"""


def test_a_body_fixed_to_a_mocap_body_gets_the_mocap_link_stiffness(monkeypatch):
    # The step holds a body welded under a mocap body as fixed, so its links carry no body term, as for the
    # mocap body itself; a free body's links are softer.
    model = mujoco.MjModel.from_xml_string(MOCAP)
    seen = {}
    real = build_fem._attachments

    def spy(bodies, starts, context, mesh):
        result = real(bodies, starts, context, mesh)
        seen[bodies[0].attach[0][1]] = result[1]
        return result

    monkeypatch.setattr(build_fem, "_attachments", spy)
    for name in ("hand", "grip", "crate"):
        build_fem.build([_beam(attach=name)], _context(model, nenv=1, roots={}))
    assert seen["grip"].size and np.all(seen["grip"] > 0)
    assert_array_equal(seen["grip"], seen["hand"])
    assert np.all(seen["crate"] < seen["hand"])
