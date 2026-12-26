"""USD tetrahedral meshes and particle sets as deformable sources: ``Scene.add_deformable(tets=..., points=...)``
on the cpu, from the readers of ``ns.usd`` and from plain arrays, with the refusals of each kind."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

import neuron_sim as ns
from neuron_sim import deformables as nd
from neuron_sim.errors import SceneError

HEADER = "#usda 1.0\n"

# Two tetrahedra sharing a face, the second authored with negative orientation; two material ids.
TETS = HEADER + """def TetMesh "Beam" {
    custom uniform int[] materialIds = [3, 1]
    int4[] tetVertexIndices = [(0,1,2,3), (0,1,2,4)]
    point3f[] points = [(0,0,0), (0.25,0,0), (0,0.5,0), (0,0,0.125), (0,0,-0.25)]
}"""

SPACING = 0.0625                     # exact in float32, so the stage values compare exactly


def _lattice(counts, offset=(0.0, 0.0, 0.0)):
    """Lattice points ``SPACING`` apart, ``counts`` per axis, shifted by ``offset``."""
    axes = [np.arange(count) * SPACING + shift for count, shift in zip(counts, offset, strict=False)]
    return np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)


def _points_prim(name, points, widths=None):
    rows = ", ".join(f"({x!r},{y!r},{z!r})" for x, y, z in points.tolist())
    extra = "" if widths is None else f" float[] widths = [{widths!r}]"
    return f'def Points "{name}" {{ point3f[] points = [{rows}]{extra} }}\n'


# A metre stage: one particle set of a 2 x 2 x 2 lattice with constant widths of one spacing, and one with a
# 2 x 2 x 1 lattice and no widths.
WATER = _lattice((2, 2, 2))
FOAM = _lattice((2, 2, 1), offset=(0.0, 0.0, 0.5))
STAGE = (HEADER + "(metersPerUnit = 1)\n" + _points_prim("Water", WATER, widths=SPACING)
         + _points_prim("Foam", FOAM))
BARE = HEADER + "(metersPerUnit = 1)\n" + _points_prim("Foam", FOAM)

DOMAIN = ((-0.5, -0.5, 0.0), (0.5, 0.5, 1.0))


def _particle_body(kind, points, **keywords):
    material = nd.SphLiquid() if kind == "sph" else nd.MpmElastic()
    return ns.Scene().add_deformable(kind, points=points, material=material, domain=DOMAIN, **keywords)


# --------------------------------------------------------------------------------------------- tetrahedra

def test_a_stage_tet_mesh_is_a_fem_source():
    layout = ns.usd.tet_meshes(TETS)
    beam = ns.Scene().add_deformable("fem", tets=layout, pos=(0.0, 0.0, 1.0))
    assert beam.count == len(layout.points) == 5
    assert_array_equal(beam.tets, layout.tets)
    assert_allclose(beam.rest_positions, layout.points.astype(np.float64) + (0.0, 0.0, 1.0))
    assert beam.rest_positions.dtype == np.float64


def test_tet_arrays_are_a_fem_source():
    layout = ns.usd.tet_meshes(TETS)
    beam = ns.Scene().add_deformable("fem", tets=(layout.points, layout.tets), pos=(0.0, 0.0, 1.0))
    assert beam.count == 5
    assert_array_equal(beam.tets, layout.tets)
    assert_allclose(beam.rest_positions, layout.points.astype(np.float64) + (0.0, 0.0, 1.0))


def test_authored_tet_arrays_are_oriented():
    nodes = [[0, 0, 0], [0.25, 0, 0], [0, 0.5, 0], [0, 0, 0.125], [0, 0, -0.25]]
    beam = ns.Scene().add_deformable("fem", tets=(nodes, [[0, 1, 2, 3], [0, 1, 2, 4]]))
    corners = beam.rest_positions[beam.tets]
    edge = corners[:, 1:] - corners[:, :1]
    assert np.all(np.einsum("ij,ij->i", edge[:, 0], np.cross(edge[:, 1], edge[:, 2])) > 0)


def test_a_stage_tet_mesh_is_a_pbd_solid_source():
    layout = ns.usd.tet_meshes(TETS)
    solid = ns.Scene().add_deformable("pbd", tets=layout, material=nd.PbdElastic())
    assert solid.count == 5
    assert_array_equal(solid.tets, layout.tets)


def test_a_fem_body_from_a_stage_builds_at_rest():
    scene = ns.Scene(dt=1e-3)
    scene.add_plane()
    beam = scene.add_deformable("fem", tets=ns.usd.tet_meshes(TETS), pos=(0.0, 0.0, 1.0),
                                material=nd.FemElastic(youngs_modulus=2e5))
    scene.build(nenv=2, device="cpu")
    positions = beam.get_positions()
    assert positions.shape == (2, 5, 3)
    assert_allclose(positions, np.broadcast_to(beam.rest_positions, positions.shape), atol=1e-6)


def test_resolution_is_refused_with_tets():
    scene = ns.Scene()
    with pytest.raises(SceneError, match="resolution"):
        scene.add_deformable("fem", tets=ns.usd.tet_meshes(TETS), resolution=0.05)
    with pytest.raises(SceneError, match="resolution"):
        scene.add_deformable("pbd", tets=ns.usd.tet_meshes(TETS), resolution=0.05)
    assert scene.entities() == ()


# --------------------------------------------------------------------------------------------- particles

@pytest.mark.parametrize("kind", ["sph", "mpm"])
def test_stage_particles_are_a_particle_source(kind):
    water, foam = ns.usd.particles(STAGE)
    body = _particle_body(kind, [water, foam], pos=(0.1, 0.0, 0.2))
    assert body.count == len(WATER) + len(FOAM) == 12
    assert_allclose(body.rest_positions, np.concatenate([water.position, foam.position]) + (0.1, 0.0, 0.2))
    assert_allclose(body.rest_positions[:8], WATER + (0.1, 0.0, 0.2))
    geometry = body._body.geometry
    assert geometry.spacing == pytest.approx(SPACING)                # the widths of the first set
    assert_allclose(geometry.volume, SPACING ** 3)


@pytest.mark.parametrize("kind", ["sph", "mpm"])
def test_one_particle_set_or_an_array_without_widths_measures_the_spacing(kind):
    foam, = ns.usd.particles(BARE)
    for points in (foam, FOAM, FOAM.tolist()):
        body = _particle_body(kind, points)
        assert body.count == 4
        assert_allclose(body.rest_positions, FOAM)
        assert body._body.geometry.spacing == pytest.approx(SPACING)


@pytest.mark.parametrize("kind", ["sph", "mpm"])
def test_resolution_sets_the_spacing_of_given_points(kind):
    body = _particle_body(kind, ns.usd.particles(STAGE), resolution=0.1)
    assert body._body.geometry.spacing == pytest.approx(0.1)
    assert_allclose(body._body.geometry.volume, 0.1 ** 3)


@pytest.mark.parametrize("kind", ["sph", "mpm", "pbd"])
def test_resolution_of_given_points_is_a_world_spacing_under_a_scale(kind):
    material = {"sph": nd.SphLiquid(), "mpm": nd.MpmElastic(), "pbd": nd.PbdParticles()}[kind]
    keywords = {} if kind == "pbd" else {"domain": DOMAIN}
    body = ns.Scene().add_deformable(kind, points=WATER, material=material, scale=2.0, resolution=0.1,
                                     **keywords)
    assert_allclose(body.rest_positions, 2.0 * WATER)
    assert body._body.geometry.spacing == pytest.approx(0.1)
    assert_allclose(body._body.geometry.volume, 0.1 ** 3)


def test_pbd_particles_take_stage_points():
    water, _ = ns.usd.particles(STAGE)
    drops = ns.Scene().add_deformable("pbd", points=water, material=nd.PbdParticles(), pos=(0.0, 0.0, 0.5))
    assert drops.count == 8
    assert_allclose(drops.rest_positions, WATER + (0.0, 0.0, 0.5))


def test_the_stage_velocities_are_not_used():
    text = HEADER + '(metersPerUnit = 1)\ndef Points "Spray" { point3f[] points = [(0,0,0), (0.0625,0,0)] ' \
                    'vector3f[] velocities = [(1,0,0), (0,2,0)] }'
    scene = ns.Scene(dt=1e-3, integrator="euler")
    body = scene.add_deformable("sph", points=ns.usd.particles(text), material=nd.SphLiquid(), domain=DOMAIN,
                                pos=(0.0, 0.0, 0.3), velocity=(0.0, 0.0, -0.5))
    assert body.count == 2
    scene.build(nenv=1, device="cpu")
    assert_allclose(body.get_velocities()[0], np.broadcast_to((0.0, 0.0, -0.5), (2, 3)), atol=1e-6)


# --------------------------------------------------------------------------------------------- refusals

@pytest.mark.parametrize("kind, keywords, match", [
    ("cloth", dict(points=WATER, material=nd.Cloth()), "cloth bodies take shape=, mesh=, not points="),
    ("cable", dict(points=WATER, material=nd.Cable()), "cable bodies take shape=, not points="),
    ("cloth", dict(tets=(WATER[:4], [[0, 1, 2, 3]]), material=nd.Cloth()), "not tets="),
    ("mpm", dict(tets=(WATER[:4], [[0, 1, 2, 3]])), "mpm bodies take shape=, mesh=, points=, not tets="),
    ("sph", dict(tets=(WATER[:4], [[0, 1, 2, 3]])), "not tets="),
    ("fem", dict(points=WATER), "fem bodies take shape=, mesh=, file=, tets=, not points="),
    ("pbd", dict(points=WATER, material=nd.PbdElastic()), "only PbdParticles"),
    ("pbd", dict(tets=(WATER[:4], [[0, 1, 2, 3]]), material=nd.PbdParticles()), "only PbdElastic"),
    ("sph", dict(points=WATER, material=nd.SphLiquid(), sampler="poisson"), "given points are used as they are"),
])
def test_a_kind_refuses_the_array_source_it_does_not_take(kind, keywords, match):
    scene = ns.Scene()
    with pytest.raises(SceneError, match=match):
        scene.add_deformable(kind, **keywords)
    assert scene.entities() == ()


@pytest.mark.parametrize("sources, listed", [
    (dict(tets=(WATER[:4], [[0, 1, 2, 3]]), points=WATER), "tets=, points="),
    (dict(shape=nd.Box((0.1, 0.1, 0.1)), points=WATER), "shape=, points="),
    (dict(file="beam.msh", tets=(WATER[:4], [[0, 1, 2, 3]])), "file=, tets="),
    ({}, "none"),
])
def test_two_sources_are_refused(sources, listed):
    with pytest.raises(SceneError, match=f"exactly one of shape=, mesh=, file=, tets= and points=; got {listed}"):
        ns.Scene().add_deformable("fem", **sources)


@pytest.mark.parametrize("tets, match", [
    ("beam.msh", "tets must be a tetrahedral layout"),
    ((np.zeros((4, 2)), [[0, 1, 2, 3]]), r"nodes of tets= must have shape \(n, 3\)"),
    ((np.zeros((4, 3)), [[0.0, 1.0, 2.0, 3.0]]), "integer node indices"),
    ((np.zeros((4, 3)), [[0, 1, 2]]), "integer node indices"),
    ((np.zeros((4, 3)), [[0, 1, 2, 3]]), "degenerate"),
])
def test_bad_tets_are_refused(tets, match):
    with pytest.raises(SceneError, match=match):
        ns.Scene().add_deformable("fem", tets=tets)


@pytest.mark.parametrize("points, match", [
    (np.zeros((4, 2)), r"points must have shape \(n, 3\)"),
    ("a set and an array", "mixes particle sets"),
    (np.zeros((0, 3)), "no row"),
    ([[0.0, 0.0, 0.0]], "single point"),
    ([[0.0, 0.0, 0.0], [np.inf, 0.0, 0.0]], "finite"),
])
def test_bad_points_are_refused(points, match):
    if isinstance(points, str):
        points = [ns.usd.particles(BARE)[0], np.zeros(3)]
    with pytest.raises(SceneError, match=match):
        _particle_body("sph", points)
