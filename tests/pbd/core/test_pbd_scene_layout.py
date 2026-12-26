"""Closed-form mesh checks and direct reads by the PBD reference functions."""

from math import pi, sqrt

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.pbd.core.pbd_scene_layout import pbd_scene_layout
from neuron_sim.pbd.core.pbd_area_step.reference import pbd_area_step
from neuron_sim.pbd.core.pbd_dihedral.reference import pbd_dihedral
from neuron_sim.pbd.core.pbd_mixed_step.reference import pbd_mixed_step

POINTS = [[0, 0, 0], [2, 0, 0], [0, 3, 0], [0, 0, 4], [0, 0, -2]]
MASS = [0, 1, 2, 0, 3]
FACES = [[0, 1, 2], [1, 0, 3]]
CELLS = [[0, 1, 2, 3], [0, 1, 2, 4]]
KINDS = ('distance', 'area', 'dihedral', 'volume')


def mesh(dtype=np.float64, **kwargs):
    return pbd_scene_layout(np.array(POINTS, dtype), MASS, FACES, CELLS, **kwargs)


def check_rest(table, rows, expected):
    assert_array_equal(table.endpoints, rows)
    assert_array_equal(table.fixed, np.asarray(MASS)[rows] == 0)
    reference = np.asarray(expected, np.float64)
    error = np.abs(table.rest.astype(np.float64) - reference) / (np.abs(reference) + 1)
    ratio = error.max() / (16 * np.finfo(table.rest.dtype).eps)
    assert ratio <= 1


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_all_tables(dtype):
    scene = mesh(dtype)
    pairs = [[0, 1], [0, 2], [0, 3], [0, 4], [1, 2], [1, 3], [1, 4], [2, 3], [2, 4]]
    check_rest(scene.distance, pairs, [2, 3, 4, 2, sqrt(13), sqrt(20), sqrt(8), 5, sqrt(13)])
    check_rest(scene.area, FACES, [3, 4])
    check_rest(scene.dihedral, [[0, 1, 2, 3]], [-pi / 2])
    check_rest(scene.volume, CELLS, [4, -2])
    assert scene.distance.identity == tuple(('distance', *pair) for pair in pairs)
    assert scene.area.identity == (('area', 0, 1, 2), ('area', 0, 1, 3))
    assert scene.dihedral.identity == (('dihedral', 0, 1, 2, 3),)
    assert scene.volume.identity == (('volume', 0, 1, 2, 3), ('volume', 0, 1, 2, 4))
    for kind in KINDS:
        table = getattr(scene, kind)
        assert table.fixed.dtype == bool
        assert table.rest.dtype == table.strength.dtype == table.compliance.dtype == dtype


@pytest.mark.parametrize('families', [(), *[(kind,) for kind in KINDS], ('area', 'volume')])
def test_selection(families):
    scene = mesh(families=families)
    for kind, count, width in zip(KINDS, (9, 2, 1, 2), (2, 3, 4, 4), strict=True):
        table = getattr(scene, kind)
        size = count if kind in families else 0
        assert table.endpoints.shape == table.fixed.shape == (size, width)
        assert table.rest.shape == table.material.shape == table.strength.shape == table.compliance.shape == (size,)
        assert len(table.identity) == len(table.regions) == size


def test_only_explicit_faces():
    scene = pbd_scene_layout(POINTS, MASS, tetrahedra=CELLS)
    assert len(scene.distance.rest) == 9
    assert not scene.area.identity and not scene.dihedral.identity


def test_surface_only():
    scene = pbd_scene_layout(POINTS, MASS, FACES)
    check_rest(scene.distance, [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3]], [2, 3, 4, sqrt(13), sqrt(20)])
    assert not scene.volume.identity


def test_reorder_with_materials():
    options = dict(materials=[[.25, .125], [.75, 0]], region_material=[1, 0],
                   edge_material={(1, 0): 0, (0, 2): 1, (1, 2): 0})
    scene = mesh(tetrahedron_region=[0, 1], **options)
    other = pbd_scene_layout(POINTS, MASS, FACES[::-1], CELLS[::-1], tetrahedron_region=[1, 0], **options)
    for kind in KINDS:
        table = getattr(scene, kind)
        for field, value in vars(table).items():
            actual = getattr(getattr(other, kind), field)
            if isinstance(value, tuple):
                assert value == actual
            else:
                assert_array_equal(value, actual)
    assert_array_equal(scene.distance.material, [0, 1, 1, 0, 0, 1, 0, 1, 0])
    assert scene.distance.regions == ((0, 1), (0, 1), (0,), (1,), (0, 1), (0,), (1,), (0,), (1,))
    assert_array_equal(scene.volume.strength, [.75, .25])
    assert_array_equal(scene.volume.compliance, [0, .125])
    assert_array_equal(scene.area.material, [1, 1])
    assert_array_equal(scene.dihedral.strength, [.75])


@pytest.mark.parametrize('options', [dict(boundary_edges=[[1, 0]]),
                                     dict(triangle_region=[0, 1], region_material=[0, 0])])
def test_no_hinge_across_boundary(options):
    scene = pbd_scene_layout(POINTS, MASS, FACES, **options)
    assert not scene.dihedral.identity
    assert len(scene.distance.rest) == 5
    assert_array_equal(scene.area.rest, [3, 4])


def test_distinct_materials_on_surface():
    options = dict(triangle_region=[1, 0], region_material=[0, 1], materials=[[1, 0], [.5, .25]])
    with pytest.raises(ValueError, match='conflicting materials'):
        pbd_scene_layout(POINTS, MASS, FACES, **options)
    scene = pbd_scene_layout(POINTS, MASS, FACES, edge_material={(0, 1): 1}, **options)
    assert_array_equal(scene.distance.compliance, [.25, .25, 0, .25, 0])
    assert_array_equal(scene.area.strength, [.5, 1])
    assert not scene.dihedral.identity
    areas = pbd_scene_layout(POINTS, MASS, FACES[::-1], families=['area'], **(options | dict(triangle_region=[0, 1])))
    assert_array_equal(areas.area.strength, [.5, 1])


def test_winding_and_flat_hinge():
    reversed_scene = pbd_scene_layout(POINTS, MASS, [[1, 0, 2], [0, 1, 3]], [[0, 2, 1, 3]])
    check_rest(reversed_scene.dihedral, [[0, 1, 3, 2]], [pi / 2])
    check_rest(reversed_scene.volume, [[0, 2, 1, 3]], [-4])
    flat = pbd_scene_layout(POINTS, MASS, [[0, 1, 3], [1, 0, 4]])
    check_rest(flat.dihedral, [[0, 1, 3, 4]], [0])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_multiple_hinges(dtype):
    points = np.array(POINTS[:4] + [[2, 0, -2]], dtype)
    faces = FACES + [[0, 2, 4]]
    for order in (faces, faces[::-1]):
        scene = pbd_scene_layout(points, MASS, order)
        check_rest(scene.dihedral, [[0, 1, 2, 3], [0, 2, 4, 1]], [-pi / 2, 3 * pi / 4])
        cut = pbd_scene_layout(points, MASS, order, boundary_edges=[[0, 1]])
        assert cut.dihedral.identity == (('dihedral', 0, 2, 1, 4),)
        check_rest(cut.dihedral, [[0, 2, 4, 1]], [3 * pi / 4])


def test_coincident_separate_patches_are_not_welded():
    scene = pbd_scene_layout(POINTS[:3] * 2, [0] * 6, [[0, 1, 2], [4, 3, 5]])
    assert not scene.dihedral.identity
    assert_array_equal(scene.distance.endpoints, [[0, 1], [0, 2], [1, 2], [3, 4], [3, 5], [4, 5]])
    assert scene.distance.fixed.all()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_reference_state(dtype, nenv):
    scene = mesh(dtype)
    position = np.broadcast_to(scene.position, (nenv, 5, 3)).copy()
    weights = np.broadcast_to(scene.inv_mass, (nenv, 5))
    valid = np.ones(weights.shape, bool)
    zero = np.zeros_like(position)
    args = (.125, position, zero, zero, weights)
    mixed = pbd_mixed_step(*args, valid, **scene.mixed_kwargs(nenv), iterations=3)
    results = [mixed]
    for step, table in ((pbd_area_step, scene.area), (pbd_dihedral, scene.dihedral)):
        targets = np.broadcast_to(table.rest, (nenv, len(table.rest)))
        results.append(step(*args, targets, table.endpoints, valid, np.ones(targets.shape, bool), 3))
    for result in results:
        assert_array_equal(result.position, np.broadcast_to(np.array(POINTS, dtype), position.shape))
        assert_array_equal(result.velocity, 0)


def test_mixed_active_projection():
    scene = pbd_scene_layout(POINTS, [0, 0, 0, 1, 0], tetrahedra=CELLS[:1], families=['volume'], materials=[[.5, 0]])
    position = scene.position[None].copy()
    position[0, 3, 2] = 6
    zero = np.zeros_like(position)
    result = pbd_mixed_step(.25, position, zero, zero, scene.inv_mass[None], np.ones((1, 5), bool),
                            **scene.mixed_kwargs(1), iterations=1)
    assert_array_equal(result.position[0, 3], [0, 0, 5])
    assert_array_equal(result.velocity[0, 3], [0, 0, -4])


@pytest.mark.parametrize('options, reason', [
    (dict(triangles=[[0, 1]]), 'shape'), (dict(triangles=[[0., 1., 2.]]), 'integer'),
    (dict(triangles=[[-1, 1, 2]]), 'range'), (dict(tetrahedra=[[0, 1, 2, 5]]), 'range'),
    (dict(triangles=[[0, 1, 1]]), 'repeated'), (dict(tetrahedra=[[0, 1, 2, 2]]), 'repeated'),
    (dict(triangles=[[0, 1, 2], [2, 1, 0]]), 'duplicate'),
    (dict(tetrahedra=[[0, 1, 2, 3], [1, 0, 2, 3]]), 'duplicate'),
    (dict(triangles=[[0, 3, 4]]), 'degenerate'), (dict(tetrahedra=[[0, 1, 3, 4]]), 'degenerate'),
    (dict(triangles=FACES + [[0, 1, 4]]), 'non-manifold'), (dict(triangles=[[0, 1, 2], [0, 1, 3]]), 'winding'),
    (dict(position=POINTS + [[1, 1, 1]], inv_mass=MASS + [1], tetrahedra=CELLS + [[0, 1, 2, 5]]), 'non-manifold'),
    (dict(triangles=FACES, boundary_edges=[[2, 3]]), 'not on surface'),
    (dict(triangles=FACES, edge_material={(2, 3): 0}), 'missing edge'),
    (dict(triangles=FACES, edge_material={(1, 0): 0, (0, 1): 0}), 'duplicate'),
    (dict(triangles=FACES, triangle_region=[0, 1]), 'range'), (dict(tetrahedra=CELLS, tetrahedron_region=[0]), 'shape'),
    (dict(region_material=[-1]), 'range'), (dict(materials=[[1, -1]]), 'material'),
    (dict(materials=[[np.nan, 0]]), 'material'), (dict(families=['angle']), 'unknown'),
    (dict(inv_mass=[1, -1, 0, 0, 0]), 'inv_mass'), (dict(position=[[np.inf, 1, 2]] * 5), 'finite'),
])
def test_reject_invalid(options, reason):
    with pytest.raises(ValueError, match=reason):
        pbd_scene_layout(**(dict(position=POINTS, inv_mass=MASS) | options))
