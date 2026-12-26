"""Hand-enumerated static boundary ownership on small Cartesian grids."""

import numpy as np
import pytest

from neuron_sim.mpm.core.scene_mpm_boundary import Region, load_mpm_boundary


def test_six_faces_edges_corners_and_interior():
    walls = [Region(face, 'normal') for face in ('x-', 'x+', 'y-', 'y+', 'z-', 'z+')]
    result = load_mpm_boundary((3, 3, 3), 1, walls)
    assert result.region_nodes == (
        (0, 1, 2, 3, 4, 5, 6, 7, 8), (18, 19, 20, 21, 22, 23, 24, 25, 26),
        (0, 1, 2, 9, 10, 11, 18, 19, 20), (6, 7, 8, 15, 16, 17, 24, 25, 26),
        (0, 3, 6, 9, 12, 15, 18, 21, 24), (2, 5, 8, 11, 14, 17, 20, 23, 26),
    )
    ownership = [
        (0, 2, 4), (0, 2), (0, 2, 5), (0, 4), (0,), (0, 5), (0, 3, 4), (0, 3), (0, 3, 5),
        (2, 4), (2,), (2, 5), (4,), (), (5,), (3, 4), (3,), (3, 5),
        (1, 2, 4), (1, 2), (1, 2, 5), (1, 4), (1,), (1, 5), (1, 3, 4), (1, 3), (1, 3, 5),
    ]
    assert result.active == {(node, 0): ids for node, ids in enumerate(ownership) if ids}
    assert result.conflicts == {(node, 0): ids for node, ids in enumerate(ownership) if len(ids) > 1}
    assert result.periodic == (False, False, False)


@pytest.mark.parametrize(('face', 'bounds', 'nodes'), [
    ('x+', ((1, 3), (2, 4)), (18, 19, 22, 23)),
    ('y-', ((0, 2), (1, 3)), (1, 2, 13, 14)),
    ('z+', ((1, 2), (0, 2)), (15, 19)),
])
def test_tangential_ranges(face, bounds, nodes):
    result = load_mpm_boundary((2, 3, 4), 3, [Region(face, 'sticky', bounds, material_mask=5)])
    assert result.region_nodes == (nodes,)
    assert result.active == {(node, material): (0,) for node in nodes for material in (0, 2)}
    assert not result.conflicts


def test_local_priority_and_material_isolation():
    result = load_mpm_boundary((2, 2, 2), 2, [
        Region('x-', 'normal', priority=-2),
        Region('x-', 'sticky', ((0, 1), (0, 2)), 'belt', 2, 7),
        Region('z-', 'normal', material_mask=2, priority=1),
    ], {'belt': (0, 0, 2)})
    assert result.active == {
        (0, 0): (0,), (1, 0): (0,), (2, 0): (0,), (3, 0): (0,),
        (0, 1): (1,), (1, 1): (1,), (2, 1): (2,), (3, 1): (0,), (4, 1): (2,), (6, 1): (2,),
    }
    assert result.conflicts == {(0, 1): (1, 2, 0), (1, 1): (1, 0), (2, 1): (2, 0)}
    assert result.regions[0].material_mask == 3
    assert result.regions[1].motion == 'belt'
    assert result.regions[1].priority == 7


def test_equal_conditions_coalesce_only_on_same_face():
    walls = [Region('x-', 'normal'), Region('y+', 'normal', motion='lift'), Region('x-', 'normal')]
    result = load_mpm_boundary((1, 1, 1), 1, walls, {'lift': (0, 1, 0)})
    assert result.conflicts == {(0, 0): (0, 1, 2)}
    assert result.active == {(0, 0): (0, 1)}


def test_disjoint_masks_do_not_compete():
    result = load_mpm_boundary((1, 1, 1), 2, [
        Region('y+', 'normal', material_mask=1), Region('y+', 'sticky', material_mask=2),
    ])
    assert result.active == {(0, 0): (0,), (0, 1): (1,)}
    assert not result.conflicts


def test_opposite_pairs_leave_transverse_wall_intact():
    regions = [Region(face, 'periodic') for face in ('z+', 'x-', 'z-', 'x+')]
    result = load_mpm_boundary((2, 3, 2), 1, [*regions, Region('y+', 'normal')])
    assert result.periodic == (True, False, True)
    assert result.region_nodes == ((), (), (), (), (4, 5, 10, 11))
    assert result.active == {(4, 0): (4,), (5, 0): (4,), (10, 0): (4,), (11, 0): (4,)}
    assert not result.conflicts


def test_empty_scene():
    result = load_mpm_boundary((1, 2, 3), 4, [])
    assert result.grid_shape == (1, 2, 3) and result.nmaterial == 4
    assert result.regions == result.region_nodes == ()
    assert not result.active and not result.conflicts and not result.motions


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_snapshot(dtype):
    velocity = np.array([-2.5, 0, 1.25], dtype=dtype)
    bounds = [[0, 1], [0, 2]]
    walls = [Region('y-', 'normal', bounds, 'drive', friction=dtype(0.25))]
    result = load_mpm_boundary(np.array([1, 2, 2]), 1, walls, {'drive': velocity})
    np.testing.assert_array_equal(velocity, [-2.5, 0, 1.25])
    velocity[:] = 9
    bounds[0][1] = 0
    walls.clear()
    assert result.motions == {'drive': (-2.5, 0, 1.25)}
    assert result.regions == (Region('y-', 'normal', ((0, 1), (0, 2)), 'drive', 1, 0, 0.25),)
    with pytest.raises(TypeError):
        result.active[0, 0] = ()


@pytest.mark.parametrize('shape', [(1, 2), (1, 2, 0), (-1, 2, 2), (True, 2, 2), (2.0, 2, 2), (2**30, 2, 1)])
def test_invalid_shape(shape):
    with pytest.raises(ValueError, match='grid_shape'):
        load_mpm_boundary(shape, 1, [])


@pytest.mark.parametrize('bounds', [
    ((-1, 1), (0, 2)), ((1, 1), (0, 2)), ((0, 1), (2, 1)), ((0, 3), (0, 1)),
    ((0, 1), (0, 4)), ((0, 1.5), (0, 1)), ((0, 1),), ((0, 1), (0, 1, 2)),
])
def test_invalid_ranges(bounds):
    with pytest.raises(ValueError):
        load_mpm_boundary((2, 4, 3), 1, [Region('y+', 'normal', bounds)])


@pytest.mark.parametrize('region', [
    Region('x', 'normal'), Region('x-', 'unknown'), Region('x-', 'sticky', motion='absent'),
    Region('x-', 'normal', friction=-1), Region('x-', 'normal', friction=np.nan),
    Region('x-', 'sticky', friction=1), Region('x-', 'normal', priority=True),
    Region('x-', 'normal', material_mask=0), Region('x-', 'normal', material_mask=-1),
    Region('x-', 'normal', material_mask=4), Region('x-', 'normal', material_mask=1.0),
])
def test_invalid_region(region):
    with pytest.raises(ValueError):
        load_mpm_boundary((2, 2, 2), 2, [region])


@pytest.mark.parametrize('motions', [{'a': (0, 1)}, {'': (1, 2, 3)}, {'a': (np.inf, 1, 0)}, {'a': (0, False, 1)}])
def test_invalid_source(motions):
    with pytest.raises(ValueError):
        load_mpm_boundary((2, 2, 2), 1, [], motions)


@pytest.mark.parametrize('regions', [
    [Region('x+', 'periodic')],
    [Region('x-', 'periodic'), Region('y+', 'periodic')],
    [Region('y-', 'periodic'), Region('y+', 'periodic'), Region('y-', 'periodic')],
    [Region('y-', 'periodic'), Region('y+', 'periodic'), Region('y+', 'normal', priority=9)],
    [Region('y-', 'periodic'), Region('y+', 'periodic', material_mask=1)],
    [Region('y-', 'periodic'), Region('y+', 'periodic', ((0, 1), (0, 1)))],
])
def test_invalid_periodic(regions):
    with pytest.raises(ValueError, match='periodic'):
        load_mpm_boundary((2, 2, 2), 2, regions)


@pytest.mark.parametrize('other', [
    Region('x-', 'sticky'), Region('x-', 'normal', friction=0.5), Region('x-', 'normal', motion='drive'),
    Region('y+', 'sticky', motion='drive'), Region('x+', 'normal', motion='drive'),
])
def test_incompatible_top_tier(other):
    with pytest.raises(ValueError, match='node/material'):
        load_mpm_boundary((1, 2, 3), 1, [Region('x-', 'normal'), other], {'drive': (1, 2, 3)})
