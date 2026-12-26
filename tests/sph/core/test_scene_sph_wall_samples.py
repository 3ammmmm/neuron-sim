"""Closed-form surfaces and validation for static SPH wall tables."""

from dataclasses import fields

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.sph.core.scene_sph_wall_samples import load_sph_wall_samples


def _scene():
    return dict(
        nbody=5, nmaterial=3,
        body_id=np.array([3, 1, 3, 1]),
        boundary_id=np.array([9, 41, 2, 17]),
        boundary_local=np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0], [1, 0, 0]]),
        boundary_normal=np.array([[1, 0, 0], [0, 0, 2], [0, -1, 0], [-1, 0, 0]]),
        boundary_area=np.array([4., 0., 1., 3.]),
        material_id=np.array([0, 2, 1, 2]),
        boundary_valid=np.array([False, True, True, True]),
    )


@pytest.mark.parametrize('order', [[0, 1, 2, 3], [2, 0, 3, 1], [3, 2, 1, 0]])
def test_independent_bodies(order):
    scene = _scene()
    for name, column in scene.items():
        if isinstance(column, np.ndarray):
            scene[name] = column[order]
    table = load_sph_wall_samples(**scene)
    assert_array_equal(table.body_offset, [0, 0, 2, 2, 4, 4])
    assert_array_equal(table.body_id, [1, 1, 3, 3])
    assert_array_equal(table.boundary_id, [17, 41, 2, 9])
    assert_array_equal(table.boundary_local, [[1, 0, 0], [0, 0, 1], [0, -1, 0], [1, 0, 0]])
    assert_array_equal(table.boundary_normal, [[-1, 0, 0], [0, 0, 2], [0, -1, 0], [1, 0, 0]])
    assert_array_equal(table.boundary_area, [3, 0, 1, 4])
    assert_array_equal(table.material_id, [2, 2, 1, 0])
    assert_array_equal(table.boundary_valid, [True, True, True, False])
    assert table.boundary_valid.dtype == np.bool_
    assert table.boundary_area[table.boundary_valid].sum() == 4


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_plane_strips(dtype):
    table = load_sph_wall_samples(
        1, 2, body_id=[0, 0, 0], boundary_id=[30, 10, 20],
        boundary_local=[[4.5, 1, -2], [0.5, 1, -2], [2, 1, -2]],
        boundary_normal=[[0, 0, -1]] * 3, boundary_area=[6, 2, 4],
        material_id=[1, 0, 1], boundary_valid=[True] * 3, dtype=dtype,
    )
    assert_array_equal(table.boundary_local, [[0.5, 1, -2], [2, 1, -2], [4.5, 1, -2]])
    assert_array_equal(table.boundary_normal, [[0, 0, -1]] * 3)
    assert_array_equal(table.material_id, [0, 1, 1])
    assert_array_equal(table.boundary_area, [2, 4, 6])
    assert table.boundary_area.sum() == 6 * 2
    for column in (table.boundary_local, table.boundary_normal, table.boundary_area):
        assert column.dtype == dtype


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_sphere_equal_patches(dtype):
    axes = np.vstack((np.eye(3), -np.eye(3)))
    radius = 2
    area = 4 * np.pi * radius**2
    table = load_sph_wall_samples(
        2, 1, body_id=[1] * 6, boundary_id=[5, 4, 3, 2, 1, 0],
        boundary_local=radius * axes[::-1], boundary_normal=axes[::-1],
        boundary_area=[area / 6] * 6, material_id=[0] * 6, boundary_valid=[True] * 6, dtype=dtype,
    )
    assert_array_equal(table.body_offset, [0, 0, 6])
    assert_array_equal(table.boundary_local, radius * axes)
    assert_array_equal(table.boundary_normal, axes)
    assert_array_equal(table.boundary_area, np.full(6, area / 6, dtype=dtype))
    assert abs(float(table.boundary_area.sum()) - area) <= 16 * np.finfo(dtype).eps * (area + 1)


@pytest.mark.parametrize('nbody', [0, 7])
def test_empty(nbody):
    empty = np.empty(0, dtype=int)
    table = load_sph_wall_samples(
        nbody, 0, body_id=empty, boundary_id=empty, material_id=empty,
        boundary_local=np.empty((0, 3)), boundary_normal=np.empty((0, 3)),
        boundary_area=[], boundary_valid=np.empty(0, dtype=bool),
    )
    assert_array_equal(table.body_offset, np.zeros(nbody + 1))
    assert table.boundary_local.shape == table.boundary_normal.shape == (0, 3)
    assert table.boundary_id.shape == table.boundary_valid.shape == (0,)


def test_readonly_snapshot():
    scene = _scene()
    table = load_sph_wall_samples(**scene)
    for field in fields(table):
        column = getattr(table, field.name)
        assert not column.flags.writeable
        if field.name in scene:
            assert scene[field.name].flags.writeable
            assert not np.shares_memory(column, scene[field.name])


@pytest.mark.parametrize(('name', 'value'), [
    ('nbody', -1), ('nmaterial', 3.5), ('nbody', True), ('dtype', np.float16),
    ('body_id', [0, 1, 2, 5]), ('body_id', [-1, 0, 1, 2]), ('body_id', [0., 1., 2., 3.]),
    ('material_id', [3, 1, 2, 0]), ('material_id', [0, -1, 0, 0]), ('material_id', [0, 1]),
    ('boundary_id', [9, 41, 9, 17]), ('boundary_id', [9, 41, 41, 17]),
    ('boundary_id', [0, 1, 2, -1]), ('boundary_id', np.array([0, 1, 2, 2**63], dtype=np.uint64)),
    ('boundary_area', [-1, 2, 3, 4]), ('boundary_area', [0, np.nan, 2, 3]),
    ('boundary_area', [0, 1, np.inf, 3]), ('boundary_area', np.ones((4, 1))),
    ('boundary_normal', np.zeros((4, 3))), ('boundary_normal', [[0, 1, np.inf]] * 4),
    ('boundary_normal', np.ones((3, 4))), ('boundary_local', np.zeros((4, 2))),
    ('boundary_local', [[np.nan, 0, 0]] * 4), ('boundary_valid', [1, 0, 1, 1]),
    ('boundary_valid', [[True] * 4]),
])
def test_invalid_column(name, value):
    with pytest.raises(ValueError, match=name):
        load_sph_wall_samples(**{**_scene(), name: value})


@pytest.mark.parametrize('weight', [1e40, -1e-60])
def test_invalid_area_before_or_after_cast(weight):
    with pytest.raises(ValueError, match='boundary_area'):
        load_sph_wall_samples(**{**_scene(), 'boundary_area': [1, 2, 3, weight]}, dtype=np.float32)
