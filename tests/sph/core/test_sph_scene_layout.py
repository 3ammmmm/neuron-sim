"""Independent packed rows and neighbor identities for decoded SPH points."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.sph.core.sph_scene_layout import load_sph_scene
from neuron_sim.sph.core.sph_cell_neighbors.reference import sph_cell_neighbors


def cloud(dtype=np.float32):
    return dict(
        points=np.array([[0.375, 0, 0], [0.25, 0, 0], [2, 0, 0], [-0.125, 0, 0], [1.75, 0, 0]], dtype),
        velocities=np.arange(15).reshape(5, 3),
        particle_id=np.array([80, 2**45, 20, 41, 17]),
        material_id=np.array([9, 2, 9, 5, 2]),
        wall_id=np.array([0, -1, 0, -1, -1]),
        mass=np.array([3, 1, 4, 2, 6]),
        smoothing_length=np.array([0.25, 0.5, 1, 0.75, 0.125]),
    )


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_mixed_fields(dtype, nenv):
    layout, data = load_sph_scene(**cloud(dtype), nenv=nenv)
    assert layout.nfluid == 3
    assert_array_equal(layout.source_index, [1, 3, 4, 0, 2])
    assert_array_equal(layout.slot_index, [3, 0, 4, 1, 2])
    assert_array_equal(layout.particle_id, [2**45, 41, 17, 80, 20])
    assert_array_equal(layout.material_id, [2, 5, 2, 9, 9])
    assert_array_equal(layout.wall_id, [-1, -1, -1, 0, 0])
    assert_array_equal(layout.mass, [1, 2, 6, 3, 4])
    assert_array_equal(layout.smoothing_length, [0.5, 0.75, 0.125, 0.25, 1])
    assert layout.mass.dtype == layout.smoothing_length.dtype == dtype
    expected = dict(
        pos=[[0.25, 0, 0], [-0.125, 0, 0], [1.75, 0, 0], [0.375, 0, 0], [2, 0, 0]],
        vel=[[3, 4, 5], [9, 10, 11], [12, 13, 14], [0, 1, 2], [6, 7, 8]],
        smoothing_length=[0.5, 0.75, 0.125, 0.25, 1],
        density=[0] * 5, pressure=[0] * 5, valid=[True] * 5,
    )
    for name, row in expected.items():
        actual = getattr(data, name)
        assert actual.dtype == (np.bool_ if name == 'valid' else dtype)
        assert_array_equal(actual, [row] * nenv)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('permutation', [[0, 1, 2, 3, 4], [4, 2, 1, 0, 3]])
def test_neighbor_identity_and_restore(dtype, permutation):
    inputs = {name: values[permutation] for name, values in cloud(dtype).items()}
    inputs['smoothing_length'] = 0.5
    layout, data = load_sph_scene(**inputs)
    radius = data.smoothing_length[0, 0]
    neighbors = sph_cell_neighbors(data.pos, data.valid, [0, 0, 0], 0.25, radius, 3)
    assert_array_equal(neighbors.count, [3])
    assert_array_equal(neighbors.overflow, [False])
    assert_array_equal(neighbors.pair_valid, [[True] * 3])
    paired_ids = layout.particle_id[neighbors.pair[0]]
    assert sorted(tuple(sorted(pair)) for pair in paired_ids) == [(17, 20), (41, 2**45), (80, 2**45)]
    cells = neighbors.particle_id[0]
    assert_array_equal(layout.particle_id[cells], [41, 2**45, 80, 17, 20])
    restored = np.empty_like(data.pos[0])
    restored[layout.source_index[cells]] = data.pos[0, cells]
    assert_array_equal(restored, inputs['points'])
    for name in ('particle_id', 'material_id', 'wall_id', 'mass'):
        assert_array_equal(getattr(layout, name)[layout.slot_index], inputs[name])
    assert_array_equal(data.vel[0, layout.slot_index], inputs['velocities'])


@pytest.mark.parametrize('walls, nfluid', [([-1, -1], 2), ([7, 0], 0), ([], 0)])
def test_empty_partition(walls, nfluid):
    count = len(walls)
    layout, data = load_sph_scene(
        np.zeros((count, 3)), particle_id=np.arange(count), wall_id=np.array(walls, int),
        material_id=3, mass=1.25, smoothing_length=0.25, nenv=2,
    )
    assert layout.nfluid == nfluid
    assert_array_equal(layout.wall_id[nfluid:], walls[nfluid:])
    assert_array_equal(layout.mass, [1.25] * count)
    assert_array_equal(layout.material_id, [3] * count)
    assert_array_equal(data.vel, np.zeros((2, count, 3)))
    assert data.pos[:, nfluid:].shape == (2, count - nfluid, 3)
    result = sph_cell_neighbors(data.pos[:, :nfluid], data.valid[:, :nfluid], [0, 0, 0], 1, 0.25, 1)
    assert_array_equal(result.count, [int(nfluid == 2)] * 2)


def test_snapshot_and_environment_isolation():
    inputs = cloud()
    layout, data = load_sph_scene(**inputs, nenv=2)
    for array in inputs.values():
        array.fill(0)
    for array in vars(data).values():
        array[0] = 42 if array.dtype != bool else False
    assert_array_equal(data.pos[1, 0], [0.25, 0, 0])
    assert_array_equal(data.vel[1, 0], [3, 4, 5])
    assert data.valid[1].all()
    assert not data.pressure[1].any() and not data.density[1].any()
    assert data.smoothing_length[1, 0] == layout.smoothing_length[0] == 0.5
    assert layout.mass[0] == 1 and layout.particle_id[0] == 2**45
    with pytest.raises(ValueError):
        layout.mass[0] = 0


def test_mass_required_even_with_display_widths():
    inputs = cloud()
    del inputs['mass']
    inputs['widths'] = np.ones(5)
    with pytest.raises(TypeError, match='widths'):
        load_sph_scene(**inputs)
    del inputs['widths']
    with pytest.raises(TypeError, match='mass'):
        load_sph_scene(**inputs)


@pytest.mark.parametrize('name', ['mass', 'smoothing_length'])
@pytest.mark.parametrize('bad', [0, -1, np.nan, np.inf, 1e-60, 1e60, [1, 2], [1, 1, -1, 1, 1], True])
def test_invalid_physical_field(name, bad):
    with pytest.raises(ValueError, match=name):
        load_sph_scene(**(cloud() | {name: bad}))


@pytest.mark.parametrize(('name', 'bad'), [
    ('points', np.ones((5, 2))), ('points', np.full((5, 3), np.nan)),
    ('velocities', [0, 0, 0]), ('velocities', np.full((5, 3), np.inf)),
    ('particle_id', [7, 7, 8, 9, 10]), ('particle_id', np.arange(5.0)),
    ('particle_id', np.array([0, 1, 2, 3, 2**63], np.uint64)), ('material_id', -1), ('material_id', [3]),
    ('wall_id', [-1, 0, 0, -2, 1]), ('wall_id', [True] * 5), ('wall_id', -1),
    ('nenv', True), ('nenv', 0), ('nenv', 1.5),
])
def test_invalid_scene(name, bad):
    with pytest.raises(ValueError, match=name):
        load_sph_scene(**(cloud() | {name: bad}))
