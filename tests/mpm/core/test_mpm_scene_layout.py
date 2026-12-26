"""Independent slot tables and CPU transfer checks for decoded MPM scenes."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from neuron_sim.mpm.core.mpm_scene_layout import load_mpm_scene
from neuron_sim.io.usd_geometry.usda_mesh import parse_usda_meshes
from neuron_sim.mpm.core import mpm_particle_grid
from neuron_sim.mpm.core.mpm_quadratic_transfer import reference as mpm_quadratic_transfer
from neuron_sim.mpm.core.mpm_layout import P2G
from neuron_sim.mpm.material.mpm_multimaterial.reference import mpm_multimaterial
from neuron_sim.mpm.core.mpm_state_layout import QUADRATIC


def inputs(order=(0, 1, 2, 3)):
    columns = dict(points=[[.5, 4, 1], [-.5, 6, 1], [0, 4, 1], [0, 4, 1]],
                   particle_id=[90, 42, 7, 8], material=[19, 3, 19, 3], mass=[4, 2, 1, 3],
                   density=[16, 4, 8, 2], particle_velocity=[[1, -2, 0], [-1, 0, 3], [0, 1, -1], [2, 1, 0]])
    return dict(origin=[-1, 2, 0], spacing=[.5, 2, 1], grid_shape=(5, 4, 3),
                **{key: np.asarray(value)[list(order)] for key, value in columns.items()})


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('order', [(0, 1, 2, 3), (2, 3, 1, 0), (1, 0, 3, 2)])
def test_slot_table(order, dtype):
    scene = load_mpm_scene(**inputs(order), capacity=6, dtype=dtype)
    data = scene.data
    equal(scene.particle_id, [8, 42, 7, 90, -1, -1])
    equal(scene.material_ids, [3, 19])
    equal(scene.offsets, [0, 2, 4])
    equal(scene.material, [[0, 0, 1, 1, -1, -1]])
    equal(scene.density, [2, 4, 8, 16, 0, 0])
    equal(data.particle_valid, [[True] * 4 + [False] * 2])
    equal(data.particle_mass, [[3, 2, 1, 4, 0, 0]])
    equal(data.reference_volume, [[1.5, .5, .125, .25, 0, 0]])
    equal(data.particle_position[0], [[0, 4, 1], [-.5, 6, 1], [0, 4, 1], [.5, 4, 1], [0]*3, [0]*3])
    equal(data.particle_velocity[0], [[2, 1, 0], [-1, 0, 3], [0, 1, -1], [1, -2, 0], [0]*3, [0]*3])
    assert data.particle_valid.dtype == bool and scene.material.dtype == np.int32
    assert data.reference_volume.dtype == scene.density.dtype == data.grid_position.dtype == dtype
    assert not data.particle_mass.flags.writeable


def test_grid_and_default_history():
    args = inputs()
    del args['particle_velocity']
    scene = load_mpm_scene(**args)
    data = scene.data
    assert not scene.supplied_history
    equal(scene.upper, [1, 8, 2])
    nodes = [[east, north, height] for east in (-1, -.5, 0, .5, 1) for north in (2, 4, 6, 8) for height in (0, 1, 2)]
    equal(data.grid_position, [nodes])
    equal(data.deformation_gradient, np.tile(np.eye(3), (1, 4, 1, 1)))
    equal(data.volume_ratio, 1)
    equal(data.plastic_ratio, 1)
    equal(data.affine, 0)
    equal(data.particle_velocity, 0)
    for name in scene.plan.scratch:
        equal(getattr(data, name), 0, err_msg=name)


def test_explicit_history_and_independent_rows():
    args = inputs()
    args['particle_velocity'][:] = 0
    matrices = np.array([np.eye(3) * scale for scale in (2, 3, 4, 5)])
    matrices[1, 0, 2] = -7
    scene = load_mpm_scene(**args, nenv=7, capacity=5, deformation_gradient=matrices,
                           volume_ratio=[8, 27, 64, 125], plastic_ratio=[1, .5, 2, 4], affine=-matrices)
    assert scene.supplied_history == {'particle_velocity', 'deformation_gradient', 'volume_ratio', 'plastic_ratio',
                                      'affine'}
    data = scene.data
    matrices[:] = 0
    args['points'][:] = -100
    expected = np.array([np.eye(3) * scale for scale in (5, 3, 4, 2, 1)])
    expected[1, 0, 2] = -7
    data.deformation_gradient[-1] = 0
    equal(data.deformation_gradient[0], expected)
    equal(data.affine[-1, :4], -expected[:4])
    equal(data.affine[-1, 4], 0)
    equal(data.particle_position[-1, 1], [-.5, 6, 1])
    equal(data.volume_ratio[-1], [125, 27, 64, 8, 1])
    equal(data.plastic_ratio[-1], [4, .5, 2, 1, 1])
    equal(data.particle_velocity, 0)


def test_explicit_zero_is_not_missing():
    scene = load_mpm_scene(**inputs(), capacity=5, deformation_gradient=np.zeros((4, 3, 3)))
    assert scene.supplied_history == {'particle_velocity', 'deformation_gradient'}
    equal(scene.data.deformation_gradient[0, :4], 0)
    equal(scene.data.deformation_gradient[0, 4], np.eye(3))
    equal(scene.data.plastic_ratio, 1)


def test_float32_volume_error():
    args = inputs()
    args['density'] = [7, 3, 9, 11]
    scene = load_mpm_scene(**args, dtype=np.float32)
    reference = np.array([3/11, 2/3, 1/9, 4/7])
    error = np.abs(scene.data.reference_volume[0].astype(np.float64) - reference)
    bound = 16 * np.finfo(np.float32).eps * (np.abs(reference) + 1)
    assert np.all(error <= bound)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize(('nenv', 'capacity'), [(1, 4), (7, 6), (129, 5)])
def test_transfer_and_unused_slots(dtype, nenv, capacity):
    scene = load_mpm_scene(**inputs(), dtype=dtype, nenv=nenv, capacity=capacity)
    data = scene.data
    mass = data.particle_mass.copy()
    mass[:, 4:] = 1000
    data = data.replace(particle_mass=mass)
    data.particle_position[:, 4:] = [0, 4, 1]
    data.particle_velocity[:, 4:] = -200
    params = dict(origin=scene.origin, spacing=scene.spacing)
    result = mpm_particle_grid.run(**scene.plan.arguments(P2G, data, **params))
    grid = scene.plan.store(P2G, data, result)
    expected = np.zeros((nenv, 60, 4), dtype=dtype)
    expected[:, [19, 28, 40]] = [[2, -2, 0, 6], [4, 6, 4, -1], [4, 4, -8, 0]]
    equal(grid.grid_mass, expected[..., 0])
    equal(grid.grid_momentum, expected[..., 1:])
    equal(grid.grid_mass.sum(axis=1), 10)
    equal(grid.grid_momentum.sum(axis=1), np.tile([8, -4, 5], (nenv, 1)))
    transfer = mpm_quadratic_transfer.run(**scene.plan.arguments(QUADRATIC, data, **params, dt=0))
    equal(transfer.neighbor_valid[:, 4:], False)
    phase_mass, momentum, *_ = mpm_multimaterial(
        mass, data.particle_velocity, scene.material, transfer.node_index, transfer.weight,
        np.zeros((60, 3), dtype=dtype), 0, data.particle_valid, transfer.neighbor_valid)
    equal(phase_mass.sum(axis=1), np.tile([5, 5], (nenv, 1)))
    equal(momentum.sum(axis=1), np.tile([[4, 3, 6], [4, -7, -1]], (nenv, 1, 1)))
    equal(data.grid_mass, 0)


def test_decoded_vertices_at_closed_bounds():
    mesh, = parse_usda_meshes('''#usda 1.0
        def Mesh "Points" {
            point3f[] points = [(1,1,1),(0,0,0),(0.5,0.5,0.5)]
            int[] faceVertexCounts = [3]
            int[] faceVertexIndices = [0,1,2]
        }''')
    scene = load_mpm_scene(mesh.points, particle_id=[1000, 0, 40], material=[8]*3, mass=[1, 2, 8],
                           density=[1]*3, origin=[0]*3, spacing=1, grid_shape=(2, 2, 2), dtype=np.float32)
    equal(scene.offsets, [0, 3])
    equal(scene.particle_id, [0, 40, 1000])
    args = scene.plan.arguments(P2G, scene.data, origin=scene.origin, spacing=scene.spacing)
    mass, momentum = mpm_particle_grid.run(**args)
    equal(mass.ravel(), [3, 1, 1, 1, 1, 1, 1, 2])
    equal(momentum, 0)


@pytest.mark.parametrize('capacity', [0, 3])
def test_empty_set(capacity):
    scene = load_mpm_scene(np.empty((0, 3)), particle_id=[], material=[], mass=[], density=[],
                           origin=[0]*3, spacing=1, grid_shape=(2, 3, 4), capacity=capacity)
    equal(scene.offsets, [0])
    equal(scene.material_ids, [])
    equal(scene.particle_id, [-1]*capacity)
    equal(scene.data.particle_valid, np.zeros((1, capacity), bool))
    equal(scene.data.reference_volume, 0)


@pytest.mark.parametrize('name', ['mass', 'density', 'material', 'particle_id', 'origin', 'spacing', 'grid_shape'])
def test_required(name):
    args = inputs()
    del args[name]
    with pytest.raises(TypeError, match=name):
        load_mpm_scene(**args)


@pytest.mark.parametrize(('name', 'value'), [
    ('particle_id', [90, 42, 90, 8]), ('particle_id', [-1, 2, 3, 4]), ('particle_id', [0., 1., 2., 3.]),
    ('material', [0, -2, 0, 0]), ('material', [0, 1]), ('material', [True]*4), ('material', None),
    ('mass', [0, 1, 2, 3]), ('mass', [1, 2, np.inf, 1]), ('mass', None), ('mass', [1e-46]*4),
    ('density', [1, -1, 1, 1]), ('density', [np.nan]*4), ('density', [1e-39]*4), ('density', 1),
    ('capacity', 3), ('grid_shape', (2, 3, 1)), ('grid_shape', (65536, 65536, 2)), ('spacing', 0),
    ('spacing', [1, np.nan, 1]), ('origin', [1, 2]), ('origin', [0, 0, np.inf]),
    ('points', [[0, 4, 2.5]]*4), ('points', [[-1.25, 4, 1]]*4), ('points', [[0, np.nan, 0]]*4),
    ('particle_velocity', np.zeros((1, 3))), ('deformation_gradient', np.eye(3)), ('affine', None),
    ('volume_ratio', [1, 2, 0, 4]), ('plastic_ratio', [np.inf]*4),
])
def test_invalid_input(name, value):
    args = inputs()
    args[name] = value
    with pytest.raises(ValueError):
        load_mpm_scene(**args, dtype=np.float32)
