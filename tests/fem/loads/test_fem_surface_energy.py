"""Surface energy checks using exact triangles and the induced metric.

Two independent execution paths against the reference on identical dynamic frames.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.fem.core.fem_boundary_mesh.reference import fem_boundary_mesh
from neuron_sim.fem.loads.fem_surface_energy.reference import fem_surface_energy
from neuron_sim.fem.loads.fem_surface_energy.reference import fem_surface_energy as numpy_ref
from tests.support import compiled

TETS = np.array([[0, 1, 2, 3], [2, 1, 0, 4]])
REFERENCE_FACES = np.array([[0, 1, 2], [0, 1, 3]])
REFERENCE_POINTS = np.array([[0, 0, 0], [2, 0, 0], [0, 4, 0], [0, 0, 6], [0, 0, -2], [1, 1, 1]])


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _reference_check(actual, expected, terms=None):
    assert actual.shape == expected.shape
    scale = np.abs(expected) if terms is None else terms
    bound = 16 * np.finfo(actual.dtype).eps * (scale + 1)
    ratio = np.abs(actual.astype(np.float64) - expected) / bound
    assert np.max(ratio, initial=0) <= 1


@pytest.mark.parametrize('order', [[0, 1, 2], [2, 1, 0], [1, 2, 0]])
def test_tangential_force(dtype, order):
    result = fem_surface_energy(TETS[:1], REFERENCE_FACES[:1, order], REFERENCE_POINTS[None].astype(dtype), 3)
    gradient = np.array([[-2, -1, 0], [2, 0, 0], [0, 1, 0]])
    np.testing.assert_array_equal(result.area, [[4]])
    np.testing.assert_array_equal(result.energy, [[12]])
    np.testing.assert_array_equal(result.area_gradient, gradient[None, None, order])
    np.testing.assert_array_equal(result.face_force, -3 * gradient[None, None, order])
    np.testing.assert_array_equal(result.internal_force[0, :3], -3 * gradient)
    np.testing.assert_array_equal(result.internal_force[0, 3:], 0)
    np.testing.assert_array_equal(result.reaction, 0)


def test_shared_edge_material_and_support(dtype):
    fixed = np.array([True, False, False, True, False, False])
    result = fem_surface_energy(TETS[:1], REFERENCE_FACES, REFERENCE_POINTS[None].astype(dtype), [3, 2], fixed=fixed,
                                material=[1, 0])
    expected = np.array([[[13, 2, 3], [-13, 0, 0], [0, -2, 0], [0, 0, -3], [0, 0, 0], [0, 0, 0]]])
    np.testing.assert_array_equal(result.energy, [[8, 18]])
    np.testing.assert_array_equal(result.total_energy, [26])
    np.testing.assert_array_equal(result.internal_force, expected)
    np.testing.assert_array_equal(result.reaction, -expected * fixed[:, None])


def test_internal_both_windings(dtype):
    faces = np.array([[2, 0, 1], [0, 1, 3], [1, 0, 2]])
    result = fem_surface_energy(TETS, faces, REFERENCE_POINTS[None].astype(dtype), [100, 1, 200])
    for field in (result.area, result.energy, result.area_gradient, result.face_force):
        np.testing.assert_array_equal(field[:, [0, 2]], 0)
    np.testing.assert_array_equal(result.total_energy, [6])
    np.testing.assert_array_equal(result.internal_force[0, :4], [[3, 0, 1], [-3, 0, 0], [0, 0, 0], [0, 0, -1]])


def test_mask_collapse_and_zero_tension(dtype):
    position = np.tile(REFERENCE_POINTS.astype(dtype), (4, 1, 1))
    position[1, 2] = [3, 0, 0]
    position[2, 1] = position[2, 0]
    with np.errstate(all='raise'):
        result = fem_surface_energy(TETS[:1], REFERENCE_FACES[:1], position, [[np.nan], [2], [3], [0]],
                                    active=[[False], [True], [True], [True]], fixed=True)
    np.testing.assert_array_equal(result.area[:, 0], [0, 0, 0, 4])
    np.testing.assert_array_equal(result.area_gradient[:3], 0)
    np.testing.assert_array_equal(result.area_gradient[3, 0, 0], [-2, -1, 0])
    for field in result[2:]:
        np.testing.assert_array_equal(field, 0)


def test_empty(dtype):
    result = fem_surface_energy(TETS[:0], REFERENCE_FACES[:0], REFERENCE_POINTS[None].astype(dtype), 1)
    assert result.face_force.shape == (1, 0, 3, 3)
    assert result.internal_force.shape == (1, 6, 3)
    np.testing.assert_array_equal(result.internal_force, 0)
    np.testing.assert_array_equal(result.total_energy, [0])


def _metric(position, faces):
    triangles = position[:, faces].astype(np.float64)
    edges = triangles[:, :, 1:] - triangles[:, :, :1]
    metric = edges @ edges.swapaxes(-1, -2)
    area = np.sqrt(np.linalg.det(metric)) / 2
    dual = np.linalg.solve(metric, edges) * area[..., None, None]
    return area, np.concatenate((-dual.sum(axis=2, keepdims=True), dual), axis=2)


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_deformed_boundary(dtype, nenv):
    rng = np.random.default_rng(35035)
    points = REFERENCE_POINTS.astype(dtype)
    position = (points + rng.uniform(-0.25, 0.25, (nenv, *points.shape))).astype(dtype)
    boundary = fem_boundary_mesh(points, TETS, position)
    faces = boundary.faces
    assert len(faces) == 6
    tension = rng.uniform(0.2, 3, (nenv, len(faces))).astype(dtype)
    active = rng.random(tension.shape) > 0.2
    fixed = rng.random(position.shape[:2]) > 0.5
    result = fem_surface_energy(TETS, faces, position, tension, active, fixed)
    assert all(field.dtype == dtype for field in result)
    area, gradient = _metric(position, faces)
    area[~active] = 0
    gradient[~active] = 0
    energy = area * tension
    force = -gradient * tension[..., None, None]
    nodal = np.zeros(position.shape)
    terms = np.zeros_like(nodal)
    for face, nodes in enumerate(faces):
        for corner, node in enumerate(nodes):
            contribution = force[:, face, corner]
            nodal[:, node] += contribution
            terms[:, node] += np.abs(contribution)
    _reference_check(result.area, area)
    _reference_check(result.area_gradient, gradient)
    _reference_check(result.energy, energy)
    _reference_check(result.total_energy, energy.sum(axis=1))
    _reference_check(result.face_force, force)
    _reference_check(result.internal_force, nodal, terms)
    _reference_check(result.reaction, -nodal * fixed[..., None], terms)
    np.testing.assert_array_equal(result.reaction[fixed], -result.internal_force[fixed])
    np.testing.assert_array_equal(result.reaction[~fixed], 0)
    np.testing.assert_array_equal(result.face_force[~active], 0)
    np.testing.assert_array_equal(result.internal_force[:, 5], 0)


def test_energy_difference():
    position = REFERENCE_POINTS[None] + np.random.default_rng(35).normal(0, 0.3, (1, 6, 3))
    faces = np.array([[3, 1, 0], [0, 1, 4], [2, 3, 1]])
    tension = np.array([1.5, 0.75, 2.25])
    result = fem_surface_energy(TETS, faces, position, tension)
    step = np.cbrt(np.finfo(float).eps)
    for node, axis in np.ndindex(position.shape[1:]):
        delta = np.zeros_like(position)
        delta[0, node, axis] = step
        plus = fem_surface_energy(TETS, faces, position + delta, tension)
        minus = fem_surface_energy(TETS, faces, position - delta, tension)
        difference = (plus.total_energy - minus.total_energy) / (2 * step)
        bound = step**2 * (1 + plus.total_energy + minus.total_energy)
        assert abs(difference + result.internal_force[:, node, axis]) <= bound
        for face, corner in zip(*np.nonzero(faces == node), strict=True):
            derivative = (plus.area[:, face] - minus.area[:, face]) / (2 * step)
            assert abs(derivative - result.area_gradient[:, face, corner, axis]) <= bound


def test_rigid_motion():
    position = REFERENCE_POINTS[None] + np.random.default_rng(350).normal(0, 0.2, (1, 6, 3))
    rotation = np.array([[0, -1, 0], [0.6, 0, -0.8], [0.8, 0, 0.6]])
    original = fem_surface_energy(TETS[:1], REFERENCE_FACES, position, [1, 2])
    moved = fem_surface_energy(TETS[:1], REFERENCE_FACES, position @ rotation + [2, -3, 1], [1, 2])
    _reference_check(moved.energy, original.energy)
    _reference_check(moved.area_gradient, original.area_gradient @ rotation)
    _reference_check(moved.internal_force, original.internal_force @ rotation)
    for terms in (original.internal_force, np.cross(position, original.internal_force)):
        _reference_check(terms.sum(axis=1), np.zeros((1, 3)), np.abs(terms).sum(axis=1))


KERNEL_FACES = np.array([[0, 1, 3], [2, 1, 0], [3, 2, 1], [4, 0, 1], [2, 0, 4]])
KERNEL_POINTS = np.array([[0, 0, 0], [2, 0, 0], [0, 3, 0], [0, 0, 1], [1, 0, -2], [7, 8, 9]], np.float32)


def _frame(case, nenv):
    rng = np.random.default_rng(135 + nenv)
    position = np.tile(KERNEL_POINTS, (nenv, 1, 1))
    position *= rng.uniform(0.4, 2.1, (nenv, 1, 3)).astype(np.float32)
    position += rng.normal(0, 0.13, position.shape).astype(np.float32)
    faces = KERNEL_FACES.copy()
    tension = rng.uniform(0.1, 4, (nenv, len(faces))).astype(np.float32)
    active = np.ones(tension.shape, bool)
    fixed = rng.random(position.shape[:2]) < 0.5
    fixed[:, :2] = [True, False]
    material = None
    if case == 'single':
        position[:] = KERNEL_POINTS
        faces = faces[:1]
        tension, active = 3., True
    elif case == 'collapsed':
        position[::2, 3] = position[::2, 1]
        position[1::2, :3] = [[0, 0, 0], [1, 2, 3], [2, 4, 6]]
        tension[::2, 0] = np.nan
    elif case == 'masked':
        active[::2, 2:] = False
        active[1::2, :3] = False
        tension[~active] = np.inf
        tension[:, 1] = np.nan
        tension[::2, 0] = 0
    elif case == 'material':
        faces = faces[:, ::-1]
        material = np.array([2, 1, 0, 2, 1])
        tension = np.array([0, 2.5, 1.25], np.float32)
    elif case == 'tail':
        active[::3, 3] = False
        position[-1, 3] += [1, 2, 3]
        tension[-1, 0] = 8
        fixed[-1] = True
    return faces, position, tension, active, fixed, material


def _kernel_check(actual, expected, faces, fixed):
    terms = np.zeros(expected.internal_force.shape, np.float64)
    for face, nodes in enumerate(faces):
        terms[:, nodes] += np.abs(expected.face_force[:, face].astype(np.float64))
    scales = {'internal_force': terms, 'reaction': terms,
              'total_energy': np.abs(expected.energy.astype(np.float64)).sum(axis=1)}
    for name, result, reference in zip(expected._fields, actual, expected, strict=True):
        assert result.dtype == reference.dtype == np.float32 and result.shape == reference.shape
        assert np.isfinite(reference).all() and np.isfinite(result).all()
        error = np.abs(result.astype(np.float64) - reference)
        scale = scales.get(name, np.abs(reference.astype(np.float64)))
        ratio = error / (16 * np.finfo(np.float32).eps * (scale + 1))
        location = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio.max() <= 1, (name, location, ratio.max())
    silent = expected.area == 0
    for field in (actual.area, actual.area_gradient, actual.energy, actual.face_force):
        np.testing.assert_array_equal(field[silent], 0)
    np.testing.assert_array_equal(actual.face_force[expected.energy == 0], 0)
    np.testing.assert_array_equal(actual.internal_force[terms == 0], 0)
    np.testing.assert_array_equal(actual.reaction[~fixed], 0)
    np.testing.assert_array_equal(actual.reaction[fixed], -actual.internal_force[fixed])


def _compiled(kernel, data, expected, tmp_path, monkeypatch):
    from neuron_sim.fem.loads.fem_surface_energy import kernel as surface

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
    compiler = compiled.namespace()
    batches = []
    width = 128 * kernel.G
    for index, args in enumerate(kernel.batches(data)):
        folder = tmp_path / str(index)
        folder.mkdir()
        neff, outputs = compiler['compile_trn2'](kernel.function, *args, artifacts_dir=str(folder),
                                                simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        counts = compiler['instruction_counts'](folder)
        assert counts['TENSOR_TENSOR'] > 0
        batches.append([out.reshape(width, *ref.shape[1:]) for out, ref in zip(outputs, expected, strict=True)])
    return surface.FemSurfaceEnergy(*(np.concatenate(parts)[:data.nenv] for parts in zip(*batches, strict=True)))


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('level', ['nki', 'trn2'])
@pytest.mark.parametrize(('case', 'nenv'), [
    ('single', 1), ('stretch', 7), ('collapsed', 9), ('masked', 13), ('material', 5), ('tail', 129),
])
def test_surface(level, case, nenv, tmp_path, monkeypatch):
    from neuron_sim.fem.loads.fem_surface_energy import kernel as surface
    from neuron_sim.runtime.conv import CAPACITY
    from tests.support.kernel_contract_checks import simulator_only

    faces, position, tension, active, fixed, material = _frame(case, nenv)
    expected = numpy_ref(TETS, faces, position, tension, active, fixed, material=material)
    kernel = surface.build(TETS, faces, position.shape[1], material=material)
    assert 0 < kernel.sbuf_peak <= CAPACITY
    assert kernel.writes == expected._fields
    if level == 'nki':
        with simulator_only():
            actual = kernel.run(position, tension, active, fixed)
    else:
        data = kernel.inputs(position, tension, active, fixed)
        actual = _compiled(kernel, data, expected, tmp_path, monkeypatch)
    _kernel_check(actual, expected, faces, fixed)


@pytest.mark.simulator
def test_nki_dynamic_tension():
    from neuron_sim.fem.loads.fem_surface_energy import kernel as surface

    faces, position, tension, active, fixed, _ = _frame('stretch', 7)
    kernel = surface.build(TETS, faces, position.shape[1])
    before = kernel.run(position, tension, active, fixed)
    tension[-1, 0] *= 3
    after = kernel.run(position, tension, active, fixed)
    _kernel_check(after, numpy_ref(TETS, faces, position, tension, active, fixed), faces, fixed)
    for old, new in zip(before, after, strict=True):
        np.testing.assert_array_equal(old[:-1], new[:-1])
    np.testing.assert_array_equal(before.area_gradient, after.area_gradient)
    assert after.energy[-1, 0] > before.energy[-1, 0]
