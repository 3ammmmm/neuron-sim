"""Independent strip integrals, triangle moments and displaced volume.

Compare both execution paths with the reference, including the last physical batch.
"""

from pathlib import Path

import numpy as np
import pytest
from numpy.polynomial import Polynomial

from neuron_sim.fem.core.fem_boundary_mesh.reference import fem_boundary_mesh
from neuron_sim.fem.loads.fem_hydrostatic_face.reference import fem_hydrostatic_face
from neuron_sim.fem.loads.fem_hydrostatic_face.reference import fem_hydrostatic_face as numpy_ref
from tests.support import compiled

FACE = np.array([[0, 1, 2]])
REFERENCE_UP = [0, 0, 1]


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _reference_check(actual, expected):
    expected = np.asarray(expected, dtype=np.float64)
    assert actual.shape == expected.shape
    bound = 16 * np.finfo(actual.dtype).eps * (np.abs(expected) + 1)
    ratio = np.abs(actual.astype(np.float64) - expected) / bound
    assert np.max(ratio, initial=0) <= 1


def _balance(result, force, moment):
    _reference_check(result.total_force, force)
    _reference_check(result.total_moment, moment)
    _reference_check(result.reaction_force, -force)
    _reference_check(result.reaction_moment, -moment)


@pytest.mark.parametrize('tip_down', [False, True])
@pytest.mark.parametrize('reverse', [False, True])
def test_height_sweep(dtype, tip_down, reverse):
    height = np.arange(-16, 113, dtype=dtype) / 32
    point = height[:, None] * np.array(REFERENCE_UP, dtype)
    triangle = np.array([[0, 0, 0], [2, 0, 0], [0, 0, 2]], dtype)
    if tip_down:
        triangle[:, 2] = 2 - triangle[:, 2]
    position = np.broadcast_to(triangle, (len(height), 3, 3))
    density = 1 + np.arange(len(height), dtype=dtype) % 3
    faces = FACE[:, ::-1] if reverse else FACE
    result = fem_hydrostatic_face(faces, position, point, REFERENCE_UP, density, 2)
    assert all(field.dtype == dtype for field in result)

    level = height.astype(np.float64)
    limit = np.clip(level, 0, 2)
    vertical = Polynomial([0, 1])
    width = vertical if tip_down else 2 - vertical

    def integral(section):
        return 2 * density * (level * section.integ()(limit) - (vertical * section).integ()(limit))

    base = integral(width**2 / 4)
    tip = integral(width * (1 - width / 2))
    weights = np.stack((base, base, tip), axis=1)
    direction = np.array([0, -1 if tip_down != reverse else 1, 0])
    nodal = weights[..., None] * direction
    force = integral(width)[:, None] * direction
    center = np.zeros((len(level), 3))
    wet = level > 0
    center[wet] = (weights[wet] @ triangle) / integral(width)[wet, None]
    _reference_check(result.wet_area, width.integ()(limit)[:, None])
    _reference_check(result.pressure_center, center[:, None])
    _reference_check(result.external_force, nodal)
    _balance(result, force, np.cross(center, force))
    for field in result:
        np.testing.assert_array_equal(field[~wet], 0)


def test_plane_through_middle_vertex(dtype):
    position = np.array([[[0, 0, -1], [2, 0, 0], [0, 0, 1]]], dtype)
    result = fem_hydrostatic_face(FACE, position, [0, 0, 0], REFERENCE_UP, 3, 4)
    _reference_check(result.wet_area, [[1]])
    _reference_check(result.pressure_center, [[[0.5, 0, -0.5]]])
    _reference_check(result.external_force, [[[0, 2.5, 0], [0, 1, 0], [0, 0.5, 0]]])
    _balance(result, np.array([[0, 4, 0]]), np.array([[2, 0, 2]]))


@pytest.mark.parametrize('faces', [FACE, np.array([[1, 2, 0]]), np.array([[2, 0, 1]])])
def test_asymmetric_quadrilateral(dtype, faces):
    """Subtract the signed dry cap (1/3 of the face) from the uncut integral."""
    position = np.array([[[0, 0, -2], [2, 0, -1], [0, 0, 2]]], dtype)
    result = fem_hydrostatic_face(faces, position, [0, 0, 0], REFERENCE_UP, 1, 3)
    weights = np.array([3, 2, -1]) + (2 / 3) * np.array([1 / 2, 2 / 3, 17 / 6])
    center = np.array([[11 / 15, 0, -1.1]])
    force = np.array([[0, 20 / 3, 0]])
    _reference_check(result.wet_area, [[8 / 3]])
    _reference_check(result.pressure_center, center[:, None])
    _reference_check(result.external_force, weights[None, :, None] * np.array([0, 1, 0]))
    _balance(result, force, np.cross(center, force))


def test_rotated_plane(dtype):
    position = np.array([[[1, 2, 0], [3, 2, 0], [1, 5, 4]]], dtype)
    result = fem_hydrostatic_face(FACE, position, [1, 3.5, 2], [0, -6, -8], 2, 3)
    center = np.array([[1.25, 4.25, 3]])
    force = np.array([[0, 5, -3.75]])
    _reference_check(result.wet_area, [[1.25]])
    _reference_check(result.pressure_center, center[:, None])
    _reference_check(result.external_force, np.array([0.125, 0.125, 0.75])[None, :, None] * force)
    _balance(result, force, np.cross(center, force))


def test_shared_nodes(dtype):
    position = np.array([[[0, 0, 0], [2, 0, 0], [0, 2, 0], [0, 0, 2], [4, 5, 6]]], dtype)
    result = fem_hydrostatic_face(np.array([[0, 1, 2], [0, 1, 3]]), position, [0, 0, 2], REFERENCE_UP, 1, 3)
    _reference_check(result.wet_area, [[2, 2]])
    _reference_check(result.pressure_center, [[[2 / 3, 2 / 3, 0], [0.75, 0, 0.5]]])
    _reference_check(result.external_force, [[[0, 3, -4], [0, 3, -4], [0, 0, -4], [0, 2, 0], [0, 0, 0]]])
    _balance(result, np.array([[0, 8, -12]]), np.array([[-12, 8, 6]]))


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_submerged_tetrahedron(dtype, nenv):
    reference = np.array([[0, 0, 0], [2, 0, 0], [0, 3, 0], [0, 0, 1]], dtype)
    offset = np.arange(nenv, dtype=dtype) % 4
    position = reference + offset[:, None, None] * np.array([1, -1, 0], dtype)
    position[:, 3, 2] += offset
    faces = fem_boundary_mesh(reference, np.array([[0, 1, 2, 3]]), position).faces
    normal = np.eye(3, dtype=dtype)[np.arange(nenv) % 3]
    gravity = 1 + offset
    result = fem_hydrostatic_face(faces, position, [6, 6, 6], normal, 2, gravity)
    volume = 1 + offset.astype(np.float64)
    force = (2 * volume * gravity)[:, None] * normal
    _balance(result, force, np.cross(position.astype(np.float64).mean(axis=1), force))


@pytest.mark.parametrize('height, density, gravity, area', [(0, 2, 3, 0), (1, 0, 3, 2), (1, 2, 0, 2)])
def test_zero_load(dtype, height, density, gravity, area):
    position = np.array([[[0, 0, 0], [2, 0, 0], [0, 2, 0], [1, 0, 0]]], dtype)
    result = fem_hydrostatic_face(np.array([[0, 1, 2], [0, 1, 3]]), position, [0, 0, height], REFERENCE_UP, density,
                                  gravity)
    np.testing.assert_array_equal(result.wet_area, [[area, 0]])
    for field in result[1:]:
        np.testing.assert_array_equal(field, 0)


def test_empty_boundary(dtype):
    result = fem_hydrostatic_face(FACE[:0], np.zeros((7, 4, 3), dtype), [0, 0, 0], REFERENCE_UP, 1, 1)
    assert result.wet_area.shape == (7, 0)
    assert result.pressure_center.shape == (7, 0, 3)
    for field in result[2:]:
        np.testing.assert_array_equal(field, 0)


SHELL = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
KERNEL_UP = np.array([0, 0, 1], np.float32)
CASES = ('through_vertex', 'edge_scan', 'tip_scan', 'quad', 'rotating', 'shared', 'closed', 'switch', 'degenerate')


def _case(case):
    if case == 'through_vertex':
        return FACE, np.array([[[0, 0, -1], [2, 0, 0], [0, 0, 1]]], np.float32), [0, 0, 0], KERNEL_UP, 3, 4
    if case in ('edge_scan', 'tip_scan'):
        heights = np.arange(-16, 113, dtype=np.float32) / 32
        position = np.tile(np.array([[0, 0, 0], [2, 0, 0], [0, 0, 2]], np.float32), (129, 1, 1))
        faces = FACE
        if case == 'tip_scan':
            position[:, :, 2] = 2 - position[:, :, 2]
            faces = FACE[:, ::-1]
        return faces, position, heights[:, None] * KERNEL_UP, KERNEL_UP, 1 + np.arange(129) % 3, 2
    if case == 'quad':
        triangle = np.array([[0, 0, -2], [2, 0, -1], [0, 0, 2]], np.float32)
        return FACE, np.stack([np.roll(triangle, shift, axis=0) for shift in range(3)]), [0, 0, 0], KERNEL_UP, 1, 3
    if case == 'rotating':
        angle = np.linspace(-1.2, 1.2, 33, dtype=np.float32)
        position = np.tile(np.eye(3, dtype=np.float32), (len(angle), 1, 1))
        position[:, 0, 0] = position[:, 2, 2] = np.cos(angle)
        position[:, 0, 2] = np.sin(angle)
        position[:, 2, 0] = -np.sin(angle)
        normal = np.stack((angle, 2 + angle, 3 - angle), axis=1)
        return FACE, position, [.1, .2, .3], normal, 1.5, .75

    position = np.tile(np.array([[0, 0, 0], [2, 0, 0], [0, 2, 0], [0, 0, 2], [4, 5, 6]], np.float32), (7, 1, 1))
    if case == 'shared':
        return SHELL[:2], position, [0, 0, 2], KERNEL_UP, 1, 3
    if case == 'closed':
        position += np.linspace(-.5, .5, 7, dtype=np.float32)[:, None, None]
        return SHELL, position, [0, 0, 2.25], KERNEL_UP * 3, 1, 2
    if case == 'switch':
        position[:, :, 2] += np.array([3, -1, 2, 0, -2, 1, -3], np.float32)[:, None]
        return SHELL, position, [0, 0, 1], KERNEL_UP, [1, 0, 2, 3, 1, 2, 1], [2, 3, 1, 2, 0, 2, 1]
    assert case == 'degenerate'
    position[:, 2] = position[:, 1] / 2
    return SHELL, position, [0, 0, 1], KERNEL_UP, 1, 1


def _kernel_check(case, actual, inputs):
    expected = numpy_ref(*inputs)
    assert actual._fields == expected._fields
    worst = (0., '', 0)
    for name in expected._fields:
        observed, reference = getattr(actual, name), getattr(expected, name)
        assert observed.dtype == reference.dtype == np.float32
        assert observed.shape == reference.shape
        assert np.isfinite(observed).all()
        target = reference.astype(np.float64)
        ratio = np.abs(observed - target) / (16 * np.finfo(np.float32).eps * (np.abs(target) + 1))
        location = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio.max() <= 1, (name, location, observed[location], reference[location], ratio.max())
        worst = max(worst, (float(ratio.max()), name, int(location[0])))
    dry = expected.wet_area == 0
    np.testing.assert_array_equal(actual.wet_area[dry], 0)
    np.testing.assert_array_equal(actual.pressure_center[dry], 0)
    quiet = np.all(expected.external_force == 0, axis=(1, 2))
    for field in actual[1:]:
        np.testing.assert_array_equal(field[quiet], 0)
    np.testing.assert_array_equal(actual.reaction_force, -actual.total_force)
    np.testing.assert_array_equal(actual.reaction_moment, -actual.total_moment)
    if case == 'through_vertex':
        np.testing.assert_allclose(actual.external_force[0, :, 1], [2.5, 1., .5], rtol=16 * np.finfo(np.float32).eps)
    if case == 'shared':
        np.testing.assert_array_equal(actual.external_force[:, -1], 0)


@pytest.mark.simulator
@pytest.mark.parametrize('case', CASES)
def test_nki(case):
    from neuron_sim.fem.loads.fem_hydrostatic_face import kernel as device

    inputs = _case(case)
    _kernel_check(case, device.fem_hydrostatic_face(*inputs), inputs)


@pytest.mark.simulator
@pytest.mark.parametrize('nodes', [0, 3])
def test_nki_empty_faces(nodes):
    from neuron_sim.fem.loads.fem_hydrostatic_face import kernel as device

    inputs = np.empty((0, 3), int), np.zeros((7, nodes, 3), np.float32), [0, 0, 0], KERNEL_UP, 1, 1
    actual = device.fem_hydrostatic_face(*inputs)
    for field, expected in zip(actual, numpy_ref(*inputs), strict=True):
        np.testing.assert_array_equal(field, expected, strict=True)


@pytest.mark.compiled
@pytest.mark.parametrize('case', CASES)
def test_trn2(case, tmp_path, monkeypatch):
    from neuron_sim.fem.loads.fem_hydrostatic_face import kernel as device
    from neuron_sim.runtime.conv import CAPACITY

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
    compiler = compiled.namespace()
    inputs = _case(case)
    program = device.build(inputs[0], inputs[1].shape[1])
    assert 0 < program.sbuf_peak <= CAPACITY
    data = program.frame(*inputs[1:])
    batches = []
    for index, args in enumerate(program.batches(data)):
        folder = tmp_path / str(index)
        folder.mkdir()
        neff, outputs = compiler['compile_trn2'](program.function, *args, artifacts_dir=str(folder),
                                                 simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        counts = compiler['instruction_counts'](folder)
        assert counts['TENSOR_TENSOR'] > 0
        batches.append(outputs)
    assert len(batches) == (data.nenv + 127) // 128
    fields = [np.concatenate(parts).reshape(-1, *shape)[:data.nenv]
              for parts, shape in zip(zip(*batches, strict=True), program.output_shapes, strict=True)]
    _kernel_check(case, device.FemHydrostaticFace(*fields), inputs)
