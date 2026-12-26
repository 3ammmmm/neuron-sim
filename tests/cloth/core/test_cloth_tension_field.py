"""Spectral and barycentric reconstruction independent of the tension NumPy reference.

Compare all resident outputs in NKI and compiled instruction simulation.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.cloth.core.cloth_tension_field.reference import cloth_tension_field
from neuron_sim.cloth.core.cloth_tension_field.reference import cloth_tension_field as numpy_ref
from tests.support import compiled

FACE = np.array([[0, 1, 2]])
UV = np.array([[[0, 0], [2, 0], [0, 1]]])
POINTS = np.array([[[1, 0, 1], [3, 1, 0], [0, 1, 2]]])


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def reference_check(actual, expected, scale=None):
    assert actual.shape == expected.shape
    if scale is None:
        scale = np.abs(expected)
    bound = 16 * np.finfo(actual.dtype).eps * (1 + scale)
    ratio = np.abs(actual.astype(float) - expected) / bound
    assert ratio.max() <= 1


def _reconstruct(reference, current, faces, stress):
    result = cloth_tension_field(reference, current, faces, stress)
    for field in result[:-1]:
        assert field.dtype == current.dtype
    shape = (len(current), len(faces))
    np.testing.assert_array_equal(result.valid, np.ones(shape, bool), strict=True)
    values, axes = np.linalg.eigh(np.broadcast_to(stress.astype(float), shape + (2, 2)))
    positive = (axes * np.maximum(values, 0)[..., None, :]) @ axes.swapaxes(-1, -2)
    projector = axes[..., 1:] @ axes[..., 1:].swapaxes(-1, -2)
    projector[values[..., 0] == values[..., 1]] = np.eye(2)
    reference_check(result.principal_stress, values[..., ::-1])
    reference_check(result.major_projector, projector)
    reference_check(result.effective_stress, positive)

    nodes = np.zeros(current.shape, float)
    magnitude = np.zeros_like(nodes)
    for index, vertices in enumerate(faces):
        basis = np.column_stack((np.ones(3), reference[index]))
        slopes = np.linalg.solve(basis, np.eye(3))[1:]
        area = abs(np.linalg.det(basis)) / 2
        tangent = current[:, vertices].astype(float).swapaxes(-1, -2) @ slopes.T
        traction = positive[:, index] @ slopes
        expected = -area * (tangent @ traction).swapaxes(-1, -2)
        reference_check(result.force[:, index], expected)
        for corner, vertex in enumerate(vertices):
            nodes[:, vertex] += expected[:, corner]
            magnitude[:, vertex] += np.abs(expected[:, corner])
    reference_check(result.node_force, nodes, magnitude)
    return result


@pytest.mark.parametrize('tensor', [
    [[2, 0], [0, 0]], [[0, 0], [0, -3]], [[0, 0], [0, 2]],
    [[2, 0], [0, -1]], [[0, 2], [2, 0]], [[0, -1], [-1, 0]],
    [[3, -1], [-1, 2]], [[-3, 1], [1, -2]], [[1, -2], [-2, -2]],
    [[2, 0], [0, 2]], [[-1, 0], [0, -1]], [[0, 0], [0, 0]],
])
def test_modes(dtype, tensor):
    stress = np.array(tensor, dtype)
    result = _reconstruct(UV.astype(dtype), POINTS.astype(dtype), FACE, stress)
    if np.linalg.eigvalsh(stress.astype(float))[-1] <= 0:
        for field in (result.effective_stress, result.force, result.node_force):
            np.testing.assert_array_equal(field, 0)


def test_near_repeated_root(dtype):
    eps = np.finfo(dtype).eps
    stress = np.array([[1, eps], [eps, 1]], dtype)
    result = _reconstruct(UV.astype(dtype), POINTS.astype(dtype), FACE, stress)
    np.testing.assert_array_equal(result.effective_stress[0, 0], stress)


@pytest.mark.parametrize('isotropic', [False, True])
def test_frames(dtype, isotropic):
    material = np.array([[0.6, -0.8], [0.8, 0.6]])
    world = np.array([[0, 0, 1], [0.6, -0.8, 0], [0.8, 0.6, 0]])
    stress = np.diag([2., 2. if isotropic else -1.])
    rotated = stress if isotropic else material @ stress @ material.T
    result = _reconstruct((UV @ material.T).astype(dtype), (POINTS @ world.T + 2).astype(dtype),
                          FACE, rotated.astype(dtype))
    along = POINTS[0, 1] - POINTS[0, 0]
    across = POINTS[0, 2] - POINTS[0, 0]
    end_one = -0.5 * along
    end_two = -2 * across if isotropic else np.zeros(3)
    forces = np.array([-end_one - end_two, end_one, end_two])
    reference_check(result.node_force, (forces @ world.T)[None])


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_shared_nodes(dtype, nenv):
    rng = np.random.default_rng(620)
    faces = np.array([[0, 1, 2], [1, 2, 3], [2, 3, 4]])
    uv = np.array([[0, 0], [1.2, 0.2], [-0.1, 1], [1, 1.4], [0.3, 2.1]], dtype)
    current = rng.uniform(-1, 1, (nenv, 6, 3)).astype(dtype)
    entries = rng.uniform(-1.5, 1.5, (nenv, 3, 3)).astype(dtype)
    stress = entries[..., [0, 1, 1, 2]].reshape(nenv, 3, 2, 2)
    result = _reconstruct(uv[faces], current, faces, stress)
    np.testing.assert_array_equal(result.node_force[:, 5], 0)
    order = rng.permutation(nenv)
    shuffled = cloth_tension_field(uv[faces], current[order], faces, stress[order])
    for actual, original in zip(shuffled, result, strict=True):
        np.testing.assert_array_equal(actual, original[order])


def test_degenerate_reference_and_collapsed_current(dtype):
    faces = np.repeat(FACE, 3, axis=0)
    reference = np.repeat(UV.astype(dtype), 3, axis=0)
    reference[1, 2] = [3, 0]
    reference[2, 1] = 0
    current = np.concatenate((POINTS, np.zeros_like(POINTS))).astype(dtype)
    stress = np.eye(2, dtype=dtype)
    with np.errstate(all='raise'):
        result = cloth_tension_field(reference, current, faces, stress)
    np.testing.assert_array_equal(result.valid, [[True, False, False]] * 2)
    for field in result[:4]:
        np.testing.assert_array_equal(field[:, 1:], 0)
    np.testing.assert_array_equal(result.effective_stress[1, 0], stress)
    np.testing.assert_array_equal(result.node_force[1], 0)
    np.testing.assert_array_equal(result.node_force, result.force[:, 0])


EPS = np.finfo(np.float32).eps
CASES = ('biaxial', 'compression', 'uniaxial', 'shear', 'switch', 'double', 'near', 'rotate', 'shared', 'degenerate',
         'collapsed', 'repeated_vertex', 'tail')


def _case(name):
    reference = np.array([[[0, 0], [2, 0], [0, 1]]], np.float32)
    current = np.array([[[1, 0, 1], [3, 1, 0], [0, 1, 2]]], np.float32)
    faces = np.array([[0, 1, 2]], np.int32)
    stress = np.array([[2, 0], [0, -1]], np.float32)
    if name == 'biaxial':
        stress[:] = [[3, -1], [-1, 2]]
    elif name == 'compression':
        stress[:] = [[-3, 1], [1, -2]]
    elif name == 'uniaxial':
        current = np.repeat(current, 128, axis=0)
        stress = np.zeros((128, 1, 2, 2), np.float32)
        stress[:, 0, 0, 0] = -np.linspace(0.1, 15, 128)
    elif name == 'shear':
        stress[:] = [[0, -2], [-2, 0]]
    elif name in ('switch', 'double'):
        values = np.array([-2, -1, -EPS, 0, EPS, 1, 2], np.float32)
        current = np.repeat(current, len(values), axis=0)
        stress = np.zeros((len(values), 1, 2, 2), np.float32)
        stress[:, 0, 0, 0] = values
        stress[:, 0, 1, 1] = values if name == 'double' else np.array([-1, 0, 1, 1, 1, 0, -1])
    elif name == 'near':
        stress[:] = [[1, EPS], [EPS, 1]]
    elif name == 'rotate':
        material = np.array([[0.6, -0.8], [0.8, 0.6]], np.float32)
        world = np.array([[0, 0, 1], [0.6, -0.8, 0], [0.8, 0.6, 0]], np.float32)
        reference = reference @ material.T
        current = current @ world.T + 2
        stress = material @ stress @ material.T
    elif name in ('shared', 'tail'):
        nenv = 129 if name == 'tail' else 7
        rng = np.random.default_rng(120)
        faces = np.array([[0, 1, 2], [1, 2, 3], [2, 3, 4]], np.int64)
        uv = np.array([[0, 0], [1.2, 0.2], [-0.1, 1], [1, 1.4], [0.3, 2.1]], np.float32)
        reference = uv[faces]
        current = rng.uniform(-1, 1, (nenv, 6, 3)).astype(np.float32)
        entries = rng.uniform(-1.5, 1.5, (nenv, 3, 3)).astype(np.float32)
        stress = entries[..., [0, 1, 1, 2]].reshape(nenv, 3, 2, 2)
    elif name == 'degenerate':
        faces = np.repeat(faces, 4, axis=0)
        reference = np.repeat(reference, 4, axis=0)
        reference[1, 2] = [3, 0]
        reference[2, 1] = 0
        reference[3, 2] = [1, EPS]
        stress = np.repeat(stress[None], 4, axis=0)
        stress[1:] = np.nan
    elif name == 'collapsed':
        current[:] = 3
    elif name == 'repeated_vertex':
        faces = np.array([[0, 1, 0], [2, 0, 1]], np.int32)
        reference = np.repeat(reference, 2, axis=0)
        stress[:] = [[1, 1], [1, 2]]
    else:
        raise ValueError(name)
    return reference, current, faces, stress


def _compiled(inputs, folder):
    from neuron_sim.cloth.core.cloth_tension_field import kernel

    reference, current, faces, stress = inputs
    nenv, vertices, _ = current.shape
    rows = len(faces)
    program = kernel.build(rows=rows, vertices=vertices)
    data = SimpleNamespace(nenv=nenv, current=current, reference=np.broadcast_to(reference, (nenv, rows, 3, 2)),
                           faces=np.broadcast_to(faces, (nenv, rows, 3)),
                           stress=np.broadcast_to(stress, (nenv, rows, 2, 2)))
    compile_trn2 = compiled.compile_trn2
    batches = []
    for index, args in enumerate(program.batches(data)):
        path = folder / str(index)
        path.mkdir()
        neff, outputs = compile_trn2(program.function, *args, artifacts_dir=str(path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        assert np.isin(outputs[-1], (0, 1)).all()
        batches.append(outputs)
    tails = ((rows, 2), (rows, 2, 2), (rows, 2, 2), (rows, 3, 3), (vertices, 3), (rows,))
    fields = [np.concatenate(parts).reshape(-1, *tail)[:nenv]
              for parts, tail in zip(zip(*batches, strict=True), tails, strict=True)]
    return kernel.ClothTensionField(*fields[:-1], fields[-1].astype(bool))


def kernel_check(inputs, actual):
    expected = numpy_ref(*inputs)
    np.testing.assert_array_equal(actual.valid, expected.valid, strict=True)
    magnitude = np.zeros_like(expected.node_force, dtype=np.float64)
    np.add.at(magnitude, (slice(None), inputs[2]), np.abs(expected.force))
    for name, value, target in zip(actual._fields[:-1], actual[:-1], expected[:-1], strict=True):
        assert value.shape == target.shape and value.dtype == np.float32
        assert np.isfinite(value).all()
        scale = magnitude if name == 'node_force' else np.abs(target.astype(float))
        ratio = np.abs(value.astype(float) - target) / (16 * EPS * (1 + scale))
        assert ratio.max() <= 1, name
    for value in actual[:4]:
        np.testing.assert_array_equal(value[~expected.valid], 0)
    compressed = expected.principal_stress[..., 0] <= 0
    repeated = expected.principal_stress[..., 0] == expected.principal_stress[..., 1]
    np.testing.assert_array_equal(actual.major_projector[repeated], expected.major_projector[repeated])
    np.testing.assert_array_equal(actual.effective_stress[compressed], 0)
    np.testing.assert_array_equal(actual.force[compressed], 0)
    np.testing.assert_array_equal(actual.force[np.all(expected.force == 0, axis=(-1, -2))], 0)
    np.testing.assert_array_equal(actual.node_force[magnitude == 0], 0)


@pytest.mark.simulator
@pytest.mark.parametrize('name', CASES)
def test_nki(name):
    from neuron_sim.cloth.core.cloth_tension_field import kernel
    from tests.support.kernel_contract_checks import simulator_only

    inputs = _case(name)
    with simulator_only():
        actual = kernel.cloth_tension_field(*inputs)
    kernel_check(inputs, actual)


@pytest.mark.compiled
@pytest.mark.parametrize('name', CASES)
def test_trn2(name, tmp_path):
    inputs = _case(name)
    kernel_check(inputs, _compiled(inputs, tmp_path))
