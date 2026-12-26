"""Closed-form loads and independent volume derivatives for cloth pressure.

Exercise both NKI execution paths against the float32 closed-cloth reference.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.cloth.loads.cloth_pressure.reference import cloth_pressure
from neuron_sim.cloth.loads.cloth_pressure.reference import cloth_pressure as numpy_ref
from tests.support import compiled

TETRA = np.array([[0, 0, 0], [1, 0, 0], [0, 2, 0], [0, 0, 3]])
SHELL = np.array([[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]])
CUBE = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                 [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]])
BOX = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
                [0, 1, 5], [0, 5, 4], [3, 7, 6], [3, 6, 2],
                [0, 4, 7], [0, 7, 3], [1, 2, 6], [1, 6, 5]])


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


@pytest.mark.parametrize('external', [0, 6, 12])
def test_tetrahedron(dtype, external):
    result = cloth_pressure(TETRA[None].astype(dtype), SHELL, 2, 3, external)
    sign = (6 - external) // 6
    np.testing.assert_array_equal(result.volume, [[1]])
    np.testing.assert_array_equal(result.pressure_diff, [[6 - external]])
    loads = np.array([[18, 9, 6], [-18, 0, 0], [0, -9, 0], [0, 0, -6]])
    nodes = np.array([[-6, -3, -2], [6, 0, 0], [0, 3, 0], [0, 0, 2]])
    np.testing.assert_array_equal(result.face_force, sign * loads[None])
    np.testing.assert_array_equal(result.node_force, sign * nodes[None])
    assert result.valid.item()


@pytest.mark.parametrize('scale', [0.5, 1, 2])
def test_rotated_translated_cube(dtype, scale):
    rotation = np.array([[0, -1, 0], [0, 0, 1], [-1, 0, 0]])
    points = (scale * CUBE @ rotation + [32768, -4096, 1024]).astype(dtype)
    result = cloth_pressure(points[None], BOX, 1, 24, 6)
    pressure = 24 / scale**3 - 6
    normals = np.array([[0, 0, -1], [0, 0, 1], [0, -1, 0], [0, 1, 0], [-1, 0, 0], [1, 0, 0]])
    expected = np.repeat(normals @ rotation, 2, axis=0) * (pressure * scale**2 / 2)
    np.testing.assert_array_equal(result.volume, [[scale**3]])
    np.testing.assert_array_equal(result.pressure_diff, [[pressure]])
    np.testing.assert_array_equal(result.face_force, expected[None])
    np.testing.assert_array_equal(result.node_force.sum(axis=1), 0)
    np.testing.assert_array_equal(np.cross(points, result.node_force).sum(axis=1), 0)


def _projection(points, horizontal, vertical):
    left = points[..., horizontal]
    right = points[..., vertical]
    return ((left * np.roll(right, -1, axis=-1) - right * np.roll(left, -1, axis=-1)).sum(axis=-1) / 2)


def _volume(points):
    triangles = points[:, BOX]
    return (_projection(triangles, 0, 1) * triangles[..., 2].mean(axis=-1)).sum(axis=1)


def _gradient(points):
    gradient = np.empty_like(points)
    for node, axis in np.ndindex(points.shape[1:]):
        shift = np.zeros_like(points)
        shift[:, node, axis] = 1
        gradient[:, node, axis] = (_volume(points + shift) - _volume(points - shift)) / 2
    return gradient


def _check(actual, reference, scale=None):
    if scale is None:
        scale = np.abs(reference)
    bound = 16 * np.finfo(actual.dtype).eps * (1 + scale)
    ratio = np.max(np.abs(actual.astype(np.longdouble) - reference) / bound)
    assert ratio <= 1


@pytest.mark.parametrize('count', [1, 7, 129])
def test_volume_gradient(dtype, count):
    rng = np.random.default_rng(1106)
    position = (CUBE + rng.uniform(-0.14, 0.14, (count, 8, 3))).astype(dtype)
    material = rng.uniform(0.7, 2.8, (count, 3)).astype(dtype)
    result = cloth_pressure(position, BOX, *np.hsplit(material, 3))
    for field in (result.volume, result.pressure_diff, result.face_force, result.node_force):
        assert field.dtype == dtype
    for mask in (result.face_valid, result.closed, result.valid, result.inverted):
        assert mask.dtype == np.bool_
    np.testing.assert_array_equal(result.chamber, np.zeros(len(BOX), dtype=int))
    np.testing.assert_array_equal(result.face_valid, np.ones((count, 12), bool))
    np.testing.assert_array_equal(result.closed, np.ones((count, 1), bool))
    np.testing.assert_array_equal(result.valid, result.closed)
    np.testing.assert_array_equal(result.inverted, False)

    points = position.astype(np.longdouble)
    reference, coefficient, external = material.astype(np.longdouble).T
    volume = _volume(points)
    pressure = coefficient * reference / volume - external
    triangles = points[:, BOX]
    area = np.stack([_projection(triangles, axis, (axis + 1) % 3) for axis in (1, 2, 0)], axis=-1)
    faces = area * pressure[:, None, None]
    nodes = _gradient(points) * pressure[:, None, None]
    terms = np.zeros_like(points)
    for index, vertices in enumerate(BOX):
        terms[:, vertices] += np.abs(faces[:, index, None]) / 3
    arm = points - [0.5, -0.25, 1.25]
    actual = result.node_force.astype(np.longdouble)
    _check(result.volume, volume[:, None])
    _check(result.pressure_diff, pressure[:, None])
    _check(result.face_force, faces)
    _check(result.node_force, nodes, terms)
    _check(actual.sum(axis=1).astype(dtype), 0, np.abs(nodes).sum(axis=1))
    _check(np.cross(arm, actual).sum(axis=1).astype(dtype), 0, np.abs(np.cross(arm, nodes)).sum(axis=1))


def test_chambers_sharing_one_vertex(dtype):
    points = np.vstack((TETRA, 2 * TETRA[1:] * [-1, -1, 1])).astype(dtype)
    second = np.array([0, 4, 5, 6])[SHELL]
    faces = np.stack((SHELL, second), axis=1).reshape(-1, 3)
    active = np.ones((2, 8), bool)
    active[1, 4] = False
    result = cloth_pressure(np.stack((points, points)), faces, [2, 4], [3, 6], [0, 9], active)
    np.testing.assert_array_equal(result.chamber, [0, 1] * 4)
    np.testing.assert_array_equal(result.face_valid, active)
    np.testing.assert_array_equal(result.closed, [[True, True], [False, True]])
    np.testing.assert_array_equal(result.valid, result.closed)
    np.testing.assert_array_equal(result.volume, [[1, 8], [0, 8]])
    np.testing.assert_array_equal(result.pressure_diff, [[6, -6], [0, -6]])
    np.testing.assert_array_equal(result.node_force[:, 0], [[-30, -15, 6], [-24, -12, 8]])
    np.testing.assert_array_equal(result.node_force[1, 1:4], 0)
    np.testing.assert_array_equal(result.face_force[1, ::2], 0)
    np.testing.assert_array_equal(result.node_force.sum(axis=1), 0)


def test_chamber_states(dtype):
    points = np.tile(TETRA.astype(dtype), (4, 1, 1))
    points[1, 3] = [1, 2, 0]
    points[2, 3, 2] = -3
    points[3, 3] = points[3, 0]
    with np.errstate(all='raise'):
        result = cloth_pressure(points, SHELL, 1, 7, 1)
    np.testing.assert_array_equal(result.face_valid, [[True] * 4] * 3 + [[True, False, False, True]])
    np.testing.assert_array_equal(result.closed[:, 0], [True, True, True, False])
    np.testing.assert_array_equal(result.volume[:, 0], [1, 0, -1, 0])
    np.testing.assert_array_equal(result.inverted[:, 0], [False, False, True, False])
    np.testing.assert_array_equal(result.valid[:, 0], [True, False, False, False])
    np.testing.assert_array_equal(result.pressure_diff[:, 0], [6, 0, 0, 0])
    np.testing.assert_array_equal(result.face_force[1:], 0)
    np.testing.assert_array_equal(result.node_force[1:], 0)


@pytest.mark.parametrize('bad_vertex', [[0.5, 0.5, 0], [np.nan, 0, 0], [0, np.inf, 0]])
def test_failed_face_disables_nonflat_shell(dtype, bad_vertex):
    points = CUBE[None].astype(dtype)
    points[0, 1] = bad_vertex
    with np.errstate(all='raise'):
        result = cloth_pressure(points, BOX, 1, 6, 0)
    assert not result.face_valid[0, 0] and result.face_valid[0, 1]
    assert not result.closed.item() and not result.valid.item()
    np.testing.assert_array_equal(result.pressure_diff, 0)
    np.testing.assert_array_equal(result.face_force, 0)
    np.testing.assert_array_equal(result.node_force, 0)


def test_reversed_winding(dtype):
    result = cloth_pressure(CUBE[None].astype(dtype), BOX[:, ::-1], 1, 6, 0)
    assert result.closed.item() and result.inverted.item() and not result.valid.item()
    assert result.volume.item() == -1
    np.testing.assert_array_equal(result.node_force, 0)


def test_empty_mesh(dtype):
    result = cloth_pressure(TETRA[None].astype(dtype), SHELL[:0], 1, 6, 0)
    assert result.volume.shape == (1, 0)
    assert result.face_force.shape == (1, 0, 3)
    np.testing.assert_array_equal(result.node_force, np.zeros((1, 4, 3)))


@pytest.mark.parametrize('faces', [SHELL[:-1], np.vstack((SHELL[0, ::-1], SHELL[1:])),
                                   np.vstack((SHELL, SHELL[0])), np.array([[1, 1, 2]]),
                                   np.vstack((SHELL, [0, 1, 4])), SHELL.astype(float), SHELL.T])
def test_invalid_topology(faces):
    with pytest.raises(ValueError):
        cloth_pressure(np.zeros((1, 5, 3)), faces, 1, 1, 0, active=False)


@pytest.mark.parametrize('index', [-1, 4])
def test_bad_index(index):
    faces = SHELL.copy()
    faces[0, 0] = index
    with pytest.raises(IndexError):
        cloth_pressure(TETRA[None].astype(float), faces, 1, 1, 0, active=False)


def test_invalid_parameters():
    with pytest.raises(TypeError):
        cloth_pressure(TETRA[None], SHELL, 1, 1, 0)
    with pytest.raises(TypeError):
        cloth_pressure(TETRA[None].astype(float), SHELL, 1, 1, 0, active=1)
    with pytest.raises(ValueError):
        cloth_pressure(TETRA[None].astype(float), SHELL, 0, 1, 0)


def _cases():
    tetra = TETRA[None].astype(np.float32)
    for name, pressure in [('inflate', 0), ('balance', 6), ('compress', 12)]:
        yield name, (tetra, SHELL, 2, 3, pressure, True)
    yield 'reverse', (tetra, SHELL[:, ::-1], 2, 3, 0, True)
    states = np.tile(tetra, (7, 1, 1))
    states[1, 3] = [1, 2, 0]
    states[2, 3, 2] *= -1
    states[3, 3] = 0
    states[4, 2, 0] = np.nan
    states[5, 1, 1] = np.inf
    states[6, 0, 2] = -np.inf
    yield 'states', (states, SHELL, 1, 7, 1, True)
    yield 'inactive', (tetra, SHELL, 2, 3, 0, [True, False, True, True])
    rotation = np.array([[0, -1, 0], [0, 0, 1], [-1, 0, 0]])
    for scale in (0.5, 1, 2):
        points = (scale * CUBE @ rotation + [32768, -4096, 1024]).astype(np.float32)
        yield f'rigid-{scale}', (points[None], BOX, 1, 24, 6, True)
    cube = CUBE[None].astype(np.float32)
    cube[0, 1] = [0.5, 0.5, 0]
    yield 'collapsed-face', (cube, BOX, 1, 6, 0, True)
    second = np.array([0, 4, 5, 6])[SHELL]
    faces = np.stack((SHELL, second), axis=1).reshape(-1, 3)
    shared = np.vstack((TETRA, 2 * TETRA[1:] * [-1, -1, 1])).astype(np.float32)
    yield 'shared', (shared[None], faces, [2, 4], [3, 6], [0, 9], True)
    mixed = np.tile(shared, (7, 1, 1))
    active = np.ones((7, 8), bool)
    active[1, 4] = active[2, 7] = False
    mixed[3, 6, 2] *= -1
    mixed[4, 1, 0] = np.nan
    mixed[5, 0, 2] = np.inf
    mixed[6, 3] = 0
    yield 'isolation', (mixed, faces, [2, 4], [3, 6], [0, 9], active)
    time = np.linspace(0, 1, 129, dtype=np.float32)[:, None]
    stretch = np.tile(shared, (len(time), 1, 1))
    stretch[:, [1, 4], 0] *= 1 + time * np.array([0.5, -0.25])
    enabled = np.ones((len(time), 8), bool)
    enabled[32:70, 3] = enabled[-1, 2] = False
    yield 'sequence', (stretch, faces, 1 + time, [3, 6], 2 * time, enabled)
    rng = np.random.default_rng(1106)
    for count in (1, 7, 129):
        points = (CUBE + rng.uniform(-0.14, 0.14, (count, 8, 3))).astype(np.float32)
        material = rng.uniform(0.7, 2.8, (count, 3)).astype(np.float32)
        yield f'deform-{count}', (points, BOX, *np.hsplit(material, 3), True)


def _compiled(tmp_path, width, position, faces, reference, coefficient, external, active):
    from neuron_sim.cloth.loads.cloth_pressure import kernel

    compile_trn2 = compiled.namespace()['compile_trn2']
    mesh = kernel.bind(faces, position.shape[1])
    program = kernel.build(G=width, mesh=mesh)
    count = len(position)
    shape = count, len(mesh.anchors)
    data = SimpleNamespace(nenv=count, position=position, reference_volume=np.broadcast_to(reference, shape),
                           coefficient=np.broadcast_to(coefficient, shape), external_pressure=np.broadcast_to(
                               external, shape), active=np.broadcast_to(active, (count, len(faces))))
    parts = []
    for batch, args in enumerate(program.batches(data)):
        folder = tmp_path / str(batch)
        folder.mkdir()
        neff, outputs = compile_trn2(program.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        parts.append(outputs)

    def unpack(tiles):
        field = np.concatenate(tiles).reshape(-1, *tiles[0].shape[2:])[:count]
        if field.shape[-1] == 1:
            field = field[..., 0]
        if field.dtype == np.int32:
            assert np.isin(field, [0, 1]).all()
            return field.astype(bool)
        return field

    return kernel.ClothPressure(np.array(mesh.chamber), *(unpack(tiles) for tiles in zip(*parts, strict=True)))


def _kernel_check(actual, expected, faces):
    total = np.zeros_like(expected.node_force, dtype=np.float64)
    np.add.at(total, (slice(None), faces), np.abs(expected.face_force[:, :, None, :].astype(np.float64)) / 3)
    for name, got, want in zip(expected._fields, actual, expected, strict=True):
        assert got.dtype == want.dtype and got.shape == want.shape
        if want.dtype != np.float32:
            np.testing.assert_array_equal(got, want, err_msg=name)
            continue
        scale = total if name == 'node_force' else np.abs(want.astype(np.float64))
        ratio = np.abs(got.astype(np.float64) - want) / (16 * np.finfo(np.float32).eps * (1 + scale))
        assert ratio.max() <= 1, name
    invalid = ~expected.valid
    np.testing.assert_array_equal(actual.pressure_diff[invalid], 0)
    np.testing.assert_array_equal(actual.face_force[invalid[:, expected.chamber]], 0)
    np.testing.assert_array_equal(actual.node_force[total == 0], 0)
    np.testing.assert_array_equal(actual.volume[~expected.closed], 0)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('level', ['nki', 'trn2'])
@pytest.mark.parametrize('name,args', [pytest.param(name, args, id=name) for name, args in _cases()])
def test_pressure(tmp_path, level, name, args):
    from neuron_sim.cloth.loads.cloth_pressure import kernel
    from tests.support.kernel_contract_checks import simulator_only

    expected = numpy_ref(*args)
    width = 2 if name == 'deform-7' else 1
    if level == 'nki':
        with simulator_only():
            actual = kernel.cloth_pressure(*args, G=width)
    else:
        actual = _compiled(tmp_path, width, *args)
    _kernel_check(actual, expected, args[1])
    if name == 'inflate':
        np.testing.assert_array_equal(actual.node_force[0], [[-6, -3, -2], [6, 0, 0], [0, 3, 0], [0, 0, 2]])
    if name == 'shared':
        np.testing.assert_array_equal(actual.node_force[0, 0], [-30, -15, 6])


@pytest.mark.simulator
@pytest.mark.parametrize('faces', [SHELL[:-1], np.vstack((SHELL, SHELL[0])), SHELL.astype(float),
                                   np.vstack((SHELL[0, ::-1], SHELL[1:])), np.array([[0, 0, 1]])])
def test_nki_rejects_bad_topology(faces):
    from neuron_sim.cloth.loads.cloth_pressure import kernel

    with pytest.raises(ValueError):
        kernel.cloth_pressure(TETRA[None].astype(np.float32), faces, 1, 1, 0, False)
