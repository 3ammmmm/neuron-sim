"""Compare both NKI paths with the float32 FEM gas law and load assembly."""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.fem.core.fem_boundary_mesh.reference import fem_boundary_mesh
from neuron_sim.fem.loads.fem_cavity_pressure.reference import fem_cavity_pressure
from neuron_sim.fem.loads.fem_cavity_pressure.reference import fem_cavity_pressure as numpy_ref
from tests.cloth.loads.test_cloth_pressure import BOX, CUBE
from tests.support import compiled

PRECISIONS = pytest.mark.parametrize('dtype', [np.float32, np.float64])
UNIT = np.vstack((np.zeros(3), np.eye(3)))
FACES = np.array([[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]])
IDS = np.zeros(4, dtype=int)
TETS = np.array([[0, 1, 2, 3], [0, 5, 4, 6]])
PAIR = np.vstack((UNIT, -np.eye(3)))
INTERLEAVED = TETS[::-1, FACES].transpose(1, 0, 2).reshape(-1, 3)
LABELS = np.tile([1, 0], 4)


def _reference_check(actual, expected, dtype, scale=None):
    if scale is None:
        scale = np.abs(expected)
    bound = 16 * np.finfo(dtype).eps * (1 + scale)
    ratio = np.abs(actual.astype(np.float64) - expected) / bound
    assert np.max(ratio) <= 1, np.max(ratio)


@PRECISIONS
@pytest.mark.parametrize('scale', [0.5, 1, 2])
def test_transformed_tetrahedron(dtype, scale):
    rotation = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])
    position = (UNIT @ rotation.T * scale + [8192, -4096, 2048]).astype(dtype)[None]
    result = fem_cavity_pressure(position, FACES, IDS, 1 / 6, 6, 3, 2, fixed=[True, False, False, True])
    pressure = 6 / scale**6
    expected = np.vstack((-np.ones(3), np.eye(3))) @ rotation.T * ((pressure - 3) * scale**2 / 6)
    np.testing.assert_array_equal(result.volume, np.array([[scale**3 / 6]], dtype=dtype))
    np.testing.assert_array_equal(result.pressure, [[pressure]])
    np.testing.assert_array_equal(result.pressure_diff, [[pressure - 3]])
    np.testing.assert_array_equal(result.node_force, expected[None])
    np.testing.assert_array_equal(result.face_force, -3 * expected[None])
    expected[1:3] = 0
    np.testing.assert_array_equal(result.support_load, expected[None])


def _det(rows):
    first, second, third = rows.transpose(1, 2, 0)
    return (first[0] * (second[1] * third[2] - second[2] * third[1])
            + first[1] * (second[2] * third[0] - second[0] * third[2])
            + first[2] * (second[0] * third[1] - second[1] * third[0]))


def _variation(edges, motion):
    delta = motion[:, 1:] - motion[:, :1]
    derivative = np.zeros(len(edges))
    for row in range(3):
        replaced = edges.copy()
        replaced[:, row] = delta[:, row]
        derivative += _det(replaced)
    return derivative / 6


@PRECISIONS
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_shared_virtual_work(dtype, nenv):
    rng = np.random.default_rng(23023)
    position = (PAIR + rng.integers(-8, 9, (nenv, 7, 3)) / 64).astype(dtype)
    fixed = rng.random((nenv, 7)) < 0.4
    fixed[:, 0] = True
    reference = np.array([0.125, 0.25], dtype=dtype)
    initial = np.array([3, 1.5], dtype=dtype)
    gamma = np.array([1.4, 1.75], dtype=dtype)
    outside = rng.uniform(0.5, 3, (nenv, 2)).astype(dtype)
    result = fem_cavity_pressure(position, INTERLEAVED, LABELS, reference, initial, outside, gamma, fixed)
    for field in result:
        assert field.dtype == (np.bool_ if field is result.valid else dtype)
    np.testing.assert_array_equal(result.valid, np.ones((nenv, 2), bool))
    direction = rng.integers(-16, 17, position.shape) / 16
    nodes = np.zeros(position.shape)
    magnitudes = np.zeros_like(nodes)
    faces = np.empty((nenv, 8, 3))
    work = np.zeros(nenv)
    for label, tet in enumerate(TETS):
        vertices = position[:, tet].astype(np.float64)
        edges = vertices[:, 1:] - vertices[:, :1]
        volume = _det(edges) / 6
        pressure = initial[label] * (reference[label] / volume)**gamma[label]
        difference = pressure - outside[:, label]
        _reference_check(result.volume[:, label], volume, dtype)
        _reference_check(result.pressure[:, label], pressure, dtype)
        _reference_check(result.pressure_diff[:, label], difference, dtype, pressure + outside[:, label])
        work += difference * _variation(edges, direction[:, tet])
        for corner, node in enumerate(tet):
            for axis in range(3):
                motion = np.zeros_like(vertices)
                motion[:, corner, axis] = 1
                load = difference * _variation(edges, motion)
                nodes[:, node, axis] += load
                magnitudes[:, node, axis] += abs(load)
                faces[:, 2 * corner + 1 - label, axis] = -3 * load
    _reference_check(result.face_force, faces, dtype)
    _reference_check(result.node_force, nodes, dtype, magnitudes)
    np.testing.assert_array_equal(result.support_load, np.where(fixed[..., None], result.node_force, 0))
    forces = result.node_force.astype(np.float64)
    _reference_check(forces.sum(axis=1), 0, dtype, abs(nodes).sum(axis=1))
    _reference_check((forces * direction).sum(axis=(1, 2)), work, dtype, abs(nodes * direction).sum(axis=(1, 2)))


@PRECISIONS
def test_bipyramid_boundary(dtype):
    reference = np.vstack((UNIT, [0, 0, -1])).astype(dtype)
    current = reference[None].copy()
    current[:, 3, 2] = 2
    mesh = fem_boundary_mesh(reference, np.array([[0, 1, 2, 3], [0, 2, 1, 4]]), current)
    result = fem_cavity_pressure(current, mesh.faces, np.zeros(6, int), 1, 4, 2, 1)
    np.testing.assert_array_equal(result.volume, [[0.5]])
    np.testing.assert_array_equal(result.node_force, [[[-3, -3, 0], [3, 0, 0], [0, 3, 0], [0, 0, 1], [0, 0, -1]]])


@PRECISIONS
def test_shared_wall(dtype):
    position = np.vstack((UNIT, [0, 0, -1])).astype(dtype)[None]
    lower = np.array([0, 2, 1, 4])
    faces = np.vstack((FACES, lower[FACES]))
    result = fem_cavity_pressure(position, faces, np.repeat([0, 1], 4), 1 / 6, [9, 15], 3, 1)
    np.testing.assert_array_equal(result.face_force[0, [3, 7]], [[0, 0, -3], [0, 0, 6]])
    np.testing.assert_array_equal(result.node_force, [[[-3, -3, 1], [3, 0, 0], [0, 3, 0], [0, 0, 1], [0, 0, -2]]])
    np.testing.assert_array_equal(result.support_load, 0)


@PRECISIONS
def test_empty_boundary(dtype):
    position = UNIT.astype(dtype)[None]
    result = fem_cavity_pressure(position, FACES[:0], IDS[:0], 1, 1, 0, 1, fixed=True)
    assert result.volume.shape == (1, 0)
    assert result.face_force.shape == (1, 0, 3)
    np.testing.assert_array_equal(result.node_force, np.zeros_like(position))
    np.testing.assert_array_equal(result.support_load, np.zeros_like(position))


@PRECISIONS
def test_invalid_and_disabled_isolation(dtype):
    position = np.tile(PAIR.astype(dtype), (7, 1, 1))
    position[0, 3] = [1, 1, 0]
    position[1, 3, 2] = -1
    position[2, 3] = position[2, 1]
    position[3, 3] = np.nan
    position[4, 3] = np.inf
    active = np.ones((7, 2), bool)
    active[5, 0] = False
    active[6] = False
    with np.errstate(all='raise'):
        result = fem_cavity_pressure(position, INTERLEAVED, LABELS, 1 / 6, 8, 2, 1.4, True, active)
    expected = np.zeros_like(position)
    expected[:6, 0] = 1
    expected[:6, 4:] = -np.eye(3)
    np.testing.assert_array_equal(result.volume[:, 0], np.array([0, -1, 0, 0, 0, 1, 1], dtype=dtype) / 6)
    valid = active.copy()
    valid[:, 0] = False
    np.testing.assert_array_equal(result.valid, valid)
    np.testing.assert_array_equal(result.pressure, valid * 8)
    np.testing.assert_array_equal(result.pressure_diff, valid * 6)
    np.testing.assert_array_equal(result.face_force[:, LABELS == 0], 0)
    np.testing.assert_array_equal(result.node_force, expected)
    np.testing.assert_array_equal(result.support_load, expected)


@PRECISIONS
def test_reversed_shell(dtype):
    result = fem_cavity_pressure(UNIT.astype(dtype)[None], FACES[:, ::-1], IDS, 1, 3, 2, 1)
    np.testing.assert_array_equal(result.volume, [[dtype(-1 / 6)]])
    for field in result[1:]:
        np.testing.assert_array_equal(field, 0)


@pytest.mark.parametrize('faces, labels', [
    (FACES[:-1], IDS[:-1]), (np.vstack((FACES, FACES[0])), np.zeros(5, int)),
    (np.vstack((FACES[0, ::-1], FACES[1:])), IDS), (FACES, IDS - 1),
    (INTERLEAVED, np.array([0, 1, 1, 0, 1, 0, 1, 0])), (INTERLEAVED, np.zeros(8, int)),
])
def test_bad_topology(faces, labels):
    with pytest.raises(ValueError):
        fem_cavity_pressure(PAIR[None], faces, labels, 1, 1, 0, 1, active=False)


@pytest.mark.parametrize('volume', [0, -1, np.inf, np.nan])
def test_bad_reference(volume):
    with pytest.raises(ValueError):
        fem_cavity_pressure(UNIT[None], FACES, IDS, volume, 1, 0, 1)


def _cases():
    unit = UNIT[None].astype(np.float32)
    fixed = [True, False, False, True]
    for scale in (.5, 1, 2):
        points = (unit * scale + [8192, -4096, 2048]).astype(np.float32)
        yield f'scale-{scale}', (points, FACES, IDS, 1 / 6, 6, 3, 2, fixed, True)
    yield 'reversed', (unit, FACES[:, ::-1], IDS, 1, 4, 2, 1.4, True, True)
    yield 'empty', (unit, FACES[:0], IDS[:0], 1, 4, 2, 1, True, True)
    yield 'balanced', (unit, FACES, IDS, 1 / 6, 7, 7, 1.4, fixed, True)
    wall = np.vstack((UNIT, [0, 0, -1])).astype(np.float32)[None]
    faces = np.vstack((FACES, np.array([0, 2, 1, 4])[FACES]))
    yield 'wall', (wall, faces, np.repeat([0, 1], 4), 1 / 6, [9, 15], 3, 1, True, True)
    pair = PAIR[None].astype(np.float32)
    yield 'shared', (pair, INTERLEAVED, LABELS, [.25, .12], [6, 8], [3, 7], [1.4, .75], False, True)
    mixed = np.repeat(pair, 7, axis=0)
    mixed[0, 3] = [1, 1, 0]
    mixed[1, 3, 2] = -1
    mixed[2, 3] = mixed[2, 1]
    mixed[3, 3] = np.nan
    mixed[4, 3] = np.inf
    enabled = np.ones((7, 2), bool)
    enabled[5, 0] = enabled[6, :] = False
    yield 'isolation', (mixed, INTERLEAVED, LABELS, 1 / 6, 8, 2, 1.4, True, enabled)
    yield 'overflow', (pair, INTERLEAVED, LABELS, [1, 1 / 6], [1e38, 4], 2, 2, False, True)
    cube = np.repeat(CUBE[None].astype(np.float32), 2, axis=0)
    cube[1, 1] = [.5, .5, 0]
    yield 'collapsed', (cube, BOX, np.zeros(len(BOX), int), 1, 3, 1, 1.2, False, True)
    rng = np.random.default_rng(123)
    for count in (7, 129):
        points = (pair + rng.uniform(-.09, .09, (count, 7, 3))).astype(np.float32)
        params = [rng.uniform(low, high, (count, 2)).astype(np.float32)
                  for low, high in ((.12, .21), (2, 6), (.1, 1), (.7, 1.6))]
        yield f'dynamic-{count}', (points, INTERLEAVED, LABELS, *params, rng.random((count, 7)) < .4,
                                   rng.random((count, 2)) < .8)


def _compiled(tmp_path, program, data):
    from neuron_sim.fem.loads.fem_cavity_pressure import kernel

    compile_trn2 = compiled.namespace()['compile_trn2']
    parts = []
    for batch, ports in enumerate(program.batches(data)):
        folder = tmp_path / str(batch)
        folder.mkdir()
        neff, outputs = compile_trn2(program.function, *ports, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        parts.append(outputs)
    mesh = program.mesh
    rows = [len(mesh.anchors)] * 4 + [len(mesh.faces), mesh.nvertex, mesh.nvertex]
    fields = []
    for name, size, tiles in zip(program.writes, rows, zip(*parts, strict=True), strict=True):
        values = np.concatenate(tiles).reshape(-1, *tiles[0].shape[2:])[:data.nenv, :size]
        if name == 'valid':
            assert values.dtype == np.int32 and np.isin(values, [0, 1]).all()
            values = values.astype(bool)
        fields.append(values[..., 0] if values.shape[-1] == 1 else values)
    return kernel.FemCavityPressure(*fields)


def _kernel_check(actual, expected, args):
    _, faces, cavity, _, _, external, _, fixed, _ = args
    contributions = np.zeros_like(expected.node_force, dtype=np.float64)
    np.add.at(contributions, (slice(None), faces), np.abs(expected.face_force[:, :, None, :].astype(np.float64)) / 3)
    scales = {'node_force': contributions, 'support_load': contributions,
              'pressure_diff': np.abs(expected.pressure.astype(np.float64)) + np.abs(np.asarray(external, np.float32))}
    for name, got, want in zip(expected._fields, actual, expected, strict=True):
        assert got.shape == want.shape and got.dtype == want.dtype
        if name == 'valid':
            np.testing.assert_array_equal(got, want)
            continue
        scale = scales.get(name, np.abs(want.astype(np.float64)))
        ratio = np.abs(got.astype(np.float64) - want) / (16 * np.finfo(np.float32).eps * (1 + scale))
        assert ratio.max(initial=0) <= 1, name
    invalid = ~expected.valid
    np.testing.assert_array_equal(actual.volume[expected.volume == 0], 0)
    np.testing.assert_array_equal(actual.pressure[invalid], 0)
    np.testing.assert_array_equal(actual.pressure_diff[invalid], 0)
    np.testing.assert_array_equal(actual.face_force[invalid[:, cavity]], 0)
    np.testing.assert_array_equal(actual.node_force[contributions == 0], 0)
    mask = np.broadcast_to(fixed, actual.node_force.shape[:2])
    np.testing.assert_array_equal(actual.support_load, np.where(mask[..., None], actual.node_force, 0))


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('level', ['nki', 'trn2'])
@pytest.mark.parametrize('name,args', [pytest.param(name, args, id=name) for name, args in _cases()])
def test_cavity(tmp_path, level, name, args):
    from neuron_sim.fem.loads.fem_cavity_pressure import kernel
    from tests.support.kernel_contract_checks import simulator_only

    expected = numpy_ref(*args)
    position, faces, cavity, *dynamic = args
    width = 2 if name == 'dynamic-7' else 1
    if level == 'nki':
        with simulator_only():
            actual = kernel.run(*args, G=width)
    else:
        program = kernel.build(faces, cavity, position.shape[1], G=width)
        actual = _compiled(tmp_path, program, program.inputs(position, *dynamic))
    _kernel_check(actual, expected, args)
    if name == 'wall':
        np.testing.assert_array_equal(actual.node_force[0, 0], [-3, -3, 1])
    if name == 'isolation':
        np.testing.assert_array_equal(actual.valid[:, 1], [True] * 6 + [False])


@pytest.mark.simulator
@pytest.mark.parametrize('faces,cavity', [(np.vstack((FACES[0, ::-1], FACES[1:])), IDS),
                                          (INTERLEAVED, np.array([0, 1, 1, 0, 1, 0, 1, 0])),
                                          (INTERLEAVED, np.zeros(8, int))])
def test_nki_bad_shell(faces, cavity):
    from neuron_sim.fem.loads.fem_cavity_pressure import kernel

    with pytest.raises(ValueError):
        kernel.build(faces, cavity, len(PAIR))
