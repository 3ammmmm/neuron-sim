"""Exercise the same raw meshes in both the NKI and compiled trn2 simulators.

Independent face incidence counts and analytic tetrahedron area vectors.
"""

from collections import defaultdict
from itertools import combinations, permutations
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.fem.core.fem_boundary_mesh.reference import fem_boundary_mesh
from tests.support import compiled

UNIT = np.vstack((np.zeros(3), np.eye(3))).astype(np.float32)
CELL = [[0, 1, 2, 3]]
SHARED = [[2, 3, 0, 1], [1, 4, 2, 0]]
BIPYRAMID = np.vstack((UNIT, [0, 0, -1]))
CASES = [
    pytest.param(UNIT, CELL, 1, id='unit'),
    pytest.param(UNIT, [[3, 0, 2, 1]], 7, id='permutation'),
    pytest.param(BIPYRAMID, SHARED, 129, id='shared-tail'),
    pytest.param(BIPYRAMID, SHARED[::-1], 7, id='inversion'),
    pytest.param(np.vstack((BIPYRAMID, [1, 1, 2])), [*SHARED, [5, 2, 1, 0]], 7, id='nonmanifold'),
    pytest.param(UNIT, CELL * 2, 1, id='no-boundary'),
    pytest.param(UNIT, CELL * 3, 7, id='four-nonmanifold-faces'),
    pytest.param(np.vstack((UNIT, [1, 1, 0])), [[0, 1, 2, 4], *CELL, [0, 1, 2, 2]], 7, id='invalid-neighbors'),
    pytest.param(np.vstack((UNIT, UNIT + 3)), [*CELL, [4, 7, 6, 5]], 7, id='disconnected'),
    pytest.param(np.vstack((UNIT, UNIT)), [[7, 4, 5, 6], *CELL], 7, id='coincident'),
    pytest.param(np.vstack(([9, 9, 9], UNIT, [.25] * 3)),
                 [[5, 2, 3, 4], [1, 4, 5, 3], [2, 1, 4, 5], [3, 5, 1, 2]], 7, id='interior'),
    pytest.param(UNIT, CELL, 7, id='collapse'),
    pytest.param(BIPYRAMID, SHARED, 7, id='new-frame'),
    pytest.param(UNIT, [], 1, id='no-tets'),
    pytest.param(UNIT, CELL, 0, id='no-frames'),
]

_UNIT = np.vstack((np.zeros(3), np.eye(3)))
_TET = np.array([[0, 1, 2, 3]])
_VECTORS = np.array([[1, 1, 1], [-1, 0, 0], [0, -1, 0], [0, 0, -1]]) / 2


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _check(actual, expected):
    assert actual._fields == expected._fields
    for field, got, want in zip(expected._fields, actual, expected, strict=True):
        assert got.shape == want.shape and got.dtype == want.dtype, field
        if want.dtype.kind != 'f' or field == 'triangles':
            np.testing.assert_array_equal(got, want, strict=True, err_msg=field)
            continue
        finite = np.isfinite(want)
        np.testing.assert_array_equal(got[~finite], want[~finite])
        error = np.abs(got.astype(float) - want) / (np.abs(want.astype(float)) + 1)
        error[~finite] = 0
        if error.size:
            location = tuple(map(int, np.unravel_index(error.argmax(), error.shape)))
            assert error.max() <= 16 * np.finfo(np.float32).eps, (field, location)
    np.testing.assert_array_equal(actual.normal[expected.degenerate_faces], 0.)
    np.testing.assert_array_equal(actual.area[expected.degenerate_faces], 0.)


def _compile_batch(program, args, folder):
    compile_trn2 = compiled.namespace()['compile_trn2']
    folder.mkdir(parents=True)
    neff, outputs = compile_trn2(program.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    return outputs


@pytest.mark.parametrize('level', [pytest.param('level1', marks=pytest.mark.simulator),
                                   pytest.param('level2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('reference,cells,nenv', CASES)
def test_boundary(level, reference, cells, nenv, request, tmp_path):
    from neuron_sim.fem.core.fem_boundary_mesh import kernel as fem
    from neuron_sim.runtime.conv import CAPACITY
    from tests.support.kernel_contract_checks import simulator_only

    case = request.node.callspec.id.removesuffix('-' + level)
    rest = reference.astype(np.float32)
    tets = np.asarray(cells, dtype=np.uint32).reshape(-1, 4)
    rng = np.random.default_rng(111)
    current = rest + rng.normal(0, .15, (nenv, *rest.shape)).astype(np.float32)
    if case == 'unit':
        current[0] = rest
    elif case == 'inversion':
        current[::2, :, 0] *= -1
    elif case == 'collapse':
        current[0] = 0
        current[1, 3] = current[1, 0]
        current[2] = rest
        current[2, 3] = [2, 0, 0]
    program = fem.build(rest, tets)
    assert program.reads == ('reference', 'tets', 'current')
    assert 0 < program.sbuf_peak <= CAPACITY
    before = None
    for frame in range(2 if case == 'new-frame' else 1):
        if frame:
            current[-1, 4] += [1, -2, 3]
        expected = fem_boundary_mesh(rest, tets, current)
        if level == 'level1':
            with simulator_only():
                actual = program.run(current)
        else:
            outputs = [_compile_batch(program, args, tmp_path / str(frame) / str(batch))
                       for batch, args in enumerate(program.inputs(current))]
            actual = program.unpack(outputs, len(current))
        _check(actual, expected)
        if case == 'unit':
            np.testing.assert_array_equal(actual.faces, [[2, 1, 0], [0, 1, 3], [3, 2, 0], [1, 2, 3]])
            np.testing.assert_array_equal(actual.area[0, :3], [.5] * 3)
        if case == 'new-frame':
            if before is not None:
                changed = (actual.triangles != before.triangles).any(axis=(-2, -1))
                assert not changed[:-1].any()
                np.testing.assert_array_equal(changed[-1], (expected.faces == 4).any(axis=1))
            before = actual


@pytest.mark.parametrize('level', [pytest.param('level1', marks=pytest.mark.simulator),
                                   pytest.param('level2', marks=pytest.mark.compiled)])
def test_raw_bindings(level, tmp_path):
    from neuron_sim.fem.core.fem_boundary_mesh import kernel as fem
    from tests.support.kernel_contract_checks import simulator_only

    rest = BIPYRAMID.astype(np.float32)
    cells = np.asarray(SHARED, dtype=np.int64)
    program = fem.build(np.zeros_like(rest), np.zeros_like(cells), G=2)
    current = np.tile(rest, (129, 1, 1))
    current[:, 3, 2] -= np.arange(129, dtype=np.float32) / 64
    args = next(program.inputs(current))
    args[0][:] = rest
    args[1][:] = cells
    if level == 'level1':
        with simulator_only():
            outputs = program.simulate_batch(*args)
    else:
        outputs = _compile_batch(program, args, tmp_path / 'raw')
    for index in (*range(7), 10, 11):
        assert outputs[index].dtype == np.int32
    np.testing.assert_array_equal(outputs[-1][0, 0, 0], [6, 5, 0])
    _check(program.unpack([outputs], len(current)), fem_boundary_mesh(rest, cells, current))


@pytest.mark.simulator
@pytest.mark.parametrize('bad', [np.nan, np.inf, -np.inf])
def test_level1_nonfinite(bad):
    from neuron_sim.fem.core.fem_boundary_mesh import kernel as fem

    current = np.tile(UNIT, (7, 1, 1))
    current[-1, 2, 0] = bad
    for implementation in (fem.run, fem_boundary_mesh):
        with pytest.raises(ValueError, match='finite'):
            implementation(UNIT, np.array(CELL), current)


def _check_boundary(mesh, reference, tets, excluded=()):
    incidence = defaultdict(list)
    for row, tet in enumerate(tets.tolist()):
        if row not in excluded:
            for triple in combinations(tet, 3):
                opposite, = set(tet).difference(triple)
                incidence[frozenset(triple)].append((row, opposite))
    expected = {key: values[0] for key, values in incidence.items() if len(values) == 1}
    assert mesh.faces.shape == (len(expected), 3)
    assert mesh.owner.shape == mesh.opposite.shape == (len(expected),)
    for face, owner, opposite in zip(mesh.faces, mesh.owner, mesh.opposite, strict=True):
        assert (owner, opposite) == expected.pop(frozenset(face))
        frame = reference[[*face, opposite]].astype(float)
        assert np.linalg.det(frame[1:] - frame[0]) < 0
    assert not expected
    bad = sorted(sorted(key) for key, values in incidence.items() if len(values) > 2)
    np.testing.assert_array_equal(mesh.nonmanifold_faces, np.array(bad).reshape(-1, 3))
    np.testing.assert_array_equal(mesh.degenerate_tets, np.isin(np.arange(len(tets)), excluded))
    surface = sorted({node for key, values in incidence.items() if len(values) == 1 for node in key})
    np.testing.assert_array_equal(mesh.surface_nodes, surface)
    inverse = np.full(len(reference), -1)
    inverse[surface] = np.arange(len(surface))
    np.testing.assert_array_equal(mesh.node_to_surface, inverse)


@pytest.mark.parametrize('order', list(permutations(range(4))))
def test_reference_winding(dtype, order):
    reference = _UNIT.astype(dtype)
    tets = np.array([order], dtype=np.uint32)
    mesh = fem_boundary_mesh(reference, tets, reference[None])
    _check_boundary(mesh, reference, tets)
    vectors = _VECTORS[mesh.opposite].astype(dtype)
    area = np.linalg.norm(vectors, axis=1)
    np.testing.assert_array_equal(mesh.area, area[None])
    np.testing.assert_array_equal(mesh.normal, (vectors / area[:, None])[None])


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_current_geometry(dtype, nenv):
    reference = _UNIT.astype(dtype)
    rng = np.random.default_rng(11011)
    maps = 2 * np.eye(3, dtype=dtype) + rng.integers(-2, 3, (nenv, 3, 3)).astype(dtype) / 8
    maps[::2, 0] *= -1
    current = reference @ maps.swapaxes(1, 2) + rng.integers(-4, 5, (nenv, 1, 3)).astype(dtype)
    mesh = fem_boundary_mesh(reference, _TET, current)
    _check_boundary(mesh, reference, _TET)
    for field in (mesh.triangles, mesh.area, mesh.normal):
        assert field.dtype == dtype
    np.testing.assert_array_equal(mesh.triangles, current[:, mesh.faces])
    np.testing.assert_array_equal(mesh.degenerate_faces, np.zeros((nenv, 4), bool))
    transform = maps.astype(float)
    vectors = np.linalg.det(transform)[:, None, None] * (_VECTORS[mesh.opposite] @ np.linalg.inv(transform))
    area = np.linalg.norm(vectors, axis=-1)
    tol = 16 * np.finfo(dtype).eps
    np.testing.assert_allclose(mesh.area, area, rtol=tol, atol=tol)
    np.testing.assert_allclose(mesh.normal, vectors / area[..., None], rtol=tol, atol=tol)


@pytest.mark.parametrize('count', [2, 3, 4])
def test_shared_face(dtype, count):
    reference = np.vstack((_UNIT, [[0, 0, -1], [1, 1, 2], [2, 1, -1]])).astype(dtype)
    tets = np.array([[2, 3, 0, 1], [1, 4, 2, 0], [5, 2, 1, 0], [0, 6, 1, 2]])[:count]
    mesh = fem_boundary_mesh(reference, tets, reference[None])
    _check_boundary(mesh, reference, tets)
    assert len(mesh.faces) == 3 * count


def test_interior_and_disconnected(dtype):
    reference = np.vstack(([[9, 9, 9]], _UNIT, [[0.25]*3], _UNIT + 4, _UNIT)).astype(dtype)
    tets = np.array([[5, 2, 3, 4], [1, 4, 5, 3], [2, 1, 4, 5], [3, 5, 1, 2], [9, 6, 7, 8], [10, 11, 12, 13]])
    current = np.stack((reference, reference.copy()))
    current[1, 10:] += 7
    mesh = fem_boundary_mesh(reference, tets, current)
    _check_boundary(mesh, reference, tets)
    assert len(mesh.faces) == 12
    assert mesh.node_to_surface[5] == -1
    compact = current[:, mesh.surface_nodes]
    np.testing.assert_array_equal(mesh.triangles, compact[:, mesh.node_to_surface[mesh.faces]])


def test_invalid_reference_neighbors(dtype):
    reference = np.vstack((_UNIT, [[1, 1, 0]])).astype(dtype)
    tets = np.array([[0, 1, 2, 4], [2, 1, 3, 0], [0, 1, 2, 2]])
    mesh = fem_boundary_mesh(reference, tets, reference[None])
    _check_boundary(mesh, reference, tets, (0, 2))


def test_collapsed_frame(dtype):
    reference = _UNIT.astype(dtype)
    current = np.repeat(reference[None], 3, axis=0)
    current[1, 3] = 0
    current[2] = 0
    with np.errstate(all='raise'):
        mesh = fem_boundary_mesh(reference, _TET, current)
    collapsed = np.stack((np.zeros(4, bool), np.isin(mesh.opposite, [1, 2]), np.ones(4, bool)))
    np.testing.assert_array_equal(mesh.degenerate_faces, collapsed)
    np.testing.assert_array_equal(mesh.normal[collapsed], 0)
    np.testing.assert_array_equal(mesh.area[collapsed], 0)
    np.testing.assert_array_equal(mesh.area[1, ~collapsed[1]], [0.5, 0.5])


@pytest.mark.parametrize('tets', [np.empty((0, 4), int), np.array([[0, 0, 1, 2]]), np.repeat(_TET, 2, axis=0)])
def test_empty_boundary(dtype, tets):
    reference = _UNIT.astype(dtype)
    mesh = fem_boundary_mesh(reference, tets, reference[None])
    _check_boundary(mesh, reference, tets, (0,) if len(tets) == 1 else ())
    assert mesh.triangles.shape == (1, 0, 3, 3)
    assert mesh.normal.shape == (1, 0, 3)
    assert mesh.area.shape == mesh.degenerate_faces.shape == (1, 0)


@pytest.mark.parametrize('index', [-1, 4])
def test_invalid_index(dtype, index):
    reference = _UNIT.astype(dtype)
    with pytest.raises(IndexError):
        fem_boundary_mesh(reference, np.array([[0, 1, 2, index]]), reference[None])
