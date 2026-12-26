"""Independent affine-coordinate, interpolation and work checks for embedded points.

Run the same material and frame cases on NKI and compiled trn2 programs.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.fem.core.fem_embedded_surface.reference import fem_embedded_surface
from neuron_sim.fem.core.fem_embedded_surface.reference import fem_embedded_surface as numpy_ref
from tests.support import compiled

_MESH = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, -1], [1, 1, 0]]
_TETS = np.array([[0, 1, 2, 3], [2, 0, 1, 4], [0, 1, 2, 5]])


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _close(actual, expected, dtype):
    tolerance = 32 * np.finfo(dtype).eps
    np.testing.assert_allclose(actual, expected, atol=tolerance, rtol=tolerance)


def _static(dtype, points, candidates, tets=_TETS):
    reference = np.array(_MESH, dtype=dtype)
    points = np.asarray(points, dtype=dtype).reshape(-1, 3)
    position = reference[None]
    force = np.ones((1, *points.shape), dtype=dtype)
    return fem_embedded_surface(reference, tets, points, np.asarray(candidates), position, position * 0, force)


@pytest.mark.parametrize('point, candidates, owner, weights', [
    ([.125, .25, .5], [1, 0], 0, [.125, .125, .25, .5]),
    ([.125, .25, -.5], [0, 1], 1, [.25, .125, .125, .5]),
    ([.25, .125, 0], [1, 0, 1], 0, [.625, .25, .125, 0]),
    ([.25, .125, 0], [0, 1], 0, [.625, .25, .125, 0]),
    ([.25, .125, 0], [2, -1, 1, 9], 1, [.125, .625, .25, 0]),
    ([.25, .25, .5], [0], 0, [0, .25, .25, .5]),
    ([0, .25, 0], [1, 0], 0, [.75, 0, .25, 0]),
    ([0, 0, 0], [1, 0], 0, [1, 0, 0, 0]),
    ([0, 0, -1], [1], 1, [0, 0, 0, 1]),
])
def test_material_binding(dtype, point, candidates, owner, weights):
    result = _static(dtype, [point], [candidates])
    np.testing.assert_array_equal(result.owner, [owner])
    np.testing.assert_array_equal(result.valid, [True])
    np.testing.assert_array_equal(result.weights, [weights])
    np.testing.assert_array_equal(result.position, [[point]])
    np.testing.assert_array_equal(result.velocity, 0)
    expected = np.zeros((1, len(_MESH), 3))
    expected[0, _TETS[owner]] = np.array(weights)[:, None]
    np.testing.assert_array_equal(result.external_force, expected)


@pytest.mark.parametrize('point, candidates', [
    ([.5, .5, .5], [0, 1]),
    ([-.001, .25, 0], [0, 1]),
    ([.125, .25, -.25], [0]),
    ([.125, .25, 0], [2]),
    ([0, 0, 0], [-1, 3]),
    ([np.nan, 0, 0], [0]),
    ([0, 0, 0], np.empty(0, dtype=int)),
])
def test_unbound(dtype, point, candidates):
    with np.errstate(all='raise'):
        result = _static(dtype, [point], [candidates])
    np.testing.assert_array_equal(result.owner, [-1])
    np.testing.assert_array_equal(result.valid, [False])
    for field in result[2:]:
        np.testing.assert_array_equal(field, 0)


@pytest.mark.parametrize('empty_points', [False, True])
def test_empty(dtype, empty_points):
    count = 0 if empty_points else 2
    tets = _TETS if empty_points else _TETS[:0]
    result = _static(dtype, np.zeros((count, 3)), np.zeros(count, dtype=int), tets)
    assert result.position.shape == result.velocity.shape == (1, count, 3)
    assert result.weights.shape == (count, 4)
    np.testing.assert_array_equal(result.owner, -1)
    np.testing.assert_array_equal(result.external_force, 0)


def _skew(dtype):
    transform = np.array([[2, 1, 0], [-1, 3, 1], [1, 0, 2]], dtype=dtype)
    reference = np.array(_MESH, dtype=dtype) @ transform + [1, -2, 3]
    return reference.astype(dtype)


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_affine_motion(dtype, nenv):
    reference = _skew(dtype)
    points = np.array([[1, 2, 3, 2], [2, 1, 4, 1]], dtype=dtype) / 8
    points = np.einsum('pi,pij->pj', points, reference[_TETS[:2]])
    frame = np.arange(nenv, dtype=dtype)[:, None, None] / 16
    deformation = np.array([[1, 2, 0], [0, -1, .5], [0, 0, 0]], dtype=dtype) + frame
    rate = np.array([[0, 1, -1], [-1, 0, 2], [1, -2, 0]], dtype=dtype) - frame
    position = reference @ deformation + 2 * frame
    velocity = reference @ rate + 3 - frame
    force = np.zeros((nenv, 2, 3), dtype=dtype)
    result = fem_embedded_surface(reference, _TETS, points, np.array([0, 1]), position, velocity, force)
    np.testing.assert_array_equal(result.owner, [0, 1])
    _close(result.position, points @ deformation + 2 * frame, dtype)
    _close(result.velocity, points @ rate + 3 - frame, dtype)
    np.testing.assert_array_equal(result.external_force, 0)


@pytest.mark.parametrize('order', [[0, 1, 2, 3], [2, 1, 3, 0], [3, 2, 0, 1]])
def test_shared_node_work(dtype, order):
    rng = np.random.default_rng(12012)
    reference = _skew(dtype)
    tets = _TETS[:2, order]
    owners = np.array([1, 0, 1, 1, 0, 0, 1])
    fractions = rng.dirichlet(np.full(4, 2.), size=len(owners))
    points = np.einsum('pi,pij->pj', fractions, reference[_TETS[owners]]).astype(dtype)
    candidates = np.tile([1, 0], (len(points), 1))
    position, velocity = rng.uniform(-1, 1, (2, 7, *reference.shape)).astype(dtype)
    force = rng.uniform(-1, 1, (7, *points.shape)).astype(dtype)
    result = fem_embedded_surface(reference, tets, points, candidates, position, velocity, force)
    assert result.valid.dtype == np.bool_ and result.owner.dtype.kind == 'i'
    assert all(field.dtype == dtype for field in result[2:])
    np.testing.assert_array_equal(result.owner, owners)
    np.testing.assert_array_equal(result.valid, True)

    matrix = np.zeros((len(points), len(reference)))
    for index, nodes in enumerate(tets[owners]):
        system = np.vstack((reference[nodes].astype(np.float64).T, np.ones(4)))
        matrix[index, nodes] = np.linalg.solve(system, [*points[index], 1.])
    _close(result.weights, matrix[np.arange(len(points))[:, None], tets[owners]], dtype)
    _close(result.position, matrix @ position, dtype)
    _close(result.velocity, matrix @ velocity, dtype)
    _close(result.external_force, matrix.T @ force, dtype)
    _close(result.external_force.sum(axis=1), force.sum(axis=1), dtype)
    point_work = (result.velocity * force).sum(axis=(1, 2))
    node_work = (velocity * result.external_force).sum(axis=(1, 2))
    _close(point_work, node_work, dtype)


def test_invalid_load_isolated(dtype):
    reference = np.array(_MESH, dtype=dtype)
    points = np.array([[0, 0, 1], [0, 0, 0], [2, 0, 0]], dtype=dtype)
    force = np.full((1, 3, 3), np.nan, dtype=dtype)
    force[0, 0] = [1, -2, 3]
    state = reference[None]
    result = fem_embedded_surface(reference, _TETS, points, np.array([0, 2, 0]), state, -state, force)
    np.testing.assert_array_equal(result.valid, [True, False, False])
    expected = np.zeros_like(state)
    expected[:, 3] = force[:, 0]
    np.testing.assert_array_equal(result.external_force, expected)
    np.testing.assert_array_equal(result.position[:, 1:], 0)
    np.testing.assert_array_equal(result.velocity[:, 1:], 0)


CASES = ("shared", "omitted", "outside", "degenerate", "nonfinite", "boundary", "reordered", "many",
         "skew", "dynamic", "sequence", "tail", "bad_state", "no_slots", "thin")


def _case(case):
    reference = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, -1], [1, 1, 0]], np.float32)
    tets = np.array([[0, 1, 2, 3], [2, 0, 1, 4], [0, 1, 2, 5]], np.int32)
    points = np.array([[.25, .125, 0], [.25, .25, .125], [.1, .3, -.2]], np.float32)
    candidates = np.tile([1, 0, 1], (3, 1))
    if case == "omitted":
        candidates = np.array([1, 1, 0])
    elif case == "outside":
        points[0] = [.4, .4, .4]
        candidates[1] = [-1, 3, 99]
    elif case == "degenerate":
        candidates = np.array([[2, 2], [2, 0], [2, 1]])
    elif case == "nonfinite":
        reference[3, 1] = np.inf
        points[2, 0] = np.nan
    elif case == "boundary":
        points = np.array([[-2.**-21, .25, 0], [-2.**-19, 0, 0], [1 + 2.**-21, 0, 0]], np.float32)
    elif case == "reordered":
        tets = tets[:, [3, 2, 0, 1]]
        points = reference[[0, 1, 4]]
    elif case == "many":
        points = np.random.default_rng(112).dirichlet(np.ones(4), 8)[:, 1:].astype(np.float32)
        candidates = np.zeros(len(points), np.int32)
    elif case in ("skew", "tail", "sequence"):
        affine = np.array([[2, 1, 0], [-1, 3, 1], [1, 0, 2]], np.float32)
        reference = reference @ affine - 1
        points = points @ affine - 1
    elif case == "no_slots":
        candidates = np.empty((3, 0), dtype=int)
    elif case == "thin":
        reference[5, 2] = 2.**-20
        candidates = np.array([2, 0, 1])
    return reference, tets, points, candidates


def _frames(case, reference, points):
    count = {"shared": 1, "tail": 129, "dynamic": 127}.get(case, 7)
    rng = np.random.default_rng(1120 + CASES.index(case))
    for step in range(3 if case == "sequence" else 1):
        position, velocity = rng.uniform(-1, 1, (2, count, *reference.shape)).astype(np.float32)
        force = rng.uniform(-1, 1, (count, *points.shape)).astype(np.float32)
        if case == "shared":
            position[:] = reference
            velocity[:] = 2 * reference + 1
            force[:] = [[1, 2, -3], [2, -1, 4], [0, 0, 0]]
        elif case in ("outside", "nonfinite", "no_slots"):
            force[:, 1] = np.nan
        elif case == "bad_state":
            position[1, 3, 0] = np.nan
            velocity[3, 4, 1] = np.inf
            force[5, 1, 2] = -np.inf
        elif case == "dynamic":
            position += reference
            position[0] = 0
            position[-1] = -reference
        if step == 2:
            force.fill(0)
        yield position, velocity, force


def _check(name, actual, expected):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype, name
    if expected.dtype.kind != "f":
        np.testing.assert_array_equal(actual, expected, err_msg=name)
        return
    finite = np.isfinite(expected)
    np.testing.assert_array_equal(actual[~finite], expected[~finite], err_msg=name)
    assert np.isfinite(actual[finite]).all(), name
    ratio = np.zeros_like(expected, dtype=np.float64)
    target = expected[finite].astype(np.float64)
    ratio[finite] = abs(actual[finite] - target) / (abs(target) + 1)
    maximum = ratio.max(initial=0.)
    assert maximum <= 16 * np.finfo(np.float32).eps, name


def _verify(case, result, expected, frame):
    for name, actual, target in zip(expected._fields, result, expected, strict=True):
        _check(name, actual, target)
    invalid = ~expected.valid
    np.testing.assert_array_equal(result.weights[invalid], 0)
    np.testing.assert_array_equal(result.position[:, invalid], 0)
    np.testing.assert_array_equal(result.velocity[:, invalid], 0)
    np.testing.assert_array_equal(result.external_force[expected.external_force == 0], 0)
    if case == "shared":
        np.testing.assert_array_equal(result.owner, [0, 0, 1])
        np.testing.assert_array_equal(result.weights[0], [.625, .25, .125, 0])
        np.testing.assert_array_equal(result.position[0, 0], [.25, .125, 0])
        _, velocity, force = frame
        np.testing.assert_array_equal(result.external_force.sum(axis=1), force.sum(axis=1))
        np.testing.assert_array_equal((result.velocity * force).sum(), (velocity * result.external_force).sum())


@pytest.mark.simulator
@pytest.mark.parametrize("case", CASES)
def test_level1(case):
    from neuron_sim.fem.core.fem_embedded_surface import kernel as fem
    from neuron_sim.runtime.conv import CAPACITY
    from tests.support.kernel_contract_checks import simulator_only

    mesh = _case(case)
    with simulator_only():
        program = fem.build(*mesh)
        frames = list(_frames(case, mesh[0], mesh[2]))
        results = [program.run(*frame) for frame in frames]
    assert 0 < program.sbuf_peak <= CAPACITY
    for frame, result in zip(frames, results, strict=True):
        _verify(case, result, numpy_ref(*mesh, *frame), frame)


@pytest.mark.simulator
@pytest.mark.parametrize("case", ["empty_points", "empty_tets", "tail"])
def test_level1_layout(case):
    from neuron_sim.fem.core.fem_embedded_surface import kernel as fem
    from tests.support.kernel_contract_checks import simulator_only

    reference, tets, points, candidates = _case(case)
    if case == "empty_points":
        points, candidates = points[:0], candidates[:0]
    if case == "empty_tets":
        tets = tets[:0]
    mesh = reference, tets, points, candidates
    rng = np.random.default_rng(211)
    frame = tuple(rng.standard_normal((129, *array.shape), dtype=np.float32)
                  for array in (reference, reference, points))
    with simulator_only():
        result = fem.run(*mesh, *frame, G=2)
    _verify(case, result, numpy_ref(*mesh, *frame), frame)


@pytest.mark.compiled
@pytest.mark.parametrize("case", CASES)
def test_level2(case, monkeypatch, tmp_path):
    from neuron_sim.fem.core.fem_embedded_surface import kernel as fem
    from neuron_sim.runtime.conv import CAPACITY

    monkeypatch.setenv("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    monkeypatch.setenv("NEURON_LOGICAL_NC_CONFIG", "1")
    tools = compiled.namespace()
    mesh = _case(case)
    program = fem.build(*mesh)
    assert 0 < program.sbuf_peak <= CAPACITY
    for step, frame in enumerate(_frames(case, mesh[0], mesh[2])):
        expected = numpy_ref(*mesh, *frame)
        data = SimpleNamespace(nenv=len(frame[0]), **dict(zip(program.reads, frame, strict=True)))
        chunks = [[], [], []]
        for batch, args in enumerate(program.batches(data)):
            folder = tmp_path / f"{step}-{batch}"
            folder.mkdir()
            neff, outputs = tools["compile_trn2"](program.function, *args, artifacts_dir=str(folder),
                                                 simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            owner, valid, weights, *states = outputs
            for field, target in ((owner, expected.owner), (valid, expected.valid)):
                assert field.dtype == np.int32
                np.testing.assert_array_equal(field, np.broadcast_to(target[:, None], (128, 1, len(target), 1)))
            _check("weights", weights, np.broadcast_to(expected.weights, (128, 1, len(mesh[2]), 4)))
            for parts, state, target in zip(chunks, states, expected[3:], strict=True):
                assert state.shape == (128, 1, *target.shape[1:])
                parts.append(state[:, 0])
        result = fem.FemEmbeddedSurface(owner[0, 0, :, 0].astype(int), valid[0, 0, :, 0].astype(bool),
                                        weights[0, 0], *(np.concatenate(parts)[:data.nenv] for parts in chunks))
        _verify(case, result, expected, frame)
