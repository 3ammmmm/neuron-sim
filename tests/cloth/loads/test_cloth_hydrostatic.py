"""Independent polygon clipping and degree-two surface quadrature.

Check the same rounded batches in NKI and in lowered trn2 programs.
"""

from itertools import permutations
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.cloth.loads.cloth_hydrostatic.reference import cloth_hydrostatic
from neuron_sim.cloth.loads.cloth_hydrostatic.reference import cloth_hydrostatic as numpy_ref
from tests.support import compiled


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


FACE = np.array([[0, 1, 2]])


def _integrate(points, gravity, level, density):
    """Walk oriented edges, triangulate the polygon, sample each edge midpoint."""
    strength = np.linalg.norm(gravity)
    depths = level + points @ gravity / strength
    basis = np.eye(3)
    polygon = []
    for end in range(3):
        start = end - 1
        if depths[start] * depths[end] < 0:
            fraction = depths[start] / (depths[start] - depths[end])
            polygon.append((1 - fraction) * basis[start] + fraction * basis[end])
        if depths[end] >= 0:
            polygon.append(basis[end])
    loads = np.zeros((3, 3))
    moment = np.zeros(3)
    for index in range(1, len(polygon) - 1):
        triangle = np.array([polygon[0], polygon[index], polygon[index + 1]])
        origin, first, second = triangle @ points
        area = np.cross(first - origin, second - origin) / 2
        samples = (triangle + np.roll(triangle, 1, axis=0)) / 2
        pressure = density * strength * (samples @ depths)
        forces = pressure[:, None] * area / 3
        loads += samples.T @ forces
        moment += np.cross(samples @ points, forces).sum(axis=0)
    return loads, moment


def _check(position, faces, minus, plus, gravity, fixed):
    dtype = position.dtype
    count = len(position)
    gravity = np.broadcast_to(np.asarray(gravity, dtype=dtype), (count, 3))
    fixed = np.broadcast_to(fixed, position.shape[:2])
    parameters = [np.broadcast_to(np.asarray(value, dtype=dtype), (count, len(faces)))
                  for value in (minus[0], plus[0], minus[1], plus[1])]
    actual = cloth_hydrostatic(position, faces, *parameters, gravity, fixed)
    negative, positive, rho_minus, rho_plus = [value.astype(np.float64) for value in parameters]
    points = position.astype(np.float64)
    gravity = gravity.astype(np.float64)
    face = np.zeros((count, len(faces), 3))
    node = np.zeros_like(points)
    moment = np.zeros((count, 3))
    for env in range(count):
        for index, vertices in enumerate(faces):
            args = points[env, vertices], gravity[env]
            bottom, torque_minus = _integrate(*args, negative[env, index], rho_minus[env, index])
            top, torque_plus = _integrate(*args, positive[env, index], rho_plus[env, index])
            face[env, index] = (bottom - top).sum(axis=0)
            moment[env] += torque_minus - torque_plus
            for vertex, force in zip(vertices, bottom - top, strict=True):
                node[env, vertex] += force
    expected = face, node, face.sum(axis=1), moment, np.where(fixed[..., None], -node, 0)
    ratios = []
    for value, reference in zip(actual, expected, strict=True):
        assert value.dtype == dtype and value.shape == reference.shape
        error = np.abs(value.astype(np.float64) - reference)
        ratio = error / (16 * np.finfo(dtype).eps * (1 + np.abs(reference)))
        assert ratio.max() <= 1, (ratio.max(), np.unravel_index(ratio.argmax(), ratio.shape))
        ratios.append(float(ratio.max()))
    np.testing.assert_array_equal(actual.reaction[fixed], -actual.node_force[fixed])
    np.testing.assert_array_equal(actual.reaction[~fixed], 0)
    return actual


@pytest.mark.parametrize('minus, plus, load', [
    (-1, -2, 0), (0, 0, 0), (1, -1, 6), (-2, 2, -6), (1, 2, 0), (2, 1, 9),
])
def test_horizontal(dtype, minus, plus, load):
    position = np.array([[[0, 0, 0], [3, 0, 0], [0, 2, 0]]], dtype=dtype)
    result = _check(position, FACE, (minus, 2), (plus, 1), [0, 0, -3], [True, False, True])
    np.testing.assert_array_equal(result.node_force, np.full_like(position, [0, 0, load]))
    np.testing.assert_array_equal(result.total_moment, [[2 * load, -3 * load, 0]])


@pytest.mark.parametrize('heights', [(-1, 0, 1), (0, 0, 1), (-1, 1, 1)])
def test_level_sweep(dtype, heights):
    points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=dtype)
    points[:, 2] = heights
    levels = np.linspace(-1.5, 1.5, 49)[:, None]
    position = np.broadcast_to(points, (len(levels), 3, 3))
    result = _check(position, FACE, (levels, 1.3), (-levels / 2, 0.7), [0, 0, -2], [False, True, False])
    assert np.all(np.diff(result.total_force[:, 2]) >= 0)


@pytest.mark.parametrize('count', [1, 7, 129])
def test_shared_rotated(dtype, count):
    rng = np.random.default_rng(4106)
    quaternion = rng.normal(size=(count, 4))
    quaternion /= np.linalg.norm(quaternion, axis=1, keepdims=True)
    vector = quaternion[:, None, 1:]

    def rotate(points):
        delta = np.cross(vector, points) + quaternion[:, None, :1] * points
        return points + 2 * np.cross(vector, delta)

    mesh = np.array([[-0.6, -0.5, -0.4], [0.7, -0.5, 0.2], [0.5, 0.6, 0.7], [-0.5, 0.4, -0.1]])
    position = (rotate(mesh) + rng.uniform(-0.2, 0.2, (count, 1, 3))).astype(dtype)
    gravity = rotate(np.array([0, 0, -2.7]))[:, 0]
    faces = np.array([[0, 1, 2], [2, 3, 0]])
    fixed = rng.random((count, 4)) < 0.5
    minus = rng.uniform(-0.6, 0.9, (count, 2)), [1.2, 0.9]
    plus = rng.uniform(-0.4, 0.6, (count, 1)), [0.7, 1.1]
    _check(position, faces, minus, plus, gravity, fixed)


@pytest.mark.parametrize('order, sign', [
    ([0, 1, 2], 1), ([1, 2, 0], 1), ([2, 0, 1], 1),
    ([0, 2, 1], -1), ([1, 0, 2], -1), ([2, 1, 0], -1),
])
def test_submerged_tip(dtype, order, sign):
    """The wet quarter has center of pressure at (1/8, 1/8, -1/2)."""
    position = np.array([[[0, 0, -1], [1, 0, 1], [0, 1, 1]]], dtype=dtype)
    result = cloth_hydrostatic(position, np.array([order]), 0, -1, 1, 1, [0, 0, -96], True)
    area = sign * np.array([-1, -1, 0.5])
    expected = np.array([6, 1, 1])[:, None] * area
    np.testing.assert_array_equal(result.node_force[0], expected)
    np.testing.assert_array_equal(result.reaction[0], -expected)
    np.testing.assert_array_equal(result.total_force[0], 8 * area)
    np.testing.assert_array_equal(result.total_moment[0], np.cross([1, 1, -4], area))


@pytest.mark.parametrize('gravity, offset', [([0, 0, 0], 1), ([0, 0, -10], 0)])
def test_degenerate(dtype, gravity, offset):
    position = np.array([[[0, 0, -1], [1, 1, 0], [2, 2, 1]]], dtype=dtype)
    position[0, 2, 0] += offset
    faces = np.array([[0, 1, 2], [1, 1, 0]])
    with np.errstate(all='raise'):
        result = cloth_hydrostatic(position, faces, 0.5, 0, 1000, 500, gravity, True)
    for value in result:
        np.testing.assert_array_equal(value, 0)


BOUND = 16 * np.finfo(np.float32).eps


def _compiled(data, faces, folder):
    from neuron_sim.cloth.loads.cloth_hydrostatic import kernel

    program = kernel.build(faces=faces, vertices=data.position.shape[1])
    compile_trn2 = compiled.namespace()['compile_trn2']
    batches = []
    for index, args in enumerate(program.batches(data)):
        path = folder / str(index)
        path.mkdir()
        neff, outputs = compile_trn2(program.function, *args, artifacts_dir=str(path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        batches.append(outputs)
    fields = [np.concatenate(parts, axis=0)[:data.nenv, 0] for parts in zip(*batches, strict=True)]
    fields[2] = fields[2][:, 0]
    fields[3] = fields[3][:, 0]
    return kernel.ClothHydrostatic(*fields)


def _ratio(actual, expected):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype == np.float32
    assert np.isfinite(actual).all()
    error = np.abs(actual.astype(np.float64) - expected)
    ratio = error / (BOUND * (1 + np.abs(expected.astype(np.float64))))
    assert ratio.max() <= 1, (ratio.max(), np.unravel_index(ratio.argmax(), ratio.shape))
    return float(ratio.max())


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def check(request, tmp_path):
    from neuron_sim.cloth.loads.cloth_hydrostatic import kernel
    from tests.support.kernel_contract_checks import simulator_only

    def run(points, faces, minus, plus, rho_minus, rho_plus, gravity, fixed):
        position = np.asarray(points, np.float32)
        count, vertices = position.shape[:2]
        params = [np.asarray(value, np.float32) for value in (minus, plus, rho_minus, rho_plus)]
        gravity = np.asarray(gravity, np.float32)
        fixed = np.asarray(fixed, bool)
        args = (position, faces, *params, gravity, fixed)
        expected = numpy_ref(*args)
        if request.param == 'nki':
            with simulator_only():
                actual = kernel.cloth_hydrostatic(*args)
        else:
            data = SimpleNamespace(nenv=count, position=position, gravity=np.broadcast_to(gravity, (count, 3)),
                                   fixed=np.broadcast_to(fixed, (count, vertices)))
            for name, value in zip(('level_minus', 'level_plus', 'density_minus', 'density_plus'), params, strict=True):
                setattr(data, name, np.broadcast_to(value, (count, len(faces))))
            actual = _compiled(data, faces, tmp_path)
        [_ratio(value, ref) for value, ref in zip(actual, expected, strict=True)]
        supported = np.broadcast_to(fixed, (count, vertices))
        reaction = np.where(supported[..., None], -actual.node_force, np.float32(0))
        np.testing.assert_array_equal(actual.reaction.view(np.uint32), reaction.view(np.uint32))
        return actual
    return run


@pytest.mark.parametrize('heights', [(-1, 0, 1), (0, 0, 1), (-1, 1, 1)])
def test_crossing(check, heights):
    triangle = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]])
    triangle[:, 2] = heights
    points = triangle[list(permutations(range(3)))]
    levels = np.linspace(-1.5, 1.5, 49)[:, None]
    mesh = np.broadcast_to(points, (49, 6, 3, 3)).reshape(49, 18, 3)
    result = check(mesh, np.arange(18).reshape(6, 3), levels, -levels / 2, 1.3, 0.7, [0, 0, -2], False)
    assert np.all(np.diff(result.face_force[:, 0, 2]) >= 0)


def test_dry_wet_cancellation(check):
    points = np.broadcast_to([[0, 0, 0], [3, 0, 0], [0, 2, 0]], (6, 3, 3))
    minus = np.array([-1, 0, 1, -2, 1, 2])[:, None]
    plus = np.array([-2, 0, -1, 2, 2, 1])[:, None]
    result = check(points, FACE, minus, plus, 2, 1, [0, 0, -3], [True, False, True])
    np.testing.assert_allclose(result.total_force[:, 2], [0, 0, 18, -18, 0, 27], atol=0, rtol=BOUND)
    for field in result:
        np.testing.assert_array_equal(field[[0, 1, 4]], 0)


def test_kernel_degenerate(check):
    points = np.array([[[0, 0, -1], [1, 1, 0], [2, 2, 1]], [[0, 0, -1], [1, 1, 0], [3, 2, 1]]])
    result = check(points, np.array([[0, 1, 2], [1, 1, 0]]), 0.5, 0, 1000, 500, [[0, 0, -10], [0, 0, 0]], True)
    for field in result:
        np.testing.assert_array_equal(field, 0)


def test_pressure_center(check):
    result = check([[[0, 0, -1], [1, 0, 1], [0, 1, 1]]], FACE, 0, -1, 1, 1, [0, 0, -96], True)
    _ratio(result.total_force, np.array([[-8, -8, 4]], np.float32))
    _ratio(result.total_moment, np.array([[-3.5, 3.5, 0]], np.float32))


@pytest.mark.parametrize('count', [7, 129])
def test_rotated_shared(check, count):
    rng = np.random.default_rng(141)
    quat = rng.normal(size=(count, 4))
    quat /= np.linalg.norm(quat, axis=1, keepdims=True)
    vector = quat[:, None, 1:]

    def rotate(values):
        return values + 2 * np.cross(vector, np.cross(vector, values) + quat[:, None, :1] * values)

    mesh = np.array([[-0.6, -0.5, -0.4], [0.7, -0.5, 0.2], [0.5, 0.6, 0.7], [-0.5, 0.4, -0.1]])
    points = rotate(mesh) + rng.uniform(-0.2, 0.2, (count, 4, 3))
    gravity = rotate(np.array([0, 0, -2.7]))[:, 0]
    levels = rng.uniform(-0.6, 0.9, (2, count, 2))
    densities = rng.uniform(0.2, 1.5, (2, count, 2))
    levels[:, 0] = 0.15
    densities[:, 0] = 1.2
    result = check(points, np.array([[0, 1, 2], [2, 3, 0]]), *levels, *densities, gravity, rng.random((count, 4)) < 0.5)
    for field in result:
        np.testing.assert_array_equal(field[0], 0)
    assert np.any(result.node_force[-1] != 0)


@pytest.mark.simulator
def test_nki_wrong_pressure_center(monkeypatch):
    from neuron_sim.cloth.loads.cloth_hydrostatic import kernel
    from tests.support.kernel_contract_checks import simulator_only

    original = kernel._side

    def distribute_equally(cx, *args):
        loads = original(cx, *args)
        cx.issue('add', loads[0], loads[0], loads[1])
        cx.issue('add', loads[0], loads[0], loads[2])
        cx.issue('scale', loads[0], loads[0], 1. / 3.)
        for load in loads[1:]:
            cx.issue('copy', load, loads[0])
        return loads

    monkeypatch.setattr(kernel, '_side', distribute_equally)
    points = np.array([[[0, 0, -1], [1, 0, 1], [0, 1, 1]]], np.float32)
    with simulator_only():
        result = kernel.cloth_hydrostatic(points, FACE, 0, -1, 1, 1, [0, 0, -96])
    _ratio(result.total_force, np.array([[-8, -8, 4]], np.float32))
    with pytest.raises(AssertionError):
        _ratio(result.total_moment, np.array([[-3.5, 3.5, 0]], np.float32))


@pytest.mark.simulator
def test_nki_inline():
    from neuron_sim.cloth.loads.cloth_hydrostatic import kernel
    from neuron_sim.runtime.conv import Context

    cx = Context(2)
    inputs = (cx.temp(4, 3), *(cx.temp(2, 1) for _ in range(4)), cx.temp(1, 3), cx.temp(4, 1))
    live = cx.live
    outputs = kernel.emit(cx, ((0, 1, 2), (2, 3, 0)), *inputs)
    for field in outputs:
        cx.release(field)
    assert cx.live == live and cx.instructions['DMA'] == 0
    assert not cx.free.intersection(tile.slot for tile in inputs)
