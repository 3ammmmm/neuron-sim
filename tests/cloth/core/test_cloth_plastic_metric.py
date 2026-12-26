"""Closed-form loading paths and independent triangle virtual work.

Run the same loading paths through NKI and the lowered trn2 program.
"""

import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.cloth.core.cloth_plastic_metric.reference import cloth_plastic_metric
from neuron_sim.cloth.core.cloth_plastic_metric.reference import cloth_plastic_metric as numpy_ref
from tests.support import compiled

FACE = np.array([[0, 1, 2]])
UV = np.array([[0, 0], [2, 0], [0, 1]])


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _axial(dtype, warp, weft, history=1, enabled=True):
    points = np.array([[[0, 0, 0], [2 * warp, 0, 0], [0, weft, 0]]], dtype=dtype)
    return cloth_plastic_metric(UV.astype(dtype), points, FACE, 4, 2, 3, 0.625, 1.5, history, enabled)


@pytest.mark.parametrize('warp,weft,rest,elastic', [
    (1, 1, [1, 1], [0, 0]),
    (1.25, 0.5, [1, 1], [0.28125, -0.375]),
    (1.5, 2, [1, 1], [0.625, 1.5]),
    (3, 1, [2, 1], [0.625, 0]),
    (1, 4, [1, 2], [0, 1.5]),
    (3, 8, [2, 4], [0.625, 1.5]),
    (0, 0, [1, 1], [-0.5, -0.5]),
])
def test_axial(dtype, warp, weft, rest, elastic):
    result = _axial(dtype, warp, weft)
    assert result.valid.item()
    np.testing.assert_array_equal(result.strain[0, 0], np.diag([(warp**2-1)/2, (weft**2-1)/2]))
    np.testing.assert_array_equal(result.plastic_stretch[0, 0], rest)
    np.testing.assert_array_equal(result.elastic_strain[0, 0], np.diag(elastic))
    tension = 4 * elastic[0] * warp / (2 * rest[0]**2)
    transverse = 2 * elastic[1] * weft / rest[1]**2
    expected = [[tension, transverse, 0], [-tension, 0, 0], [0, -transverse, 0]]
    np.testing.assert_array_equal(result.face_force[0, 0], expected)
    np.testing.assert_array_equal(result.node_force[0], expected)


def test_unload_reload(dtype):
    loaded = _axial(dtype, 3, 1)
    relaxed = _axial(dtype, 2, 1, loaded.plastic_stretch)
    np.testing.assert_array_equal(relaxed.node_force, 0)
    compressed = _axial(dtype, 1, 1, relaxed.plastic_stretch)
    assert compressed.node_force[0, 1, 0] == 0.1875
    frozen = _axial(dtype, 6, 4, compressed.plastic_stretch, False)
    assert frozen.node_force[0, 1, 0] == -12
    reloaded = _axial(dtype, 6, 4, frozen.plastic_stretch)
    for state in (loaded, relaxed, compressed, frozen):
        np.testing.assert_array_equal(state.plastic_stretch, [[[2, 1]]])
    np.testing.assert_array_equal(reloaded.plastic_stretch, [[[4, 2]]])


def _virtual_work(uv, points, stiffness, limits, old, enabled):
    coords = uv.tolist()
    twice_area = sum(coords[row][0] * (coords[row-2][1] - coords[row-1][1]) for row in range(3))
    basis = [((coords[row-2][1] - coords[row-1][1]) / twice_area,
              (coords[row-1][0] - coords[row-2][0]) / twice_area) for row in range(3)]
    tangents = [sum(points[row].astype(float) * basis[row][axis] for row in range(3)) for axis in range(2)]
    uu, vv = (vector @ vector for vector in tangents)
    cross = tangents[0] @ tangents[1]
    total = np.array([[uu - 1, cross], [cross, vv - 1]]) / 2
    rest = old.astype(float)
    for axis, squared in enumerate((uu, vv)):
        trial = (squared / rest[axis]**2 - 1) / 2
        if enabled and trial > limits[axis]:
            rest[axis] *= math.sqrt((1 + 2 * trial) / (1 + 2 * limits[axis]))
    warp, weft = rest
    gamma = cross / (warp * weft)
    axial = (uu / warp**2 - 1) / 2
    lateral = (vv / weft**2 - 1) / 2
    elastic = [[axial, gamma / 2], [gamma / 2, lateral]]
    normal = stiffness[0] * axial
    transverse = stiffness[1] * lateral
    shear = stiffness[2] * gamma
    stress = [[normal, shear], [shear, transverse]]
    forces = [-abs(twice_area) / 2 * (
        normal * du * tangents[0] / warp**2 + transverse * dv * tangents[1] / weft**2
        + shear * (dv * tangents[0] + du * tangents[1]) / (warp * weft)
    ) for du, dv in basis]
    return total, rest, elastic, stress, forces


def _reference_check(actual, expected, magnitude=None):
    scale = np.abs(expected) if magnitude is None else magnitude
    ratio = np.abs(actual.astype(float) - expected) / (16 * np.finfo(actual.dtype).eps * (1 + scale))
    assert ratio.max() <= 1, ratio.max()
    return ratio.max()


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_shared_nodes(dtype, nenv):
    rng = np.random.default_rng(613)
    faces = np.array([[0, 1, 2], [1, 2, 3], [2, 3, 4]])
    uv = np.array([[[1, 1], [3, 2], [1, 3]], [[1, 0], [0, 2], [2, 0]],
                   [[0, 1], [1, 1], [1, 3]]], dtype=dtype)
    points = rng.integers(-6, 7, (nenv, 6, 3)).astype(dtype) / 4
    history = rng.integers(4, 8, (nenv, 3, 2)).astype(dtype) / 4
    enabled = rng.integers(0, 2, (nenv, 3)).astype(bool)
    warp = [1, 0.5, 0.25]
    weft = [0.5, 0.25, 1]
    shear = rng.integers(0, 5, (nenv, 3)).astype(dtype) / 8
    limits = [0.125, 0.25, 0]
    saved = history.copy()
    result = cloth_plastic_metric(uv, points, faces, warp, weft, shear, limits, 0.375, history, enabled)
    np.testing.assert_array_equal(history, saved)
    assert all(field.dtype == dtype for field in result[:-1])
    assert result.valid.dtype == np.bool_ and result.valid.shape == (nenv, 3) and result.valid.all()
    expected = [np.zeros((nenv, 3, *tail)) for tail in [(2, 2), (2,), (2, 2), (2, 2), (3, 3)]]
    assembled = np.zeros(points.shape)
    magnitude = np.zeros(points.shape)
    for env, face in np.ndindex(nenv, 3):
        indices = faces[face]
        stiffness = warp[face], weft[face], float(shear[env, face])
        values = _virtual_work(uv[face], points[env, indices], stiffness, (limits[face], 0.375),
                               saved[env, face], enabled[env, face])
        for field, value in zip(expected, values, strict=True):
            field[env, face] = value
        assembled[env, indices] += values[-1]
        magnitude[env, indices] += np.abs(values[-1])
    ratios = [_reference_check(actual, target) for actual, target in zip(result[:5], expected, strict=True)]
    ratios.append(_reference_check(result.node_force, assembled, magnitude))
    np.testing.assert_array_equal(result.node_force[:, 5], 0)
    np.testing.assert_array_equal(result.plastic_stretch[~enabled], saved[~enabled])


@pytest.mark.parametrize('deformed', [False, True])
def test_rigid_rotation(dtype, deformed):
    rotation = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], dtype=dtype)
    points = np.array([[[0, 0, 0], [2, 0, 0], [0, 1, 0]]], dtype=dtype)
    if deformed:
        points[0, 1:] = [[6, 0, 0], [1, 2, 2]]
    positions = np.concatenate((points, points @ rotation + [2, 3, -4])).astype(dtype)
    result = cloth_plastic_metric(UV.astype(dtype), positions, FACE, 2, 3, 1, 0.625, 0.625)
    for field in result[:4]:
        np.testing.assert_array_equal(field[1], field[0])
    for force in result[4:6]:
        np.testing.assert_array_equal(force[1], force[0] @ rotation)
    if deformed:
        np.testing.assert_array_equal(result.plastic_stretch[1], [[2, 2]])
        assert result.stress[1, 0, 0, 1] == 0.75
    else:
        np.testing.assert_array_equal(result.plastic_stretch, 1)
        np.testing.assert_array_equal(result.node_force, 0)


def test_invalid_reference(dtype):
    uv = np.array([UV, [[0, 0], [0, 0], [1, 2]], [[0, 0], [1, 0], [2, np.finfo(dtype).eps]]], dtype=dtype)
    points = np.array([[[0, 0, 0], [6, 0, 0], [0, 1, 0]]], dtype=dtype)
    with np.errstate(all='raise'):
        result = cloth_plastic_metric(uv, points, FACE.repeat(3, axis=0), 4, 2, 1, 0, 0, [1.5, 1])
    np.testing.assert_array_equal(result.valid, [[True, False, False]])
    np.testing.assert_array_equal(result.plastic_stretch, [[[3, 1], [1.5, 1], [1.5, 1]]])
    for field in (result.strain, result.elastic_strain, result.stress, result.face_force):
        np.testing.assert_array_equal(field[:, 1:], 0)
    np.testing.assert_array_equal(result.node_force, 0)


@pytest.mark.parametrize('bad', [dict(warp=-1), dict(weft=np.inf), dict(shear=np.nan), dict(warp_yield=-0.1),
                                 dict(weft_yield=np.nan), dict(plastic_stretch=[1, 0.9]), dict(plastic_stretch=np.inf)])
def test_invalid_material(dtype, bad):
    material = dict(warp=1, weft=2, shear=3, warp_yield=0, weft_yield=1)
    with pytest.raises(ValueError, match='finite'):
        cloth_plastic_metric(UV.astype(dtype), np.zeros((1, 3, 3), dtype), FACE, **(material | bad))


KERNEL_UV = np.array([[0, 0], [2, 0], [0, 1]], np.float32)
FACES = np.array([[0, 1, 2], [1, 2, 3], [2, 3, 4]])
CORNERS = np.array([[[1, 1], [3, 2], [1, 3]], [[1, 0], [0, 2], [2, 0]],
                    [[0, 1], [1, 1], [1, 3]]], np.float32)


@pytest.fixture(params=[pytest.param('level1', marks=pytest.mark.simulator),
                        pytest.param('level2', marks=pytest.mark.compiled)])
def run(request, tmp_path):
    from neuron_sim.cloth.core.cloth_plastic_metric import kernel
    from neuron_sim.runtime.conv import CAPACITY, Kernel

    launches = 0
    simulate = Kernel.simulate_batch
    level2 = request.param == 'level2'
    if level2:
        tools = compiled.namespace()

    def launch(program, *inputs):
        nonlocal launches
        launches += 1
        assert 0 < program.sbuf_peak <= CAPACITY
        assert program.writes == kernel.ClothPlasticMetric._fields
        if level2:
            folder = str(tmp_path / str(launches))
            neff, outputs = tools['compile_trn2'](program.function, *inputs, artifacts_dir=folder,
                                                  simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
        else:
            outputs = simulate(program, *inputs)
        assert all(field.dtype == np.float32 for field in outputs)
        assert np.isin(outputs[-1], [0, 1]).all()
        return outputs

    def step(*args, G=1):
        before = launches
        with patch.object(Kernel, 'simulate_batch', launch):
            result = kernel.cloth_plastic_metric(*args, G=G)
        assert launches - before == (len(args[1]) + 128 * G - 1) // (128 * G)
        return result

    return step


def _kernel_check(actual, expected, faces):
    assert actual._fields == expected._fields and actual.valid.dtype == np.bool_
    np.testing.assert_array_equal(actual.valid, expected.valid)
    magnitude = np.zeros(expected.node_force.shape, np.float64)
    np.add.at(magnitude, (slice(None), faces), abs(expected.face_force))
    worst = (0., '', 0)
    for name in expected._fields[:-1]:
        value, target = getattr(actual, name), getattr(expected, name)
        assert value.shape == target.shape and value.dtype == target.dtype == np.float32
        scale = magnitude if name == 'node_force' else abs(target.astype(float))
        ratio = abs(value.astype(float) - target) / (16 * np.finfo(np.float32).eps * (1 + scale))
        index = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio.max() <= 1, (name, index, ratio.max(), value[index], target[index])
        worst = max(worst, (float(ratio.max()), name, int(index[0])))
        if name != 'node_force':
            np.testing.assert_array_equal(value[~expected.valid], target[~expected.valid])


@pytest.mark.parametrize('swap', [False, True])
def test_history(run, swap):
    reference = KERNEL_UV[:, ::-1] if swap else KERNEL_UV
    history = expected_history = 1
    for stretch, enabled, limit in [(3, True, 0.625), (1, True, 0.625), (4, False, 0.), (4, True, 0.25)]:
        current = np.array([[[0, 0, 0], [2 * stretch, 0, 0], [0.25, 1, 0.5]]], np.float32)
        args = reference, current, FACE, 1, 0.5, 0.25, limit, 0.125
        saved = np.copy(history)
        actual = run(*args, history, enabled)
        expected = numpy_ref(*args, expected_history, enabled)
        _kernel_check(actual, expected, FACE)
        np.testing.assert_array_equal(history, saved)
        if stretch == 1 or not enabled:
            np.testing.assert_array_equal(actual.plastic_stretch, history)
            assert actual.stress[0, 0, int(swap), int(swap)] != 0
        history, expected_history = actual.plastic_stretch, expected.plastic_stretch


def _shared(nenv):
    rng = np.random.default_rng(613)
    points = rng.integers(-6, 7, (nenv, 6, 3)).astype(np.float32) / 4
    history = rng.integers(4, 8, (nenv, 3, 2)).astype(np.float32) / 4
    enabled = rng.integers(0, 2, (nenv, 3)).astype(bool)
    shear = rng.integers(0, 5, (nenv, 3)).astype(np.float32) / 8
    return CORNERS, points, FACES, [1, 0.5, 0.25], [0.5, 0.25, 1], shear, [0.125, 0.25, 0], 0.375, history, enabled


@pytest.mark.parametrize('nenv,group', [(1, 1), (7, 2), (129, 1)])
def test_shared(run, nenv, group):
    args = _shared(nenv)
    actual = run(*args, G=group)
    _kernel_check(actual, numpy_ref(*args), FACES)
    np.testing.assert_array_equal(actual.node_force[:, 5], 0)
    np.testing.assert_array_equal(actual.plastic_stretch[~args[-1]], args[-2][~args[-1]])


def test_degenerate_and_collapsed(run):
    reference = np.array([KERNEL_UV, [[0, 0], [0, 0], [1, 2]], [[0, 0], [1, 0], [2, np.finfo(np.float32).eps]]],
                         np.float32)
    points = np.zeros((7, 3, 3), np.float32)
    points[1:, 1:] = [[6, 0, 0], [0, 1, 0]]
    faces = FACE.repeat(3, 0)
    args = reference, points, faces, 4, 2, 1, 0, 0, [1.5, 1]
    actual = run(*args)
    _kernel_check(actual, numpy_ref(*args), faces)
    np.testing.assert_array_equal(actual.valid, np.tile([True, False, False], (7, 1)))
    np.testing.assert_array_equal(actual.strain[0, 0], np.diag([-0.5, -0.5]))


def test_switch_faces(run):
    reference, points, faces, warp, weft, shear, limits, _, history, enabled = _shared(7)
    expected_history = history.copy()
    for scale, active, threshold in [(1.25, enabled, limits), (0.75, ~enabled, 0.), (1., enabled, 0.25)]:
        args = reference, points * scale, faces, warp, weft, shear, threshold, 0.125
        saved = history.copy()
        actual = run(*args, history, active)
        expected = numpy_ref(*args, expected_history, active)
        _kernel_check(actual, expected, faces)
        np.testing.assert_array_equal(history, saved)
        np.testing.assert_array_equal(actual.plastic_stretch[~active], saved[~active])
        assert (actual.plastic_stretch >= saved).all()
        history, expected_history = actual.plastic_stretch, expected.plastic_stretch


@pytest.mark.simulator
def test_level1_wrong_assembly_and_stale_history(monkeypatch):
    from neuron_sim.cloth.core.cloth_plastic_metric import kernel

    args = _shared(7)
    expected = numpy_ref(*args)
    scatter = kernel.scatter_add_static

    def wrong(cx, dst, indices, src):
        scatter(cx, dst, np.roll(indices, 1), src)

    with monkeypatch.context() as change:
        change.setattr(kernel, 'scatter_add_static', wrong)
        broken = kernel.cloth_plastic_metric(*args)
        with pytest.raises(AssertionError, match='node_force'):
            _kernel_check(broken, expected, FACES)
    stale = kernel.cloth_plastic_metric(*args[:-2], 1, args[-1])
    with pytest.raises(AssertionError, match='plastic_stretch'):
        _kernel_check(stale, expected, FACES)
