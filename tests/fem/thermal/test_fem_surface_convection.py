"""Analytic and independent edge-midpoint checks of convective heat exchange.

Runtime convection frames against the reference at both NKI verification levels.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.fem.thermal.fem_surface_convection.reference import fem_surface_convection
from neuron_sim.fem.thermal.fem_surface_convection.reference import fem_surface_convection as numpy_ref
from tests.support import compiled

_POINTS = [[0, 0, 0], [2, 0, 0], [0, 3, 0], [0, 0, 1], [0, 0, -2], [4, 5, 6]]
_TETS = np.array([[3, 0, 1, 2], [2, 1, 4, 0]])
_BASE = np.array([[0, 1, 2]])
_OUTER = np.array([[2, 1, 3], [0, 4, 2], [1, 0, 3], [4, 1, 2], [2, 3, 0], [1, 4, 0]])


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _reference_check(actual, expected, magnitude=None):
    assert actual.shape == expected.shape
    if magnitude is None:
        magnitude = np.abs(expected)
    bound = 16 * np.finfo(actual.dtype).eps * (magnitude + 1)
    ratio = np.abs(actual.astype(float) - expected) / bound
    assert np.all(ratio <= 1), ratio.max()


@pytest.mark.parametrize('ambient', [4, 12, 20])
def test_uniform(dtype, ambient):
    position = np.array([_POINTS], dtype=dtype)
    initial = np.full((1, 6), 12, dtype=dtype)
    result = fem_surface_convection(_TETS[:1], _BASE, position, initial, [1, 2, 4, 1, 1, 1], ambient, 4, 0.5)
    heat = 2 * (ambient - 12)
    np.testing.assert_array_equal(result.area, [[3]])
    np.testing.assert_array_equal(result.face_heat, [[3 * heat]])
    np.testing.assert_array_equal(result.environment_heat, [-3 * heat])
    np.testing.assert_array_equal(result.nodal_heat, [[heat, heat, heat, 0, 0, 0]])
    np.testing.assert_array_equal(result.support_heat, 0)
    np.testing.assert_array_equal(result.temperature, [[12 + heat, 12 + heat / 2, 12 + heat / 4, 12, 12, 12]])
    np.testing.assert_array_equal(initial, 12)


def test_linear_zero_net_flux(dtype):
    position = np.array([_POINTS], dtype=dtype)
    initial = np.array([[2, 10, 18, 40, 0, 0]], dtype=dtype)
    result = fem_surface_convection(_TETS[:1], _BASE[:, ::-1], position, initial, 2, 10, 4, 1)
    np.testing.assert_array_equal(result.face_heat, 0)
    np.testing.assert_array_equal(result.nodal_heat, [[8, 0, -8, 0, 0, 0]])
    np.testing.assert_array_equal(result.temperature, [[6, 10, 14, 40, 0, 0]])


def test_deformed_area(dtype):
    position = np.tile(np.array(_POINTS, dtype=dtype), (4, 1, 1))
    position[:, 1, 0] = [2, -6, 0, 2]
    position[-1, 3] = [0, 0, 9]
    initial = np.zeros((4, 6), dtype=dtype)
    result = fem_surface_convection(_TETS[:1], _BASE, position, initial, 1, 4, 1, 1)
    np.testing.assert_array_equal(result.area[:, 0], [3, 9, 0, 3])
    np.testing.assert_array_equal(result.face_heat[:, 0], [12, 36, 0, 12])
    np.testing.assert_array_equal(result.temperature[:, 1], [4, 12, 0, 4])


def test_shared_nodes_and_support_balance(dtype):
    position = np.array([_POINTS], dtype=dtype)
    initial = np.full((1, 6), 10, dtype=dtype)
    capacity = np.array([0, 2, 1, 4, 0, 1], dtype=dtype)
    result = fem_surface_convection(_TETS, np.array([[0, 1, 3], [0, 4, 1]]), position, initial,
                                    capacity, [22, 7], [3, 4.5], 1, fixed=capacity == 0)
    np.testing.assert_array_equal(result.face_heat, [[36, -27]])
    np.testing.assert_array_equal(result.nodal_heat, [[3, 3, 0, 12, -9, 0]])
    np.testing.assert_array_equal(result.support_heat, [[3, 0, 0, 0, -9, 0]])
    np.testing.assert_array_equal(result.temperature, [[10, 11.5, 10, 13, 10, 10]])
    stored = ((result.temperature - initial) * capacity).sum(axis=1)
    np.testing.assert_array_equal(stored + result.support_heat.sum(axis=1) + result.environment_heat, 0)


@pytest.mark.parametrize('options', [dict(insulated=True), dict(coefficient=0), dict(dt=0)])
def test_no_exchange(dtype, options):
    position = np.array([_POINTS], dtype=dtype)
    initial = np.array([[-0., 4, 7, 9, 2, 1]], dtype=dtype)
    result = fem_surface_convection(_TETS, _OUTER, position, initial, 1, 21, **({'coefficient': 2, 'dt': 1} | options))
    assert result.temperature.tobytes() == initial.tobytes()
    for field in result[1:-1]:
        np.testing.assert_array_equal(field, 0)


def _quadrature(position, initial, ambient, coefficient, dt, insulated):
    area = np.empty_like(ambient)
    face = np.zeros_like(ambient)
    nodal = np.zeros_like(initial)
    for slot, nodes in enumerate(_OUTER):
        first = position[:, nodes[1]] - position[:, nodes[0]]
        second = position[:, nodes[2]] - position[:, nodes[0]]
        gram = (first**2).sum(axis=1) * (second**2).sum(axis=1) - (first * second).sum(axis=1)**2
        area[:, slot] = np.sqrt(gram) / 2
        weight = np.where(insulated[:, slot], 0, coefficient[:, slot]) * area[:, slot] * dt / 3
        for start, end in zip(nodes, np.roll(nodes, 1), strict=True):
            midpoint = (initial[:, start] + initial[:, end]) / 2
            heat = weight * (ambient[:, slot] - midpoint)
            face[:, slot] += heat
            nodal[:, start] += heat / 2
            nodal[:, end] += heat / 2
    return area, face, nodal


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_regional_quadrature(dtype, nenv):
    rng = np.random.default_rng(26026)
    maps = np.eye(3) + rng.uniform(-0.25, 0.25, (nenv, 3, 3))
    position = (_POINTS @ maps).astype(dtype)
    initial = rng.uniform(1, 30, (nenv, 6)).astype(dtype)
    capacity = rng.uniform(1, 4, initial.shape).astype(dtype)
    fixed = rng.random(initial.shape) < 0.3
    regions = [1, 2, 0, 2, 1, 0]
    ambient = rng.uniform(0, 35, (nenv, 3)).astype(dtype)[:, regions]
    coefficient = rng.uniform(0, 3, (nenv, 3)).astype(dtype)[:, regions]
    insulated = rng.random(ambient.shape) < 0.2
    dt = rng.uniform(0.01, 0.2, nenv).astype(dtype)
    if nenv > 1:
        fixed[0] = True
        insulated[1] = True
        dt[2] = 0
    inputs = position, initial, ambient, coefficient, dt
    area, face, nodal = _quadrature(*(value.astype(np.longdouble) for value in inputs), insulated)
    support = np.where(fixed, nodal, 0)
    expected = initial.astype(float) + (nodal - support) / capacity
    result = fem_surface_convection(
        _TETS, _OUTER, position, initial, capacity, ambient, coefficient, dt, fixed, insulated
    )
    assert all(field.dtype == dtype for field in result)
    _reference_check(result.area, area)
    _reference_check(result.face_heat, face)
    _reference_check(result.nodal_heat, nodal)
    _reference_check(result.support_heat, support)
    _reference_check(result.environment_heat, -face.sum(axis=1), np.abs(face).sum(axis=1))
    _reference_check(result.temperature, expected)
    stored = np.where(fixed, 0, result.nodal_heat).sum(axis=1)
    balance = stored + result.support_heat.sum(axis=1) + result.environment_heat
    _reference_check(balance, np.zeros(nenv), np.abs(nodal).sum(axis=1) + np.abs(face.sum(axis=1)))
    unchanged = fixed | (nodal == 0)
    assert result.temperature[unchanged].tobytes() == initial[unchanged].tobytes()
    np.testing.assert_array_equal(result.face_heat[insulated | (dt[:, None] == 0)], 0)
    np.testing.assert_array_equal(result.nodal_heat[nodal == 0], 0)
    np.testing.assert_array_equal(result.support_heat[~fixed], 0)


@pytest.mark.parametrize(('faces', 'message'), [
    ([[0, 1, 2]], 'exterior'),
    ([[0, 1, 2], [2, 1, 0]], 'exterior'),
    ([[3, 0, 1], [0, 3, 1]], 'duplicate'),
    ([[0, 3, 4]], 'not a tetrahedron face'),
])
def test_invalid_face(dtype, faces, message):
    position = np.array([_POINTS], dtype=dtype)
    with pytest.raises(ValueError, match=message):
        fem_surface_convection(_TETS, np.array(faces), position, position[..., 0], 1, 20, 1, 1)


TETS = np.array([[0, 1, 2, 3], [2, 1, 0, 4]])
FACES = np.array([[0, 1, 3], [3, 2, 1], [4, 0, 1], [2, 0, 4]])
POINTS = np.array([[0, 0, 0], [2, 0, 0], [0, 3, 0], [0, 0, 1], [0, 0, -2], [4, 5, 6]], np.float32)


def _compiled(kernel, data, folder):
    from neuron_sim.fem.thermal.fem_surface_convection import kernel as convection

    compiler = compiled.namespace()
    batches = []
    for index, args in enumerate(kernel.batches(data)):
        artifacts = folder / str(index)
        artifacts.mkdir(parents=True)
        neff, outputs = compiler['compile_trn2'](kernel.function, *args, artifacts_dir=str(artifacts),
                                                simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        counts = compiler['instruction_counts'](artifacts)
        assert counts['TENSOR_TENSOR'] > 0
        batches.append([output.reshape(128 * kernel.G, -1) for output in outputs])
    result = convection.FemSurfaceConvection(*(np.concatenate(parts)[:data.nenv]
                                              for parts in zip(*batches, strict=True)))
    return result._replace(environment_heat=result.environment_heat[:, 0])


def _compare(name, actual, reference, scale=None, steps=1):
    assert actual.dtype == reference.dtype == np.float32 and actual.shape == reference.shape
    assert np.isfinite(actual).all() and np.isfinite(reference).all()
    error = np.abs(actual.astype(np.float64) - reference)
    if scale is None:
        scale = np.abs(reference.astype(np.float64))
    ratio = error / (16 * np.finfo(np.float32).eps * steps * (scale + 1))
    location = np.unravel_index(ratio.argmax(), ratio.shape)
    assert ratio.max() <= 1, (name, location, ratio.max())


def _kernel_check(actual, expected, data, faces, step, previous):
    np.testing.assert_array_equal(actual.area > 0, expected.area > 0)
    active = ~data.insulated & (data.coefficient > 0) & (data.dt[:, None] > 0)
    np.testing.assert_array_equal(actual.face_heat[~active | (expected.area == 0)], 0)
    np.testing.assert_array_equal(actual.area[expected.area == 0], 0)
    np.testing.assert_array_equal(actual.support_heat[~data.fixed], 0)
    np.testing.assert_array_equal(actual.support_heat[data.fixed], actual.nodal_heat[data.fixed])
    unchanged = data.fixed | (expected.nodal_heat == 0)
    np.testing.assert_array_equal(actual.temperature[unchanged].view(np.uint32),
                                  previous[unchanged].view(np.uint32))
    nodal_terms = np.zeros(data.temperature.shape, np.float64)
    face_terms = np.zeros(data.ambient.shape, np.float64)
    for index, face in enumerate(faces):
        isolated = numpy_ref(TETS, face[None], data.position, data.temperature, data.capacity, data.ambient[:, [index]],
                        data.coefficient[:, [index]], data.dt, data.fixed, data.insulated[:, [index]])
        terms = np.abs(isolated.nodal_heat.astype(np.float64))
        nodal_terms += terms
        face_terms[:, index] = terms.sum(axis=1)
    np.testing.assert_array_equal(actual.nodal_heat[nodal_terms == 0], 0)
    scales = {'nodal_heat': nodal_terms, 'support_heat': nodal_terms, 'face_heat': face_terms,
              'environment_heat': np.abs(expected.face_heat.astype(np.float64)).sum(axis=1)}
    for name in expected._fields:
        _compare(name, getattr(actual, name), getattr(expected, name), scales.get(name),
                 step if name in scales else 1)
    for region in range(min(2, len(faces))):
        selected = slice(region, None, 2)
        _compare('region', actual.face_heat[:, selected].sum(axis=1), expected.face_heat[:, selected].sum(axis=1),
                 np.abs(expected.face_heat[:, selected].astype(np.float64)).sum(axis=1), step)


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize(('case', 'nenv'), [
    ('single', 1), ('shared', 7), ('insulated', 5), ('collapsed', 9), ('supports', 11),
    ('zero', 6), ('reversed', 13), ('frames', 17), ('tail', 129),
    ('balanced', 1), ('equilibrium', 3), ('cooling', 2), ('grouped', 129),
    ('changing_supports', 7), ('partial', 8), ('tail_frames', 129),
])
def test_convection(level, case, nenv, tmp_path, monkeypatch):
    from neuron_sim.fem.thermal.fem_surface_convection import kernel as convection
    from neuron_sim.runtime.conv import CAPACITY
    from tests.support.kernel_contract_checks import simulator_only

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
    rng = np.random.default_rng(126 + nenv)
    faces = FACES[:1] if case in ('single', 'balanced') else FACES
    if case == 'partial':
        faces = FACES[[2, 0]]
    if case == 'reversed':
        faces = faces[::-1, ::-1]
    kernel = convection.build(TETS, faces, len(POINTS), G=2 if case == 'grouped' else 1)
    assert kernel.sbuf_peak <= CAPACITY
    position = np.tile(POINTS, (nenv, 1, 1))
    temperature = rng.uniform(12, 24, position.shape[:2]).astype(np.float32)
    temperature[:, -1] = -0.
    capacity = rng.uniform(2, 8, temperature.shape).astype(np.float32)
    fixed = np.zeros_like(temperature, bool)
    fixed[::2, 0] = True
    if case == 'supports':
        fixed[::2] = True
        fixed[1::2, 1:4] = True
    capacity[fixed] = 0
    coefficient = rng.uniform(.25, 2, (nenv, len(faces))).astype(np.float32)
    insulated = np.zeros_like(coefficient, bool)
    dt = rng.uniform(.01, .07, nenv).astype(np.float32)
    if case == 'single':
        temperature.fill(10)
        coefficient, dt = 3., .5
    elif case == 'balanced':
        temperature[:, faces[0]] = [28, 40, 52]
        coefficient, dt = 1., 1.
    else:
        position += rng.normal(0, .1, position.shape).astype(np.float32)
    if case == 'collapsed':
        position[::2, 3] = position[::2, 1]
        position[1::2, 4] = position[1::2, 0]
    elif case == 'insulated':
        insulated[::2] = True
        insulated[1::2, ::2] = True
    elif case == 'zero':
        coefficient[::2] = 0
        dt[1::2] = 0
    elif case in ('tail', 'tail_frames'):
        position[-1, 3] += [2, 1, 3]
        fixed[-1] = True
        insulated[-1, 1:] = True
    reference = temperature.copy()
    frames = {'frames': 3, 'changing_supports': 2, 'tail_frames': 2}.get(case, 1)
    for frame in range(frames):
        ambient = np.array([40, -5, 40, -5], np.float32)[:len(faces)]
        if case == 'equilibrium':
            temperature[:, :-1] = reference[:, :-1] = 18.
            ambient = 18.
        elif case == 'cooling':
            ambient = np.array([[-2.], [-10.]], np.float32)
        if frame:
            position[:, 3] *= [1.5, .8, 1.75]
            ambient = 35 - ambient if frame == 1 else ambient
            coefficient = coefficient[:, ::-1] * np.float32(.8)
            insulated[:, frame] = True
            if case == 'changing_supports':
                capacity[fixed] = 4.
                fixed = ~fixed
                capacity[fixed] = 0.
        options = capacity, ambient, coefficient, dt, fixed, insulated
        data = kernel.inputs(position, reference, *options)
        expected = numpy_ref(TETS, faces, position, reference, *options)
        if level == 'nki':
            with simulator_only():
                actual = kernel.run(position, temperature, *options)
        else:
            actual = _compiled(kernel, kernel.inputs(position, temperature, *options), tmp_path / str(frame))
        _kernel_check(actual, expected, data, faces, frame + 1, temperature)
        if case == 'single':
            _compare('analytic', actual.face_heat, np.array([[45]], np.float32))
        elif case == 'balanced':
            np.testing.assert_array_equal(actual.face_heat, 0)
            _compare('analytic', actual.nodal_heat[:, faces[0]], np.array([[1, 0, -1]], np.float32))
        temperature, reference = actual.temperature, expected.temperature


@pytest.mark.simulator
@pytest.mark.parametrize('faces', [[[0, 1, 2]], [[0, 1, 3], [3, 1, 0]], [[0, 3, 4]]])
def test_nki_invalid_boundary(faces):
    from neuron_sim.fem.thermal.fem_surface_convection import kernel as convection

    with pytest.raises(ValueError):
        convection.build(TETS, np.array(faces), len(POINTS))
