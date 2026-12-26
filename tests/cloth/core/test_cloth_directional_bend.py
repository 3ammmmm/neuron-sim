"""Material-axis closed forms and virtual work for directional hinges.

Exercise the same hinge cases through NKI and the lowered trn2 program.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.cloth.core.cloth_directional_bend.reference import cloth_directional_bend
from neuron_sim.cloth.core.cloth_hinge_bending.reference import cloth_hinge_bending
from neuron_sim.cloth.core.cloth_directional_bend.reference import cloth_directional_bend as numpy_ref
from tests.support import compiled
from tests.support.chip_probe import resources

HINGES = np.array([[0, 1, 2, 3], [1, 3, 0, 4]])
UV = np.array([[[[1, 2], [4, 6], [-1, 3]], [[2, 1], [-3, 1], [1, -2]]],
               [[[2, 3], [2, 1], [4, 2]], [[0, 1], [2, 3], [-1, 2]]]])
MESH = np.array([[0, 0, 0], [2, 0, 0], [0.25, 1.5, 0], [1.5, -1, -0.75], [3, -1, 0.25], [4, 1, 2]])


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _check(actual, expected, *, terms=None, difference=False):
    expected = np.asarray(expected, dtype=np.float64)
    scale = np.abs(expected) if terms is None else terms
    tolerance = 16 * np.finfo(np.float32).eps
    if actual.dtype == np.float64:
        tolerance = 32 * np.finfo(np.float64).eps ** (2/3 if difference else 1)
    ratio = np.abs(actual.astype(np.float64) - expected) / (tolerance * (1 + scale))
    assert np.max(ratio) <= 1, ratio


def _energy(points, rest, stiffness):
    start, end, left, right = np.moveaxis(points, -2, 0)
    axis = end - start
    axis /= np.linalg.norm(axis, axis=-1, keepdims=True)
    ray = left - start
    ray -= axis * np.sum(ray * axis, axis=-1, keepdims=True)
    target = start - right
    angle = np.arctan2(np.sum(target * np.cross(axis, ray), axis=-1), np.sum(target * ray, axis=-1))
    error = np.arctan2(np.sin(angle - rest), np.cos(angle - rest))
    return angle, stiffness * error**2 / 2


def _verify(result, current, rest, stiffness):
    points = current[:, HINGES].astype(np.float64)
    assert result.valid.dtype == np.bool_ and result.valid.all()
    assert all(field.shape == points.shape[:2] for field in (*result[:3], result.valid))
    assert result.force.shape == points.shape and result.node_force.shape == current.shape
    assert all(field.dtype == current.dtype for field in result[:-1])
    angle, energy = _energy(points, rest, stiffness)
    _check(result.stiffness, stiffness)
    _check(result.angle, angle)
    _check(result.energy, energy)
    step = np.cbrt(np.finfo(np.float64).eps)
    shift = step * np.eye(12).reshape(12, 1, 1, 4, 3)
    plus = _energy(points + shift, rest, stiffness)[1]
    minus = _energy(points - shift, rest, stiffness)[1]
    force = np.moveaxis((minus - plus) / (2 * step), 0, -1).reshape(points.shape)
    _check(result.force, force, difference=True)
    nodes = np.zeros(current.shape)
    terms = np.zeros_like(nodes)
    for row, indices in enumerate(HINGES):
        for slot, node in enumerate(indices):
            nodes[:, node] += force[:, row, slot]
            terms[:, node] += np.abs(force[:, row, slot])
    _check(result.node_force, nodes, terms=terms, difference=True)
    np.testing.assert_array_equal(result.node_force[:, -1], 0)


@pytest.mark.parametrize('count', [1, 7, 129])
def test_reference_rotated_shared_nodes(dtype, count):
    rng = np.random.default_rng(624)
    quat = rng.normal(size=(count, 1, 4))
    quat /= np.linalg.norm(quat, axis=-1, keepdims=True)
    vector = quat[..., 1:]
    points = np.broadcast_to(MESH, (count, *MESH.shape)).copy()
    points[:, 3, 2] += rng.uniform(-0.2, 0.2, count)
    current = (points + 2 * np.cross(vector, np.cross(vector, points) + quat[..., :1] * points)).astype(dtype)
    warp = rng.uniform(0.5, 1.5, (count, 1)).astype(dtype)
    weft = np.array([0.25, 0.75], dtype=dtype)
    rest = rng.uniform(-0.3, 0.3, (count, 2)).astype(dtype)
    result = cloth_directional_bend(UV.astype(dtype), current, HINGES, warp, weft, rest)
    fraction = np.array([8/25, 3/4])
    stiffness = fraction * warp.astype(float) + (1 - fraction) * weft.astype(float)
    _verify(result, current, rest.astype(float), stiffness)


@pytest.mark.parametrize('modulus', [0, 1.25])
def test_isotropic(dtype, modulus):
    current = MESH[None].astype(dtype)
    rest = np.array([-3, 2.75], dtype=dtype)
    result = cloth_directional_bend(UV.astype(dtype), current, HINGES, modulus, modulus, rest)
    _verify(result, current, rest.astype(float), modulus)
    isotropic = cloth_hinge_bending(current, HINGES, rest, modulus)
    for actual, expected in zip(result[1:], isotropic, strict=True):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize('swap', [False, True])
def test_material_axes(dtype, swap):
    reference = UV.astype(dtype)
    if swap:
        reference = reference[..., ::-1]
    current = MESH[None].astype(dtype)
    result = cloth_directional_bend(reference, current, HINGES, 5, 1)
    expected = np.array([3.72, 2]) if swap else np.array([2.28, 4])
    _verify(result, current, 0, expected)
    wrong = cloth_directional_bend(reference[..., ::-1], current, HINGES, 5, 1)
    assert np.all((result.energy > wrong.energy) == (expected > 3))
    equivalent = cloth_directional_bend(reference[..., ::-1], current, HINGES, 1, 5)
    for actual, other in zip(result, equivalent, strict=True):
        np.testing.assert_array_equal(actual, other)


@pytest.mark.parametrize('sign', [-1, 1])
def test_rest_and_wrap(dtype, sign):
    current = MESH[None].astype(dtype)
    current[0, 3, 1:] = [0, -sign]
    angle = dtype(sign * np.pi / 2)
    args = UV[:1].astype(dtype), current, HINGES[:1], 3, 0.5
    relaxed = cloth_directional_bend(*args, angle)
    assert relaxed.valid.all()
    _check(relaxed.angle, angle)
    for field in relaxed[2:5]:
        np.testing.assert_array_equal(field, 0)
    bent = cloth_directional_bend(*args, -sign * 3)
    delta = sign * (np.pi / 2 + 3 - 2 * np.pi)
    _check(bent.energy, 1.3 * delta**2 / 2)
    _check(bent.force[0, 0, 2], [0, 0, 1.3 * delta / 1.5])


@pytest.mark.parametrize('case', ['left_uv', 'right_uv', 'edge_uv', 'left', 'right', 'edge', 'boundary', 'inactive'])
def test_invalid_row(dtype, case):
    reference = UV.astype(dtype)
    current = MESH[None].astype(dtype)
    hinges = HINGES.copy()
    if case in ('left_uv', 'right_uv'):
        triangle = reference[0, int(case == 'right_uv')]
        triangle[2] = 2 * triangle[1] - triangle[0]
    elif case == 'edge_uv':
        reference[0, 0, 1] = reference[0, 0, 0]
    elif case == 'boundary':
        hinges[0, 3] = -1
    elif case == 'edge':
        current[0, 0] = current[0, 1]
    elif case in ('left', 'right'):
        current[0, 2 if case == 'left' else 3] = [1, 0, 0]
    with np.errstate(all='raise'):
        result = cloth_directional_bend(reference, current, hinges, 2, 1, active=[case != 'inactive', False])
    for field in result:
        np.testing.assert_array_equal(field, 0)


def test_mixed_boundary_and_collapse(dtype):
    current = np.tile(MESH.astype(dtype), (3, 1, 1))
    current[1, 2] = [1, 0, 0]
    hinges = HINGES.copy()
    hinges[1, 3] = -1
    active = [[True, True], [True, True], [False, True]]
    result = cloth_directional_bend(UV.astype(dtype), current, hinges, 2, 1, active=active)
    np.testing.assert_array_equal(result.valid, [[True, False], [False, False], [False, False]])
    _check(result.energy[0, 0], 1.32 * np.arctan(0.75)**2 / 2)
    for field in result[:4]:
        np.testing.assert_array_equal(field[~result.valid], 0)
    np.testing.assert_array_equal(result.node_force[1:], 0)
    np.testing.assert_array_equal(result.node_force[0, :4], result.force[0, 0])
    np.testing.assert_array_equal(result.node_force[0, 4:], 0)


def _compare(result, expected, hinges):
    np.testing.assert_array_equal(result.valid, expected.valid)
    terms = np.zeros(expected.node_force.shape, np.float64)
    np.add.at(terms, (slice(None), hinges), np.abs(expected.force.astype(np.float64)))
    for name, actual, want in zip(result._fields, result, expected, strict=True):
        assert actual.dtype == want.dtype and actual.shape == want.shape
        if name == 'valid':
            continue
        assert np.isfinite(actual).all()
        scale = terms if name == 'node_force' else np.abs(want.astype(np.float64))
        ratio = np.abs(actual.astype(np.float64) - want) / (16 * np.finfo(np.float32).eps * (1 + scale))
        assert ratio.max() <= 1, (name, ratio.max())
        if name == 'node_force':
            np.testing.assert_array_equal(actual[terms == 0], 0.)
        else:
            np.testing.assert_array_equal(actual[~expected.valid], 0.)
    silent = expected.energy == 0
    np.testing.assert_array_equal(result.energy[silent], 0.)
    np.testing.assert_array_equal(result.force[silent], 0.)


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('compiled', marks=pytest.mark.compiled)])
def run(request, tmp_path):
    from nki import _config

    from neuron_sim.cloth.core.cloth_directional_bend import kernel
    from tests.support.kernel_contract_checks import simulator_only

    def evaluate(reference, current, hinges=HINGES, warp=5., weft=1., rest=0., active=True, *, group=1):
        args = reference, current, hinges, warp, weft, rest, active
        expected = numpy_ref(*args)
        if request.param == 'nki':
            with simulator_only():
                result = kernel.cloth_directional_bend(*args, G=group)
        else:
            program, data = kernel._prepare(*args, group)
            compile_trn2 = compiled.namespace()['compile_trn2']
            reports = []

            def launch(*batch):
                folder = tmp_path / str(len(reports))
                folder.mkdir()
                with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
                    neff, outputs = compile_trn2(program.function, *batch, artifacts_dir=str(folder),
                                                 simulate_compiled=True)
                assert Path(neff).stat().st_size > 0
                report = resources(folder)
                reports.append(report)
                assert report['instructions'] == program.instructions
                assert report['sbuf_bytes_per_partition'] <= 212984
                np.testing.assert_array_equal(outputs[-1], outputs[-1].astype(bool))
                return outputs

            result = kernel._run(program, data, launch)
            assert len(reports) == (len(current) + 128 * group - 1) // (128 * group)
        _compare(result, expected, hinges)
        return result

    return evaluate


@pytest.mark.parametrize('swap', [False, True])
def test_axes(run, swap):
    reference = UV.astype(np.float32)
    if swap:
        reference = reference[..., ::-1]
    current = MESH[None].astype(np.float32)
    result = run(reference, current)
    _check(result.stiffness, [[3.72, 2.] if swap else [2.28, 4.]])
    wrong = numpy_ref(reference[..., ::-1], current, HINGES, 5., 1.)
    for field in ('stiffness', 'energy', 'force', 'node_force'):
        with pytest.raises(AssertionError):
            _check(getattr(result, field), getattr(wrong, field))


def test_isotropic_and_silent(run):
    current = np.tile(MESH.astype(np.float32), (3, 1, 1))
    modulus = np.array([[1.25, 1.25], [0., 1.25], [0., 0.]], np.float32)
    result = run(UV.astype(np.float32), current, HINGES, modulus, modulus, [-3., 2.75])
    assert result.valid.all()
    np.testing.assert_array_equal(result.stiffness, modulus)
    np.testing.assert_array_equal(result.node_force[1, HINGES[1]], result.force[1, 1])
    np.testing.assert_array_equal(result.node_force[2], 0.)


@pytest.mark.parametrize('count,group', [(7, 2), (129, 1)])
def test_kernel_rotated_shared_nodes(run, count, group):
    rng = np.random.default_rng(624)
    quat = rng.normal(size=(count, 1, 4))
    quat /= np.linalg.norm(quat, axis=-1, keepdims=True)
    vector = quat[..., 1:]
    points = np.tile(MESH, (count, 1, 1))
    points[:, 3, 2] += rng.uniform(-0.2, 0.2, count)
    current = (points + 2 * np.cross(vector, np.cross(vector, points) + quat[..., :1] * points)).astype(np.float32)
    warp = rng.uniform(0.5, 1.5, (count, 1)).astype(np.float32)
    rest = rng.uniform(-0.3, 0.3, (count, 2)).astype(np.float32)
    result = run(UV.astype(np.float32), current, HINGES, warp, [0.25, 0.75], rest, group=group)
    assert result.valid.all()
    np.testing.assert_array_equal(result.node_force[:, -1], 0.)


@pytest.mark.parametrize('case', ['left_uv', 'right_uv', 'boundary', 'inactive'])
def test_isolation(run, case):
    reference = UV.astype(np.float32)
    hinges = HINGES.copy()
    if case == 'boundary':
        hinges[0, 3] = -1
    elif case.endswith('_uv'):
        face = reference[0, int(case == 'right_uv')]
        face[2] = 2 * face[1] - face[0]
    result = run(reference, MESH[None].astype(np.float32), hinges, active=[case != 'inactive', True])
    np.testing.assert_array_equal(result.valid, [[False, True]])
    np.testing.assert_array_equal(result.node_force[0, hinges[1]], result.force[0, 1])


def test_dynamic_collapse(run):
    current = np.tile(MESH.astype(np.float32), (4, 1, 1))
    current[0, 2] = [1, 0, 0]
    current[1, 3] = [1, 0, 0]
    current[2, 0] = current[2, 1]
    result = run(UV.astype(np.float32), current)
    np.testing.assert_array_equal(result.valid, [[False, True], [False, False], [False, False], [True, True]])


def test_wrap_and_relaxed(run):
    current = np.tile(MESH.astype(np.float32), (7, 1, 1))
    current[:6, 3, 1:] = [[0, -1], [0, 1]] * 3
    current[6, 3, 1:] = [1, 0]
    rest = np.array([np.pi / 2, -np.pi / 2, -3., 3., 30., -1e20, 0.], np.float32)[:, None]
    result = run(UV[:1].astype(np.float32), current, HINGES[:1], 3., 0.5, rest)
    np.testing.assert_array_equal(result.energy[:2], 0.)
    _check(result.angle[-1], np.pi)
    _check(result.force[2, 0, 2], [0, 0, 1.3 * (3 - 1.5 * np.pi) / 1.5])


def test_threshold(run):
    current = np.tile(MESH.astype(np.float32), (3, 1, 1))
    current[:, 2] = [1, 0, 0]
    current[:, 2, 1] = np.array([0.5, 1, 2]) * np.finfo(np.float32).eps
    result = run(UV.astype(np.float32), current)
    np.testing.assert_array_equal(result.valid[:, 0], [False, False, True])
