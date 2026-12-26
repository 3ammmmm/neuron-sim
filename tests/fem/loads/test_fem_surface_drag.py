"""Runtime geometry, seven-point drag and shared-node reactions at both NKI levels."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.fem.core.fem_nodal_step.reference import fem_nodal_step
from neuron_sim.fem.loads.fem_surface_drag.reference import fem_surface_drag
from neuron_sim.fem.loads.fem_surface_drag.reference import fem_surface_drag as numpy_ref
from tests.support import compiled
from tests.support.chip_probe import resources

FACE = np.array([[0, 1, 2]])


@pytest.fixture(params=[np.float32, np.float64])
def position(request):
    return np.array([[[0, 0, 0], [2, 0, 0], [0, 3, 0]]], dtype=request.param)


def check(actual, expected, term_sum=None):
    expected = np.asarray(expected, dtype=np.float64)
    assert actual.shape == expected.shape
    scale = np.abs(expected) if term_sum is None else term_sum
    bound = 16 * np.finfo(actual.dtype).eps * (1 + scale)
    ratio = np.abs(actual.astype(np.float64) - expected) / bound
    assert np.all(ratio <= 1), ratio.max()


def balance(result, total, moment, power, moment_terms=None):
    check(result.total_force, total)
    check(result.total_moment, moment, moment_terms)
    check(result.fluid_force, -np.asarray(total))
    check(result.fluid_moment, -np.asarray(moment), moment_terms)
    check(result.dissipation_power, power)
    assert np.all(result.dissipation_power >= 0)


@pytest.mark.parametrize('relative,traction', [
    ([0, 0, 2], [0, 0, 8]), ([0, 0, -2], [0, 0, -8]),
    ([3, -4, 0], [15, -20, 0]), ([3, -4, -2], [15, -20, -8]),
])
def test_uniform_plane(position, relative, traction):
    velocity = np.full_like(position, 1.5)
    flow = np.add(relative, 1.5)
    result = fem_surface_drag(position, velocity, FACE, flow, 2, 2, 1)
    assert all(field.dtype == position.dtype for field in result)
    check(result.area, [[3]])
    check(result.normal, [[[0, 0, 1]]])
    check(result.external_force, [[traction] * 3])
    total = 3 * np.array(traction)
    check(result.face_force, [[total]])
    balance(result, [total], [np.cross([2 / 3, 1, 0], total)], [np.dot(relative, total)])


def test_comoving(position):
    velocity = position * 0.7 + 1.3
    result = fem_surface_drag(position, velocity, FACE, velocity.copy(), 3, 4, 5)
    for field in result[3:]:
        np.testing.assert_array_equal(field, 0)


@pytest.mark.parametrize('order', [[0, 1, 2], [2, 1, 0], [1, 2, 0]])
def test_affine_motion(position, order):
    velocity = np.zeros_like(position)
    velocity[0, 1, 2] = -2
    result = fem_surface_drag(position, velocity, np.array([order]), [0, 0, 0], 2, 1, 3)
    corners = velocity[0, order].astype(float)
    midpoints = (corners.sum(axis=0) - corners) / 2
    check(result.material_velocity, [[np.vstack((corners, midpoints, corners.mean(axis=0)))]])
    check(result.normal, [[[0, 0, -1 if order[0] == 2 else 1]]])
    check(result.external_force, [[[0, 0, 0.4], [0, 0, 1.2], [0, 0, 0.4]]])
    balance(result, [[0, 0, 2]], [[1.2, -2.4, 0]], [2.4])


def test_opposing_slip(position):
    velocity = np.zeros_like(position)
    velocity[0, :, 0] = [-2, 2, 0]
    result = fem_surface_drag(position, velocity, FACE, [0, 0, 0], 2, 0, 1)
    check(result.external_force, [[[0.8, 0, 0], [-0.8, 0, 0], [0, 0, 0]]])
    balance(result, [[0, 0, 0]], [[0, 0, 0]], [3.2])


def test_shared_fixed_node(position):
    points = np.concatenate((position, np.array([[[2, 3, 0], [0, 0, 1]]], dtype=position.dtype)), axis=1)
    velocity = np.zeros_like(points)
    result = fem_surface_drag(points, velocity, np.array([[0, 1, 2], [2, 3, 1]]), [0, 0, 1], 2, [1, 3], 0)
    expected = np.zeros_like(points)
    expected[0, :, 2] = [1, 4, 4, 3, 0]
    check(result.external_force, expected)
    check(result.face_force, [[[0, 0, 3], [0, 0, 9]]])
    balance(result, [[0, 0, 12]], [[21, -14, 0]], [12])
    step = fem_nodal_step(np.empty((0, 4), int), np.empty((1, 0, 4, 3), points.dtype), True,
                          result.external_force, 1, [False, True, False, False, False], points, velocity, 0.5)
    np.testing.assert_array_equal(step.position[:, 1], points[:, 1])
    np.testing.assert_array_equal(step.velocity[:, 1], velocity[:, 1])
    check(step.total_force, expected)
    check(step.velocity[0, :, 2], [0.5, 0, 2, 1.5, 0])


def test_consecutive_deformation(position):
    velocity = np.zeros_like(position)
    for corner, area, normal, total, moment, power in [
        ([0, 3, 0], 3, [0, 0, 1], [0, 0, 12], [12, -8, 0], 24),
        ([0, 0, 6], 6, [0, -1, 0], [0, 6, 0], [-12, 0, 4], 6),
        ([1, 0, 0], 0, [0, 0, 0], [0, 0, 0], [0, 0, 0], 0),
        ([0, -3, 0], 3, [0, 0, -1], [0, 0, 12], [-12, -8, 0], 24),
    ]:
        position[0, 2] = corner
        with np.errstate(all='raise'):
            result = fem_surface_drag(position, velocity, FACE, [0, 1, 2], 2, 1, 0)
        check(result.area, [[area]])
        check(result.normal, [[normal]])
        balance(result, [total], [moment], [power])
        if not area:
            for field in result:
                np.testing.assert_array_equal(field, 0)


@pytest.mark.parametrize('count', [7, 129])
def test_oblique_batch(position, count):
    dtype = position.dtype
    index = np.arange(count)
    height = 1 + index % 5
    points = np.zeros((count, 3, 3), dtype=dtype)
    points[:, 1] = [3, 4, 0]
    points[:, 2, 2] = height
    points[:, :, 0] += index[:, None] / 16
    velocity = np.full_like(points, 0.5)
    speed = (index - 36) / 64
    flow = velocity.copy()
    flow[:, 2] += speed[:, None] * [1, -2, 2]
    density = (1 + index % 3)[:, None]
    result = fem_surface_drag(points, velocity, FACE, flow, density, 2, 0.5)
    normal = np.array([0.8, -0.6, 0])
    tangent = np.array([-0.6, -0.8, 2])
    area = height * 2.5
    traction = 8 * normal + 0.5 * np.sqrt(5) * tangent
    total = (area * density[:, 0] * speed * abs(speed) / 12)[:, None] * traction
    fractions = np.array([0.2, 0.2, 0.6])
    center = fractions @ points.astype(float)
    power = 0.6 * speed * (total @ [1, -2, 2])
    check(result.area[:, 0], area)
    check(result.normal[:, 0], np.tile(normal, (count, 1)))
    check(result.external_force, fractions[None, :, None] * total[:, None])
    check(result.face_force[:, 0], total)
    positive = center[:, [1, 2, 0]] * total[:, [2, 0, 1]]
    negative = center[:, [2, 0, 1]] * total[:, [1, 2, 0]]
    balance(result, total, np.cross(center, total), power, abs(positive) + abs(negative))


def test_empty(position):
    result = fem_surface_drag(position, position, np.empty((0, 3), int), [1, 2, 3], 1, 1, 1)
    assert result.area.shape == (1, 0)
    for field in result:
        np.testing.assert_array_equal(field, 0)


def test_invalid_inputs(position):
    with pytest.raises(IndexError):
        fem_surface_drag(position, position, np.array([[0, -1, 1]]), [0, 0, 0], 1, 1, 1)
    with pytest.raises(ValueError, match='nonnegative'):
        fem_surface_drag(position, position, FACE, [0, 0, 0], 1, 1, -1)


CASES = [('comoving', 7), ('tangent', 1), ('deformed', 7), ('collapsed', 7), ('shared', 7), ('tail', 129)]


def _frame(case, nenv):
    faces = np.array([[0, 1, 2], [2, 1, 3]])
    nodes = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [2, 1, 3]], np.float32)
    position = np.repeat(nodes[None], nenv, axis=0)
    phase = np.linspace(0, 1, nenv, dtype=np.float32)
    rng = np.random.default_rng(149)
    velocity, flow = rng.uniform(-1, 1, (2, *position.shape)).astype(np.float32)
    if case == 'comoving':
        flow[:] = velocity
    elif case == 'tangent':
        faces = faces[:1]
        velocity.fill(0)
        flow[:] = [1, -2, 0]
    elif case == 'collapsed':
        position[:, 2] = position[:, 1] / 2
        position[0, 3] = position[0, 1]
    elif case == 'deformed':
        position[:, 1, 0] += 2 * phase
        position[:, 2, 2] += phase
        velocity.fill(0)
        flow[:] = [0, 0, 1]
    else:
        faces[1] = [1, 3, 2]
        position += rng.uniform(-.3, .3, position.shape).astype(np.float32)
        position += phase[:, None, None]
    density = np.stack((1 + phase, 1.5 - phase), axis=1)[:, :len(faces)]
    normal_coeff = np.broadcast_to(np.array([1.25, .75], np.float32)[:len(faces)], density.shape)
    tangent_coeff = np.broadcast_to(np.array([.2, .5], np.float32)[:len(faces)], density.shape)
    return faces, SimpleNamespace(nenv=nenv, position=position, velocity=velocity, flow=flow, density=density,
                                  normal_coeff=normal_coeff, tangent_coeff=tangent_coeff)


def _check(case, actual, expected):
    assert actual._fields == expected._fields
    errors = {}
    for name, value, reference in zip(actual._fields, actual, expected, strict=True):
        assert value.shape == reference.shape and value.dtype == reference.dtype == np.float32
        assert np.isfinite(value).all() and np.isfinite(reference).all()
        ref = reference.astype(np.float64)
        error = np.abs(value - ref) / ((1 + np.abs(ref)) * (16 * np.finfo(np.float32).eps))
        errors[name] = float(error.max())
        assert errors[name] <= 1, (name, errors[name], np.unravel_index(error.argmax(), error.shape))
    np.testing.assert_array_equal(actual.external_force[:, 4], 0)
    np.testing.assert_array_equal(actual.fluid_force, -actual.total_force)
    np.testing.assert_array_equal(actual.fluid_moment, -actual.total_moment)
    assert np.all(actual.dissipation_power >= 0)
    if case == 'comoving':
        for field in actual[3:]:
            np.testing.assert_array_equal(field, 0)
    elif case == 'tangent':
        np.testing.assert_array_equal(actual.face_force[..., 2], 0)
        assert np.all(actual.face_force[..., 0] > 0)
    elif case == 'collapsed':
        np.testing.assert_array_equal(actual.normal[:, 0], 0)
        np.testing.assert_array_equal(actual.face_force[:, 0], 0)
        np.testing.assert_array_equal(actual.external_force[0], 0)
    elif case == 'deformed':
        assert actual.area[-1, 0] > 4 * actual.area[0, 0]
    elif case == 'tail':
        assert not np.array_equal(actual.external_force[0], actual.external_force[-1])


@pytest.mark.simulator
@pytest.mark.parametrize('case,nenv', CASES)
def test_nki(case, nenv):
    from neuron_sim.fem.loads.fem_surface_drag import kernel as drag

    faces, data = _frame(case, nenv)
    args = (data.position, data.velocity, faces, data.flow, data.density, data.normal_coeff, data.tangent_coeff)
    _check(case, drag.fem_surface_drag(*args), numpy_ref(*args))


@pytest.mark.simulator
def test_nki_broadcast():
    from neuron_sim.fem.loads.fem_surface_drag import kernel as drag

    faces, data = _frame('shared', 7)
    args = (data.position, data.velocity, faces, data.flow[:, :1], 1., [.75, .5], data.tangent_coeff[:, :1])
    _check('shared', drag.fem_surface_drag(*args, G=2), numpy_ref(*args))


@pytest.mark.compiled
@pytest.mark.parametrize('case,nenv', CASES)
def test_trn2(case, nenv, tmp_path, monkeypatch):
    from nki import _config

    from neuron_sim.fem.loads.fem_surface_drag import kernel as drag
    from neuron_sim.runtime.conv import CAPACITY

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
    compiler = compiled.namespace()
    faces, data = _frame(case, nenv)
    kernel = drag.build(faces, data.position.shape[1])
    assert 0 < kernel.sbuf_peak <= CAPACITY
    expected = numpy_ref(data.position, data.velocity, faces, data.flow, data.density, data.normal_coeff,
                         data.tangent_coeff)
    chunks = []
    for index, args in enumerate(kernel.batches(data)):
        folder = tmp_path / str(index)
        folder.mkdir()
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
            neff, outputs = compiler['compile_trn2'](kernel.function, *args, artifacts_dir=str(folder),
                                                      simulate_compiled=True)
        stats = resources(folder)
        assert 0 < stats['sbuf_bytes_per_partition'] <= CAPACITY
        counts = compiler['instruction_counts'](folder)
        assert Path(neff).stat().st_size > 0 and counts['TENSOR_TENSOR'] > 0
        chunks.append([value.reshape(128, *ref.shape[1:]) for value, ref in zip(outputs, expected, strict=True)])
    assert len(chunks) == (nenv + 127) // 128
    actual = drag.FemSurfaceDrag(*(np.concatenate(parts)[:nenv] for parts in zip(*chunks, strict=True)))
    _check(case, actual, expected)
