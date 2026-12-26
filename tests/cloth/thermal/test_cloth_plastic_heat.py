"""Closed loading paths and independent face and node balances.

Compare every field of the simulated and lowered cloth heat kernels with the reference.
"""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.cloth.thermal.cloth_plastic_heat.reference import cloth_plastic_heat
from neuron_sim.cloth.thermal.cloth_plastic_heat.reference import cloth_plastic_heat as numpy_ref
from tests.support import compiled as compiled_support
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def triangle(dtype):
    return dict(reference=np.array([[0, 0], [3, 0], [0, 2]], dtype=dtype),
                position=np.array([[[0, 0, 0], [3, 0, 0], [0, 2, 0]]], dtype=dtype),
                faces=np.array([[0, 1, 2]]), temperature=np.array([[10, 20, 30]], dtype=dtype),
                heat_capacity=[1, 2, 4], stiffness=[8, 16, 4], yield_strain=[0.125, 0.25, 0.125],
                heat_fraction=1)


@pytest.mark.parametrize('axis', [0, 1])
@pytest.mark.parametrize('fraction', [0, 0.25, 1])
def test_single_direction(dtype, axis, fraction):
    data = triangle(dtype)
    data['position'][0, axis + 1, axis] *= 1.5
    data['heat_fraction'] = fraction
    result = cloth_plastic_heat(**data)
    direction = np.eye(3)[axis][None, None]
    limit = [0.125, 0.25][axis]
    energy = [0.1875, 1.5][axis]
    work = [1.5, 4.5][axis]
    assert_array_equal(result.strain, 0.625 * direction)
    assert_array_equal(result.plastic_strain, (0.625 - limit) * direction)
    assert_array_equal(result.elastic_strain, limit * direction)
    assert_array_equal(result.elastic_energy, energy)
    assert_array_equal(result.plastic_work, work)
    assert_array_equal(result.face_heat, fraction * work)
    assert_array_equal(result.node_heat, fraction * work / 3)
    assert_array_equal(result.temperature, data['temperature'] + fraction * work / 3 / np.array([1, 2, 4]))
    assert_array_equal(result.boundary_heat, 0)


def test_elastic_no_heat(dtype):
    data = triangle(dtype)
    data['position'][0, 1, 0] = 1.5
    data['position'][0, 2, 1] = 2.25
    result = cloth_plastic_heat(**data)
    assert_array_equal(result.elastic_strain, [[[-0.375, 17 / 128, 0]]])
    assert_array_equal(result.elastic_energy, 1.5 * (8 * 0.375**2 + 16 * (17 / 128)**2))
    for field in (result.plastic_strain, result.plastic_work, result.face_heat, result.node_heat):
        assert_array_equal(field, 0)
    assert_array_equal(result.temperature, data['temperature'])


def test_load_hold_unload_reload(dtype):
    data = triangle(dtype)
    data['heat_fraction'] = 0.5
    total_work = 0
    previous_energy = 0
    for length, permanent, elastic, work, stress_integral in [
        (4.5, 0.5, 0.125, 1.5, 0.125 / 2 + 0.5),
        (4.5, 0.5, 0.125, 0, 0),
        (3, 0.5, -0.5, 0, -0.625 * (1 - 4) / 2),
        (3.75, 0.5, -0.21875, 0, 0.28125 * (-4 - 1.75) / 2),
        (6, 1.375, 0.125, 2.625, 0.34375 * (-1.75 + 1) / 2 + 0.875),
    ]:
        data['position'][0, 1, 0] = length
        before = data['temperature'].copy()
        result = cloth_plastic_heat(**data)
        assert_array_equal(data['temperature'], before)
        assert_array_equal(result.plastic_strain, [[[permanent, 0, 0]]])
        assert_array_equal(result.elastic_energy, 12 * elastic**2)
        assert_array_equal(result.plastic_work, work)
        assert_array_equal(result.elastic_energy - previous_energy + result.plastic_work, 3 * stress_integral)
        previous_energy = result.elastic_energy
        total_work += work
        assert_array_equal(result.temperature, [[10, 20, 30]] + total_work / np.array([[6, 12, 24]]))
        data.update(temperature=result.temperature, plastic_strain=result.plastic_strain)


def test_shear_reversal(dtype):
    data = triangle(dtype)
    for displacement, permanent, work in [(1, 0.375, 0.5625), (0.75, 0.375, 0), (-1, -0.375, 1.125)]:
        data['position'][0, 2, 0] = displacement
        result = cloth_plastic_heat(**data)
        assert_array_equal(result.plastic_strain, [[[0, 0, permanent]]])
        assert_array_equal(result.elastic_strain, [[[0, displacement**2 / 8, displacement / 2 - permanent]]])
        assert_array_equal(result.plastic_work, work)
        assert_array_equal(result.node_heat, work / 3)
        data.update(plastic_strain=result.plastic_strain, temperature=result.temperature)


def test_shared_edge_reservoir(dtype):
    data = triangle(dtype)
    data.update(reference=np.array([[0, 0], [3, 0], [0, 2], [3, -4], [5, 1]], dtype=dtype),
                position=np.array([[[0, 0, 0], [4.5, 0, 0], [0, 2, 0], [4.5, -4, 0], [0, 0, 1]]], dtype=dtype),
                faces=np.array([[0, 1, 2], [0, 1, 3]]), stiffness=[[8, 16, 4], [32, 2, 3]],
                heat_fraction=[1, 0.5], temperature=np.full((1, 5), 25, dtype=dtype),
                heat_capacity=[2, 1, 0, 4, 5], fixed=[False, True, False, False, False])
    result = cloth_plastic_heat(**data)
    assert_array_equal(result.plastic_work, [[1.5, 12]])
    assert_array_equal(result.face_heat, [[1.5, 6]])
    assert_array_equal(result.node_heat, [[2.5, 2.5, 0.5, 2, 0]])
    assert_array_equal(result.boundary_heat, [[0, 2.5, 0.5, 0, 0]])
    assert_array_equal(result.temperature, [[26.25, 25, 25, 25.5, 25]])
    stored = (result.temperature - data['temperature']) @ data['heat_capacity']
    assert_array_equal(stored + result.boundary_heat.sum(axis=1), result.face_heat.sum(axis=1))


def test_inactive_and_degenerate(dtype):
    data = triangle(dtype)
    reference = np.tile(data['reference'], (3, 1, 1))
    reference[1, 2] = [6, 0]
    reference[2, 1] = 0
    history = np.array([[[0.25, 0.5, -0.25]] * 3], dtype=dtype)
    data.update(reference=reference, faces=np.tile(data['faces'], (3, 1)), active=[False, True, True],
                plastic_strain=history.copy())
    data['position'] *= 3
    result = cloth_plastic_heat(**data)
    assert_array_equal(result.valid, False)
    assert_array_equal(result.plastic_strain, history)
    for field in (result.strain, result.elastic_strain, result.elastic_energy, result.plastic_work,
                  result.face_heat, result.node_heat, result.boundary_heat):
        assert_array_equal(field, 0)
    assert_array_equal(result.temperature, data['temperature'])


def test_collapsed_current(dtype):
    data = triangle(dtype)
    data['position'].fill(0)
    result = cloth_plastic_heat(**data)
    assert_array_equal(result.valid, True)
    assert_array_equal(result.elastic_strain, [[[-0.5, -0.5, 0]]])
    assert_array_equal(result.elastic_energy, 9)
    assert_array_equal(result.plastic_work, 0)


@pytest.mark.parametrize('count', [1, 7, 129])
def test_batch(dtype, count):
    rng = np.random.default_rng(4040)
    reference = np.array([[0, 0], [2, 0], [1, 2], [3, 2]], dtype=dtype)
    faces = np.array([[0, 1, 2], [3, 2, 1]])
    position = np.zeros((count, 4, 3), dtype=dtype)
    position[..., :2] = reference
    position += rng.uniform(-0.6, 0.6, position.shape).astype(dtype)
    temperature = rng.uniform(280, 320, (count, 4)).astype(dtype)
    capacity = rng.uniform(0.5, 2, (count, 4)).astype(dtype)
    fixed = rng.random((count, 4)) < 0.3
    active = rng.random((count, 2)) > 0.2
    limits = np.array([[0.07, 0.15, 0.12], [0.16, 0.08, 0.19]], dtype=dtype)
    stiffness = np.array([[4.2, 1.3, 3.5], [2.6, 3.8, 1.7]], dtype=dtype)
    fraction = rng.uniform(0, 1, (count, 2)).astype(dtype)
    history = rng.uniform(0, 0.2, (count, 2, 3)).astype(dtype)
    history[..., 2] -= 0.1
    permanent = history.astype(np.float64)
    result = cloth_plastic_heat(reference[faces], position, faces, temperature, capacity, stiffness,
                                limits, fraction, history, active, fixed)
    assert_array_equal(history, permanent)
    assert_array_equal(result.valid, active)
    assert result.valid.dtype == np.bool_
    strain = np.zeros_like(permanent)
    elastic = np.zeros_like(permanent)
    energy = np.zeros((count, 2))
    work = np.zeros_like(energy)
    eps = np.finfo(dtype).eps
    for env, face in zip(*np.nonzero(active), strict=True):
        corners = position[env, faces[face]].astype(np.float64)
        base, diagonal, side = np.diff(corners[[0, 1, 2, 0]], axis=0)
        warp = (base @ base - 4) / 8
        weft = (side @ side + diagonal @ diagonal - 10 - 4 * warp) / 16
        shear = (side @ side - diagonal @ diagonal) / 8
        strain[env, face] = [warp, weft, shear]
        for mode, total in enumerate([warp, weft, shear]):
            trial = total - permanent[env, face, mode]
            limit = float(limits[face, mode])
            modulus = float(stiffness[face, mode])
            drive = abs(trial) if mode == 2 else trial
            assert abs(drive - limit) > 16 * eps * (limit + 1)
            recoverable = trial
            if drive > limit:
                recoverable = np.copysign(limit, trial)
                permanent[env, face, mode] += trial - recoverable
                work[env, face] += 2 * modulus * limit * (drive - limit)
            elastic[env, face, mode] = recoverable
            energy[env, face] += modulus * recoverable**2
    heat = work * fraction
    nodes = heat @ np.array([[1, 1, 1, 0], [0, 1, 1, 1]]) / 3
    boundary = np.where(fixed, nodes, 0)
    warmed = temperature + (nodes - boundary) / capacity
    assert_array_equal(result.temperature[fixed], temperature[fixed])
    assert_array_equal(result.plastic_strain[~active], history[~active])
    assert_array_equal(result.node_heat[nodes == 0], 0)
    assert_array_equal(result.temperature[nodes == 0], temperature[nodes == 0])
    expected = (strain, permanent, elastic, energy, work, heat, nodes, boundary, warmed)
    maximum = 0
    for actual, target in zip(result[1:], expected, strict=True):
        assert actual.dtype == dtype and actual.shape == target.shape
        ratio = np.abs(actual.astype(np.float64) - target) / (16 * eps * (np.abs(target) + 1))
        assert np.all(ratio <= 1)
        maximum = max(maximum, ratio.max())


@pytest.mark.parametrize('name,value', [('heat_fraction', -0.1), ('heat_fraction', 1.1), ('yield_strain', -1),
                                        ('heat_capacity', -1), ('plastic_strain', [0, -1, 0]), ('stiffness', np.inf)])
def test_invalid_material(dtype, name, value):
    data = triangle(dtype)
    data[name] = value
    with pytest.raises(ValueError):
        cloth_plastic_heat(**data)


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def run(request, tmp_path_factory):
    from nki import _config

    from neuron_sim.cloth.thermal.cloth_plastic_heat import kernel
    from neuron_sim.runtime.conv import CAPACITY, Kernel
    from tests.support.kernel_contract_checks import simulator_only

    def compiled(program, *inputs):
        folder = tmp_path_factory.mktemp('cloth')
        compile_trn2 = compiled_support.namespace()['compile_trn2']
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
            neff, outputs = compile_trn2(program.function, *inputs, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        stats = resources(folder)
        assert 0 < stats['sbuf_bytes_per_partition'] <= program.sbuf_peak <= CAPACITY
        assert stats['instructions']['DMA'] == len(inputs) + len(outputs)
        return outputs

    def launch(data):
        if request.param == 'nki':
            with simulator_only():
                result = kernel.cloth_plastic_heat(**data)
        else:
            with patch.object(Kernel, 'simulate_batch', autospec=True, side_effect=compiled) as calls:
                result = kernel.cloth_plastic_heat(**data)
            assert calls.call_count == (len(data['position']) + 127) // 128
        return result

    return launch


def _check(actual, expected):
    assert actual._fields == expected._fields
    for name, value, target in zip(expected._fields, actual, expected, strict=True):
        assert value.shape == target.shape and value.dtype == target.dtype
        if name == 'valid':
            np.testing.assert_array_equal(value, target)
            continue
        reference = target.astype(np.float64)
        error = np.abs(value - reference)
        ratio = error / (16 * np.finfo(np.float32).eps * (np.abs(reference) + 1))
        assert ratio.max() <= 1, name
        np.testing.assert_array_equal(value[target == 0], 0, err_msg=name)
    held = expected.node_heat == expected.boundary_heat
    np.testing.assert_array_equal(actual.temperature[held], expected.temperature[held])
    frozen = ~expected.valid
    np.testing.assert_array_equal(actual.plastic_strain[frozen], expected.plastic_strain[frozen])


@pytest.mark.parametrize('axis', [0, 1])
def test_direction(run, axis):
    data = triangle(np.float32)
    data['position'][0, axis + 1, axis] *= 1.5
    data['heat_fraction'] = 0.25
    result = run(data)
    _check(result, numpy_ref(**data))
    np.testing.assert_array_equal(result.plastic_work, (1.5, 4.5)[axis])
    np.testing.assert_array_equal(result.plastic_strain > 0, (np.arange(3) == axis)[None, None])


@pytest.mark.parametrize('scale', [0., 0.75, 1.0625])
def test_elastic(run, scale):
    data = triangle(np.float32)
    data['position'] *= scale
    result = run(data)
    _check(result, numpy_ref(**data))
    assert result.valid.all() and result.elastic_energy.item() > 0
    np.testing.assert_array_equal(result.temperature, data['temperature'])


def test_hold_unload_reload(run):
    data = triangle(np.float32)
    reference = data.copy()
    for length, increment in ((4.5, 1.5), (4.5, 0.), (3., 0.), (6., 2.625)):
        data['position'][0, 1, 0] = length
        result = run(data)
        expected = numpy_ref(**reference)
        _check(result, expected)
        np.testing.assert_array_equal(result.plastic_work, increment)
        data.update(plastic_strain=result.plastic_strain, temperature=result.temperature)
        reference.update(plastic_strain=expected.plastic_strain, temperature=expected.temperature)


@pytest.mark.parametrize('sign', [-1, 1])
def test_reverse_shear(run, sign):
    data = triangle(np.float32)
    data['plastic_strain'] = [0.125, 0.25, -sign * 0.25]
    data['position'][0, 2, 0] = sign
    result = run(data)
    _check(result, numpy_ref(**data))
    assert result.plastic_strain[0, 0, 2] == sign * 0.375


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_shared(run, nenv):
    uv = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], np.float32)
    faces = np.array([[0, 1, 2], [1, 2, 3]])
    rng = np.random.default_rng(140)
    position = np.zeros((nenv, 4, 3), np.float32)
    position[..., :2] = uv * [1.5, 1.25]
    position[:, 3, 2] = rng.uniform(0.1, 0.6, nenv)
    data = dict(reference=uv, position=position, faces=faces,
                temperature=rng.uniform(5, 15, (nenv, 4)).astype(np.float32),
                heat_capacity=[0, 1.75, 2, 3], fixed=[False, False, True, False],
                stiffness=rng.uniform(1, 7, (nenv, 2, 3)), yield_strain=rng.uniform(0.05, 0.15, (nenv, 2, 3)),
                heat_fraction=rng.uniform(0.2, 1, (nenv, 2)), plastic_strain=rng.uniform(0, 0.1, (nenv, 2, 3)),
                active=np.arange(nenv)[:, None] % 3 != [1, 2])
    result = run(data)
    _check(result, numpy_ref(**data))
    assert result.face_heat[0].min() > 0
    np.testing.assert_array_equal(result.node_heat[:, 1], result.node_heat[:, 2])
    np.testing.assert_array_equal(result.boundary_heat[:, [0, 2]], result.node_heat[:, [0, 2]])
    assert result.node_heat[0, 1] > result.node_heat[0, [0, 3]].max()


def test_corner_uv_and_frozen_history(run):
    data = triangle(np.float32)
    data.update(faces=np.repeat(data['faces'], 3, axis=0), active=[True, True, False],
                plastic_strain=[0.25, 0.125, -0.375], heat_fraction=[0, 1, 0.5],
                reference=np.array([[[1, 1], [2, 2], [0, 2]], [[0, 0], [1, 2], [2, 4]],
                                    [[0, 0], [1, 0], [0, 1]]], np.float32))
    result = run(data)
    _check(result, numpy_ref(**data))
    np.testing.assert_array_equal(result.valid, [[True, False, False]])
    assert result.plastic_work[0, 0] > 0 and not result.node_heat.any()
