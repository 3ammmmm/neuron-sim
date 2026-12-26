"""Closed forms and independent edge-midpoint quadrature for cloth convection.

Run the same runtime boundary cases through NKI and compiled trn2 instructions.
"""

from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.cloth.thermal.cloth_forced_convection.reference import cloth_forced_convection
from neuron_sim.cloth.thermal.cloth_forced_convection.reference import cloth_forced_convection as numpy_ref
from tests.support import compiled as compiled_support


@pytest.fixture(params=[np.float32, np.float64])
def triangle(request):
    dtype = request.param
    return dict(
        position=np.array([[[0, 0, 0], [4, 0, 0], [0, 3, 0]]], dtype=dtype),
        velocity=np.array([[[3, 0, 0], [0, 6, 0], [0, 0, -3]]], dtype=dtype),
        faces=np.array([[0, 1, 2]]), temperature=np.full((1, 3), 20, dtype=dtype),
        heat_capacity=[2, 4, 8], wind=[[4, 6, -1], [1, 2, 1]], ambient=[30, 17],
        still_coeff=[1, 0], speed_coeff=[1, 2], dt=0.25,
    )


def test_two_reservoirs(triangle):
    result = cloth_forced_convection(**triangle)
    assert_array_equal(result.area, [[6]])
    assert_array_equal(result.normal, [[[0, 0, 1]]])
    assert_array_equal(result.valid, [[True]])
    assert_array_equal(result.relative_wind, [[[[3, 4, 0], [0, 0, 2]]]])
    assert_array_equal(result.speed, [[[5, 2]]])
    assert_array_equal(result.coefficient, [[[6, 4]]])
    assert_array_equal(result.side_power, [[[360, -72]]])
    assert_array_equal(result.node_power, [[96, 96, 96]])
    assert_array_equal(result.temperature, [[32, 26, 23]])
    assert_array_equal(result.air_heat, [[-90, 18]])
    assert_array_equal(result.thermostat_heat, [0])
    assert_array_equal(triangle['temperature'], 20)


@pytest.mark.parametrize('scale', [0.5, 1, 2])
def test_uniform_wind_reversed_deformed_face(triangle, scale):
    triangle['position'][0, 1, 0] *= scale
    triangle.update(faces=np.array([[0, 2, 1]]), wind=[1, 2, -5], ambient=14, still_coeff=0, speed_coeff=1)
    result = cloth_forced_convection(**triangle)
    assert_array_equal(result.normal, [[[0, 0, -1]]])
    assert_array_equal(result.area, [[6 * scale]])
    assert_array_equal(result.side_power, [[[-144 * scale, -144 * scale]]])
    assert_array_equal(result.temperature, 20 - scale * np.array([[12, 6, 3]]))


def test_swap_world_sides(triangle):
    triangle['faces'] = np.array([[1, 0, 2]])
    for name in ('wind', 'ambient', 'still_coeff', 'speed_coeff'):
        triangle[name] = triangle[name][::-1]
    result = cloth_forced_convection(**triangle)
    assert_array_equal(result.side_power, [[[-72, 360]]])
    assert_array_equal(result.air_heat, [[18, -90]])
    assert_array_equal(result.temperature, [[32, 26, 23]])


@pytest.mark.parametrize('wind', [[0, 0, 0], [0.1, -0.2, 0.7]])
@pytest.mark.parametrize('still', [0, 2])
def test_comoving(triangle, wind, still):
    triangle['velocity'][:] = wind
    triangle.update(wind=wind, still_coeff=[still, 0])
    result = cloth_forced_convection(**triangle)
    assert_array_equal(result.relative_wind, 0)
    assert_array_equal(result.speed, 0)
    assert_array_equal(result.side_power, [[[60 * still, 0]]])
    assert_array_equal(result.temperature, 20 + still * np.array([[2.5, 1.25, 0.625]]))


def test_moving_through_still_air(triangle):
    triangle['velocity'][:] = [0, 0, 3]
    triangle.update(wind=[0, 0, 0], speed_coeff=[0, 2], still_coeff=0)
    result = cloth_forced_convection(**triangle)
    assert_array_equal(result.side_power, [[[0, -108]]])
    assert_array_equal(result.air_heat, [[0, 27]])
    assert_array_equal(result.node_power, -36)


def test_zero_net_flux_with_gradient(triangle):
    triangle['temperature'][0] = [14, 20, 26]
    triangle.update(ambient=20, still_coeff=[2, 0], speed_coeff=0)
    result = cloth_forced_convection(**triangle)
    assert_array_equal(result.side_power, 0)
    assert_array_equal(result.node_power, [[6, 0, -6]])
    assert_array_equal(result.temperature, [[14.75, 20, 25.8125]])


@pytest.mark.parametrize('fixed', [[True, False, True], [True, True, True]])
def test_thermostat(triangle, fixed):
    triangle.update(fixed=fixed, heat_capacity=np.where(fixed, 0, 4))
    with np.errstate(all='raise'):
        result = cloth_forced_convection(**triangle)
    assert_array_equal(result.temperature, np.where([fixed], 20, 26))
    assert_array_equal(result.fixed_power, np.where([fixed], -96, 0))
    assert_array_equal(result.thermostat_heat, [24 * sum(fixed)])
    assert_array_equal(result.air_heat, [[-90, 18]])


def test_zero_step(triangle):
    triangle['dt'] = 0
    result = cloth_forced_convection(**triangle)
    assert_array_equal(result.node_power, 96)
    assert_array_equal(result.air_heat, 0)
    assert_array_equal(result.temperature, triangle['temperature'])


@pytest.mark.parametrize('last', [[0, 0, 0], [-2, 0, 0]])
def test_collapsed(triangle, last):
    triangle['position'][0, 2] = last
    with np.errstate(all='raise'):
        result = cloth_forced_convection(**triangle)
    assert_array_equal(result.valid, False)
    for name, value in result._asdict().items():
        assert_array_equal(value, triangle['temperature'] if name == 'temperature' else 0)


def test_mixed_faces(triangle):
    triangle['faces'] = np.array([[0, 1, 1], [0, 1, 2]])
    result = cloth_forced_convection(**triangle)
    assert_array_equal(result.valid, [[False, True]])
    assert_array_equal(result.side_power, [[[0, 0], [360, -72]]])
    assert_array_equal(result.temperature, [[32, 26, 23]])
    assert_array_equal(result.air_heat, [[-90, 18]])


@pytest.mark.parametrize('name, value', [
    ('heat_capacity', [1, 0, 2]), ('still_coeff', -1), ('speed_coeff', [1, -1]),
    ('dt', -0.1), ('wind', [0, 1]), ('ambient', np.inf),
])
def test_invalid_inputs(triangle, name, value):
    triangle[name] = value
    with pytest.raises(ValueError):
        cloth_forced_convection(**triangle)


@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_shared_patch(dtype, nenv):
    rng = np.random.default_rng(340)

    def sample(low, high, *shape):
        return rng.uniform(low, high, (nenv, *shape)).astype(dtype)

    faces = np.array([[0, 1, 2], [2, 1, 3]])
    base = np.array([[0, 0, 0], [2, 0, 1], [0, 3, 0], [2, 3, -1], [5, 5, 5]], dtype=dtype)
    position = base + sample(-0.2, 0.2, 5, 3)
    velocity = sample(-1, 1, 5, 3)
    temperature = sample(15, 25, 5)
    capacity = sample(2, 7, 5)
    wind = sample(-3, 3, 2, 2, 3)
    ambient = sample(30, 40, 2, 2)
    ambient[..., 1] -= 30
    still = sample(0, 2, 2, 2)
    slope = sample(0, 1, 2, 2)
    fixed = rng.random((nenv, 5)) < 0.3
    fixed[:, 1] = np.arange(nenv) % 2 == 0
    dt = sample(0.01, 0.1)
    original = temperature.copy()
    result = cloth_forced_convection(
        position, velocity, faces, temperature, capacity, wind, ambient, still, slope, dt, fixed,
    )
    assert_array_equal(temperature, original)
    assert_array_equal(result.valid, np.ones((nenv, 2), dtype=bool), strict=True)
    assert_array_equal(result.temperature[fixed], original[fixed], strict=True)
    assert_array_equal(result.temperature[:, 4], original[:, 4], strict=True)
    assert_array_equal(result.fixed_power[~fixed], 0)
    assert_array_equal(result.node_power[:, 4], 0)

    def check(name, actual, expected, scale=None):
        assert actual.dtype == dtype and actual.shape == expected.shape
        bound = 16 * np.finfo(dtype).eps * (1 + (np.abs(expected) if scale is None else scale))
        ratio = np.max(np.abs(actual.astype(float) - expected) / bound)
        assert ratio <= 1, (name, ratio)

    midpoint = (1 - np.eye(3)) / 2
    node = np.zeros((nenv, 5))
    magnitude = np.zeros_like(node)
    air = np.zeros((nenv, 2))
    for index, vertices in enumerate(faces):
        start, first, second = position[:, vertices].astype(float).transpose(1, 0, 2)
        edge = first - start
        axis = edge / np.linalg.norm(edge, axis=1, keepdims=True)
        offset = second - start
        height = offset - axis * (offset * axis).sum(axis=1, keepdims=True)
        area = np.linalg.norm(edge, axis=1) * np.linalg.norm(height, axis=1) / 2
        normal = np.cross(axis, height / np.linalg.norm(height, axis=1, keepdims=True))
        check('area', result.area[:, index], area)
        check('normal', result.normal[:, index], normal)
        center = velocity[:, vertices].astype(float).mean(axis=1)
        relative = wind[:, index].astype(float) - center[:, None]
        speed = np.linalg.norm(relative, axis=-1)
        coeff = still[:, index] + slope[:, index] * speed
        check('relative', result.relative_wind[:, index], relative)
        check('speed', result.speed[:, index], speed)
        check('coefficient', result.coefficient[:, index], coeff)
        mid_temperature = original[:, vertices] @ midpoint
        flux = coeff[..., None] * (ambient[:, index, :, None] - mid_temperature[:, None])
        power = flux.mean(axis=-1) * area[:, None]
        check('side', result.side_power[:, index], power)
        air -= dt[:, None] * power
        loads = (flux @ midpoint) * area[:, None, None] / 3
        node[:, vertices] += loads.sum(axis=1)
        magnitude[:, vertices] += np.abs(loads).sum(axis=1)

    reaction = np.where(fixed, -node, 0)
    thermostat = -dt * reaction.sum(axis=1)
    expected = original + dt[:, None] * (node + reaction) / capacity
    check('node', result.node_power, node, magnitude)
    check('reaction', result.fixed_power, reaction, np.where(fixed, magnitude, 0))
    check('temperature', result.temperature, expected)
    check('air', result.air_heat, air)
    check('thermostat', result.thermostat_heat, thermostat, dt * np.where(fixed, magnitude, 0).sum(axis=1))
    stored = ((result.temperature.astype(float) - original) * capacity).sum(axis=1)
    balance = stored + result.air_heat.astype(float).sum(axis=1) + result.thermostat_heat
    scale = ((np.abs(expected) + original) * capacity).sum(axis=1) + np.abs(air).sum(axis=1) + np.abs(thermostat)
    check('balance', balance.astype(dtype), np.zeros(nenv), scale)


CASES = ('closed', 'reverse', 'comoving', 'still', 'insulated', 'gradient', 'fixed', 'clamped',
         'zero_step', 'collapsed', 'mixed', 'winding', 'shared', 'deformed', 'tail', 'grouped', 'empty')


def _patch(nenv):
    rng = np.random.default_rng(134)

    def sample(low, high, *shape):
        return rng.uniform(low, high, (nenv, *shape)).astype(np.float32)

    base = np.array([[0, 0, 0], [2, 0, 1], [0, 3, 0], [2, 3, -1], [5, 5, 5]], np.float32)
    fixed = sample(0, 1, 5) < 0.3
    return dict(position=base + sample(-0.25, 0.25, 5, 3), velocity=sample(-1, 1, 5, 3),
                faces=np.array([[0, 1, 2], [2, 1, 3]]), temperature=sample(15, 25, 5),
                heat_capacity=np.where(fixed, 0, sample(2, 7, 5)), wind=sample(-3, 3, 2, 2, 3),
                ambient=sample(30, 40, 2, 2) - np.array([0, 30], np.float32),
                still_coeff=sample(0, 2, 2, 2), speed_coeff=sample(0, 1, 2, 2),
                dt=sample(0.01, 0.1), fixed=fixed)


def _case(name):
    sizes = {'shared': 1, 'deformed': 7, 'tail': 129, 'grouped': 257}
    if name in sizes:
        return _patch(sizes[name])
    data = dict(position=np.array([[[0, 0, 0], [4, 0, 0], [0, 3, 0]]], np.float32),
                velocity=np.array([[[3, 0, 0], [0, 6, 0], [0, 0, -3]]], np.float32),
                faces=np.array([[0, 1, 2]]), temperature=np.full((1, 3), 20, np.float32),
                heat_capacity=[2, 4, 8], wind=np.array([[4, 6, -1], [1, 2, 1]], np.float32),
                ambient=[30, 17], still_coeff=[1, 0], speed_coeff=[1, 2], dt=0.25)
    if name == 'reverse':
        data['wind'] *= -1
    elif name in ('comoving', 'still'):
        data['velocity'][:] = [0.1, -0.2, 0.7]
        data.update(wind=[0.1, -0.2, 0.7], still_coeff=0 if name == 'comoving' else [2, 0])
    elif name == 'insulated':
        data.update(speed_coeff=[0, 2], still_coeff=0)
    elif name == 'gradient':
        data['temperature'][0] = [14, 20, 26]
        data.update(ambient=20, still_coeff=[2, 0], speed_coeff=0)
    elif name in ('fixed', 'clamped'):
        fixed = np.array([True, name == 'clamped', True])
        data.update(fixed=fixed, heat_capacity=np.where(fixed, 0, 4))
    elif name == 'zero_step':
        data['dt'] = 0
    elif name == 'collapsed':
        data['position'][0, 2] = [-2, 0, 0]
    elif name == 'mixed':
        data['faces'] = np.array([[0, 1, 1], [0, 1, 2]])
    elif name == 'empty':
        data['faces'] = np.empty((0, 3), np.int32)
    elif name == 'winding':
        data['faces'] = np.array([[1, 0, 2]])
        for field in ('wind', 'ambient', 'still_coeff', 'speed_coeff'):
            data[field] = data[field][::-1]
    return data


def _scales(data, ref):
    faces = data['faces']
    ambient = np.broadcast_to(np.asarray(data['ambient'], np.float32), ref.coefficient.shape)
    delta = ambient[..., None] - data['temperature'][:, faces][:, :, None]
    corners = (ref.area[..., None] * ref.coefficient)[..., None] * (delta + delta.sum(-1, keepdims=True)) / 12
    nodes = np.zeros_like(ref.node_power, dtype=np.float64)
    np.add.at(nodes, (slice(None), faces), np.abs(corners.astype(np.float64)).sum(axis=2))
    dt = np.broadcast_to(data['dt'], ref.thermostat_heat.shape)
    old = data['temperature'].astype(np.float64)
    return dict(side_power=np.abs(corners.astype(np.float64)).sum(-1), node_power=nodes, fixed_power=nodes,
                temperature=np.abs(old) + np.abs(ref.temperature - old),
                air_heat=dt[:, None] * np.abs(ref.side_power.astype(np.float64)).sum(1),
                thermostat_heat=dt * np.abs(ref.fixed_power.astype(np.float64)).sum(1))


def _check(name, data, result):
    ref = numpy_ref(**data)
    scales = _scales(data, ref)
    assert result._fields == ref._fields
    worst = (0., '', 0)
    for field, actual, expected in zip(ref._fields, result, ref, strict=True):
        assert actual.shape == expected.shape and actual.dtype == expected.dtype
        if field == 'valid' or not actual.size:
            np.testing.assert_array_equal(actual, expected)
            continue
        assert np.isfinite(actual).all(), field
        scale = scales.get(field, np.abs(expected.astype(np.float64)))
        ratio = np.abs(actual.astype(np.float64) - expected) / (16 * np.finfo(np.float32).eps * (1 + scale))
        index = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio[index] <= 1, (field, index, actual[index], expected[index], ratio[index])
        worst = max(worst, (float(ratio[index]), field, int(index[0])))
        if field in ('area', 'normal', 'relative_wind', 'speed', 'coefficient', 'side_power'):
            np.testing.assert_array_equal(actual[~ref.valid], 0)
    unchanged = np.broadcast_to(data.get('fixed', False), ref.temperature.shape) | (ref.node_power == 0)
    unchanged |= np.asarray(data['dt']).reshape(-1, 1) == 0
    np.testing.assert_array_equal(result.temperature[unchanged].view('u4'), data['temperature'][unchanged].view('u4'))
    np.testing.assert_array_equal(result.fixed_power[ref.fixed_power == 0], 0)
    np.testing.assert_array_equal(result.side_power[ref.coefficient == 0], 0)
    if name == 'closed':
        np.testing.assert_array_equal(ref.side_power, [[[360, -72]]])
        np.testing.assert_array_equal(ref.temperature, [[32, 26, 23]])
    if name == 'gradient':
        np.testing.assert_array_equal(ref.node_power, [[6, 0, -6]])


@pytest.mark.simulator
@pytest.mark.parametrize('name', CASES)
def test_nki(name):
    from neuron_sim.cloth.thermal.cloth_forced_convection import kernel
    from tests.support.kernel_contract_checks import simulator_only

    data = _case(name)
    with simulator_only():
        result = kernel.cloth_forced_convection(**data, G=2 if name == 'grouped' else 1)
    _check(name, data, result)


@pytest.mark.compiled
@pytest.mark.parametrize('name', CASES)
def test_trn2(name, tmp_path, monkeypatch):
    from neuron_sim.cloth.thermal.cloth_forced_convection import kernel

    compile_trn2 = compiled_support.namespace()['compile_trn2']
    launches = []

    def compiled(program, *args):
        folder = tmp_path / str(len(launches))
        folder.mkdir()
        neff, outputs = compile_trn2(program.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        assert program.instructions['DMA'] == len(args) + len(outputs) == 22
        assert program.instructions['Vector'] > 0 and 0 < program.sbuf_peak <= 212984
        assert np.isin(outputs[2], [0, 1]).all()
        launches.append(neff)
        return outputs

    monkeypatch.setattr(kernel.Kernel, 'simulate_batch', compiled)
    data = _case(name)
    result = kernel.cloth_forced_convection(**data, G=2 if name == 'grouped' else 1)
    assert len(launches) == (2 if name in ('tail', 'grouped') else 1)
    _check(name, data, result)
