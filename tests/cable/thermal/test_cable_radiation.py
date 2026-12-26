"""Cylinder solutions and independent Boole quadrature for cable radiation.

The same physical cases through NKI and compiled trn2 simulation.
"""

import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.cable.thermal.cable_radiation import reference as numpy_ref
from neuron_sim.cable.thermal.cable_radiation.reference import run
from tests.support import compiled

CASES = ('hot', 'cold', 'equilibrium', 'gradient', 'balanced', 'shadow', 'zero_emission',
         'zero_area', 'held', 'zero_dt', 'branch', 'tail')


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def check(actual, expected, scale=None):
    expected = np.asarray(expected, dtype=np.float64)
    assert actual.shape == expected.shape
    if scale is None:
        scale = np.abs(expected)
    bound = 16 * np.finfo(actual.dtype).eps * (scale + 1)
    ratio = np.max(np.abs(actual.astype(np.float64) - expected) / bound)
    assert ratio <= 1


def cylinder(dtype):
    return dict(position=np.array([[[0, 0, 0], [0, 3, 4]]], dtype=dtype), edges=[[0, 1]],
                radius=1/32, temperature=np.full((1, 2), 320, dtype=dtype), emissivity=0.75,
                radiation_temperature=480, visibility=1, heat_capacity=64, dt=1/8)


@pytest.mark.parametrize('ambient,epsilon,visible', [
    (480, 1, 1), (0, 0.75, 1), (250, 0.25, 0.375), (320, 1, 1), (600, 0, 1), (100, 1, 0),
])
def test_isothermal_cylinder(dtype, ambient, epsilon, visible):
    data = dict(cylinder(dtype), radiation_temperature=ambient, emissivity=epsilon, visibility=visible)
    result = run(**data)
    area = math.tau * 5 / 32
    watts = area * epsilon * visible * 5.670374419e-8 * (ambient**4 - 320**4)
    check(result.area, [[area]])
    check(result.zone_power, [[[watts]]])
    check(result.endpoint_power, [[[watts / 2] * 2]])
    check(result.node_heat, [[watts / 16] * 2])
    check(result.external_heat, [[-watts / 8]])
    check(result.temperature, [[320 + watts / 1024] * 2])
    if watts == 0:
        for field in result[1:-1]:
            np.testing.assert_array_equal(field, 0)
        np.testing.assert_array_equal(result.temperature, data['temperature'])


def verify(data):
    """Integrate absorption and emission separately at five equally spaced points."""
    result = run(**data)
    dtype = data['position'].dtype
    for field in result:
        assert field.dtype == dtype

    def rounded(name):
        return np.asarray(data[name], dtype=dtype).astype(np.float64)

    position = rounded('position')
    old = rounded('temperature')
    capacity = np.broadcast_to(rounded('heat_capacity'), old.shape)
    held = data.get('fixed', False) | (capacity == 0)
    edges = data['edges']
    nenv = len(old)
    dt = np.broadcast_to(rounded('dt'), (nenv, 1))
    ambient = np.atleast_1d(rounded('radiation_temperature'))
    ambient = np.broadcast_to(ambient, (nenv, ambient.shape[-1]))
    area = np.zeros((nenv, len(edges)))
    radius = np.broadcast_to(rounded('radius'), area.shape)
    terms = np.zeros((*area.shape, ambient.shape[1], 2, 2))
    visible = np.broadcast_to(rounded('visibility'), terms.shape[:3])
    epsilon = rounded('emissivity')
    if epsilon.ndim < 3:
        epsilon = np.broadcast_to(epsilon, area.shape)[..., None]
    exposure = visible * epsilon
    shares = np.zeros((*old.shape, 2))
    for segment, (start, end) in enumerate(edges):
        delta = position[:, start] - position[:, end]
        area[:, segment] = math.tau * radius[:, segment] * np.sqrt(np.sum(delta**2, axis=1))
        factor = 5.670374419e-8 * area[:, segment, None] * exposure[:, segment]
        for index, weight in enumerate((7, 32, 12, 32, 7)):
            shape = np.array([4 - index, index]) / 4
            kelvin = old[:, [start, end]] @ shape
            measure = factor[..., None] * shape * weight / 90
            terms[:, segment, :, :, 0] += measure * ambient[..., None]**4
            terms[:, segment, :, :, 1] -= measure * kelvin[:, None, None]**4
        for corner, node in enumerate((start, end)):
            shares[:, node] += dt * terms[:, segment, :, corner].sum(axis=1)

    check(result.area, area)
    external = -dt[..., None] * terms.sum(axis=(1, 3))
    for actual, parts in ((result.zone_power, terms.sum(axis=3)), (result.endpoint_power, terms.sum(axis=2)),
                          (result.node_heat, shares), (result.external_heat, external),
                          (result.boundary_heat, np.where(held[..., None], shares, 0))):
        check(actual, parts.sum(axis=-1), np.abs(parts).sum(axis=-1))
    expected = old.copy()
    expected[~held] += shares.sum(axis=-1)[~held] / capacity[~held]
    check(result.temperature, expected)
    np.testing.assert_array_equal(result.temperature[held], old[held])
    np.testing.assert_array_equal(result.boundary_heat[~held], 0)
    np.testing.assert_array_equal(result.boundary_heat[held], result.node_heat[held])
    scale = np.abs(shares).sum(axis=(1, 2)) + np.abs(external).sum(axis=(1, 2))
    outside = result.external_heat.sum(axis=1)
    check(result.node_heat.sum(axis=1) + outside, np.zeros(nenv), scale)
    stored = capacity.astype(dtype) * (result.temperature - data['temperature'])
    balance = stored.sum(axis=1) + result.boundary_heat.sum(axis=1) + outside
    scale += np.where(held, 0, capacity * (old + expected)).sum(axis=1)
    check(balance, np.zeros(nenv), scale)
    return result


def test_gradient_two_zones(dtype):
    data = dict(cylinder(dtype), temperature=np.array([[100, 650]], dtype=dtype),
                radiation_temperature=[750, 50], visibility=[0.25, 0.5], emissivity=[[[0.5, 1]]], fixed=[True, False])
    result = verify(data)
    assert result.external_heat[0, 0] < 0 < result.external_heat[0, 1]
    assert result.endpoint_power[0, 0, 0] > 0 > result.endpoint_power[0, 0, 1]
    verify(dict(data, edges=[[1, 0]]))


def test_balanced_zones(dtype):
    data = dict(cylinder(dtype), radiation_temperature=[640, 0], visibility=[1/16, 15/16], fixed=True)
    result = verify(data)
    assert result.external_heat[0, 0] < 0 < result.external_heat[0, 1]
    np.testing.assert_array_equal(result.temperature, data['temperature'])


@pytest.mark.parametrize('nenv', [1, 129])
def test_branch_history(dtype, nenv):
    rng = np.random.default_rng(4701)
    data = dict(position=rng.normal(size=(nenv, 6, 3)).astype(dtype), edges=[[2, 1], [4, 2], [0, 2], [1, 3]],
                temperature=rng.uniform(180, 620, (nenv, 6)).astype(dtype), heat_capacity=[80, 60, 90, 0, 50, 40],
                fixed=rng.random((nenv, 6)) < 0.25, radiation_temperature=rng.uniform(100, 720, (nenv, 3)),
                visibility=rng.uniform(0, 0.33, (nenv, 4, 3)), dt=rng.uniform(0.01, 0.08, (nenv, 1)))
    for step in range(4):
        data['radius'] = rng.uniform(0.01, 0.06, (nenv, 4))
        data['emissivity'] = rng.random((nenv, 4))
        data['position'][:, 2] += [0.125, -0.25, 0.5]
        if step == 2:
            data['visibility'][-1] = 0
        result = verify(data)
        np.testing.assert_array_equal(result.node_heat[:, 5], 0)
        if step >= 2:
            np.testing.assert_array_equal(result.node_heat[-1], 0)
            np.testing.assert_array_equal(result.external_heat[-1], 0)
        data['temperature'] = result.temperature


@pytest.mark.parametrize('radius,length', [(0, 4), (1, 0)])
def test_zero_surface(dtype, radius, length):
    data = dict(cylinder(dtype), radius=radius)
    data['position'][0, 1] = [length, 0, 0]
    result = run(**data)
    for field in result[:-1]:
        np.testing.assert_array_equal(field, 0)
    np.testing.assert_array_equal(result.temperature, data['temperature'])


@pytest.mark.parametrize('changes', [dict(radiation_temperature=-1), dict(radius=-0.01), dict(emissivity=1.01),
                                     dict(visibility=-0.1), dict(visibility=[0.7, 0.4], radiation_temperature=[0, 1]),
                                     dict(dt=np.inf), dict(radiation_temperature=0, dt=1000)])
def test_invalid_inputs(dtype, changes):
    with pytest.raises(ValueError):
        run(**dict(cylinder(dtype), **changes))


def test_negative_node_temperature(dtype):
    data = cylinder(dtype)
    data['temperature'][0, 0] = -1
    with pytest.raises(ValueError, match='nonnegative'):
        run(**data)


def _inputs(case, envs=None):
    if envs is None:
        envs = 129 if case == 'tail' else 7
    if case in ('hot', 'cold', 'equilibrium', 'balanced'):
        data = dict(position=np.array([[[0, 0, 0], [0, 3, 4]]], np.float32), edges=[[0, 1]], radius=1/32,
                    temperature=np.full((1, 2), 320, np.float32), emissivity=0.75, radiation_temperature=480,
                    visibility=1, heat_capacity=64, dt=1/8)
        if case == 'balanced':
            data.update(radiation_temperature=[640, 0], visibility=[1/16, 15/16], fixed=True)
        elif case != 'hot':
            data.update(radiation_temperature=0 if case == 'cold' else 320)
        return data
    rng = np.random.default_rng(147)
    data = dict(position=rng.normal(size=(envs, 6, 3)).astype(np.float32), edges=[[2, 1], [4, 2], [0, 2], [1, 3]],
                temperature=rng.uniform(180, 620, (envs, 6)).astype(np.float32), heat_capacity=[80, 60, 90, 0, 50, 40],
                fixed=rng.random((envs, 6)) < 0.25, radiation_temperature=rng.uniform(100, 720, (envs, 3)),
                radius=rng.uniform(0.01, 0.06, (envs, 4)), emissivity=rng.random((envs, 4, 3)),
                visibility=rng.uniform(0, 0.33, (envs, 4, 3)), dt=rng.uniform(0.01, 0.08, (envs, 1)))
    if case == 'gradient':
        data.update(edges=[[1, 0]], temperature=np.tile(np.array([650, 100], np.float32), (envs, 1)),
                    position=data['position'][:, :2], radiation_temperature=[750, 50], visibility=[0.25, 0.5],
                    radius=0.04, emissivity=[[[0.5, 1]]], fixed=[False, True], heat_capacity=64)
    elif case == 'shadow':
        data['visibility'][:, 1] = 0
        data['visibility'][-1] = 0
    elif case == 'zero_emission':
        data.update(emissivity=[0, 0.7, 0, 0])
    elif case == 'zero_area':
        data['position'][:, 1] = data['position'][:, 2]
        data['radius'][:, 2] = 0
    elif case == 'held':
        data.update(fixed=[True, False, True, False, False, False])
    elif case == 'zero_dt':
        data.update(dt=0)
    return data


def _compiled(data, folder):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.cable.thermal.cable_radiation import kernel as cable_radiation

    compiler = compiled.namespace()
    packed = cable_radiation._pack(**data)
    kernel = cable_radiation.build(packed.position.shape[1], data['edges'], packed.radiation_temperature.shape[1])
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    batches = []
    for index, args in enumerate(kernel.batches(packed)):
        artifacts = folder / str(index)
        artifacts.mkdir()
        neff, outputs = compiler['compile_trn2'](kernel.function, *args, artifacts_dir=str(artifacts),
                                                simulate_compiled=True)
        stats = compiler['instruction_counts'](artifacts)
        assert Path(neff).stat().st_size > 0 and stats['TENSOR_TENSOR'] > 0
        batches.append(outputs)
    assert len(batches) == (packed.nenv + 127) // 128
    return cable_radiation.CableRadiation(*(
        np.concatenate(parts)[:packed.nenv].reshape(getattr(packed, name).shape)
        for name, parts in zip(kernel.writes, zip(*batches, strict=True), strict=True)))


def _check(data, actual):
    expected = numpy_ref.run(**data)
    absorbed = numpy_ref.run(**dict(data, temperature=np.zeros_like(data['temperature'])))
    emitted = numpy_ref.run(**dict(data, radiation_temperature=np.zeros_like(data['radiation_temperature']),
                                   fixed=True))
    held = data.get('fixed', False) | (np.asarray(data['heat_capacity']) == 0)
    held = np.broadcast_to(held, expected.temperature.shape)
    for name, value, target in zip(expected._fields, actual, expected, strict=True):
        assert value.dtype == target.dtype == np.float32 and value.shape == target.shape
        assert np.isfinite(value).all()
        if name in ('area', 'temperature'):
            scale = np.abs(target.astype(np.float64))
        else:
            scale = np.abs(getattr(absorbed, name).astype(np.float64))
            scale += np.abs(getattr(emitted, name).astype(np.float64))
            if name == 'boundary_heat':
                scale[~held] = 0
            inactive = scale == 0
            np.testing.assert_array_equal(value[inactive].view('u4'), target[inactive].view('u4'))
        ratio = np.abs(value.astype(np.float64) - target) / (16 * np.finfo(np.float32).eps * (scale + 1))
        worst = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio[worst] <= 1, (name, worst, value[worst], target[worst])
    unchanged = held | (expected.node_heat == 0)
    np.testing.assert_array_equal(actual.temperature[unchanged].view('u4'), data['temperature'][unchanged].view('u4'))
    np.testing.assert_array_equal(actual.boundary_heat[held], actual.node_heat[held])
    np.testing.assert_array_equal(actual.boundary_heat[~held], 0)
    if data['temperature'].shape == (1, 2) and np.ndim(data['radiation_temperature']) == 0:
        watts = 5.670374419e-8 * (2 * np.pi * 5 / 32) * 0.75 * (data['radiation_temperature']**4 - 320**4)
        assert abs(float(actual.zone_power.item()) - watts) <= 16 * np.finfo(np.float32).eps * (abs(watts) + 1)


@pytest.mark.simulator
@pytest.mark.parametrize('case', CASES)
def test_nki(case):
    import nki

    from neuron_sim.cable.thermal.cable_radiation import kernel as cable_radiation

    data = _inputs(case)
    with (patch.object(nki, 'simulate', wraps=nki.simulate) as launch,
          patch.object(numpy_ref, 'run', side_effect=AssertionError)):
        actual = cable_radiation.run(**data)
        assert launch.call_count == (len(data['position']) + 127) // 128
    _check(data, actual)


@pytest.mark.compiled
@pytest.mark.parametrize('case', CASES)
def test_trn2(case, tmp_path):
    data = _inputs(case)
    _check(data, _compiled(data, tmp_path))
