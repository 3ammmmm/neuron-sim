"""Closed forms and independent Simpson integration for cable convection.

Float32 cable convection on NKI and the trn2 compiler simulator.
"""

import math
from math import pi
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.cable.thermal.cable_convection import reference as numpy_ref
from neuron_sim.cable.thermal.cable_convection.reference import run

_REFERENCE = numpy_ref.run


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def check(actual, reference, dtype, scale=None):
    assert actual.dtype == dtype
    reference = np.asarray(reference, dtype=np.float64)
    assert actual.shape == reference.shape
    if scale is None:
        scale = np.abs(reference)
    bound = 16 * float(np.finfo(dtype).eps) * (1 + scale)
    ratio = np.max(np.abs(actual.astype(float) - reference) / bound)
    assert ratio <= 1


@pytest.mark.parametrize('relative, axial, transverse', [
    ([0, 0, 0], 0, 0), ([3, 0, 0], 3, 0), ([0, 3, -4], 0, 5),
    ([2, -3, 4], 2, 5), ([-2, 3, -4], 2, 5),
])
def test_uniform_relative_motion(dtype, relative, axial, transverse):
    position = np.array([[[0, 0, 0], [4, 0, 0]]], dtype=dtype)
    temperature = np.full((1, 2), 30, dtype=dtype)
    for flow in ([0, 0, 0], [7, -6, 2]):
        velocity = np.full_like(position, relative) + np.array(flow, dtype=dtype)
        result = run(position, velocity, np.array([[0, 1]]), flow, .25, temperature, 20, 8, 2, 5, .125)
        power = -10 * math.pi * (2 * axial + 5 * transverse)
        check(result.area, [[2 * math.pi]], dtype)
        check(result.axial_speed, [[[axial, axial]]], dtype)
        check(result.transverse_speed, [[[transverse, transverse]]], dtype)
        check(result.endpoint_power, [[[power, power]]], dtype)
        check(result.node_heat, [[power / 8] * 2], dtype)
        check(result.temperature, [[30 + power / 64] * 2], dtype)
        check(result.external_heat, [[-power / 4]], dtype)
        if not power:
            np.testing.assert_array_equal(result.temperature, temperature)
            np.testing.assert_array_equal(result.node_heat, 0)
            np.testing.assert_array_equal(result.external_heat, 0)
    np.testing.assert_array_equal(temperature, 30)


@pytest.mark.parametrize('dt, coefficient', [(0, 2), (1, 0)])
def test_no_exchange(dtype, dt, coefficient):
    position = np.array([[[0, 0, 0], [1, 0, 0]]], dtype=dtype)
    temperature = np.array([[3, 4]], dtype=dtype)
    result = run(position, position, np.array([[0, 1]]), [0, 1, 0], 1, temperature, 10, 2,
                 coefficient, coefficient, dt, fixed=True)
    for field in (result.node_heat, result.external_heat, result.boundary_heat):
        np.testing.assert_array_equal(field, 0)
    np.testing.assert_array_equal(result.temperature, temperature)
    if coefficient == 0:
        np.testing.assert_array_equal(result.endpoint_power, 0)
    else:
        assert np.all(result.endpoint_power > 0)


def test_opposite_temperature_gradients(dtype):
    position = np.array([[[0, 0, 0], [1, 0, 0]]], dtype=dtype)
    temperature = np.array([[7, 13]], dtype=dtype)
    for edges in (np.array([[0, 1]]), np.array([[1, 0]])):
        result = run(position, position * 0, edges, [0, 1, 0], .5, temperature, 10, 2, 0, 2, 1)
        check(result.node_heat, [[math.pi, -math.pi]], dtype)
        np.testing.assert_array_equal(result.external_heat, 0)
        check(result.temperature, [[7 + math.pi / 2, 13 - math.pi / 2]], dtype)


def test_shared_support_heat_balance(dtype):
    position = np.array([[[0, 0, 0], [2, 0, 0], [2, 3, 0], [5, 6, 7]]], dtype=dtype)
    temperature = np.full((1, 4), 10, dtype=dtype)
    result = run(position, position * 0, np.array([[0, 1], [2, 1]]), [1, 0, 0], [.5, .25],
                 temperature, 14, [2, 8, 0, 1], 2, 4, .25, fixed=[False, True, False, False])
    check(result.node_heat, math.pi * np.array([[2, 5, 3, 0]]), dtype)
    check(result.boundary_heat, math.pi * np.array([[0, 5, 3, 0]]), dtype)
    check(result.external_heat, math.pi * np.array([[-4, -6]]), dtype)
    check(result.temperature, [[10 + math.pi, 10, 10, 10]], dtype)
    np.testing.assert_array_equal(result.temperature[:, 1:], temperature[:, 1:])
    balance = 2 * (result.temperature[:, 0].astype(float) - 10)
    balance += result.external_heat.sum(axis=1, dtype=float) + result.boundary_heat.sum(axis=1, dtype=float)
    check(balance.astype(dtype), [0], dtype, 40 + 20 * math.pi)


def test_stretch_collapse_and_reopen(dtype):
    position = np.zeros((1, 3, 3), dtype=dtype)
    temperature = np.array([[10, 10, 40]], dtype=dtype)
    for length in (1, 0, 3, 2):
        position[0, 1, 0] = length
        with np.errstate(all='raise'):
            result = run(position, position * 0, np.array([[0, 1], [1, 2]]), [2, 0, 0], [.5, 0],
                         temperature, 20, 4, 1, 2, .125)
        np.testing.assert_array_equal(result.valid, [[length > 0, False]])
        for field in result[:5]:
            np.testing.assert_array_equal(field[~result.valid], 0)
        before = temperature.astype(float)
        heat = length * math.pi * (20 - before[0, 0]) / 8
        check(result.node_heat, [[heat, heat, 0]], dtype)
        check(result.temperature, before + np.array([[heat, heat, 0]]) / 4, dtype)
        np.testing.assert_array_equal(result.temperature[result.node_heat == 0], temperature[result.node_heat == 0])
        temperature = result.temperature


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_independent_simpson(dtype, nenv):
    rng = np.random.default_rng(4609)
    edges = np.array([[2, 1], [3, 0], [1, 3], [1, 4]])
    position, velocity, flow = rng.normal(size=(3, nenv, 5, 3)).astype(dtype)
    radius, parallel, normal = rng.uniform(.1, 1, (3, nenv, 4)).astype(dtype)
    temperature, ambient, capacity = rng.uniform(1, 5, (3, nenv, 5)).astype(dtype)
    fixed = rng.random((nenv, 5)) < .25
    dt = .03125
    result = run(position, velocity, edges, flow, radius, temperature, ambient, capacity, parallel, normal, dt, fixed)
    difference = ambient.astype(float) - temperature.astype(float)
    relative = flow.astype(float) - velocity.astype(float)
    area = np.zeros((nenv, len(edges)))
    axial, transverse, power, magnitude = np.zeros((4, nenv, len(edges), 2))
    heat, scale = np.zeros((2, nenv, 5))
    for env in range(nenv):
        for edge, nodes in enumerate(edges):
            start, end = position[env, nodes].astype(float)
            length = math.dist(start, end)
            direction = (end - start) / length
            area[env, edge] = math.tau * length * float(radius[env, edge])
            slopes = []
            for side, node in enumerate(nodes):
                motion = relative[env, node]
                projection = motion @ direction
                cross = math.hypot(*(motion - projection * direction))
                axial[env, edge, side] = abs(projection)
                transverse[env, edge, side] = cross
                slopes.append(abs(projection) * float(parallel[env, edge]) + cross * float(normal[env, edge]))
            for fraction, weight in ((0, 1), (.5, 4), (1, 1)):
                shape = np.array([1 - fraction, fraction])
                flux = (shape @ slopes) * (shape @ difference[env, nodes])
                term = area[env, edge] * weight / 6 * flux * shape
                power[env, edge] += term
                magnitude[env, edge] += abs(term)
            heat[env, nodes] += dt * power[env, edge]
            scale[env, nodes] += dt * magnitude[env, edge]
    np.testing.assert_array_equal(result.valid, True)
    check(result.area, area, dtype)
    check(result.axial_speed, axial, dtype)
    check(result.transverse_speed, transverse, dtype)
    check(result.endpoint_power, power, dtype, magnitude)
    check(result.external_heat, -dt * power.sum(axis=2), dtype, dt * magnitude.sum(axis=2))
    check(result.node_heat, heat, dtype, scale)
    check(result.boundary_heat, np.where(fixed, heat, 0), dtype, np.where(fixed, scale, 0))
    expected = temperature.astype(float) + np.where(fixed, 0, heat / capacity)
    check(result.temperature, expected, dtype)
    np.testing.assert_array_equal(result.temperature[fixed], temperature[fixed])
    np.testing.assert_array_equal(result.boundary_heat[~fixed], 0)


def _check(name, actual, expected):
    assert actual.shape == expected.shape and actual.dtype == np.float32
    reference = expected.astype(np.float64)
    bound = 16 * float(np.finfo(np.float32).eps) * (np.abs(reference) + 1)
    ratio = np.abs(actual - reference) / bound
    worst = np.unravel_index(ratio.argmax(), ratio.shape)
    assert ratio[worst] <= 1, (name, worst, actual[worst], expected[worst])


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def execute(request, monkeypatch, tmp_path):
    import nki

    from neuron_sim.cable.thermal.cable_convection import kernel as cable
    from neuron_sim.runtime.conv import Kernel

    launches = []
    simulate = nki.simulate

    def observed(function):
        launches.append(function)
        return simulate(function)

    def compiled(kernel, *args):
        from tests.support import compiled

        folder = tmp_path / str(len(launches))
        folder.mkdir()
        launches.append(kernel.function)
        neff, outputs = compiled.compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        assert outputs[0].dtype == np.int32 and np.isin(outputs[0], [0, 1]).all()
        assert all(field.dtype == np.float32 for field in outputs[1:])
        return outputs

    if request.param == 'trn2':
        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        monkeypatch.setattr(Kernel, 'simulate_batch', compiled)
    else:
        monkeypatch.setattr(nki, 'simulate', observed)
    monkeypatch.setattr(numpy_ref, 'run', lambda *args, **kwargs: pytest.fail('kernel called the reference'))

    def run(*args, **kwargs):
        expected = _REFERENCE(*args, **kwargs)
        before = len(launches)
        actual = cable.run(*args, **kwargs)
        assert len(launches) - before == (len(args[0]) + 127) // 128
        assert actual._fields == expected._fields
        np.testing.assert_array_equal(actual.valid, expected.valid, strict=True)
        for name in expected._fields[1:]:
            got, want = getattr(actual, name), getattr(expected, name)
            assert want.dtype == np.float32
            _check(name, got, want)
            np.testing.assert_array_equal(got[want == 0], want[want == 0])
        unchanged = expected.temperature == args[5]
        np.testing.assert_array_equal(actual.temperature[unchanged].view(np.uint32),
                                      expected.temperature[unchanged].view(np.uint32))
        return actual

    return run


@pytest.mark.parametrize('motion, coefficient', [([0, 0, 0], 0), ([0, 3, -4], 25), ([-3, 0, 0], 6)],
                         ids=['comoving', 'crossflow', 'axial'])
def test_uniform(execute, motion, coefficient):
    position = np.array([[[0, 0, 0], [4, 0, 0]]], np.float32)
    flow = np.array([7, -6, 2], np.float32)
    velocity = np.full_like(position, motion) + flow
    temperature = np.full((1, 2), 30, np.float32)
    result = execute(position, velocity, np.array([[0, 1]]), flow, .25, temperature, 20, 8, 2, 5, .125)
    _check('closed power', result.endpoint_power, np.full((1, 1, 2), -10 * pi * coefficient))


def test_stretch(execute):
    position = np.zeros((7, 3, 3), np.float32)
    velocity = np.zeros_like(position)
    edges = np.array([[0, 1], [1, 2]])
    temperature = np.full((7, 3), 10, np.float32)
    for lengths in (np.ones(7), np.array([0, 3, 2, .5, 1, 4, 1.5])):
        position[:, 1, 0] = lengths
        result = execute(position, velocity, edges, [2, 0, 0], [.5, 0], temperature, 20, 4, 1, 2, .125)
        _check('current area', result.area[:, 0], pi * lengths)
        _check('current heat', result.node_heat[:, 0], pi * lengths * (20 - temperature[:, 0]) / 8)
        temperature = result.temperature


@pytest.mark.parametrize('held', [False, True], ids=['shared', 'fixed'])
def test_junction(execute, held):
    position = np.array([[[0, 0, 0], [2, 0, 0], [2, 3, 0], [5, 6, 7]]], np.float32)
    temperature = np.array([[10, 10, 10, -0.]], np.float32)
    result = execute(position, np.zeros_like(position), np.array([[0, 1], [2, 1]]), [1, 0, 0], [.5, .25],
                     temperature, 14, [2, 8, 0, 1], 2, 4, .25, fixed=[False, held, False, False])
    _check('junction heat', result.node_heat, pi * np.array([[2, 5, 3, 0]]))
    _check('reservoirs', result.boundary_heat, pi * np.array([[0, 5 * held, 3, 0]]))
    _check('junction temperature', result.temperature[:, 1], np.array([10 if held else 10 + 5 * pi / 8]))


def test_mixed_tail(execute):
    rng = np.random.default_rng(146)
    position, velocity, flow = rng.standard_normal((3, 129, 6, 3), dtype=np.float32)
    edges = np.array([[3, 1], [2, 3], [3, 4], [0, 1], [1, 3]])
    temperature = rng.uniform(10, 25, (129, 6)).astype(np.float32)
    ambient = rng.uniform(15, 30, temperature.shape).astype(np.float32)
    radius, axial, transverse = rng.uniform(.05, .4, (3, 129, 5)).astype(np.float32)
    capacity = rng.uniform(.5, 5, temperature.shape).astype(np.float32)
    fixed = rng.random(temperature.shape) < .2
    position[-1, 3] = position[-1, 1]
    result = execute(position, velocity, edges, flow, radius, temperature, ambient, capacity, axial, transverse,
                     .03125, fixed=fixed)
    assert result.valid[0].all() and not result.valid[-1, [0, 4]].any()
