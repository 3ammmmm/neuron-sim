"""Closed-form thermal loads and a scalar cable network reference.

Check the same physical batches in NKI and trn2 instruction simulation.
"""

import math
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.cable.thermal.cable_thermal_strain.reference import run
from neuron_sim.cable.thermal.cable_thermal_strain.reference import run as reference


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def axial(dtype, start, end):
    return np.array([[[start, 0, 0], [end, 0, 0]]], dtype=dtype)


@pytest.mark.parametrize('length,speed,temp,previous,unilateral,thermal,rate,tension', [
    pytest.param(2.5, 1, 24, 20, True, 0.5, 1, 0, id='free-expansion'),
    pytest.param(2.5, 1, 24, 20, False, 0.5, 1, 0, id='free-bilateral'),
    pytest.param(2, 0, 24, 24, False, 0.5, 0, -2, id='compression'),
    pytest.param(2, 3, 24, 24, True, 0.5, 0, 0, id='slack-moving'),
    pytest.param(2.25, -1, 20, 20, True, 0, 0, 0, id='rapid-shortening'),
    pytest.param(2.25, -1, 20, 20, False, 0, 0, -1, id='signed-damping'),
    pytest.param(2.5, 0.25, [18, 26], [16, 24], True, 0.25, 0.5, 0.5, id='gradient'),
    pytest.param(2, 0.5, 20, 20, True, 0, 0, 1, id='just-taut'),
    pytest.param(2, 0, 16, 20, True, -0.5, -1, 4, id='cooling'),
])
def test_segment(dtype, length, speed, temp, previous, unilateral, thermal, rate, tension):
    result = run(axial(dtype, 0, length), axial(dtype, 7, speed), [[0, 1]], 2, 4, 2, 1/16,
                 temp, previous, 20, 0.5, [True, False], unilateral)
    expected = (thermal, 2 + thermal, rate, length - (2 + thermal), speed - rate, tension)
    for field, value in zip(result[:6], expected, strict=True):
        np.testing.assert_array_equal(field, np.array([[value]], dtype=dtype), strict=True)
    np.testing.assert_array_equal(result.node_force, axial(dtype, tension, -tension), strict=True)
    np.testing.assert_array_equal(result.reaction, axial(dtype, -tension, 0), strict=True)


def test_free_expansion_with_translation(dtype):
    result = run(axial(dtype, -1.25, 1.25), axial(dtype, 2, 3), [[0, 1]], 2, 4, 2, 1/16,
                 [20, 28], [18, 22], 20, 0.5, tension_only=False)
    np.testing.assert_array_equal(result.reference_length, [[2.5]])
    np.testing.assert_array_equal(result.reference_rate, [[1]])
    for field in result[3:]:
        np.testing.assert_array_equal(field, 0)


@pytest.mark.parametrize('dt,temp,reason', [(0, 20, 'positive dt'), (1, np.nan, 'finite'),
                                            (1, 4, 'reference length')])
def test_invalid_history(dtype, dt, temp, reason):
    with pytest.raises(ValueError, match=reason):
        run(axial(dtype, 0, 2), axial(dtype, 0, 0), [[0, 1]], 2, 4, 2, 1/16, temp, 20, 20, dt)


def test_fixed_history(dtype):
    previous = 20
    for current, length, rate, tension in [
        (20, 2, 0, 2), (22, 2.25, 0.5, 0), (26, 2.75, 1, 0), (18, 1.75, -2, 7), (18, 1.75, 0, 3),
    ]:
        result = run(axial(dtype, 0, 2.5), axial(dtype, 3, -4), [[1, 0]], 2, 4, 2, 1/16,
                     current, previous, 20, 0.5, fixed=True)
        np.testing.assert_array_equal(result.reference_length, [[length]])
        np.testing.assert_array_equal(result.reference_rate, [[rate]])
        np.testing.assert_array_equal(result.tension, [[tension]])
        np.testing.assert_array_equal(result.node_force, axial(dtype, tension, -tension))
        np.testing.assert_array_equal(result.reaction, axial(dtype, -tension, tension))
        previous = current


def test_coincident(dtype):
    result = run(axial(dtype, 1, 1), axial(dtype, -2, 3), [[0, 1]], 2, 4, 2, 1/16,
                 24, 20, 20, 0.5, fixed=[False, True], tension_only=False)
    np.testing.assert_array_equal(result.extension, [[-2.5]])
    np.testing.assert_array_equal(result.reference_rate, [[1]])
    for field in result[4:]:
        np.testing.assert_array_equal(field, 0)


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_reference_network(dtype, nenv):
    rng = np.random.default_rng(1709)
    edges = [(2, 3), (1, 0), (1, 2), (4, 1)]
    rest = np.array([1.25, 0.75, 1.125, 1], dtype=dtype)
    stiffness = np.array([1.5, 0.75, 0, 2], dtype=dtype)
    damping = np.array([0, 0.5, 1.25, 0.75], dtype=dtype)
    expansion = np.array([0.01, -0.015, 0.025, 0], dtype=dtype)
    unilateral = [True, False, True, False]
    shape = (nenv, 6)
    position = rng.uniform(-1, 1, (*shape, 3)).astype(dtype)
    velocity = rng.uniform(-0.5, 0.5, position.shape).astype(dtype)
    fixed = rng.random(shape) < 0.4
    baseline = np.arange(17, 23, dtype=dtype)
    current = rng.uniform(10, 30, shape).astype(dtype)
    previous = rng.uniform(10, 30, shape).astype(dtype)
    dt = rng.uniform(0.25, 1, (nenv, 1)).astype(dtype)
    actual = run(position, velocity, edges, rest, stiffness, damping, expansion, current, previous,
                 baseline, dt, fixed, unilateral)
    expected = np.zeros((6, nenv, len(edges)))
    tension_scale = np.zeros_like(expected[0])
    loads = np.zeros(position.shape)
    load_scale = np.zeros_like(loads)
    for env in range(nenv):
        for edge, (start, end) in enumerate(edges):
            delta = [float(position[env, end, axis]) - float(position[env, start, axis]) for axis in range(3)]
            length = math.hypot(*delta)
            unit = [component / length for component in delta]
            speed = 0.0
            thermal = 0.0
            rate = 0.0
            for node, sign in ((start, -1), (end, 1)):
                factor = float(rest[edge]) * float(expansion[edge]) / 2
                temp = float(current[env, node])
                thermal += factor * (temp - float(baseline[node]))
                rate += factor * (temp - float(previous[env, node])) / float(dt[env, 0])
                if not fixed[env, node]:
                    speed += sign * sum(float(velocity[env, node, axis]) * unit[axis] for axis in range(3))
            reference = float(rest[edge]) + thermal
            elastic = float(stiffness[edge]) * (length - reference)
            viscous = float(damping[edge]) * (speed - rate)
            tension = elastic + viscous
            if unilateral[edge]:
                tension = max(0, tension) if length >= reference else 0
            expected[:, env, edge] = thermal, reference, rate, length - reference, speed - rate, tension
            tension_scale[env, edge] = abs(elastic) + abs(viscous)
            for axis, direction in enumerate(unit):
                component = tension * direction
                loads[env, start, axis] += component
                loads[env, end, axis] -= component
                load_scale[env, start, axis] += abs(component)
                load_scale[env, end, axis] += abs(component)

    reaction = np.where(fixed[..., None], -loads, 0)
    scales = [*abs(expected[:5]), tension_scale, load_scale, np.where(fixed[..., None], load_scale, 0)]
    for _name, field, target, scale in zip(actual._fields, actual, (*expected, loads, reaction), scales, strict=True):
        assert field.shape == target.shape and field.dtype == dtype
        ratio = abs(field.astype(np.float64) - target) / (16 * np.finfo(dtype).eps * (1 + scale))
        assert ratio.max() <= 1
    np.testing.assert_array_equal(actual.tension[expected[5] == 0], 0)
    np.testing.assert_array_equal(actual.node_force[load_scale == 0], 0)
    np.testing.assert_array_equal(actual.reaction[~fixed], 0)
    np.testing.assert_array_equal(actual.reaction[fixed], -actual.node_force[fixed])


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('compiler', marks=pytest.mark.compiled)])
def backend(request, monkeypatch, tmp_path):
    from neuron_sim.cable.thermal.cable_thermal_strain import kernel as cable

    launches = []
    simulate = cable._conv.Kernel.simulate_batch

    def launch(kernel, *inputs):
        launches.append(kernel.segment)
        if request.param == 'nki':
            return simulate(kernel, *inputs)
        from tests.support import compiled

        folder = tmp_path / str(len(launches))
        folder.mkdir()
        neff, outputs = compiled.compile_trn2(kernel.function, *inputs, artifacts_dir=str(folder),
                                              simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        return outputs

    monkeypatch.setattr(cable._conv.Kernel, 'simulate_batch', launch)
    yield request.param
    assert launches and set(launches) == {'cable_thermal_strain'}


def _check(backend, inputs):
    from neuron_sim.cable.thermal.cable_thermal_strain import kernel as cable

    expected = reference(**inputs)
    actual = cable.run(**inputs)
    assert actual._fields == expected._fields
    position = inputs['position']
    edges = inputs['edges']
    tension_scale = (abs(expected.extension * inputs['stiffness']).astype(np.float64)
                     + abs(expected.extension_rate * inputs['damping']).astype(np.float64))
    load_scale = np.zeros_like(position, dtype=np.float64)
    for index, (left, right) in enumerate(edges):
        delta = position[:, right] - position[:, left]
        length = np.hypot.reduce(delta, axis=-1, keepdims=True)
        unit = np.divide(delta, length, out=np.zeros_like(delta), where=length > 0)
        contribution = abs(expected.tension[:, index, None] * unit)
        load_scale[:, left] += contribution
        load_scale[:, right] += contribution
    scales = dict(tension=tension_scale, node_force=load_scale, reaction=load_scale)
    for name, got, want in zip(expected._fields, actual, expected, strict=True):
        assert got.shape == want.shape and got.dtype == want.dtype == np.float32
        error = abs(got.astype(np.float64) - want)
        scale = scales.get(name, abs(want.astype(np.float64)))
        ratio = error / (16 * np.finfo(np.float32).eps * (1 + scale))
        assert ratio.max() <= 1, name
    inactive = expected.tension == 0
    np.testing.assert_array_equal(actual.tension[inactive], 0)
    np.testing.assert_array_equal(actual.reaction, np.where(inputs['fixed'][..., None], -actual.node_force, 0))
    return actual


@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('case', ['free', 'restrained', 'slack', 'shortening', 'heavy', 'taut'])
def test_axial(backend, nenv, case):
    env = np.arange(nenv, dtype=np.float32)[:, None]
    position = np.zeros((nenv, 2, 3), np.float32)
    velocity = np.zeros_like(position)
    fixed = np.broadcast_to([True, case == 'restrained'], (nenv, 2))
    velocity[:, 0, 0] = 9
    position[:, 1, 0] = 2
    previous = np.full((nenv, 2), 20, np.float32)
    changes = [4, -2, 1] if case == 'restrained' else [4]
    stiffness = (4 + env) * (2**14 if case == 'heavy' else 1)
    for change in changes:
        current = previous + np.array([change - 1, change + 1], np.float32)
        if case in ('free', 'taut'):
            position[:, 1, 0] = 2.5
            velocity[:, 1, 0] = 1 if case == 'free' else 2
        elif case == 'slack':
            velocity[:, 1, 0] = 100
        elif case == 'shortening':
            position[:, 1, 0] = 2.75
            velocity[:, 1, 0] = -100
        elif case == 'heavy':
            position[:, 1, 0] = 4 + env[:, 0] / 32
        else:
            velocity[:, 1, 0] = -7
        inputs = dict(position=position, velocity=velocity, edges=[[0, 1]], rest_length=2, stiffness=stiffness,
                      damping=2, expansion=1/16, temperature=current, previous_temperature=previous,
                      reference_temperature=20, dt=0.5, fixed=fixed, tension_only=case != 'restrained')
        result = _check(backend, inputs)
        np.testing.assert_array_equal(result.reference_rate, change / 4)
        if case in ('free', 'slack', 'shortening'):
            np.testing.assert_array_equal(result.node_force, 0)
        if case == 'taut':
            np.testing.assert_array_equal(result.tension, 2)
        previous = current


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_kernel_network(backend, nenv):
    rng = np.random.default_rng(117)
    edges = np.array([[0, 1], [1, 2], [2, 0], [2, 3]])
    position = np.tile(np.array([[0, 0, 0], [3, -2, 1], [1, 2, 3], [1, 2, 3], [0, 0, 0]], np.float32),
                       (nenv, 1, 1))
    position[:, 1] += rng.uniform(-0.25, 0.25, (nenv, 3)).astype(np.float32)
    velocity = rng.uniform(-1, 1, position.shape).astype(np.float32)
    fixed = rng.random((nenv, 5)) < 0.4
    fixed[:, 0] = True
    current, previous, baseline = rng.uniform(15, 25, (3, nenv, 5)).astype(np.float32)
    inputs = dict(position=position, velocity=velocity, edges=edges, rest_length=[1, 1.5, 2, 1],
                  stiffness=rng.uniform(1, 5, (nenv, 4)).astype(np.float32), damping=0.25,
                  expansion=[0.01, -0.02, 0, 0.015], temperature=current, previous_temperature=previous,
                  reference_temperature=baseline, dt=rng.uniform(0.1, 1, (nenv, 1)).astype(np.float32),
                  fixed=fixed, tension_only=rng.random((nenv, 4)) < 0.5)
    result = _check(backend, inputs)
    np.testing.assert_array_equal(result.extension_rate[:, -1], 0)
    np.testing.assert_array_equal(result.node_force[:, 3:], 0)
