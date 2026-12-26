"""Closed-form thermal cycles and an independent force-space chain solver.

The kernel cases compare both execution levels to the reference step and check thermal history independently.
"""

import math
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.pbd.material.pbd_thermal_strain.reference import pbd_thermal_strain
from neuron_sim.pbd.material.pbd_thermal_strain.reference import pbd_thermal_strain as reference
from tests.support import compiled
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _pair(dtype):
    position = np.array([[[0, 0, 0], [2, 0, 0]]], dtype)
    return dict(timestep=.5, position=position, predicted_position=position.copy(),
                inv_mass=np.array([[0, 1]], dtype), temperature=np.full((1, 2), 20, dtype),
                original_length=np.array([[2]], dtype), rest_length=np.array([[2]], dtype),
                reference_temperature=np.array([[20]], dtype), expansion=np.array([[1 / 64]], dtype),
                compliance=np.array([[.25]], dtype), endpoints=np.array([[0, 1]]),
                valid=np.ones((1, 2), bool), constraint_valid=np.ones((1, 1), bool), iterations=4)


def _exact(actual, expected):
    assert actual.dtype == expected.dtype and actual.shape == expected.shape
    assert actual.tobytes() == expected.tobytes()


@pytest.mark.parametrize('heat', [-16, 0, 16])
@pytest.mark.parametrize('weights', [(0, 0), (0, 1), (1, 0), (1, 2)])
def test_uniform_pair(dtype, heat, weights):
    data = _pair(dtype)
    data['temperature'] += heat
    data['inv_mass'][0] = weights
    result = pbd_thermal_strain(**data)
    extension = heat / 32
    impulse = extension / (1 + sum(weights))
    displacement = np.zeros_like(data['position'])
    displacement[0, :, 0] = [-weights[0] * impulse, weights[1] * impulse]
    reaction = np.zeros_like(displacement)
    reaction[0, :, 0] = [0 if weights[0] else impulse * 4, 0 if weights[1] else -impulse * 4]
    _exact(result.effective_length, np.array([[2 + extension]], dtype))
    _exact(result.position, data['position'] + displacement)
    np.testing.assert_array_equal(result.velocity, displacement * 2)
    np.testing.assert_array_equal(result.multiplier, [[impulse]])
    np.testing.assert_array_equal(result.reaction, reaction)


@pytest.mark.parametrize('dt', [.125, 1])
def test_support_force_independent_of_step(dtype, dt):
    data = _pair(dtype)
    data['timestep'] = dt
    data['temperature'][:] = 36
    data['inv_mass'][:] = 0
    data['predicted_position'][:] = np.nan
    data['compliance'][:] = .125
    result = pbd_thermal_strain(**data)
    _exact(result.position, data['position'])
    _exact(result.velocity, np.zeros_like(data['position']))
    _exact(result.multiplier, np.array([[4 * dt**2]], dtype))
    _exact(result.reaction, np.array([[[4, 0, 0], [-4, 0, 0]]], dtype))


def test_thermal_cycle(dtype):
    data = _pair(dtype)
    data['rest_length'][:] = 2.25
    data['compliance'][:] = 0
    for heat, target in [(16, 2.75), (16, 2.75), (0, 2.25), (-8, 2), (0, 2.25)]:
        data['temperature'][:] = 20 + heat
        result = pbd_thermal_strain(**data)
        _exact(result.effective_length, np.array([[target]], dtype))
        _exact(result.rest_length, np.array([[2.25]], dtype))
        assert result.position[0, 1, 0] == target
        assert result.velocity[0, 1, 0] == (target - data['position'][0, 1, 0]) * 2
        data.update(position=result.position, predicted_position=result.position, rest_length=result.rest_length)


def test_gradient_reversed(dtype):
    data = _pair(dtype)
    data['temperature'][0] = [12, 44]
    for order in ([0, 1], [1, 0]):
        data['endpoints'][0] = order
        result = pbd_thermal_strain(**data)
        assert result.effective_length.item() == 2.25
        assert result.position[0, 1, 0] == 2.125
        assert result.reaction[0, 0, 0] == .5


def _chain(dtype, count, rounds, fixed):
    def rows(values):
        return np.repeat(np.array([values], dtype), count, axis=0)

    position = rows([[0, 0, 0], [1, .25, 0], [1.5, 1, .5], [2, .25, 1], [2.75, 0, 1]])
    offset = np.arange(count, dtype=dtype)[:, None] / 16
    return dict(timestep=.5, position=position, predicted_position=position + rows(
        [[.25, 0, 0], [0, 0, .125], [0, .125, 0], [.125, 0, 0], [0, .125, 0]]),
        inv_mass=rows([1, .5, 0 if fixed else 1, 2, 0 if fixed else .5]),
        temperature=rows([8, 24, 16, 36, 32]) + offset * rows([1, -1, 2, 0, 1]),
        original_length=rows([1, 1, 1, .75]), rest_length=rows([1.125, 1, .875, .75]),
        reference_temperature=rows([12, 18, 32, 16]), expansion=rows([.01, 0, -.005, .015]),
        compliance=rows([0, .125, .25, .0625]), endpoints=np.array([[2, 1], [1, 0], [3, 2], [3, 4]]),
        valid=np.ones((count, 5), bool), constraint_valid=np.ones((count, 4), bool), iterations=rounds)


def _reference(data, env):
    def row(name):
        return data[name][env].astype(np.float64)

    dt = data['timestep']
    mass = row('inv_mass')
    start = row('position')
    points = row('predicted_position')
    points[mass == 0] = start[mass == 0]
    edges = data['endpoints']
    temperature = row('temperature')
    midpoint = np.array([sum(temperature[pair]) / 2 for pair in edges])
    target = row('rest_length') + (midpoint - row('reference_temperature')) * row('original_length') * row('expansion')
    force = np.zeros(len(edges))
    compliance = row('compliance')
    support = np.zeros_like(points)
    terms = np.zeros_like(points)
    for _ in range(data['iterations']):
        for edge, (first, second) in enumerate(edges):
            length = math.dist(points[first], points[second])
            direction = (points[second] - points[first]) / length
            mobility = (mass[first] + mass[second]) * dt**2
            new_force = (target[edge] - length + mobility * force[edge]) / (mobility + compliance[edge])
            load = (new_force - force[edge]) * direction
            force[edge] = new_force
            for node, applied in ((first, -load), (second, load)):
                if mass[node]:
                    points[node] += dt**2 * mass[node] * applied
                else:
                    support[node] -= applied
                    terms[node] += abs(applied)
    return target, points, (points - start) / dt, force * dt**2, support, terms


@pytest.mark.parametrize(('count', 'rounds'), [(1, 0), (7, 1), (129, 5)])
@pytest.mark.parametrize('fixed', [False, True])
def test_ordered_chain(dtype, count, rounds, fixed):
    data = _chain(dtype, count, rounds, fixed)
    saved = {key: value.copy() for key, value in data.items() if isinstance(value, np.ndarray)}
    target, points, speed, multiplier, reaction, terms = map(np.stack, zip(
        *(_reference(data, env) for env in range(count)), strict=True))
    result = pbd_thermal_strain(**data)
    for key, value in saved.items():
        _exact(data[key], value)
    _exact(result.rest_length, saved['rest_length'])
    pinned = data['inv_mass'] == 0
    _exact(result.position[pinned], data['position'][pinned])
    _exact(result.velocity[pinned], np.zeros_like(points[pinned], dtype=dtype))
    _exact(result.reaction[~pinned], np.zeros_like(points[~pinned], dtype=dtype))
    _exact(result.effective_length[:, 1], saved['rest_length'][:, 1])
    if not rounds:
        _exact(result.position, points.astype(dtype))
        _exact(result.multiplier, np.zeros_like(multiplier, dtype=dtype))
        _exact(result.reaction, np.zeros_like(reaction, dtype=dtype))
    maximum = 0.
    for actual, expected in zip(result[1:], (target, points, speed, multiplier, reaction), strict=True):
        assert actual.dtype == dtype and actual.shape == expected.shape
        scale = abs(expected) + 1
        if actual is result.reaction:
            scale = max(rounds, 1) * (terms + 1)
        ratio = abs(actual - expected) / (16 * np.finfo(dtype).eps * scale)
        maximum = max(maximum, ratio.max())
        assert np.all(ratio <= 1)


@pytest.mark.parametrize('mode', ['disabled', 'padding', 'coincident', 'rigid_fixed', 'empty'])
def test_reference_no_response(dtype, mode):
    data = _pair(dtype)
    expected = data['position'].copy()
    if mode == 'disabled':
        data['constraint_valid'][:] = False
        data['temperature'][:] = np.nan
    elif mode == 'padding':
        data['valid'][0, 1] = False
        data['temperature'][0, 1] = np.nan
        data['predicted_position'][0, 1] = np.nan
        expected[0, 1] = 0
    elif mode == 'coincident':
        data['position'][:] = data['predicted_position'][:] = expected[:] = 0
    elif mode == 'rigid_fixed':
        data['inv_mass'][:] = data['compliance'][:] = 0
        data['temperature'][:] = 36
    else:
        data['endpoints'] = np.empty((0, 2), int)
        for name in ('original_length', 'rest_length', 'expansion', 'reference_temperature',
                     'compliance', 'constraint_valid'):
            data[name] = data[name][:, :0]
    result = pbd_thermal_strain(**data)
    _exact(result.position, expected)
    _exact(result.velocity, np.zeros_like(expected))
    _exact(result.reaction, np.zeros_like(expected))
    _exact(result.multiplier, np.zeros_like(data['rest_length']))
    _exact(result.effective_length, data['rest_length'] + (.5 if mode == 'rigid_fixed' else 0))


@pytest.mark.parametrize(('name', 'value'), [('original_length', 0), ('rest_length', -1), ('rest_length', np.inf),
                                           ('temperature', -44), ('temperature', -45), ('temperature', np.nan),
                                           ('expansion', np.inf), ('compliance', -.5), ('endpoints', -1),
                                           ('iterations', True), ('timestep', 0)])
def test_reject(dtype, name, value):
    data = _pair(dtype)
    if isinstance(data[name], np.ndarray):
        data[name][:] = value
        data['iterations'] = 0
    else:
        data[name] = value
    with pytest.raises(ValueError):
        pbd_thermal_strain(**data)


def _check(data, actual, expected):
    for name, result, ref in zip(expected._fields, actual, expected, strict=True):
        assert result.dtype == ref.dtype == np.float32 and result.shape == ref.shape
        error = abs(result.astype(float) - ref)
        ratio = error / (16 * np.finfo(np.float32).eps * (1 + abs(ref.astype(float))))
        assert ratio.max(initial=0) <= 1, name
    dynamic = data['valid'] & (data['inv_mass'] > 0)
    active = data['constraint_valid'] & data['valid'][:, data['endpoints']].all(axis=2)
    _exact(actual.rest_length, data['rest_length'])
    _exact(actual.effective_length[~active], expected.effective_length[~active])
    _exact(actual.multiplier[~active], expected.multiplier[~active])
    _exact(actual.position[~dynamic], expected.position[~dynamic])
    _exact(actual.velocity[~dynamic], expected.velocity[~dynamic])
    _exact(actual.reaction[dynamic], expected.reaction[dynamic])


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def run(request, tmp_path, monkeypatch):
    from nki import _config
    from neuron_sim.pbd.material.pbd_thermal_strain import kernel as thermal

    if request.param == 'trn2':
        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        compile_trn2 = compiled.namespace()['compile_trn2']
    kernel = model = None
    launches = 0

    def execute(data):
        nonlocal kernel, model, launches
        expected = reference(**data)
        topology, packed = thermal.prepare(**data)
        if kernel is None:
            model = topology
            kernel = thermal.build(model)
        assert topology == model
        assert kernel.sbuf_peak <= 212984
        batches = []
        for args in kernel.batches(packed):
            if request.param == 'nki':
                outputs = kernel.simulate_batch(*args)
            else:
                folder = tmp_path / str(launches)
                folder.mkdir()
                with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
                    neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                                 simulate_compiled=True)
                assert Path(neff).stat().st_size > 0
                assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
                stats = resources(folder)
                assert 0 < stats['sbuf_bytes_per_partition'] <= 212984
                assert stats['instructions']['DMA'] <= kernel.instructions['DMA']
            launches += 1
            assert len(outputs) == 6
            assert all(array.shape[:2] == (128, 1) for array in outputs)
            batches.append(outputs)
        assert len(batches) == (packed.nenv + 127) // 128
        actual = thermal.ThermalStep(*(np.concatenate(parts)[:packed.nenv, 0, :ref.shape[1]].reshape(ref.shape)
                                       for parts, ref in zip(zip(*batches, strict=True), expected, strict=True)))
        _check(data, actual, expected)
        return actual

    return execute


@pytest.mark.parametrize('count,rounds,fixed', [(1, 1, True), (7, 2, False), (7, 3, True), (129, 3, True)])
def test_heterogeneous_chain(run, count, rounds, fixed):
    data = _chain(np.float32, count, rounds, fixed)
    data['valid'][1::4, 3] = False
    data['constraint_valid'][2::5, 1] = False
    data['temperature'][~data['valid']] = np.nan
    data['inv_mass'][~data['valid']] = np.nan
    data['predicted_position'][data['inv_mass'] == 0] = np.nan
    data['position'][:, 2, 0] = -0. if fixed else 1.5
    run(data)


@pytest.mark.parametrize('weights,heat', [((0, 0), 16), ((1, 0), -8), ((0, 1), 8), ((1, 2), -16)])
def test_support(run, weights, heat):
    data = _pair(np.float32)
    data['iterations'] = 1
    data['inv_mass'][0] = weights
    data['temperature'][0] += [heat - 4, heat + 4]
    result = run(data)
    impulse = heat / 32 / (1 + sum(weights))
    assert result.multiplier.item() == impulse
    np.testing.assert_array_equal(result.reaction[0, :, 0],
                                  [0 if weights[0] else 4 * impulse, 0 if weights[1] else -4 * impulse])


def test_cycle(run):
    data = _pair(np.float32)
    data['iterations'] = 1
    data['rest_length'].fill(2.25)
    data['compliance'].fill(0)
    for heat, target in [(16, 2.75), (16, 2.75), (-8, 2.), (0, 2.25)]:
        data['temperature'].fill(20 + heat)
        result = run(data)
        assert result.effective_length.item() == target
        assert result.rest_length.item() == 2.25
        assert data['original_length'].item() == 2
        data.update(position=result.position, predicted_position=result.position, rest_length=result.rest_length)


def test_material_rebind(run):
    data = _pair(np.float32)
    data['iterations'] = 1
    data['temperature'][0] = [12, 44]
    assert run(data).effective_length.item() == 2.25
    data['expansion'].fill(-.03125)
    data['original_length'].fill(1.5)
    data['reference_temperature'].fill(24)
    data['compliance'].fill(.125)
    data['timestep'] = .25
    assert run(data).effective_length.item() == 1.8125


@pytest.mark.parametrize('mode', ['disabled', 'padding', 'coincident', 'rigid_fixed', 'empty', 'zero_rounds'])
def test_kernel_no_response(run, mode):
    data = _pair(np.float32)
    data['iterations'] = 1
    data['temperature'].fill(36)
    if mode == 'disabled':
        data['constraint_valid'].fill(False)
        data['temperature'].fill(np.nan)
        data['compliance'].fill(np.nan)
    elif mode == 'padding':
        data['valid'][0, 1] = False
        data['predicted_position'][0, 1] = np.nan
    elif mode == 'coincident':
        data['predicted_position'].fill(0)
        data['position'].fill(0)
    elif mode == 'rigid_fixed':
        data['inv_mass'].fill(0)
        data['compliance'].fill(0)
    elif mode == 'empty':
        data['endpoints'] = data['endpoints'][:0]
        for name in ('original_length', 'rest_length', 'reference_temperature', 'expansion',
                     'compliance', 'constraint_valid'):
            data[name] = data[name][:, :0]
    else:
        data['iterations'] = 0
    result = run(data)
    for field, expected in zip(result, reference(**data), strict=True):
        _exact(field, expected)


@pytest.mark.simulator
def test_nki_public_entry():
    from neuron_sim.pbd.material.pbd_thermal_strain import kernel as thermal

    data = _chain(np.float32, 129, 2, True)
    _check(data, thermal.pbd_thermal_strain(**data), reference(**data))
    data = _pair(np.float32)
    data['iterations'] = 0
    for value in (-44, -45, np.nan, np.inf):
        data['temperature'].fill(value)
        with pytest.raises(ValueError, match='active lengths'):
            thermal.pbd_thermal_strain(**data)
    with pytest.raises(TypeError):
        thermal.pbd_thermal_strain(**_pair(np.float64))
