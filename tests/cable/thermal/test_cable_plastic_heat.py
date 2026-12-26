"""Independent work, heat and thermal history checks for cable segments.

Replay independent cable histories through NKI and compiled trn2 programs.
"""

import math
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.cable.thermal.cable_plastic_heat.reference import run
from neuron_sim.cable.thermal.cable_plastic_heat.reference import run as reference


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def segment(dtype, length, **fields):
    position = np.array([[[0, 0, 0], [length, 0, 0]]], dtype=dtype)
    inputs = dict(reference_length=1, stiffness=4, yield_tension=2, hardening=4, plastic_stretch=0,
                  temperature=0, heat_capacity=[1, 3], heat_fraction=1, expansion=0, reference_temperature=0)
    return run(position, [[0, 1]], **(inputs | fields))


def test_loading_unloading(dtype):
    history = temperature = 0
    for length, permanent, tension, energy, work, temp in [
        (1.25, 0, 1, 0.125, 0, 0),
        (2.5, 0.5, 4, 2, 2, 0.5),
        (3, 0.75, 5, 3.125, 1.25, 0.8125),
        (3, 0.75, 5, 3.125, 0, 0.8125),
        (2.25, 0.75, 2, 0.5, 0, 0.8125),
        (1.5, 0.75, 0, 0, 0, 0.8125),
        (2.75, 0.75, 4, 2, 0, 0.8125),
        (3.5, 1, 6, 4.5, 1.5, 1.1875),
    ]:
        result = segment(dtype, length, plastic_stretch=history, temperature=temperature)
        np.testing.assert_array_equal(result.plastic_stretch, [[permanent]])
        np.testing.assert_array_equal(result.tension, [[tension]])
        np.testing.assert_array_equal(result.elastic_energy, [[energy]])
        np.testing.assert_array_equal(result.plastic_work, [[work]])
        np.testing.assert_array_equal(result.edge_heat, [[work]])
        np.testing.assert_array_equal(result.temperature, [[temp, temp]])
        history, temperature = result.plastic_stretch, result.temperature


def test_unloading_work(dtype):
    peak = segment(dtype, 2.5)
    unload = segment(dtype, 2, plastic_stretch=peak.plastic_stretch, temperature=peak.temperature,
                     extension_rate=-1, damping=0.5, dt=0.5)
    np.testing.assert_array_equal(peak.elastic_energy - unload.elastic_energy, [[(4 + 2) * 0.5 / 2]])
    np.testing.assert_array_equal(unload.viscous_work, [[0.25]])
    np.testing.assert_array_equal(unload.plastic_work, 0)
    np.testing.assert_array_equal(unload.node_heat, 0)
    np.testing.assert_array_equal(unload.temperature, peak.temperature, strict=True)


@pytest.mark.parametrize('fraction', [0, 0.25, 1])
def test_work_heat_balance(dtype, fraction):
    result = segment(dtype, 2.5, heat_fraction=fraction, damping=3, extension_rate=2, dt=0.5)
    np.testing.assert_array_equal(result.trial_tension, [[6]])
    np.testing.assert_array_equal(result.tension, [[4]])
    np.testing.assert_array_equal(result.plastic_increment, [[0.5]])
    np.testing.assert_array_equal(result.viscous_work, [[6]])
    np.testing.assert_array_equal(result.plastic_work, [[2]])
    np.testing.assert_array_equal(result.node_heat, [[0.5 * fraction, 1.5 * fraction]])
    np.testing.assert_array_equal(result.temperature @ [1, 3], [2 * fraction])
    np.testing.assert_array_equal(result.edge_heat.sum(1), result.node_heat.sum(1))


@pytest.mark.parametrize('length,params,expected', [
    (1.75, {}, (0.25, 2, 1)),
    (1, {}, (0.25, 0, 0)),
    (0, {}, (0.25, 0, 0)),
    (3, {'valid': False}, (0.25, 0, 0)),
    (3, {'stiffness': 0}, (0.25, 0, 0)),
    (3, {'yield_tension': 0, 'hardening': 0}, (2, 0, 0)),
])
def test_no_heat(dtype, length, params, expected):
    result = segment(dtype, length, plastic_stretch=0.25, damping=2, extension_rate=-1, dt=0.5,
                     temperature=[4, 8], **params)
    for actual, value in zip((result.plastic_stretch, result.tension, result.viscous_work), expected, strict=True):
        np.testing.assert_array_equal(actual, [[value]])
    for field in (result.plastic_work, result.edge_heat, result.node_heat, result.thermostat_heat):
        np.testing.assert_array_equal(field, 0)
    np.testing.assert_array_equal(result.temperature, [[4, 8]])


def test_thermal_feedback(dtype):
    first = segment(dtype, 2.5, expansion=0.25)
    np.testing.assert_array_equal(first.next_reference_length, [[1.125]])
    np.testing.assert_array_equal(first.next_rest_length, [[1.625]])
    second = segment(dtype, 2.5, expansion=0.25, temperature=first.temperature, plastic_stretch=first.plastic_stretch)
    np.testing.assert_array_equal(second.tension, [[3.5]])
    np.testing.assert_array_equal(second.plastic_work, 0)
    np.testing.assert_array_equal(second.next_rest_length, first.next_rest_length)


def test_shared_thermostat(dtype):
    position = np.array([[[0, 0, 0], [2.5, 0, 0], [0, 3.5, 0], [0, 0, 1.25], [4, 4, 4]]], dtype=dtype)
    capacity = np.array([2, 2, 6, 2, 1], dtype=dtype)
    result = run(position, [[0, 1], [2, 0], [0, 3]], 1, 4, 2, [4, 0, 0], 0, 10, capacity,
                 [1, 0.5, 1], 0.25, 10, fixed_temperature=[False, False, True, False, False])
    np.testing.assert_array_equal(result.plastic_work, [[2, 4, 0]])
    np.testing.assert_array_equal(result.node_heat, [[1.5, 1, 1.5, 0, 0]])
    np.testing.assert_array_equal(result.thermostat_heat, [[0, 0, 1.5, 0, 0]])
    np.testing.assert_array_equal(result.temperature, [[10.75, 10.5, 10, 10, 10]])
    np.testing.assert_array_equal(result.next_reference_length, [[1.15625, 1.09375, 1.09375]])
    stored = (result.temperature - 10) @ capacity
    np.testing.assert_array_equal(stored + result.thermostat_heat.sum(1), [4])


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_mixed_batch(dtype, nenv):
    rng = np.random.default_rng(4801)
    edges = np.array([[2, 1], [0, 1], [1, 3], [3, 4]])
    position = rng.uniform(-1, 1, (nenv, 5, 3)).astype(dtype)
    temperature = rng.uniform(-1, 2, (nenv, 5)).astype(dtype)
    capacity = rng.uniform(1, 3, temperature.shape).astype(dtype)
    fixed = rng.random(temperature.shape) < 0.3
    history = rng.uniform(0, 0.25, (nenv, len(edges))).astype(dtype)
    material = np.array([[0.6, 1, 0.2, 0, 0.75, 0.02], [1, 2, 0.5, 1, 1, 0.04],
                         [0.75, 1.5, 0.25, 0.5, 0.3, -0.05], [1.2, 1, 0.3, 1, 0, 0]], dtype=dtype)
    temperature.flags.writeable = history.flags.writeable = False
    result = run(position, edges, *material.T[:4], history, temperature, capacity, *material.T[4:], 0.5,
                 fixed_temperature=fixed, damping=0.5, extension_rate=-0.5, dt=0.25)
    nodal = {'temperature', 'node_heat', 'thermostat_heat'}
    expected = {name: np.zeros(temperature.shape if name in nodal else history.shape) for name in result._fields}
    near = 0
    for env, points in enumerate(position.astype(float)):
        initial = temperature[env].astype(float)
        capacities = capacity[env].astype(float)
        received = expected['node_heat'][env]
        for edge, (start, end) in enumerate(edges):
            index = (env, edge)
            original, spring, limit, slope, fraction, alpha = material[edge].tolist()
            reference = original * (1 + alpha * (initial[start] + initial[end] - 1) / 2)
            total = math.dist(points[start], points[end]) - reference
            old = float(history[index])
            trial = spring * max(0, total - old)
            threshold = limit + slope * old
            near += int(abs(trial - threshold) < 16 * np.finfo(dtype).eps * (1 + threshold))
            permanent = max(old, (spring * total - limit) / (spring + slope))
            tension = min(trial, limit + slope * permanent)
            work = tension * (permanent - old)
            expected['trial_tension'][index] = trial
            expected['yielded'][index] = trial > threshold
            expected['tension'][index] = tension
            expected['plastic_stretch'][index] = permanent
            expected['plastic_increment'][index] = permanent - old
            expected['elastic_energy'][index] = tension**2 / (2 * spring)
            expected['viscous_work'][index] = 1 / 32 if tension > 0 else 0
            expected['plastic_work'][index] = work
            expected['edge_heat'][index] = fraction * work
            for node in (start, end):
                received[node] += fraction * work * capacities[node] / (capacities[start] + capacities[end])
        removed = received * fixed[env]
        updated = initial + (received - removed) / capacities
        expected['temperature'][env] = updated
        expected['thermostat_heat'][env] = removed
        for edge, (start, end) in enumerate(edges):
            original, alpha = material[edge, [0, 5]].tolist()
            reference = original * (1 + alpha * (updated[start] + updated[end] - 1) / 2)
            expected['next_reference_length'][env, edge] = reference
            expected['next_rest_length'][env, edge] = reference + expected['plastic_stretch'][env, edge]

    assert near == 0
    np.testing.assert_array_equal(result.yielded, expected.pop('yielded').astype(bool), strict=True)
    np.testing.assert_array_equal(result.temperature[fixed], temperature[fixed], strict=True)
    for name, target in expected.items():
        actual = getattr(result, name)
        assert actual.dtype == dtype and actual.shape == target.shape
        np.testing.assert_array_equal(actual[target == 0], 0)
        ratio = abs(actual - target) / (16 * np.finfo(dtype).eps * (abs(target) + 1))
        assert ratio.max() <= 1


@pytest.mark.parametrize('fields', [{'heat_fraction': -0.1}, {'heat_fraction': 1.1}, {'heat_capacity': 0},
                                    {'temperature': np.nan}, {'expansion': -3}, {'fixed_temperature': 1}])
def test_invalid_inputs(fields):
    with pytest.raises(ValueError):
        segment(np.float64, 2.5, **fields)


def _compiled(inputs, folder):
    from neuron_sim.cable.thermal.cable_plastic_heat import kernel as heat
    from tests.support import compiled

    position, edges = inputs['position'], inputs['edges']
    kernel = heat.build(edges, position.shape[1])
    data = heat._pack(position, len(edges), inputs)
    chunks = []
    for index, args in enumerate(kernel.batches(data)):
        artifacts = folder / str(index)
        artifacts.mkdir(parents=True)
        neff, outputs = compiled.compile_trn2(kernel.function, *args, artifacts_dir=str(artifacts),
                                              simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        count = min(128, len(position) - 128 * index)
        batch = []
        physical = dict(zip(kernel.output_names, outputs, strict=True))
        for name in kernel.writes:
            if name not in physical:
                assert getattr(data, name).size == 0
                batch.append(getattr(data, name)[:count])
                continue
            array = physical[name]
            assert array.shape == (128, 1, getattr(data, name).shape[1], 1)
            assert array.dtype == (np.int32 if name == 'yielded' else np.float32)
            values = array[:, 0, :, 0]
            if name == 'yielded':
                assert ((values == 0) | (values == 1)).all()
                values = values.astype(bool)
            first = chunks[0][len(batch)][0] if chunks else values[0]
            np.testing.assert_array_equal(values[count:], np.broadcast_to(first, values[count:].shape))
            batch.append(values[:count])
        chunks.append(batch)
    return heat.CablePlasticHeat(*(np.concatenate(parts) for parts in zip(*chunks, strict=True)))


def _check(actual, expected):
    assert actual._fields == expected._fields
    worst = (0., '')
    for name, got, want in zip(expected._fields, actual, expected, strict=True):
        assert got.dtype == want.dtype and got.shape == want.shape
        if name == 'yielded' or not want.size:
            np.testing.assert_array_equal(got, want)
            continue
        assert np.isfinite(got).all()
        target = want.astype(np.float64)
        ratio = np.abs(got - target) / ((np.abs(target) + 1) * 16 * np.finfo(np.float32).eps)
        assert ratio.max() <= 1, (name, ratio.max(), np.unravel_index(ratio.argmax(), ratio.shape))
        worst = max(worst, (float(ratio.max()), name))
        np.testing.assert_array_equal(got[want == 0], want[want == 0], err_msg=name)


def _inputs(case, nenv):
    position = np.zeros((nenv, 2, 3), np.float32)
    position[:, 1, 0] = 2.5
    inputs = dict(position=position, edges=np.array([[0, 1]]), reference_length=1, stiffness=4, yield_tension=2,
                  hardening=4, plastic_stretch=0, temperature=0, heat_capacity=[1, 3], heat_fraction=0.8,
                  expansion=0.125, reference_temperature=0, fixed_temperature=False, valid=True,
                  damping=0.5, extension_rate=-2, dt=0.25)
    if case == 'elastic':
        position[:, 1, 0] = 1.375
    elif case == 'slack':
        position[:, 1, 0] = np.linspace(0, 1.25, nenv)
        inputs.update(plastic_stretch=0.5, temperature=2.)
    elif case == 'isolated':
        inputs.update(edges=np.empty((0, 2), int), temperature=[-2., 3.])
    elif case == 'no_conversion':
        inputs.update(heat_fraction=0, plastic_stretch=0.125)
    elif case == 'thermostats':
        inputs.update(fixed_temperature=True, temperature=[0.5, 1.25], heat_fraction=1)
    elif case == 'parallel':
        inputs.update(edges=np.array([[0, 1], [0, 1], [1, 0], [1, 1]]), heat_fraction=[0, 0.5, 1, 1],
                      stiffness=[1, 3, 4, 5], hardening=[3, 2, 1, 0], temperature=[-1, 2])
    elif case == 'disabled':
        inputs.update(valid=[[False], [True], [True]], stiffness=[[4], [0], [4]],
                      hardening=0, yield_tension=[[2], [2], [0]], plastic_stretch=0.125)
    elif case == 'mixed':
        nodes = np.array([[0, 0, 0], [2, 0, 0], [2, 1.5, 0], [2, 1.5, 2], [0, 0, 0]], np.float32)
        inputs.update(position=np.tile(nodes, (nenv, 1, 1)), edges=np.array([[0, 1], [1, 2], [3, 1], [1, 0]]),
                      reference_length=[1, 1.25, 1, 0.75], stiffness=[4, 5, 3, 2], yield_tension=[1, 3, 1, 0.5],
                      hardening=[0, 1, 2, 2], plastic_stretch=[0.125, 0, 0.25, 0], heat_capacity=[1, 3, 2, 4, 1],
                      temperature=[2, 1, 3, 0, 5], reference_temperature=[1, 1, 1, 1, 1],
                      heat_fraction=[1, 0, 0.5, 0.75], fixed_temperature=[False, True, False, False, False])
    elif case == 'tail':
        rng = np.random.default_rng(148)
        position[:, 1] = rng.uniform(0.25, 1.5, (nenv, 3))
        position[-1, 1] = [2.75, 0, 0]
        inputs.update(plastic_stretch=rng.uniform(0, 0.25, (nenv, 1)), stiffness=rng.uniform(1, 4, (nenv, 1)),
                      heat_capacity=rng.uniform(1, 3, (nenv, 2)), yield_tension=0.5,
                      valid=np.arange(nenv)[:, None] != 0)
    return inputs


@pytest.fixture(params=['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def execute(request, monkeypatch):
    from neuron_sim.cable.thermal.cable_plastic_heat import kernel as heat

    if request.param == 'nki':
        return lambda inputs, folder: heat.run(**inputs)
    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    return _compiled


@pytest.mark.simulator
@pytest.mark.parametrize(('case', 'nenv'), [('elastic', 1), ('slack', 7), ('disabled', 3), ('mixed', 7),
                                          ('tail', 129), ('load_unload', 1), ('three_steps', 7), ('isolated', 1),
                                          ('no_conversion', 1), ('thermostats', 1), ('parallel', 7)])
def test_feedback(execute, case, nenv, tmp_path):
    inputs = _inputs(case, nenv)
    reference_inputs = inputs.copy()
    sequence = {'load_unload': [2.5, 2.], 'three_steps': [2.5, 3.25, 2.75]}.get(case, [None])
    for step, length in enumerate(sequence):
        if length is not None:
            inputs['position'][:, 1, 0] = length
        old = {name: np.copy(inputs[name]) for name in ('plastic_stretch', 'temperature')}
        expected = reference(**reference_inputs)
        limit = np.asarray(reference_inputs['yield_tension'], np.float32) + np.asarray(reference_inputs['hardening'], np.float32) * (
            np.asarray(reference_inputs['plastic_stretch'], np.float32))
        near = np.abs(expected.trial_tension - limit) < 16 * np.finfo(np.float32).eps * (np.abs(limit) + 1)
        assert not near.any()
        actual = execute(inputs, tmp_path / str(step))
        _check(actual, expected)
        if step:
            _check(actual, reference(**inputs))
        unchanged = {'plastic_stretch': ~expected.yielded,
                     'temperature': inputs['fixed_temperature'] | (expected.node_heat == 0)}
        for name, saved in old.items():
            np.testing.assert_array_equal(inputs[name], saved)
            assert not np.shares_memory(getattr(actual, name), inputs[name])
            mask = unchanged[name]
            previous = np.broadcast_to(saved.astype(np.float32), mask.shape)
            np.testing.assert_array_equal(getattr(actual, name)[mask].view(np.uint32), previous[mask].view(np.uint32))
            inputs[name] = getattr(actual, name)
            reference_inputs[name] = getattr(expected, name)
        if case == 'load_unload' and step:
            assert (actual.elastic_energy > 0).all() and not actual.edge_heat.any()
        if case == 'tail':
            assert actual.edge_heat[-1, 0] > 0 == actual.edge_heat[0, 0]


@pytest.mark.simulator
def test_reject_elastic_heat(execute, monkeypatch, tmp_path):
    from neuron_sim.cable.thermal.cable_plastic_heat import kernel as heat

    mechanics = heat._mechanics

    def contaminated(cx, endpoints, reference_length):
        mechanics(cx, endpoints, reference_length)
        fields = cx.fields
        cx.issue('add', fields['edge_heat'], fields['edge_heat'], fields['elastic_energy'])

    monkeypatch.setattr(heat, '_mechanics', contaminated)
    inputs = _inputs('elastic', 1)
    wrong = execute(inputs, tmp_path)
    with pytest.raises(AssertionError, match='edge_heat'):
        _check(wrong, reference(**inputs))
