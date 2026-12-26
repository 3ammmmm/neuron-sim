"""Compare the same physical batches with the reference before and after trn2 lowering."""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.cloth.thermal.cloth_evaporation.reference import cloth_evaporation
from neuron_sim.cloth.thermal.cloth_evaporation.reference import cloth_evaporation as numpy_ref
from tests.support import compiled as compiled_support


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def triangle(dtype):
    return dict(position=np.array([[[0, 0, 0], [3, 0, 0], [0, 2, 0]]], dtype),
                faces=np.array([[0, 1, 2]]), water_mass=np.full((1, 3), 4, dtype),
                temperature=np.full((1, 3), 12, dtype), heat_capacity=2, minimum_temperature=8,
                humidity=[0.5, 0], transfer=[4, 1], latent_heat=4, dt=0.5)


def test_two_sides(dtype):
    inputs = triangle(dtype)
    result = cloth_evaporation(**inputs)
    assert all(value.dtype == dtype for value in result)
    np.testing.assert_array_equal(result.area, [[3]])
    np.testing.assert_array_equal(result.requested_mass, [[[3, 1.5]]])
    np.testing.assert_array_equal(result.flux, [[[6, 3]]])
    np.testing.assert_array_equal(result.evaporated_mass, [[1.5] * 3])
    np.testing.assert_array_equal(result.water_mass, [[2.5] * 3])
    np.testing.assert_array_equal(result.temperature, [[9] * 3])
    np.testing.assert_array_equal(result.fixed_heat, 0)
    np.testing.assert_array_equal(result.environment_water, [[3, 1.5]])
    np.testing.assert_array_equal(result.environment_heat, [[12, 6]])
    np.testing.assert_array_equal(inputs['water_mass'], 4)
    np.testing.assert_array_equal(inputs['temperature'], 12)


@pytest.mark.parametrize('case', ['equal', 'supersaturated', 'disabled', 'collapsed', 'dry', 'cold', 'zero_dt'])
def test_no_exchange(dtype, case):
    inputs = triangle(dtype)
    if case == 'equal':
        inputs.update(surface_humidity=0.75, humidity=0.75)
    elif case == 'supersaturated':
        inputs.update(surface_humidity=0.25, humidity=[0.5, 1])
    elif case == 'disabled':
        inputs.update(active=False, transfer=np.nan)
    elif case == 'collapsed':
        inputs['position'][0, 2] = [2, 0, 0]
    elif case == 'dry':
        inputs['water_mass'].fill(0)
    elif case == 'cold':
        inputs['temperature'].fill(7)
    else:
        inputs.update(dt=0)
    with np.errstate(all='raise'):
        result = cloth_evaporation(**inputs)
    np.testing.assert_array_equal(result.area, 0 if case in ('disabled', 'collapsed') else 3)
    np.testing.assert_array_equal(result.requested_mass, [[[3, 1.5]]] if case in ('dry', 'cold') else 0)
    np.testing.assert_array_equal(result.temperature, inputs['temperature'])
    np.testing.assert_array_equal(result.water_mass, inputs['water_mass'])
    for value in (result.flux, result.evaporated_mass, result.fixed_heat,
                  result.environment_water, result.environment_heat):
        np.testing.assert_array_equal(value, 0)


def test_limits_and_continuation(dtype):
    inputs = triangle(dtype)
    inputs.update(heat_capacity=[2, 2, 0], fixed=[False, False, True])
    inputs['water_mass'][0, 0] = 0.25
    inputs['temperature'][0] = [12, 9, 8]
    for loss, water, temperature, gain in [
        ([0.25, 0.5, 1.5], [0, 3.5, 2.5], [11.5, 8, 8], [1.5, 0.75]),
        ([0, 0, 1.5], [0, 3.5, 1], [11.5, 8, 8], [1, 0.5]),
        ([0, 0, 1], [0, 3.5, 0], [11.5, 8, 8], [2/3, 1/3]),
        ([0, 0, 0], [0, 3.5, 0], [11.5, 8, 8], [0, 0]),
    ]:
        result = cloth_evaporation(**inputs)
        np.testing.assert_array_equal(result.evaporated_mass, [loss])
        np.testing.assert_array_equal(result.water_mass, [water])
        np.testing.assert_array_equal(result.temperature, [temperature])
        np.testing.assert_array_equal(result.fixed_heat, [[0, 0, 4 * loss[2]]])
        check(result.environment_water, [gain])
        check(result.environment_heat, 4 * np.array([gain]))
        check(result.flux, 2 * np.array([[gain]]))
        inputs.update(water_mass=result.water_mass, temperature=result.temperature)


def test_current_area(dtype):
    inputs = triangle(dtype)
    inputs.update(humidity=[1, 0], fixed=True)
    for height in [2, 6, -4]:
        inputs['position'][0, 2, 1] = height
        result = cloth_evaporation(**inputs)
        area = 1.5 * abs(height)
        np.testing.assert_array_equal(result.area, [[area]])
        np.testing.assert_array_equal(result.flux, [[[0, area]]])
        np.testing.assert_array_equal(result.water_mass, 4 - area / 6)


def check(actual, reference):
    reference = np.asarray(reference, np.float64)
    assert actual.shape == reference.shape
    bound = 16 * np.finfo(actual.dtype).eps * (1 + abs(reference))
    ratio = abs(actual.astype(np.float64) - reference) / bound
    assert ratio.max() <= 1, ratio.max()


@pytest.mark.parametrize('count', [1, 7, 129])
def test_shared_nodes(dtype, count):
    rng = np.random.default_rng(3618)

    def sample(low, high, *shape):
        return rng.uniform(low, high, (count, *shape)).astype(dtype)

    faces = np.array([[0, 1, 2], [2, 1, 3], [1, 4, 3]])
    position = np.array([[0, 0, 0], [2, 0, 0], [0, 2, 0], [2, 3, 1], [4, 2, 2], [0, 0, 1]], dtype)
    position = position + sample(-0.2, 0.2, 6, 3)
    water = sample(0.1, 1.2, 6)
    temp = sample(8, 12, 6)
    capacity = sample(0.2, 2, 6)
    humidity = sample(0.05, 0.95, 3, 2)
    rate = sample(0.5, 3, 3, 2)
    latent = sample(3, 6)
    step = sample(0.3, 0.9)
    active = np.ones((count, 3), bool)
    active[1::3, 1] = False
    fixed = np.array([False, False, True, False, False, False])
    result = cloth_evaporation(position, faces, water, temp, capacity, humidity, rate, latent, step,
                               minimum_temperature=8, active=active, fixed=fixed)
    assert all(value.dtype == dtype for value in result)
    assert np.all(result.water_mass >= 0) and np.all(result.temperature >= 8)
    np.testing.assert_array_equal(result.temperature[:, fixed], temp[:, fixed])
    np.testing.assert_array_equal(result.temperature[:, -1], temp[:, -1])
    np.testing.assert_array_equal(result.water_mass[:, -1], water[:, -1])
    np.testing.assert_array_equal(result.flux[~active], 0)
    np.testing.assert_array_equal(result.requested_mass[~active], 0)
    for env in range(count):
        coords, mass, initial, cap, ambient, coeff = [
            value[env].astype(np.float64) for value in (position, water, temp, capacity, humidity, rate)]
        duration, energy = float(step[env]), float(latent[env])
        area = np.zeros(3)
        request = np.zeros((3, 2))
        contributions = [[] for _ in mass]
        for index, (first, second, third) in enumerate(faces):
            if not active[env, index]:
                continue
            left, right = coords[second] - coords[first], coords[third] - coords[first]
            area[index] = np.sqrt((left @ left) * (right @ right) - (left @ right)**2) / 2
            for side in range(2):
                amount = area[index] * duration * coeff[index, side] * (1 - ambient[index, side])
                request[index, side] = amount
                for node in faces[index]:
                    contributions[node].append((index, side, amount / 3))
        gain = np.zeros_like(request)
        loss = np.zeros_like(mass)
        for node, terms in enumerate(contributions):
            total = sum(amount for _, _, amount in terms)
            budget = mass[node]
            if not fixed[node]:
                budget = min(budget, (initial[node] - 8) * cap[node] / energy)
            for index, side, amount in terms:
                share = min(amount, budget * amount / total)
                gain[index, side] += share
                loss[node] += share
        thermostat = fixed * loss * energy
        final = initial - (loss * energy - thermostat) / cap
        expected = (area, request, gain / duration, loss, mass - loss, final, thermostat,
                    gain.sum(axis=0), gain.sum(axis=0) * energy)
        for field, reference in zip(result, expected, strict=True):
            check(field[env], reference)


def _mesh(count):
    rng = np.random.default_rng(136)

    def sample(low, high, *tail):
        return rng.uniform(low, high, (count, *tail)).astype(np.float32)

    points = np.array([[0, 0, 0], [2, 0, 0], [0, 2, 0], [2, 3, 1], [4, 2, 2], [0, 0, 1]], np.float32)
    active = np.ones((count, 3), bool)
    active[1::3, 1] = False
    return dict(position=points + sample(-0.2, 0.2, 6, 3), faces=np.array([[0, 1, 2], [2, 1, 3], [1, 4, 3]]),
                water_mass=sample(0.1, 1.2, 6), temperature=sample(8, 12, 6), heat_capacity=sample(0.2, 2, 6),
                humidity=sample(0, 1.1, 3, 2), transfer=sample(0.5, 3, 3, 2), latent_heat=sample(3, 6),
                dt=sample(0.3, 0.9), minimum_temperature=8, surface_humidity=sample(0.7, 1, 3), active=active,
                fixed=sample(0, 1, 6) < 0.3)


def _case(case):
    if case in ('shared', 'tail', 'two_steps'):
        return _mesh(129 if case == 'tail' else 7)
    if case == 'mixed_dt':
        inputs = _mesh(7)
        inputs['dt'][::2] = 0
        return inputs
    if case == 'masked_face':
        inputs = _mesh(7)
        for name in ('surface_humidity', 'humidity', 'transfer'):
            inputs[name][~inputs['active']] = np.inf
        return inputs
    inputs = triangle(np.float32)
    if case == 'dry':
        inputs['water_mass'].fill(0)
    elif case == 'depleted':
        inputs['water_mass'][0] = [0.1, 0.2, 0.3]
    elif case == 'thermostat':
        inputs.update(heat_capacity=[0, 2, 0], fixed=[True, False, False])
        inputs['temperature'][0] = [7, 9, 12]
    elif case == 'zero_dt':
        inputs.update(dt=0)
    elif case == 'inactive':
        inputs.update(active=False, transfer=np.nan)
        inputs['position'].fill(np.nan)
    elif case == 'collapsed':
        inputs['position'][0, 2] = [1, 0, 0]
        inputs.update(humidity=np.nan, transfer=np.nan)
    elif case == 'saturated':
        inputs.update(surface_humidity=0.75, humidity=[0.75, 1.])
    elif case == 'one_side':
        inputs.update(humidity=[1.25, 0.25])
    elif case == 'cold':
        inputs['temperature'].fill(7)
    elif case == 'repeated':
        inputs.update(faces=np.array([[0, 1, 2], [2, 1, 0], [0, 1, 2]]), transfer=[[1, 4], [3, 0], [1, 2]])
        inputs['water_mass'][0] = [0.1, 2, 4]
    return inputs


def _run(level, inputs, folder):
    from neuron_sim.cloth.thermal.cloth_evaporation import kernel
    from neuron_sim.runtime.conv import Kernel
    from tests.support.kernel_contract_checks import simulator_only

    if level == 'nki':
        with simulator_only():
            return kernel.cloth_evaporation(**inputs)
    compiler = compiled_support.namespace()
    batches = []

    def compiled(program, *args):
        artifacts = folder / str(len(batches))
        artifacts.mkdir(parents=True)
        neff, outputs = compiler['compile_trn2'](program.function, *args, artifacts_dir=str(artifacts),
                                                simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        batches.append(neff)
        return outputs

    with patch.object(Kernel, 'simulate_batch', compiled):
        result = kernel.cloth_evaporation(**inputs)
    assert len(batches) == (len(inputs['position']) + 127) // 128
    return result


def _check(actual, expected, inputs):
    assert actual._fields == expected._fields
    worst = 0.
    for name in expected._fields:
        value, reference = getattr(actual, name), getattr(expected, name).astype(np.float64)
        assert value.shape == reference.shape and value.dtype == np.float32
        assert np.isfinite(value).all()
        ratio = abs(value - reference) / (16 * np.finfo(np.float32).eps * (1 + abs(reference)))
        assert ratio.max() <= 1, (name, ratio.max())
        worst = max(worst, ratio.max())
    unchanged = expected.evaporated_mass == 0
    fixed = np.broadcast_to(inputs.get('fixed', False), unchanged.shape)
    np.testing.assert_array_equal(actual.temperature[fixed | unchanged], inputs['temperature'][fixed | unchanged])
    np.testing.assert_array_equal(actual.water_mass[unchanged], inputs['water_mass'][unchanged])
    assert (actual.water_mass >= 0).all()
    for field in ('flux', 'requested_mass', 'fixed_heat', 'evaporated_mass', 'environment_water', 'environment_heat'):
        mask = getattr(expected, field) == 0
        np.testing.assert_array_equal(getattr(actual, field)[mask], 0)

    def balance(left, right):
        assert np.all(abs(left - right) <= 16 * np.finfo(np.float32).eps * (1 + abs(left) + abs(right)))

    lost = inputs['water_mass'].astype(np.float64) - actual.water_mass
    released = (inputs['temperature'].astype(np.float64) - actual.temperature) * inputs['heat_capacity']
    received = actual.environment_water.astype(np.float64)
    balance(lost, actual.evaporated_mass)
    balance(lost.sum(1), received.sum(1))
    balance(actual.flux.sum(1, dtype=np.float64) * np.asarray(inputs['dt'])[..., None], received)
    balance(received * np.asarray(inputs['latent_heat'])[..., None], actual.environment_heat)
    balance((released + actual.fixed_heat).sum(1), actual.environment_heat.sum(1, dtype=np.float64))


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case', ['two_sides', 'dry', 'depleted', 'thermostat', 'zero_dt', 'inactive', 'collapsed',
                                  'saturated', 'one_side', 'cold', 'mixed_dt', 'masked_face', 'repeated',
                                  'shared', 'two_steps', 'tail'])
def test_evaporation(level, case, tmp_path):
    inputs = _case(case)
    reference = inputs.copy()
    for step in range(2 if case == 'two_steps' else 1):
        expected = numpy_ref(**reference)
        actual = _run(level, inputs, tmp_path / str(step))
        _check(actual, expected, inputs)
        if case == 'two_sides':
            np.testing.assert_array_equal(actual.water_mass, [[2.5, 2.5, 2.5]])
            np.testing.assert_array_equal(actual.environment_heat, [[12, 6]])
        if case == 'depleted':
            np.testing.assert_array_equal(actual.water_mass, 0)
        if case == 'two_steps':
            inputs.update(water_mass=actual.water_mass, temperature=actual.temperature)
            reference.update(water_mass=expected.water_mass, temperature=expected.temperature)
            inputs['position'][:, 2, 1] *= 1.5
            inputs['humidity'][:, :, 0] *= 0.5
