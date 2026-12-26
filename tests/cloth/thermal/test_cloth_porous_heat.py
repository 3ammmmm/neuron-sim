"""Closed stream balances and a scalar enthalpy ledger for shared triangles.

Compare both standalone launches to the reference float32 heat ledger.
"""

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.cloth.thermal.cloth_porous_heat.reference import cloth_porous_heat
from neuron_sim.cloth.thermal.cloth_porous_heat.reference import cloth_porous_heat as numpy_ref
from tests.support import compiled
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float32, np.float64])
def triangle(request):
    dtype = request.param
    return dict(
        position=np.array([[[0, 0, 0], [4, 0, 0], [0, 3, 0]]], dtype=dtype),
        faces=np.array([[0, 1, 2]]), temperature=np.array([[12, 18, 24]], dtype=dtype),
        heat_capacity=[2, 4, 8], pressure_minus=12, pressure_plus=4,
        temperature_minus=30, temperature_plus=6, porosity=0.25, impedance=4,
        volumetric_heat_capacity=4, effectiveness=0.5, dt=0.5,
    )


@pytest.mark.parametrize('sign', [1, -1])
def test_inlet_reversal(triangle, sign):
    if sign < 0:
        triangle.update(pressure_minus=4, pressure_plus=12)
    result = cloth_porous_heat(**triangle)
    assert_array_equal(result.area, [[6]])
    assert_array_equal(result.pressure_jump, [[8 * sign]])
    assert_array_equal(result.direction, [[sign]])
    assert_array_equal(result.flux, [[3 * sign]])
    assert_array_equal(result.face_temperature, [[18]])
    assert_array_equal(result.inlet_temperature, [[30 if sign > 0 else 6]])
    assert_array_equal(result.outlet_temperature, [[24 if sign > 0 else 12]])
    assert_array_equal(result.fluid_heat_minus, [[-180 if sign > 0 else 72]])
    assert_array_equal(result.fluid_heat_plus, [[144 if sign > 0 else -36]])
    assert_array_equal(result.face_heat, [[36 * sign]])
    assert_array_equal(result.node_heat, [[12 * sign] * 3])
    assert_array_equal(result.temperature, [[12 + 6 * sign, 18 + 3 * sign, 24 + 1.5 * sign]])
    assert_array_equal(triangle['temperature'], [[12, 18, 24]])


@pytest.mark.parametrize('path', ['balanced', 'closed', 'inactive', 'collapsed'])
def test_no_stream(triangle, path):
    if path == 'balanced':
        triangle['pressure_plus'] = 12
    elif path == 'closed':
        triangle['porosity'] = 0
    elif path == 'inactive':
        triangle.update(active=False, impedance=0)
    else:
        triangle['position'][0, 2] = [2, 0, 0]
    result = cloth_porous_heat(**triangle)
    valid = path in ('balanced', 'closed')
    assert_array_equal(result.valid, [[valid]])
    assert_array_equal(result.area, [[6 if valid else 0]])
    assert_array_equal(result.pressure_jump, [[8 if path == 'closed' else 0]])
    for value in (result.direction, result.flux, result.inlet_temperature, result.outlet_temperature,
                  result.face_heat, result.fluid_heat_minus, result.fluid_heat_plus, result.node_heat):
        assert_array_equal(value, 0)
    assert_array_equal(result.temperature, triangle['temperature'])


@pytest.mark.parametrize('path', ['isothermal', 'insulated', 'zero_dt'])
def test_stream_without_cloth_heat(triangle, path):
    if path == 'isothermal':
        triangle['temperature'].fill(30)
    elif path == 'insulated':
        triangle['effectiveness'] = 0
    else:
        triangle['dt'] = 0
    result = cloth_porous_heat(**triangle)
    assert_array_equal(result.flux, [[3]])
    assert_array_equal(result.outlet_temperature, [[24 if path == 'zero_dt' else 30]])
    assert_array_equal(result.fluid_heat_minus, [[0 if path == 'zero_dt' else -180]])
    assert_array_equal(result.fluid_heat_plus, -result.fluid_heat_minus)
    assert_array_equal(result.face_heat, 0)
    assert_array_equal(result.node_heat, 0)
    assert_array_equal(result.temperature, triangle['temperature'])


def test_mixed_streams(triangle):
    triangle.update(faces=np.array([[0, 1, 2], [0, 2, 1], [1, 2, 0], [2, 0, 1]]),
                    pressure_minus=[12, 4, 4, 12], pressure_plus=[4, 12, 4, 4],
                    porosity=[0.25, 0.25, 1, 0])
    result = cloth_porous_heat(**triangle)
    assert_array_equal(result.direction, [[1, -1, 0, 0]])
    assert_array_equal(result.inlet_temperature, [[30, 6, 0, 0]])
    assert_array_equal(result.outlet_temperature, [[24, 12, 0, 0]])
    assert_array_equal(result.fluid_heat_minus, [[-180, 72, 0, 0]])
    assert_array_equal(result.fluid_heat_plus, [[144, -36, 0, 0]])
    assert_array_equal(result.face_heat, [[36, -36, 0, 0]])
    assert_array_equal(result.node_heat, 0)
    assert_array_equal(result.temperature, triangle['temperature'])


@pytest.mark.parametrize('name,value', [('impedance', 0), ('porosity', 1.1), ('effectiveness', -0.1),
                                        ('volumetric_heat_capacity', 0), ('heat_capacity', 0), ('dt', -1)])
def test_invalid_material(triangle, name, value):
    triangle[name] = value
    with pytest.raises(ValueError):
        cloth_porous_heat(**triangle)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('count', [1, 7, 129])
def test_shared_patch(dtype, count):
    rng = np.random.default_rng(470)
    faces = np.array([[0, 1, 2], [2, 1, 3], [2, 3, 4]])
    base = [[0, 0, 0], [3, 0, 1], [0, 2, 0], [3, 2, 1], [1, 5, -1], [7, 7, 7]]
    position = (base + rng.uniform(-0.3, 0.3, (count, 6, 3))).astype(dtype)
    temperature = rng.uniform(12, 22, (count, 6)).astype(dtype)
    capacity = rng.uniform(3, 12, temperature.shape).astype(dtype)
    dt = rng.uniform(0.1, 0.5, count).astype(dtype)
    pressure = rng.uniform(6, 12, (count, 3)).astype(dtype)
    opposite = np.array([2, 16, 4], dtype=dtype)
    minus = rng.uniform(32, 44, pressure.shape).astype(dtype)
    plus = rng.uniform(1, 6, pressure.shape).astype(dtype)
    porosity = rng.uniform(0.1, 1, pressure.shape).astype(dtype)
    impedance = np.array([5, 3, 7], dtype=dtype)
    fluid = rng.uniform(1, 4, (count, 1)).astype(dtype)
    efficiency = np.array([0.25, 0.75, 1], dtype=dtype)
    result = cloth_porous_heat(position, faces, temperature, capacity, pressure, opposite, minus, plus,
                               porosity, impedance, fluid, efficiency, dt)
    expected = np.empty((9, count, len(faces)))
    area, jump, flux, mean, inlet, outlet, heat, left, right = expected
    incidence = np.zeros((len(faces), temperature.shape[1]))
    for index, nodes in enumerate(faces):
        incidence[index, nodes] = 1 / 3
        for env in range(count):
            origin, first, second = position[env, nodes].astype(float)
            edge, other = first - origin, second - origin
            slot = env, index
            area[slot] = math.sqrt((edge @ edge) * (other @ other) - (edge @ other) ** 2) / 2
            jump[slot] = float(pressure[slot]) - float(opposite[index])
            speed = jump[slot] / float(impedance[index])
            flux[slot] = speed * float(porosity[slot]) * area[slot]
            mean[slot] = math.fsum(temperature[env, nodes]) / 3
            upstream, downstream = (left, right) if speed > 0 else (right, left)
            inlet[slot] = minus[slot] if speed > 0 else plus[slot]
            fraction = float(efficiency[index])
            outlet[slot] = (1 - fraction) * inlet[slot] + fraction * mean[slot]
            carried = abs(flux[slot]) * float(fluid[env, 0]) * float(dt[env])
            upstream[slot] = -carried * inlet[slot]
            downstream[slot] = carried * outlet[slot]
            heat[slot] = -left[slot] - right[slot]

    ratios = []

    def check(actual, reference, scale=None):
        assert actual.dtype == dtype and actual.shape == reference.shape
        bound = 16 * np.finfo(dtype).eps * (1 + (abs(reference) if scale is None else scale))
        ratio = np.max(abs(actual.astype(float) - reference) / bound)
        assert ratio <= 1
        ratios.append(ratio)

    assert_array_equal(result.valid, np.ones_like(area, dtype=bool))
    assert_array_equal(result.direction, np.sign(jump).astype(np.int8), strict=True)
    for actual, reference in zip((result.area, result.pressure_jump, result.flux, result.face_temperature,
                                  result.inlet_temperature, result.outlet_temperature, result.face_heat,
                                  result.fluid_heat_minus, result.fluid_heat_plus), expected, strict=True):
        check(actual, reference)
    check(result.node_heat, heat @ incidence, abs(heat) @ incidence)
    updated = temperature.astype(float) + (heat @ incidence) / capacity
    check(result.temperature, updated)
    assert_array_equal(result.temperature[:, -1], temperature[:, -1])
    residual = result.fluid_heat_minus.astype(float) + result.fluid_heat_plus + result.face_heat
    face_ratio = np.max(abs(residual) / (16 * np.finfo(dtype).eps * (1 + abs(left) + abs(right) + abs(heat))))
    assert face_ratio <= 1
    gain = (result.temperature.astype(float) - temperature) * capacity
    balance = gain.sum(axis=1) + (result.fluid_heat_minus.astype(float) + result.fluid_heat_plus).sum(axis=1)
    scale = ((abs(updated) + abs(temperature)) * capacity).sum(axis=1) + (abs(left) + abs(right)).sum(axis=1)
    ratio = np.max(abs(balance) / (16 * np.finfo(dtype).eps * (1 + scale)))
    assert ratio <= 1


def _case(mode, count):
    rng = np.random.default_rng(147)
    base = [[0, 0, 0], [3, 0, 1], [0, 2, 0], [3, 2, 1], [1, 5, -1], [7, 7, 7]]
    faces = np.array([[0, 1, 2], [2, 1, 3], [2, 3, 4]])
    shape = count, len(faces)

    def sample(low, high, size=shape):
        return rng.uniform(low, high, size).astype(np.float32)

    state = dict(position=np.asarray(base, np.float32) + sample(-0.3, 0.3, (count, 6, 3)), faces=faces,
                 temperature=sample(12, 22, (count, 6)), heat_capacity=sample(3, 12, (count, 6)),
                 pressure_minus=sample(6, 12), pressure_plus=sample(1, 4),
                 temperature_minus=sample(32, 44), temperature_plus=sample(1, 6),
                 porosity=sample(0.1, 1), impedance=sample(3, 7), volumetric_heat_capacity=sample(1, 4),
                 effectiveness=sample(0.1, 1), dt=sample(0.1, 0.5, count), active=np.ones(shape, bool))
    if mode == 'reverse':
        state['pressure_plus'] += 15
    elif mode == 'closed':
        state['porosity'].fill(0)
    elif mode == 'balanced':
        state['pressure_plus'] = state['pressure_minus'].copy()
    elif mode == 'masked':
        state['active'][:, 0] = False
        state['position'][:, 0] = np.nan
        state['position'][:, 4] = state['position'][:, 3]
        for name in ('pressure_minus', 'temperature_plus', 'impedance', 'volumetric_heat_capacity'):
            state[name][:, ::2] = np.nan
    elif mode == 'mixed':
        state['pressure_plus'][::2, 1] += 15
        state['pressure_plus'][1::2, ::2] += 15
        state['dt'][1::7] = 0
        state['effectiveness'][2::7] = 0
        state['porosity'][3::7, 1] = 0
        state['pressure_plus'][-1] += 20
    return state


def _check(outputs, state):
    from neuron_sim.cloth.thermal.cloth_porous_heat import kernel

    expected = numpy_ref(**state)
    assert kernel.BINDING.writes == expected._fields
    scale = np.zeros_like(expected.node_heat, dtype=np.float64)
    np.add.at(scale, (slice(None), state['faces']), np.abs(expected.face_heat[..., None] / 3))
    bounds = {'node_heat': scale,
              'temperature': np.abs(state['temperature']) + np.abs(expected.node_heat / state['heat_capacity'])}
    for name, result, reference in zip(expected._fields, outputs, expected, strict=True):
        assert result.shape == reference.shape
        if name in ('valid', 'direction'):
            np.testing.assert_array_equal(result, reference, err_msg=name)
            continue
        assert result.dtype == reference.dtype == np.float32
        error = np.abs(result.astype(np.float64) - reference)
        limit = 16 * np.finfo(np.float32).eps * (bounds.get(name, np.abs(reference).astype(np.float64)) + 1)
        ratio = error / limit
        assert np.all(ratio <= 1), name
        np.testing.assert_array_equal(result[reference == 0], 0, err_msg=name)
    unchanged = expected.node_heat == 0
    np.testing.assert_array_equal(outputs[-1][unchanged].view(np.uint32),
                                  state['temperature'][unchanged].view(np.uint32))


@pytest.mark.parametrize('mode,count', [('forward', 1), ('reverse', 7), ('closed', 7), ('balanced', 1),
                                        ('masked', 7), ('mixed', 129)])
@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
def test_exchange(mode, count, level, tmp_path):
    from neuron_sim.cloth.thermal.cloth_porous_heat import kernel
    from tests.support.kernel_contract_checks import simulator_only

    state = _case(mode, count)
    if level == 'nki':
        with simulator_only():
            outputs = kernel.cloth_porous_heat(**state)
        assert outputs.valid.dtype == np.bool_ and outputs.direction.dtype == np.int8
    else:
        from nki import _config

        program = kernel.build(faces=state['faces'], nvertex=state['temperature'].shape[1])
        compile_trn2 = compiled.namespace()['compile_trn2']
        chunks = []
        for index, args in enumerate(program.batches(SimpleNamespace(nenv=count, **state))):
            folder = tmp_path / str(index)
            folder.mkdir()
            with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
                neff, batch = compile_trn2(program.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            stats = resources(folder)
            assert 0 < stats['sbuf_bytes_per_partition'] <= program.sbuf_peak <= 212984
            chunks.append(batch)
        assert len(chunks) == (count + 127) // 128
        outputs = [np.concatenate(parts)[:count, 0, :, 0] for parts in zip(*chunks, strict=True)]
    _check(outputs, state)


@pytest.mark.simulator
def test_broadcast_single_triangle():
    from neuron_sim.cloth.thermal.cloth_porous_heat import kernel
    from tests.support.kernel_contract_checks import simulator_only

    position = np.array([[[0, 0, 0], [3, 0, 0], [0, 4, 0]]], np.float32)
    with simulator_only():
        result = kernel.cloth_porous_heat(position, np.array([[0, 1, 2]]), np.full((1, 3), 18, np.float32),
                                          2, 12, 4, 30, 6, 0.25, 4, 4, 0.5, 0.5)
    np.testing.assert_array_equal(result.face_heat, [[36]])
    np.testing.assert_array_equal(result.fluid_heat_minus, [[-180]])
    np.testing.assert_array_equal(result.fluid_heat_plus, [[144]])
    np.testing.assert_array_equal(result.temperature, [[24, 24, 24]])
