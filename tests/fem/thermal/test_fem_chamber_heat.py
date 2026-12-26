"""Closed-form tetrahedra and independent triangular midpoint quadrature, then a check of all moving chamber
ports on NKI and compiled trn2 programs.
"""

import inspect
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.fem.thermal.fem_chamber_heat.static import BINDING, STAGES
from neuron_sim.fem.thermal.fem_chamber_heat.reference import FemChamberHeat, fem_chamber_heat
from neuron_sim.fem.thermal.fem_chamber_heat.reference import fem_chamber_heat as numpy_ref
from tests.support import compiled

FACES = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
POINTS = [[0, 0, 0], [2, 0, 0], [0, 3, 0], [0, 0, 1]]


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def check(actual, expected, dtype, magnitude=None):
    assert actual.dtype == dtype
    reference = np.asarray(expected, np.longdouble)
    scale = abs(reference) if magnitude is None else magnitude
    ratio = abs(actual - reference) / (16 * np.finfo(dtype).eps * (scale + 1))
    assert np.all(ratio <= 1), ratio.max()


def inputs(dtype):
    return dict(position=np.array([POINTS], dtype), faces=FACES, cavity=np.zeros(4, int),
                temperature=np.full((1, 4), 12, dtype), capacity=4, previous_volume=1,
                internal_energy=64, gas_capacity=8, gamma=1.5, external_pressure=2,
                coefficient=[2, 0, 0, 0], dt=0.25)


def test_binding():
    assert STAGES == () and BINDING.segment == 'fem_chamber_heat'
    assert BINDING.reads == tuple(name for name in inspect.signature(fem_chamber_heat).parameters
                                  if name not in ('faces', 'cavity'))
    assert BINDING.writes == FemChamberHeat._fields


@pytest.mark.parametrize('wall', [4, 8, 12])
def test_constant_volume(dtype, wall):
    args = inputs(dtype)
    args['temperature'].fill(wall)
    result = fem_chamber_heat(**args, fixed=[True, False, False, False])
    share = (8 - wall) / 2
    energy = 64 - 3 * share
    np.testing.assert_array_equal(result.volume, [[1]])
    np.testing.assert_array_equal(result.boundary_work, 0)
    np.testing.assert_array_equal(result.face_heat, [[3 * share, 0, 0, 0]])
    np.testing.assert_array_equal(result.nodal_heat, [[share, share, share, 0]])
    np.testing.assert_array_equal(result.support_heat, [[share, 0, 0, 0]])
    np.testing.assert_array_equal(result.temperature, [[wall, wall + share / 4, wall + share / 4, wall]])
    np.testing.assert_array_equal(result.gas_heat, [[-3 * share]])
    np.testing.assert_array_equal(result.internal_energy, [[energy]])
    np.testing.assert_array_equal(result.gas_temperature, [[energy / 8]])
    np.testing.assert_array_equal(result.pressure, [[energy / 2]])


@pytest.mark.parametrize('height', [0.5, 1.5])
def test_adiabatic(dtype, height):
    args = inputs(dtype)
    args['position'][0, 3, 2] = height
    result = fem_chamber_heat(**args, insulated=True)
    work = 32 * (height - 1)
    np.testing.assert_array_equal(result.temperature, args['temperature'])
    np.testing.assert_array_equal(result.nodal_heat, 0)
    np.testing.assert_array_equal(result.gas_heat, 0)
    np.testing.assert_array_equal(result.boundary_work, [[work]])
    np.testing.assert_array_equal(result.internal_energy, [[64 - work]])
    np.testing.assert_array_equal(result.gas_temperature, [[(64 - work) / 8]])
    check(result.pressure, [[(64 - work) / (2 * height)]], dtype)
    check(result.face_force[0, 0], [0, 0, -3 * ((64 - work) / (2 * height) - 2)], dtype)


def test_moving_area(dtype):
    args = inputs(dtype)
    first = fem_chamber_heat(**args)
    args.update(previous_volume=first.volume, internal_energy=first.internal_energy, temperature=first.temperature)
    args['position'][0, 1, 0] *= 2
    args['position'][0, 3, 2] /= 2
    second = fem_chamber_heat(**args)
    np.testing.assert_array_equal(second.volume, first.volume)
    np.testing.assert_array_equal(second.area[:, 0], [6])
    np.testing.assert_array_equal(second.gas_heat, [[3 * (11.5 - 70 / 8)]])


def enumerate_faces(points, faces, labels, wall, coefficients, dt, insulated, initial, previous):
    area = np.zeros(len(faces), np.longdouble)
    vectors = np.zeros((len(faces), 3), np.longdouble)
    heat = np.zeros_like(area)
    nodal = np.zeros_like(wall)
    gas = np.zeros(2, np.longdouble)
    volume = np.array([points[3, 2] - points[0, 2], points[0, 2] - points[4, 2]])
    for index, (nodes, chamber) in enumerate(zip(faces, labels, strict=True)):
        vertices = points[nodes]
        for axis in range(3):
            horizontal, vertical = vertices[:, [(axis + 1) % 3, (axis + 2) % 3]].T
            vectors[index, axis] = horizontal @ (np.roll(vertical, -1) - np.roll(vertical, 1)) / 2
        area[index] = np.sqrt(vectors[index] @ vectors[index])
        if insulated[index]:
            continue
        for left, right in zip(nodes, np.roll(nodes, 1), strict=True):
            midpoint = (wall[left] + wall[right]) / 2
            flux = coefficients[index] * dt * area[index] / 3 * (initial[chamber] / 8 - midpoint)
            heat[index] += flux
            nodal[[left, right]] += flux / 2
            gas[chamber] -= flux
    work = initial / (2 * previous) * (volume - previous)
    energy = initial + gas - work
    pressure = energy / (2 * volume)
    difference = pressure - [2, 40]
    forces = vectors * difference[labels, None]
    assembled = np.zeros_like(points)
    force_scale = np.zeros_like(points)
    for nodes, force in zip(faces, forces, strict=True):
        assembled[nodes] += force / 3
        force_scale[nodes] += abs(force) / 3
    return dict(volume=volume, area=area, face_heat=heat, nodal_heat=nodal, gas_heat=gas, boundary_work=work,
                internal_energy=energy, gas_temperature=energy / 8, pressure=pressure, pressure_diff=difference,
                face_force=forces, node_force=assembled), force_scale


@pytest.mark.parametrize('count', [1, 7, 129])
def test_shared_wall(dtype, count):
    other = np.where(FACES == 3, 4, FACES)[:, ::-1]
    faces = np.stack([FACES, other], axis=1).reshape(-1, 3)
    labels = np.tile([0, 1], 4)
    points = np.tile(np.array(POINTS + [[0, 0, -1]], dtype), (count, 1, 1))
    row = np.arange(count)
    points[:, 3, 2] += row / 256
    points[:, 4, 2] -= (row % 7) / 16
    points[:, 3, 0] = (row % 5) / 8
    points += np.array([8, -16, 4], dtype)
    wall = np.array([3, 7, 12, 14, 5], dtype) + row[:, None].astype(dtype) / 128
    initial = np.tile(np.array([64, 48], dtype), (count, 1))
    previous = np.array([1, 1.25], dtype)
    coefficients = np.array([1, 2, 0.5, 0, 1.5, 2, 1, 0.25], dtype)
    insulated = (row[:, None] + np.arange(8)) % 6 == 0
    fixed = np.array([True, False, False, True, False])
    capacity = np.array([0, 4, 8, 0, 2], dtype)
    dt = ((row % 4 + 1) / 64).astype(dtype)
    result = fem_chamber_heat(points, faces, labels, wall, capacity, previous, initial, 8, 1.5,
                              [2, 40], coefficients, dt, fixed, insulated)
    np.testing.assert_array_equal(result.valid, np.ones((count, 2), bool))
    np.testing.assert_array_equal(result.temperature[:, fixed], wall[:, fixed])
    for env in row:
        reference, force_scale = enumerate_faces(
            points[env].astype(np.longdouble), faces, labels, wall[env].astype(np.longdouble),
            coefficients, dt[env], insulated[env], initial[env].astype(np.longdouble), previous)
        nodal = reference['nodal_heat']
        reference['support_heat'] = np.where(fixed, nodal, 0)
        updated = wall[env].astype(np.longdouble)
        updated[~fixed] += nodal[~fixed] / capacity[~fixed]
        reference['temperature'] = updated
        for name, expected in reference.items():
            check(getattr(result, name)[env], expected, dtype, force_scale if name == 'node_force' else None)
        stored = (result.temperature[env] - wall[env]) * capacity
        balance = stored.sum() + result.support_heat[env].sum() + result.gas_heat[env].sum()
        scale = ((abs(updated) + abs(wall[env])) * capacity).sum() + abs(nodal).sum() + abs(reference['gas_heat']).sum()
        check(balance, 0, dtype, scale)
        residual = result.internal_energy[env] - initial[env] + result.boundary_work[env] - result.gas_heat[env]
        check(residual, 0, dtype, initial[env] + reference['internal_energy'] + abs(reference['boundary_work'])
              + abs(reference['gas_heat']))


def test_invalid_isolation(dtype):
    args = inputs(dtype)
    points = np.repeat(args['position'], 8, axis=0)
    points[:4, 3, 2] = [-1, 0, np.nan, np.inf]
    args.update(position=points, temperature=np.full((8, 4), 12, dtype),
                previous_volume=np.array([1, 1, 1, 1, 0, np.nan, 1, 1])[:, None], active=(np.arange(8) != 6)[:, None])
    with np.errstate(all='raise'):
        result = fem_chamber_heat(**args)
    np.testing.assert_array_equal(result.valid[:, 0], np.arange(8) == 7)
    np.testing.assert_array_equal(result.volume[:, 0], [-1, 0, 0, 0, 1, 1, 1, 1])
    np.testing.assert_array_equal(result.internal_energy[:, 0], [64] * 7 + [70])
    np.testing.assert_array_equal(result.temperature[:-1], 12)
    for field in ('face_heat', 'nodal_heat', 'gas_heat', 'boundary_work', 'gas_temperature', 'pressure',
                  'pressure_diff', 'face_force', 'node_force'):
        np.testing.assert_array_equal(getattr(result, field)[:-1], 0)


def test_shared_invalid_shell(dtype):
    args = inputs(dtype)
    args.update(position=np.array([POINTS + [[0, 0, np.nan]]], dtype),
                faces=np.vstack([FACES, np.where(FACES == 3, 4, FACES)[:, ::-1]]),
                cavity=np.repeat([0, 1], 4), temperature=np.full((1, 5), 12, dtype),
                coefficient=[2, 0, 0, 0, 2, 2, 2, 2])
    result = fem_chamber_heat(**args)
    np.testing.assert_array_equal(result.valid, [[True, False]])
    np.testing.assert_array_equal(result.gas_heat, [[6, 0]])
    np.testing.assert_array_equal(result.nodal_heat, [[-2, -2, -2, 0, 0]])
    np.testing.assert_array_equal(result.face_force[:, 4:], 0)
    np.testing.assert_array_equal(result.node_force[0, 0], [-16.5, -11, -33])


def test_zero_dt(dtype):
    args = inputs(dtype)
    args.update(dt=0, external_pressure=32)
    result = fem_chamber_heat(**args)
    np.testing.assert_array_equal(result.temperature, args['temperature'])
    np.testing.assert_array_equal(result.gas_heat, 0)
    np.testing.assert_array_equal(result.pressure, 32)
    np.testing.assert_array_equal(result.node_force, 0)


def test_empty(dtype):
    args = inputs(dtype)
    args.update(faces=FACES[:0], cavity=np.empty(0, int), coefficient=0)
    result = fem_chamber_heat(**args)
    assert result.volume.shape == result.area.shape == (1, 0)
    np.testing.assert_array_equal(result.node_force, 0)
    np.testing.assert_array_equal(result.temperature, args['temperature'])


@pytest.mark.parametrize('changes', [dict(coefficient=-1), dict(dt=-1), dict(capacity=0), dict(gas_capacity=0),
                                     dict(gamma=1), dict(faces=FACES[:3], cavity=np.zeros(3, int)),
                                     dict(cavity=np.ones(4, int)), dict(previous_volume=0.125)])
def test_invalid_input(dtype, changes):
    with pytest.raises(ValueError):
        fem_chamber_heat(**(inputs(dtype) | changes))


def _shared(count):
    other = np.where(FACES == 3, 4, FACES)[:, ::-1]
    faces = np.stack((FACES, other), axis=1).reshape(-1, 3)
    position = np.tile(np.array(POINTS + [[0, 0, -1]], np.float32), (count, 1, 1))
    row = np.arange(count)
    position[:, 3, 2] += (row % 131) / 256
    position[:, 4, 2] -= (row % 7) / 16
    position[:, 3, 0] = (row % 5) / 8
    position += [8, -16, 4]
    wall = np.array([3, 7, 12, 14, 5], np.float32) + (row[:, None] % 137).astype(np.float32) / 128
    return dict(position=position, faces=faces, cavity=np.tile([0, 1], 4), temperature=wall,
                capacity=[0, 4, 8, 0, 2], previous_volume=[1, 1.25], internal_energy=[64, 48],
                gas_capacity=8, gamma=1.5, external_pressure=[2, 40], coefficient=[1, 2, .5, 0, 1.5, 2, 1, .25],
                dt=(row % 4 + 1) / 64, fixed=[True, False, False, True, False],
                insulated=(row[:, None] + np.arange(8)) % 6 == 0, active=(row[:, None] + [1, 2]) % 11 != 0)


def _cases():
    for name, wall in [('cold', 4), ('balanced', 8), ('hot', 12)]:
        args = inputs(np.float32)
        args['temperature'].fill(wall)
        yield name, args
    for name, height in [('compression', .5), ('adiabatic', 1.5)]:
        args = inputs(np.float32)
        args['position'][0, 3, 2] = height
        args['insulated'] = name == 'adiabatic'
        yield name, args
    args = inputs(np.float32)
    args['faces'] = FACES[:, ::-1]
    yield 'inward', args
    yield 'empty', inputs(np.float32) | dict(faces=FACES[:0], cavity=np.empty(0, int), coefficient=0)
    yield 'zero-step', inputs(np.float32) | dict(dt=0, external_pressure=32)
    args = _shared(9)
    args['position'][:4, 3, 2] = [3, 4, np.nan, np.inf]
    args['position'][4, 3] = args['position'][4, 1]
    prior = np.ones((9, 2), np.float32)
    prior[5:, 0] = [0, -1, np.nan, np.inf]
    args['previous_volume'] = prior
    yield 'isolation', args
    for count in (1, 7, 129):
        yield f'shared-{count}', _shared(count)


def _compiled(tmp_path, program, data):
    compile_trn2 = compiled.namespace()['compile_trn2']
    parts = []
    for index, ports in enumerate(program.batches(data)):
        folder = tmp_path / str(index)
        folder.mkdir()
        neff, outputs = compile_trn2(program.function, *ports, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        parts.append(outputs)
    return program.unpack(data.nenv, parts)


def _check(actual, expected, args):
    labels, faces = args['cavity'], args['faces']
    forces = np.zeros_like(expected.node_force, dtype=np.float64)
    np.add.at(forces, (slice(None), faces), np.abs(expected.face_force[:, :, None, :].astype(np.float64)) / 3)
    heat = np.zeros_like(expected.gas_heat, dtype=np.float64)
    np.add.at(heat, (slice(None), labels), np.abs(expected.face_heat.astype(np.float64)))
    scales = dict(node_force=forces, gas_heat=heat,
                  pressure_diff=abs(expected.pressure.astype(np.float64)) + np.asarray(args['external_pressure']))
    assert actual._fields == expected._fields
    for name, got, want in zip(expected._fields, actual, expected, strict=True):
        assert got.shape == want.shape and got.dtype == want.dtype
        if name == 'valid':
            np.testing.assert_array_equal(got, want)
            continue
        scale = scales.get(name, abs(want.astype(np.float64)))
        ratio = abs(got.astype(np.float64) - want) / (16 * np.finfo(np.float32).eps * (1 + scale))
        assert np.all(ratio <= 1), (name, ratio.max())
    invalid = ~expected.valid
    for name in ('gas_temperature', 'pressure', 'pressure_diff', 'boundary_work', 'gas_heat'):
        np.testing.assert_array_equal(getattr(actual, name)[invalid], 0)
    np.testing.assert_array_equal(actual.internal_energy[invalid], expected.internal_energy[invalid])
    np.testing.assert_array_equal(actual.face_force[invalid[:, labels]], 0)
    np.testing.assert_array_equal(actual.face_heat[invalid[:, labels] | args.get('insulated', False)], 0)
    fixed = np.broadcast_to(args.get('fixed', False), expected.temperature.shape)
    unchanged = fixed | (expected.nodal_heat == 0)
    np.testing.assert_array_equal(actual.temperature[unchanged].view(np.uint32),
                                  args['temperature'][unchanged].view(np.uint32))
    np.testing.assert_array_equal(actual.support_heat, np.where(fixed, actual.nodal_heat, 0))


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('name,args', [pytest.param(name, args, id=name) for name, args in _cases()])
def test_chamber(tmp_path, level, name, args):
    from neuron_sim.fem.thermal.fem_chamber_heat import kernel
    from tests.support.kernel_contract_checks import simulator_only

    expected = numpy_ref(**args)
    width = 2 if name == 'shared-7' else 1
    if level == 'nki':
        with simulator_only():
            actual = kernel.run(**args, G=width)
    else:
        program = kernel.build(args['faces'], args['cavity'], args['position'].shape[1], G=width)
        data = program.inputs(**{key: args[key] for key in program.reads if key in args})
        actual = _compiled(tmp_path, program, data)
    _check(actual, expected, args)
    if name == 'hot':
        np.testing.assert_array_equal(actual.gas_heat, [[6]])
        np.testing.assert_array_equal(actual.pressure, [[35]])
        np.testing.assert_array_equal(actual.face_force[0, 0], [0, 0, -99])
    if name == 'isolation':
        np.testing.assert_array_equal(actual.valid, np.tile([False, True], (9, 1)))


@pytest.mark.simulator
def test_nki_negative_energy():
    from neuron_sim.fem.thermal.fem_chamber_heat import kernel
    from tests.support.kernel_contract_checks import simulator_only

    args = inputs(np.float32)
    args['temperature'].fill(0)
    args['dt'] = 2
    with simulator_only(), pytest.raises(ValueError, match='negative updated gas energy'):
        kernel.run(**args)


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
def test_switch(tmp_path, level):
    from neuron_sim.fem.thermal.fem_chamber_heat import kernel
    from tests.support.kernel_contract_checks import simulator_only

    args = inputs(np.float32) | dict(dt=1.25)
    program = kernel.build(FACES, args['cavity'], 4)
    for step in range(2):
        expected = numpy_ref(**args)
        fields = {key: args[key] for key in program.reads if key in args}
        if level == 'nki':
            with simulator_only():
                actual = program.run(**fields)
        else:
            folder = tmp_path / str(step)
            folder.mkdir()
            actual = _compiled(folder, program, program.inputs(**fields))
        _check(actual, expected, args)
        assert (actual.gas_heat[0, 0] > 0) == (step == 0)
        args.update(temperature=actual.temperature, internal_energy=actual.internal_energy,
                    previous_volume=actual.volume, dt=.125)
        args['position'][0, 1, 0] = 4
        args['position'][0, 3, 2] = .5
