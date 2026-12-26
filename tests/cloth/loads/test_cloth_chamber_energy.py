"""Closed-form thermal and projected-area references for two tetrahedra.

Exercise the same chamber cases in NKI and in compiled trn2 simulation.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.cloth.loads.cloth_chamber_energy.reference import BINDING, cloth_chamber_energy
from neuron_sim.cloth.loads.cloth_chamber_energy.reference import cloth_chamber_energy as numpy_ref
from tests.chip.contact.test_broadphase import segment_resources
from tests.support import compiled

POINTS = [[0, 0, 0], [2, 0, 0], [0, 3, 0], [0, 0, 1], [0, 0, -2]]
FACES = np.array([[0, 2, 1], [1, 2, 3], [0, 3, 2], [0, 1, 3], [2, 1, 4], [0, 2, 4], [0, 4, 1]])
SIDES = np.array([[0, 1]] + [[0, -1]] * 3 + [[1, -1]] * 3)
EMPTY = np.empty((0, 2), dtype=int)
equal = np.testing.assert_array_equal


@pytest.fixture(params=[np.float32, np.float64])
def points(request):
    return np.array([POINTS], dtype=request.param)


def advance(points, current=None, **kwargs):
    inputs = dict(faces=FACES, sides=SIDES, gas=[2, 1], energy=[8, 4], heat=0,
                  openings=EMPTY, conductance=1, dt=1)
    return cloth_chamber_energy(points, points if current is None else current, **(inputs | kwargs))


def test_fixed_volume_heat(points):
    result = advance(points, heat=[4, -2], cv=2, gas_constant=3)
    assert result._fields == BINDING.writes
    equal(result.work, 0)
    equal(result.energy, [[12, 2]])
    equal(result.temperature, [[3, 1]])
    equal(result.pressure, [[18, 1.5]])
    equal(result.face_force[:, 0], [[0, 0, -49.5]])
    assert result.transfer.shape == (1, 0)


def test_adiabatic_round_trip(points):
    moved = points.copy()
    moved[0, 3:, 2] = [0.25, -8]
    first = advance(points, moved, cv=2)
    equal(first.work, [[-8, 2]])
    equal(first.energy, [[16, 2]])
    equal(first.pressure, [[32, 0.125]])
    second = advance(moved, points, gas=first.gas, energy=first.energy, cv=2)
    equal(second.energy, [[8, 4]])
    equal(second.work + first.work, 0)
    equal(second.face_force[:, 0], [[0, 0, -9]])


@pytest.mark.parametrize('direction', [1, -1])
def test_transport(points, direction):
    result = advance(points, openings=np.array([[0, 1]])[:, ::direction], conductance=0.25, dt=0.5,
                     heat=[2, 0], faces=FACES[:, ::direction], sides=SIDES[:, ::direction])
    equal(result.initial_pressure, [[10, 2]])
    equal(result.flux, [[2 * direction]])
    equal(result.transfer, [[direction]])
    equal(result.energy_transfer, [[5 * direction]])
    equal(result.gas, [[1, 2]])
    equal(result.energy, [[5, 9]])
    equal(result.temperature, [[5, 4.5]])
    equal(result.face_force[:, 0], [[0, 0, -1.5]])
    equal(result.energy.sum(axis=1), [14])


def test_competing_outlets(points):
    result = advance(points, openings=[[0, 1], [-1, 0], [1, 0]], conductance=[1, 2, 1],
                     gas=[2, 0], energy=[8, 0])
    equal(result.transfer, [[0.5, -1, -0.5]])
    equal(result.energy_transfer, [[2, -4, -2]])
    equal(result.gas, [[0, 1]])
    equal(result.energy, [[0, 4]])
    equal(result.temperature, [[0, 4]])
    equal(result.pressure, [[0, 2]])


def test_no_reexport(points):
    result = advance(points, openings=[[0, 1], [1, -1]], conductance=[0.25, 4], energy=[6, 4])
    equal(result.transfer, [[1, 1]])
    equal(result.energy_transfer, [[3, 4]])
    equal(result.gas, [[1, 1]])
    equal(result.energy, [[3, 3]])


def test_reservoir(points):
    result = advance(points, gas=[2, 0], energy=[8, 0], openings=[[1, -1]], cv=2,
                     external_pressure=4, external_temperature=3, dt=0.5)
    equal(result.transfer, [[-2]])
    equal(result.energy_transfer, [[-12]])
    equal(result.energy, [[8, 12]])
    equal(result.temperature, [[2, 3]])
    equal(result.pressure, [[4, 3]])
    equal(result.face_force[:, 1:4], 0)
    equal(result.face_force[:, 0], [[0, 0, -3]])


@pytest.mark.parametrize(('dt', 'conductance'), [(0, 1), (1, 0)])
def test_no_flow(points, dt, conductance):
    result = advance(points, openings=[[0, 1]], dt=dt, conductance=conductance)
    for field in (result.transfer, result.energy_transfer, result.flux):
        equal(field, 0)
    equal(result.gas, [[2, 1]])
    equal(result.energy, [[8, 4]])


@pytest.mark.parametrize('failure', ['previous', 'inverted', 'collapsed', 'inactive', 'nonfinite'])
def test_invalid_neighbor(points, failure):
    current = points.copy()
    active = np.ones(7, dtype=bool)
    if failure == 'previous':
        points[0, 3, 2] = -1
    elif failure == 'inactive':
        active[2] = False
    else:
        current[0, 3, 2] = {'inverted': -1, 'collapsed': 0, 'nonfinite': np.nan}[failure]
    result = advance(points, current, active=active, heat=[10, 2], openings=[[0, 1], [-1, 0]],
                     external_pressure=1)
    equal(result.valid, [[False, True]])
    equal(result.previous_volume, [[{'previous': -1, 'inactive': 0}.get(failure, 1), 2]])
    equal(result.volume, [[{'previous': 1, 'inverted': -1}.get(failure, 0), 2]])
    equal(result.work, 0)
    equal(result.transfer, 0)
    equal(result.energy_transfer, 0)
    equal(result.energy, [[8, 6]])
    equal(result.gas, [[2, 1]])
    equal(result.pressure, [[0, 3]])
    equal(result.temperature, [[0, 6]])
    equal(result.face_force[:, 0], [[0, 0, 6]])
    equal(result.face_force[:, 1:4], 0)


def test_broken_membrane(points):
    result = advance(points, active=np.arange(7) != 0, heat=1, openings=[[0, 1]])
    equal(result.valid, False)
    equal(result.energy, [[8, 4]])
    equal(result.node_force, 0)


def test_mixed_donors(points):
    batch = np.repeat(points, 3, axis=0)
    current = batch.copy()
    current[1, 4, 2] = np.nan
    gas = np.array([[2, 1], [1, 2], [1, 2]], dtype=points.dtype)
    energy = np.array([[8, 4], [1, 10], [1, 10]], dtype=points.dtype)
    result = advance(batch, current, gas=gas, energy=energy, openings=[[0, 1]], conductance=1)
    equal(result.valid, [[True, True], [True, False], [True, True]])
    equal(result.transfer, [[2], [0], [-2]])
    equal(result.energy_transfer, [[8], [0], [-10]])
    equal(result.gas, [[0, 3], [1, 2], [3, 0]])
    equal(result.energy, [[0, 12], [1, 10], [11, 0]])
    equal(result.energy.sum(axis=1), [12, 11, 11])
    equal(result.gas.sum(axis=1), [3, 3, 3])
    equal(gas, [[2, 1], [1, 2], [1, 2]])
    equal(energy, [[8, 4], [1, 10], [1, 10]])


@pytest.mark.parametrize('inputs', [dict(cv=0), dict(heat=-9), dict(gas=[0, 1]), dict(dt=-1),
                                    dict(energy=[np.nan, 1]), dict(openings=[[0, 0]])])
def test_invalid_state(points, inputs):
    with pytest.raises(ValueError):
        advance(points, **inputs)


@pytest.mark.parametrize('size', [1, 7, 129])
def test_moving_membrane(points, size):
    dtype = points.dtype
    previous = np.repeat(points, size, axis=0)
    current = previous.copy()
    current[:, :3, 2] = np.linspace(-0.25, 0.375, size, dtype=dtype)[:, None]
    heat = np.linspace(0, 1, size, dtype=dtype)[:, None]
    step = np.linspace(0.125, 0.25, size, dtype=dtype)
    result = advance(previous, current, heat=heat, dt=step, openings=[[0, 1]],
                     conductance=0.25, cv=2, external_pressure=0.25)
    equal(result.valid, True)
    equal(result.previous_volume, np.tile([1, 2], (size, 1)))
    for name, field in result._asdict().items():
        assert field.dtype == (np.bool_ if name == 'valid' else dtype)

    shift = current[:, 0, 2].astype(float)
    upper, lower = 1 - shift, 2 + shift
    volume = np.column_stack((upper, lower))
    adiabatic = [8, 4] / np.sqrt(volume / [1, 2])
    heated = adiabatic + heat.astype(float)
    initial = heated / (2 * volume)
    flux = (initial[:, :1] - initial[:, 1:]) / 4
    transfer = step[:, None].astype(float) * flux
    transport = transfer * heated[:, :1] / 2
    gas = [2, 1] + transfer * [-1, 1]
    energy = heated + transport * [-1, 1]
    temperature = energy / (2 * gas)
    pressure = gas * temperature / volume
    top, bottom = (pressure - 0.25).T
    force = np.zeros((size, 7, 3))
    force[:, 0, 2] = 3 * (bottom - top)
    for offset, height, gauge, sign in [(1, upper, top, 1), (4, lower, bottom, -1)]:
        force[:, offset] = np.column_stack((1.5 * height * gauge, height * gauge, sign * 3 * gauge))
        force[:, offset + 1, 0] = -1.5 * height * gauge
        force[:, offset + 2, 1] = -height * gauge
    weights = (np.arange(5)[:, None, None] == FACES).any(axis=2) / 3

    def check(name, actual, reference, magnitude=None):
        assert actual.shape == reference.shape
        bound = 16 * np.finfo(dtype).eps * (1 + (abs(reference) if magnitude is None else magnitude))
        ratio = np.max(abs(actual.astype(float) - reference) / bound)
        assert ratio <= 1, name

    for name, reference in [('volume', volume), ('initial_pressure', initial), ('flux', flux),
                            ('transfer', transfer), ('energy_transfer', transport), ('gas', gas),
                            ('energy', energy), ('temperature', temperature), ('pressure', pressure),
                            ('face_force', force)]:
        check(name, getattr(result, name), reference)
    check('work', result.work, [8, 4] - adiabatic, [8, 4] + adiabatic)
    check('node_force', result.node_force, weights @ force, weights @ abs(force))
    check('total energy', result.energy.sum(axis=1), heated.sum(axis=1))
    check('total mass', result.gas.sum(axis=1), np.full(size, 3.0))


def _inputs(case, count):
    previous = np.repeat(np.array([POINTS], np.float32), count, axis=0)
    position = previous.copy()
    inputs = dict(previous_position=previous, position=position, faces=FACES, sides=SIDES,
                  gas=[2, 1], energy=[8, 2], heat=[0.5, -0.25], openings=[[0, 1], [0, -1], [-1, 1]],
                  conductance=[0.125, 0.25, 0.5], dt=0.25, external_pressure=1.5, external_temperature=3.)
    if case == 'compression':
        position[:, 3, 2] = 0.5
        inputs.update(openings=EMPTY, conductance=0)
    elif case == 'expansion':
        position[:, 4, 2] = -4
        inputs.update(cv=2, gas_constant=3, conductance=0)
    elif case == 'membrane':
        position[:, 1, 2] = 0.375
        inputs.update(dt=0, energy=[2, 14])
    elif case == 'limit':
        inputs.update(conductance=[3, 2, 1], dt=1, gas=[0.5, 2], external_pressure=4)
    elif case == 'reverse':
        inputs.update(gas=[0, 3], energy=[0, 12], heat=[7, 1], cv=2, external_pressure=5)
    elif case == 'disconnect':
        active = np.ones((count, len(FACES)), bool)
        active[::2, 2] = False
        active[1::3, 0] = False
        inputs.update(active=active, conductance=np.arange(count * 3).reshape(count, 3) % 3)
    elif case == 'invalid-frame':
        previous[::2, 3, 2] = -1
        position[1::2, 4, 2] = 0
        previous[-1, 4, 0] = np.nan
    elif case == 'internal':
        inputs.update(openings=[[0, 1]], conductance=0.25, heat=0, dt=0.5)
    elif case == 'rewound':
        position[:, 2, 1] = 2.5
        inputs.update(faces=FACES[::-1, ::-1], sides=SIDES[::-1, ::-1], gas_constant=2,
                      openings=[[1, 0], [-1, 0], [1, -1]], dt=0.0625)
    elif case == 'batch':
        rng = np.random.default_rng(152)

        def sample(low, high, *tail):
            return rng.uniform(low, high, (count, *tail)).astype(np.float32)

        previous[:, 3:, 2] *= sample(0.75, 1.25, 2)
        position[:, 3:, 2] *= sample(0.7, 1.3, 2)
        position[:, 1, 2] = sample(-0.2, 0.2)
        conductance = sample(0, 0.35, 3)
        conductance[::3, 0] = 0
        inputs.update(gas=sample(1, 3, 2), energy=sample(1, 5, 2), heat=sample(-0.1, 0.4, 2),
                      conductance=conductance, dt=sample(0.05, 0.3), external_pressure=sample(0.5, 2),
                      external_temperature=sample(1, 4), cv=2, gas_constant=1)
    return inputs


def _check(actual, expected, inputs):
    from neuron_sim.cloth.loads.cloth_chamber_energy import kernel

    assert actual._fields == expected._fields == kernel.BINDING.writes
    loads = np.zeros_like(expected.node_force, dtype=np.float64)
    np.add.at(loads, (slice(None), inputs['faces']), np.abs(expected.face_force[:, :, None].astype(np.float64)) / 3)
    energy = np.asarray(inputs['energy'], np.float32).astype(np.float64)
    scales = dict(node_force=loads, work=energy + np.abs(energy - expected.work))
    for name, got, want in zip(expected._fields, actual, expected, strict=True):
        assert got.shape == want.shape and got.dtype == want.dtype
        if name == 'valid':
            np.testing.assert_array_equal(got, want)
            continue
        reference = want.astype(np.float64)
        error = np.abs(got - reference)
        bound = 16 * np.finfo(np.float32).eps * (1 + scales.get(name, np.abs(reference)))
        ratio = error / bound
        assert np.all(ratio <= 1), name
    for name in ('work', 'initial_pressure', 'pressure', 'temperature', 'gas', 'energy'):
        np.testing.assert_array_equal(getattr(actual, name)[~expected.valid], getattr(expected, name)[~expected.valid])
    for name in ('flux', 'transfer', 'energy_transfer', 'work', 'gas', 'temperature'):
        want = getattr(expected, name)
        np.testing.assert_array_equal(getattr(actual, name)[want == 0], 0)
    np.testing.assert_array_equal(actual.node_force[loads == 0], 0)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('level', ['nki', 'trn2'])
@pytest.mark.parametrize('case', ['compression', 'expansion', 'membrane', 'limit', 'reverse', 'disconnect',
                                  'invalid-frame', 'internal', 'rewound', 'batch'])
def test_chamber(tmp_path, level, case):
    from nki import _config

    from neuron_sim.cloth.loads.cloth_chamber_energy import kernel
    from tests.support.kernel_contract_checks import simulator_only

    count = 129 if case == 'batch' else 7 if case in ('disconnect', 'invalid-frame') else 1
    inputs = _inputs(case, count)
    expected = numpy_ref(**inputs)
    if level == 'nki':
        with simulator_only():
            actual = kernel.cloth_chamber_energy(**inputs)
    else:
        tools = compiled.namespace()
        launches = []

        def launch(program, *args):
            folder = tmp_path / str(len(launches))
            folder.mkdir()
            with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
                neff, outputs = tools['compile_trn2'](program.function, *args, artifacts_dir=str(folder),
                                                      simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            launches.append(neff)
            report = segment_resources(folder)
            assert 0 < report['sbuf_bytes_per_partition'] <= kernel.conv.CAPACITY
            assert report['instructions']['DMA'] <= program.instructions['DMA']
            assert np.isin(outputs[2], [0, 1]).all()
            return outputs

        actual = kernel.cloth_chamber_energy(**inputs, launch=launch)
        assert len(launches) == (count + 127) // 128
    _check(actual, expected, inputs)
    if case == 'internal':
        np.testing.assert_array_equal(actual.energy.sum(axis=1), 10)
    if case == 'limit':
        assert actual.gas[0, 0] == 0 and actual.energy[0, 0] == 0
    if case == 'membrane':
        assert actual.face_force[0, 0, 2] > 0
