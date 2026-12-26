"""Two pyramids sharing a triangular membrane, plus independent stitch lips, then the kernel against the reference.

The kernel cases exercise the same signed seam ledger and shared membrane at both levels.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.cloth.seams.cloth_seam_vent.static import BINDING
from neuron_sim.cloth.seams.cloth_seam_damage.reference import advance
from neuron_sim.cloth.seams.cloth_seam_vent.reference import ClothSeamVent, cloth_seam_vent
from tests.support import compiled as compiled_support
from tests.support.chip_probe import resources

FACES = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3], [0, 4, 1], [0, 2, 4], [2, 1, 4]])
SIDES = np.array([[0, 1]] + [[0, -1]] * 3 + [[1, -1]] * 3)
EDGES = np.array([[[5, 6], [7, 8]]])
equal = np.testing.assert_array_equal


@pytest.fixture(params=[np.float32, np.float64])
def position(request):
    return np.array([[[0, 0, 0], [2, 0, 0], [0, 3, 0], [0, 0, 1], [0, 0, -2],
                      [0, 0, 0], [4, 0, 0], [3, 1, 0], [-1, 1, 0]]], dtype=request.param)


def vent(position, openings=((0, -1),), **changes):
    inputs = dict(gas=[12, 8], damage=1, permeability=1, dt=0.25, faces=FACES, sides=SIDES,
                  edges=np.repeat(EDGES, len(openings), axis=0), coordinate=[0.25, 0.5], width=1)
    return cloth_seam_vent(position, openings=openings, **(inputs | changes))


@pytest.mark.parametrize('damage,distance', [(0, 2), (0.75, 1), (1, 0)])
def test_sealed(position, damage, distance):
    position[:, 7:, 1] = distance
    result = vent(position, damage=damage)
    equal(result.gap, [[distance]])
    for field in (result.area, result.conductance, result.transfer, result.flux, result.external_loss):
        equal(field, 0)
    equal(result.gas, [[12, 8]])
    equal(result.face_force[:, 0], [[0, 0, -24]])


def test_internal(position):
    result = vent(position, [[1, 0]], width=0.5, permeability=2)
    equal(result.area, [[0.5]])
    equal(result.transfer, [[-2]])
    equal(result.external_loss, [0])
    equal(result.gas, [[10, 10]])
    equal(result.pressure, [[10, 5]])
    equal(result.face_force[:, 0], [[0, 0, -15]])
    equal(result.node_force[:, 3], [[0, 0, 10]])


def test_single_discharge(position):
    result = vent(position, external_pressure=2)
    equal(result.gas, [[9.5, 8]])
    equal(result.external_loss, [2.5])
    equal(result.flux, [[10]])
    equal(result.node_force[:, 3], [[0, 0, 7.5]])


def test_intake(position):
    result = vent(position, [[-1, 1]], external_pressure=20, dt=2)
    equal(result.external_loss, [-32])
    equal(result.gas, [[12, 40]])
    equal(result.node_force[:, 4], 0)


def test_distinct_strips_on_shell(position):
    edges = np.array([[[0, 1], [0, 2]], [[0, 3], [4, 0]]])
    result = vent(position, [[0, -1], [1, 0]], edges=edges, coordinate=[[0, 0.5], [0.5, 0.25]],
                  width=[0.5, 0.25])
    equal(result.gap, [[1.5, 2]])
    equal(result.transfer, [[2.25, -1]])
    equal(result.gas, [[8.75, 9]])
    equal(result.external_loss, [2.25])


@pytest.mark.parametrize('order', [[0, 1, 2], [2, 0, 1]])
def test_competition(position, order):
    pairs = np.array([[0, 1], [-1, 0], [1, -1]])[order]
    result = vent(position, pairs, width=np.array([3, 2, 4])[order], dt=1)
    assert np.all(result.gas >= 0)
    equal(result.transfer, np.array([[6, -6, 8]])[:, order])
    equal(result.gas, [[0, 6]])
    equal(result.external_loss, [14])
    equal(result.face_force[:, 0], [[0, 0, 9]])


def test_damage_replay(position):
    gas, history = np.array([[12, 8]], dtype=position.dtype), 0
    for distance, reset, damage, remaining in [(1, False, 0.5, 12), (1, False, 1, 9),
                                                (0, False, 1, 9), (2, False, 1, 4.5), (0, True, 0, 4.5)]:
        position[:, 7:, 1] = distance
        state = advance(position, np.zeros_like(position), EDGES, [0.25, 0.5], 2, 0, 1, 2, 0.25,
                        damage=history, reset=reset)
        equal(state.damage, [[damage]])
        before = gas.copy()
        result = vent(position, gas=gas, damage=state.damage)
        equal(gas, before)
        equal(result.gas, [[remaining, 8]])
        equal(result.external_loss, before[:, 0] - remaining)
        gas, history = result.gas, state.damage


def test_empty(position):
    result = vent(position, np.empty((0, 2), dtype=int))
    assert result.transfer.shape == (1, 0)
    equal(result.external_loss, [0])
    equal(result.gas, [[12, 8]])


def test_invalid_shell(position):
    result = vent(position, [[0, 1], [1, -1]], active=np.arange(7) != 1)
    equal(result.valid, [[False, True]])
    equal(result.transfer, [[0, 1]])
    equal(result.gas, [[12, 7]])
    equal(result.face_force[:, 0], [[0, 0, 10.5]])


def test_nonfinite_lip(position):
    position[:, 7, 0] = np.nan
    result = vent(position)
    equal(result.area, 0)
    equal(result.gas, [[12, 8]])


@pytest.mark.parametrize('changes', [dict(damage=1.2), dict(width=-1), dict(permeability=np.inf),
                                     dict(coordinate=-0.1), dict(edges=np.repeat(EDGES, 2, axis=0))])
def test_invalid_strip(position, changes):
    with pytest.raises(ValueError):
        vent(position, **changes)


def ledger(gas, volume, exterior, conductance, step, pairs):
    pressure = [*np.divide(gas, volume), exterior]
    demand = [step * coeff * (pressure[left] - pressure[right])
              for (left, right), coeff in zip(pairs, conductance, strict=True)]
    donors = [right if amount < 0 else left for (left, right), amount in zip(pairs, demand, strict=True)]
    factors = {}
    for chamber, stock in enumerate(gas):
        total = sum(abs(amount) for amount, source in zip(demand, donors, strict=True) if source == chamber)
        factors[chamber] = stock / total if total > stock else 1.0
    transfer = np.array([amount * factors.get(source, 1.0)
                         for amount, source in zip(demand, donors, strict=True)])
    accounts = np.array([*gas, 0.0])
    for (left, right), amount in zip(pairs, transfer, strict=True):
        accounts[left] -= amount
        accounts[right] += amount
    return transfer, accounts[:2], accounts[2]


def loads(points, pressure, exterior):
    boundary = [*pressure, exterior]
    faces = []
    face_terms = []
    nodes = np.zeros_like(points)
    terms = np.zeros_like(points)
    for face, (left, right) in zip(FACES, SIDES, strict=True):
        triangle = points[face]
        projected = []
        for axis in range(3):
            first, second = triangle[:, (axis + 1) % 3], triangle[:, (axis + 2) % 3]
            projected.append(first @ np.roll(second, -1) - second @ np.roll(first, -1))
        normal = np.array(projected) / 2
        contributions = (normal * boundary[left], -normal * boundary[right])
        faces.append(sum(contributions))
        face_terms.append(sum(map(abs, contributions)))
        for force in contributions:
            for vertex in face:
                nodes[vertex] += force / 3
                terms[vertex] += abs(force / 3)
    return faces, nodes, {'face_force': np.array(face_terms), 'node_force': terms}


@pytest.mark.parametrize('count', [1, 7, 129])
def test_deformed_batch(position, count):
    dtype = position.dtype
    rows = np.arange(count)
    points = np.repeat(position, count, axis=0)
    points[:, 1, 0] = 2 + rows % 5 / 8
    points[:, 2, 1] = 3 + rows % 7 / 8
    points[:, 3, 0] = rows % 4 / 8
    points[:, 4, 2] = -2 - rows % 3 / 4
    points[:, 7:, 1] = (0.7 + rows % 9 / 16)[:, None]
    points[:, 7:, 2] = 0.375
    pairs = np.array([[0, 1], [-1, 0], [1, -1]])
    damage = np.column_stack((rows % 2, np.ones(count), rows % 3 == 0))
    step = np.choose(rows % 3, [0.125, 0, 4]).astype(dtype)
    gas = np.column_stack((16 + rows % 6, 6 + rows % 4)).astype(dtype)
    exterior = (0.5 + rows % 3 / 8).astype(dtype)
    widths = np.array([0.25, 0.5, 1])
    fractions = np.array([[0.25, 0.5], [0.5, 0.25], [0.75, 0.125]])
    result = vent(points, pairs, gas=gas, damage=damage, dt=step, external_pressure=exterior,
                  width=widths, coordinate=fractions, permeability=[1, 0.5, 2])
    assert result._fields == BINDING.writes
    assert np.all(result.gas >= 0)
    equal(result.valid, True)
    equal(result.transfer[step == 0], 0)
    equal(result.flux[step == 0], 0)
    equal(result.area[damage == 0], 0)
    ratios = {}
    for index, current in enumerate(points.astype(float)):
        base = current[1, 0] * current[2, 1] / 2
        volume = base * np.array([1, -current[4, 2]]) / 3
        gap = np.sqrt(np.array([0, 0, 0.5]) ** 2 + current[7, 1] ** 2 + current[7, 2] ** 2)
        area = gap * widths * damage[index]
        conductance = area * [1, 0.5, 2]
        stock = gas[index].astype(float)
        outside, duration = float(exterior[index]), float(step[index])
        transfer, updated, loss = ledger(stock, volume, outside, conductance, duration, pairs)
        pressure = updated / volume
        faces, nodes, terms = loads(current, pressure, outside)
        expected = dict(gap=gap, area=area, conductance=conductance, volume=volume, initial_pressure=stock / volume,
                        transfer=transfer, flux=transfer / duration if duration else np.zeros(3), gas=updated,
                        external_loss=loss, pressure=pressure, face_force=faces, node_force=nodes)
        for name, reference in expected.items():
            actual = getattr(result, name)
            assert actual.dtype == dtype
            scale = terms.get(name, np.abs(reference))
            bound = 16 * np.finfo(dtype).eps * (1 + scale)
            ratio = np.max(np.abs(actual[index].astype(float) - reference) / bound)
            assert ratio <= 1, (name, index, ratio)
            ratios[name] = max(ratios.get(name, 0), float(ratio))


class Model(SimpleNamespace):
    def cache(self, key, factory):
        if key not in self.programs:
            self.programs[key] = factory()
        return self.programs[key]


class Data(SimpleNamespace):
    def replace(self, **updates):
        return Data(**(vars(self) | updates))


def scene(case):
    count = {'tail': 129, 'competition': 1, 'empty': 1}.get(case, 7)
    pairs = np.array([[0, 1], [-1, 0], [1, -1]])
    edges = np.array([[[5, 6], [7, 8]], [[6, 5], [8, 7]], [[5, 6], [8, 7]]])
    coordinate = np.array([[.25, .5], [.75, .5], [.25, .5]])
    width = np.array([3, 2, 4])
    if case == 'empty':
        pairs, edges, coordinate, width = pairs[:0], edges[:0], coordinate[:0], width[:0]
    if case == 'reordered':
        pairs = pairs[::-1, ::-1]
        edges, coordinate, width = edges[::-1], coordinate[::-1], width[::-1]
    topology = dict(faces=np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3], [0, 4, 1], [0, 2, 4], [2, 1, 4]]),
                    sides=np.array([[0, 1]] + [[0, -1]] * 3 + [[1, -1]] * 3), edges=edges, openings=pairs,
                    coordinate=coordinate, width=width)
    rest = [[0, 0, 0], [2, 0, 0], [0, 3, 0], [0, 0, 1], [0, 0, -2], [0, 0, 0], [4, 0, 0], [3, 1, 0], [-1, 1, 0]]
    position = np.tile(np.asarray(rest, np.float32), (count, 1, 1))
    gas = np.tile(np.array([12, 8], np.float32), (count, 1))
    damage = np.ones((count, len(edges)), np.float32)
    permeability = np.ones_like(damage)
    dt = np.ones(count, np.float32)
    exterior = np.zeros(count, np.float32)
    active = np.ones((count, 7), bool)
    if case == 'sealed':
        damage[:] = [0, .5, .999]
    elif case == 'coincident':
        position[:, 7:, 1] = 0
    elif case == 'internal':
        permeability[:, 1:] = 0
        dt[:] = .125
    elif case == 'intake':
        exterior[:] = 15
        dt[:] = .125
    elif case == 'reverse':
        gas[:] = [2, 20]
    elif case == 'paused':
        dt[:] = 0
    elif case == 'inactive':
        active[np.arange(count), np.arange(count)] = False
    elif case == 'invalid':
        position[0, 7, 0] = np.nan
        position[1, 3, 1] = np.inf
        position[2, 4] = position[2, 0]
        position[3, 3, 2] = -1
    elif case == 'tail':
        rows = np.arange(count)
        position[:, 1, 0] += rows % 5 / 8
        position[:, 2, 1] += rows % 7 / 8
        position[:, 3, 0] += rows % 4 / 8
        position[:, 4, 2] -= rows % 3 / 4
        position[:, 7:, 1] = (.7 + rows % 9 / 16)[:, None]
        position[:, 7, 2] = .75
        damage[::3, 0] = .25
        gas[:, 1] += rows / 32
        dt[:] = .03125
        exterior[:] = rows % 4 / 2
    elif case == 'distinct':
        edges[1:] = [[[0, 1], [0, 2]], [[0, 3], [4, 0]]]
        coordinate[1:] = [[0, .5], [.5, .25]]
        permeability[:] = [.125, .25, .5]
    elif case == 'dry':
        gas[:, 0] = 0
        exterior[:] = 3
    elif case == 'replay':
        damage[:] = .5
        dt[:] = .0625
    data = Data(nenv=count, dtype=np.float32, position=position, gas=gas, damage=damage, permeability=permeability,
                dt=dt, external_pressure=exterior, active=active)
    return Model(**topology, nvertex=len(rest), programs={}), topology, data


def compare(result, expected, data, topology):
    from neuron_sim.cloth.seams.cloth_seam_vent.kernel import BINDING

    limits = {}
    terms = np.zeros_like(expected.node_force, np.float64)
    for index, face in enumerate(topology['faces']):
        terms[:, face] += np.abs(expected.face_force[:, index:index + 1].astype(np.float64)) / 3
    limits['node_force'] = terms
    outside = (topology['openings'] == -1).any(axis=1)
    limits['external_loss'] = np.abs(expected.transfer[:, outside].astype(np.float64)).sum(axis=1)
    worst = (0., '', 0)
    for name, value, target in zip(BINDING.writes, result, expected, strict=True):
        assert value.dtype == target.dtype and value.shape == target.shape
        if name == 'valid' or not target.size:
            np.testing.assert_array_equal(value, target)
            continue
        assert np.isfinite(value).all(), name
        reference = target.astype(np.float64)
        ratio = np.abs(value - reference) / ((1 + limits.get(name, np.abs(reference))) * 16 * np.finfo(np.float32).eps)
        worst = max(worst, (float(ratio.max()), name, int(np.unravel_index(ratio.argmax(), ratio.shape)[0])))
        assert ratio.max() <= 1, (name, worst)
        if name in ('gap', 'area', 'conductance', 'transfer', 'flux', 'pressure', 'initial_pressure', 'face_force'):
            np.testing.assert_array_equal(value[target == 0], 0)
    unchanged = expected.gas == data.gas
    np.testing.assert_array_equal(result.gas[unchanged], data.gas[unchanged])
    assert (result.gas >= 0).all()


def compiled(program, args, folder):
    from nki import _config

    from neuron_sim.runtime.conv import CAPACITY

    folder.mkdir()
    tools = compiled_support.namespace()
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
        neff, outputs = tools['compile_trn2'](program.function, *args, artifacts_dir=str(folder),
                                             simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    log = (folder / 'log-neuron-cc.txt').read_text()
    assert '--target trn2' in log and 'bir_sim finished' in log
    report = resources(folder)
    assert 0 < report['sbuf_bytes_per_partition'] <= CAPACITY
    return outputs


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case', ['empty', 'sealed', 'coincident', 'internal', 'competition', 'intake', 'reverse',
                                  'paused', 'inactive', 'invalid', 'tail', 'distinct', 'dry', 'reordered', 'replay',
                                  'clear'])
def test_vent(level, case, tmp_path, monkeypatch):
    from neuron_sim.runtime.conv import CAPACITY, run_segment
    from tests.support.kernel_contract_checks import simulator_only
    from neuron_sim.cloth.seams.cloth_seam_vent.kernel import BINDING, build

    model, topology, data = scene(case)
    program = build(model)
    assert program.writes == ClothSeamVent._fields and 0 < program.sbuf_peak <= CAPACITY
    simulate = program.simulate_batch
    launches = []

    def launch(*args):
        outputs = simulate(*args) if level == 'nki' else compiled(program, args, tmp_path / str(len(launches)))
        bits = outputs[program.output_names.index('valid')]
        assert bits.dtype == np.int32 and np.isin(bits, [0, 1]).all()
        assert len(args) + len(outputs) == program.instructions['DMA']
        launches.append(len(outputs))
        return outputs

    monkeypatch.setattr(program, 'simulate_batch', launch)
    for frame in range(2 if case in ('replay', 'clear') else 1):
        expected = cloth_seam_vent(*(getattr(data, name) for name in BINDING.reads), **topology)
        if not frame:
            data = data.replace(**{key: np.full_like(value, 17) for key, value in zip(BINDING.writes, expected,
                                                                                      strict=True) if key != 'gas'})
        if level == 'nki':
            with simulator_only():
                updated, info = run_segment(model, data, BINDING.segment)
            assert info['executed'] == 'simulator'
        else:
            updated = program.simulate(data)
        assert len(launches) == (frame + 1) * ((data.nenv + 127) // 128)
        result = ClothSeamVent(*(getattr(updated, name) for name in BINDING.writes))
        compare(result, expected, data, topology)
        if case == 'competition':
            np.testing.assert_array_equal(result.transfer, [[6, -6, 8]])
            np.testing.assert_array_equal(result.gas, [[0, 6]])
        if case == 'clear' and frame:
            np.testing.assert_array_equal(result.face_force, 0)
            np.testing.assert_array_equal(result.node_force, 0)
        if case == 'replay':
            assert bool(result.area.any()) == bool(frame)
            updated.damage[:] = 1
            updated.position[:, 7:, 1] = 2
            updated.position[:, 3, 2] = 1.5
        if case == 'clear':
            updated.active[:] = False
        data = updated
