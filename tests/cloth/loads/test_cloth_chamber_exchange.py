"""Two tetrahedra with a single common base, volumes 1 and 2.

Compare physical NKI and compiled trn2 batches to the reference, including history.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.cloth.loads.cloth_chamber_exchange.reference import cloth_chamber_exchange
from neuron_sim.cloth.loads.cloth_chamber_exchange.reference import ClothChamberExchange
from neuron_sim.cloth.loads.cloth_chamber_exchange.reference import cloth_chamber_exchange as reference
from tests.support import compiled

POINTS = np.array([[0, 0, 0], [1, 0, 0], [0, 2, 0], [0, 0, 3], [0, 0, -6]])
FACES = np.array([[0, 2, 1], [1, 2, 3], [0, 3, 2], [0, 1, 3], [2, 1, 4], [0, 2, 4], [0, 4, 1]])
SIDES = np.array([[0, 1]] + [[0, -1]] * 3 + [[1, -1]] * 3)
EMPTY = np.empty((0, 2), dtype=int)
equal = np.testing.assert_array_equal


@pytest.fixture(params=[np.float32, np.float64])
def position(request):
    return POINTS[None].astype(request.param)


def test_shared_membrane(position):
    result = cloth_chamber_exchange(position, FACES, SIDES, [15, 6], [[0, 1]], 1, 0.5, 3)
    equal(result.valid, [[True, True]])
    equal(result.volume, [[1, 2]])
    equal(result.initial_pressure, [[15, 3]])
    equal(result.flux, [[12]])
    equal(result.transfer, [[6]])
    equal(result.gas, [[9, 12]])
    equal(result.pressure, [[9, 6]])
    equal(result.face_force, [[[0, 0, -3], [18, 9, 6], [-18, 0, 0], [0, -9, 0],
                               [18, 9, -3], [-18, 0, 0], [0, -9, 0]]])
    equal(result.node_force, [[[-12, -6, -1], [12, 0, 0], [0, 6, 0], [0, 0, 2], [0, 0, -1]]])
    equal(result.node_force.sum(axis=1), 0)
    equal(np.cross(position, result.node_force).sum(axis=1), 0)


def test_reverse_flow_and_winding(position):
    result = cloth_chamber_exchange(position, FACES[:, ::-1], SIDES[:, ::-1], [2, 20], [[0, 1]], 0.5, 0.5)
    equal(result.flux, [[-4]])
    equal(result.gas, [[4, 18]])
    equal(result.face_force[:, 0], [[0, 0, 5]])


@pytest.mark.parametrize('order', [[0, 1, 2], [2, 0, 1]])
def test_competing_outlets(position, order):
    openings = np.array([[0, 1], [-1, 0], [1, 0]])[order]
    result = cloth_chamber_exchange(position, FACES, SIDES, [12, 0], openings, np.array([1, 2, 3])[order], 2)
    equal(result.transfer, np.array([[2, -4, -6]])[:, order])
    equal(result.flux, np.array([[1, -2, -3]])[:, order])
    equal(result.gas, [[0, 8]])
    equal(result.pressure, [[0, 4]])


def test_closed_depletion(position):
    result = cloth_chamber_exchange(position, FACES, SIDES, [0, 24], [[0, 1], [1, 0]], [3, 1], 4)
    equal(result.transfer, [[-18, 6]])
    equal(result.gas, [[24, 0]])
    equal(result.gas.sum(axis=1), [24])


def test_three_chamber_network(position):
    points = np.concatenate((position, position[:, :4] + 8), axis=1)
    faces = np.vstack((FACES, FACES[:4] + 5))
    sides = np.vstack((SIDES, [[2, -1]] * 4))
    openings = [[0, 1], [2, 0]]
    first = cloth_chamber_exchange(points, faces, sides, [12, 8, 0], openings, [3, 1], 1)
    equal(first.volume, [[1, 2, 1]])
    equal(first.transfer, [[8, -4]])
    equal(first.gas, [[0, 16, 4]])
    second = cloth_chamber_exchange(points, faces, sides, first.gas, openings, [3, 1], 0.25)
    equal(second.transfer, [[-6, 1]])
    equal(second.gas, [[7, 10, 3]])
    equal(second.gas.sum(axis=1), [20])
    equal(first.gas, [[0, 16, 4]])


def test_inflow_not_spent_in_same_step(position):
    result = cloth_chamber_exchange(position, FACES, SIDES, [10, 4], [[0, 1], [1, -1]], [1, 5], 1)
    equal(result.transfer, [[8, 4]])
    equal(result.gas, [[2, 8]])


def test_exterior_supply(position):
    result = cloth_chamber_exchange(position, FACES, SIDES, [0, 4], [[0, -1], [-1, 1]], [2, 3], 2, 6)
    equal(result.transfer, [[-24, 24]])
    equal(result.gas, [[24, 28]])
    equal(result.face_force[:, 0], [[0, 0, -10]])


@pytest.mark.parametrize(('conductance', 'step'), [(0, 1), (3, 0)])
def test_closed_valve(position, conductance, step):
    result = cloth_chamber_exchange(position, FACES, SIDES, [3, 0], [[0, 1]], conductance, step)
    equal(result.transfer, 0)
    equal(result.flux, 0)
    equal(result.gas, [[3, 0]])
    equal(result.face_force[:, 0], [[0, 0, -3]])


def test_equal_pressure(position):
    result = cloth_chamber_exchange(position, FACES, SIDES, [6, 12], [[0, 1], [0, -1]], 9, 1, 6)
    equal(result.transfer, 0)
    equal(result.gas, [[6, 12]])
    equal(result.face_force, 0)
    equal(result.node_force, 0)


def test_disabled_membrane(position):
    result = cloth_chamber_exchange(position, FACES, SIDES, [4, 8], EMPTY, 0, 1, 3, np.arange(7) != 0)
    equal(result.valid, False)
    equal(result.gas, [[4, 8]])
    assert result.flux.shape == (1, 0)
    equal(result.node_force, 0)


def test_invalid_shell_isolated(position):
    points = position.repeat(4, axis=0)
    points[:3, 3, 2] = [-3, 0, np.nan]
    active = np.ones((4, 7), dtype=bool)
    active[3, 2] = False
    result = cloth_chamber_exchange(points, FACES, SIDES, [5, 14], [[0, 1], [-1, 0], [1, -1]], 1, 0.5, 3, active)
    equal(result.volume[:, 0], [-1, 0, 0, 0])
    equal(result.valid, [[False, True]] * 4)
    equal(result.transfer, [[0, 0, 2]] * 4)
    equal(result.gas, [[5, 12]] * 4)
    equal(result.pressure, [[0, 6]] * 4)
    equal(result.face_force[:, 1:4], 0)
    equal(result.face_force[:, 0], [[0, 0, 3]] * 4)
    equal(result.node_force[:, 3], 0)
    assert np.isfinite(result.node_force).all()


@pytest.mark.parametrize('size', [1, 7, 129])
def test_batched_exchange(position, size):
    dtype = position.dtype
    rng = np.random.default_rng(28)
    points = (position * rng.uniform(0.8, 1.2, (size, 1, 3)) + rng.uniform(-1, 1, (size, 1, 3))).astype(dtype)
    gas = rng.uniform(2, 9, (size, 2)).astype(dtype)
    conductance = rng.uniform(0.1, 0.5, (size, 1)).astype(dtype)
    step = rng.uniform(0.05, 0.2, size).astype(dtype)
    ambient = rng.uniform(1, 2, size).astype(dtype)
    result = cloth_chamber_exchange(points, FACES, SIDES, gas, [[0, 1]], conductance, step, ambient)
    edges = points[:, 1:].astype(float) - points[:, :1].astype(float)
    width, depth = edges[:, 0, 0], edges[:, 1, 1]
    heights = edges[:, 2:, 2]
    base = width * depth / 2
    volumes = base[:, None] * abs(heights) / 3
    initial = gas / volumes
    rate = conductance[:, 0] * (initial[:, 0] - initial[:, 1])
    amount = step * rate
    updated = gas + np.column_stack((-amount, amount))
    pressure = updated / volumes
    gauge = pressure - ambient[:, None]
    forces = np.zeros((size, 7, 3))
    forces[:, 0, 2] = base * (pressure[:, 1] - pressure[:, 0])
    for chamber, index in enumerate([1, 4]):
        magnitude = abs(heights[:, chamber]) * gauge[:, chamber] / 2
        forces[:, index, 0] = depth * magnitude
        forces[:, index, 1] = width * magnitude
        forces[:, index, 2] = (1 - 2 * chamber) * base * gauge[:, chamber]
        forces[:, index + 1, 0] = -forces[:, index, 0]
        forces[:, index + 2, 1] = -forces[:, index, 1]
    weights = (np.arange(5)[:, None, None] == FACES).any(axis=-1) / 3
    ratios = {}

    def check(name, actual, expected, scale=None):
        assert actual.dtype == dtype and actual.shape == expected.shape
        bound = 16 * np.finfo(dtype).eps * (1 + (abs(expected) if scale is None else scale))
        ratios[name] = float(np.max(abs(actual.astype(float) - expected) / bound))
        assert ratios[name] <= 1, ratios

    equal(result.valid, True)
    check('volume', result.volume, volumes)
    check('initial', result.initial_pressure, initial)
    check('flux', result.flux[:, 0], rate)
    check('transfer', result.transfer[:, 0], amount)
    check('gas', result.gas, updated)
    check('pressure', result.pressure, pressure)
    check('face', result.face_force, forces)
    check('node', result.node_force, weights @ forces, weights @ abs(forces))
    check('total', result.gas.sum(axis=1), gas.astype(float).sum(axis=1))


@pytest.mark.parametrize('bad', ['duplicate', 'missing', 'winding', 'self', 'outside', 'negative'])
def test_invalid_model(position, bad):
    faces, sides = FACES.copy(), SIDES.copy()
    opening, conductance = [[0, 1]], 1
    if bad == 'duplicate':
        faces = np.vstack((faces, faces[0, ::-1]))
        sides = np.vstack((sides, [1, 0]))
    elif bad == 'missing':
        faces, sides = faces[1:], sides[1:]
    elif bad == 'winding':
        faces[0] = faces[0, ::-1]
    elif bad == 'self':
        opening = [[0, 0]]
    elif bad == 'outside':
        opening = [[0, 2]]
    else:
        conductance = -1
    with pytest.raises(ValueError):
        cloth_chamber_exchange(position, faces, sides, [4, 7], opening, conductance, 1)


KERNEL_POINTS = np.array([[0, 0, 0], [1, 0, 0], [0, 2, 0], [0, 0, 3], [0, 0, -6]], np.float32)
BOUND = 16 * np.finfo(np.float32).eps


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def launch(request, monkeypatch, tmp_path):
    from neuron_sim.runtime.conv import Kernel

    simulate = Kernel.simulate_batch
    calls = []
    if request.param == 'trn2':
        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        compiler = compiled.namespace()['compile_trn2']

    def run(program, *args):
        calls.append(program)
        if request.param == 'nki':
            outputs = simulate(program, *args)
        else:
            folder = tmp_path / str(len(calls))
            folder.mkdir()
            neff, outputs = compiler(program.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
        assert program.sbuf_peak <= 212984
        assert program.writes == ClothChamberExchange._fields
        for name, tile in zip(program.writes, outputs, strict=True):
            assert tile.dtype == (np.int32 if name == 'valid' else np.float32)
            assert tile.shape[:2] == (128, 1)
            if name == 'valid':
                assert np.isin(tile, (0, 1)).all()
        return outputs

    monkeypatch.setattr(Kernel, 'simulate_batch', run)
    return calls


def _check(launch, points, gas, openings, conductance, dt, exterior=0, active=True, faces=FACES, sides=SIDES):
    from neuron_sim.cloth.loads.cloth_chamber_exchange.kernel import cloth_chamber_exchange

    args = points, faces, sides, gas, openings, conductance, dt, exterior, active
    expected = reference(*args)
    before = len(launch)
    result = cloth_chamber_exchange(*args)
    assert len(launch) - before == (len(points) + 127) // 128
    np.testing.assert_array_equal(result.valid, expected.valid, strict=True)
    for name in expected._fields:
        if name == 'valid':
            continue
        actual = getattr(result, name)
        target = getattr(expected, name).astype(np.float64)
        assert actual.shape == target.shape and actual.dtype == np.float32
        magnitude = np.abs(target)
        if name == 'node_force':
            magnitude.fill(0)
            np.add.at(magnitude, (slice(None), faces), np.abs(expected.face_force.astype(np.float64)[:, :, None]) / 3)
        ratio = np.abs(actual - target) / (BOUND * (magnitude + 1))
        assert ratio.max(initial=0) <= 1, name
    invalid = ~expected.valid
    for name in ('initial_pressure', 'gas', 'pressure'):
        np.testing.assert_array_equal(getattr(result, name)[invalid], getattr(expected, name)[invalid])
    closed = (np.broadcast_to(conductance, expected.flux.shape) == 0) | (np.broadcast_to(dt, len(points))[:, None] == 0)
    for chamber in np.asarray(openings).T:
        closed |= (chamber >= 0) & invalid[:, chamber]
    for field in (result.transfer, result.flux):
        np.testing.assert_array_equal(field[closed], 0.)
    return result


@pytest.mark.parametrize('conductance,dt', [(0, 0.5), (1, 0)], ids=['closed', 'zero-step'])
def test_membrane_at_rest(launch, conductance, dt):
    result = _check(launch, KERNEL_POINTS[None], [15, 6], [[0, 1]], conductance, dt, 3)
    np.testing.assert_array_equal(result.gas, [[15, 6]])
    np.testing.assert_allclose(result.face_force[:, 0], [[0, 0, -12]], atol=BOUND, rtol=BOUND)


def test_kernel_competing_outlets(launch):
    result = _check(launch, KERNEL_POINTS[None], [12, 0], [[0, 1], [1, 0], [-1, 0]], [1, 2, 3], 2)
    np.testing.assert_allclose(result.transfer, [[2, -4, -6]], atol=BOUND, rtol=BOUND)
    np.testing.assert_array_equal(result.gas[:, 0], 0)


def test_reverse_and_external_supply(launch):
    points = np.tile(KERNEL_POINTS, (7, 1, 1))
    points[:, 4, 2] -= np.arange(7) * 0.75
    result = _check(launch, points, [0, 16], [[0, 1], [-1, 0], [1, -1]], [2, 3, 1], 2, 5)
    assert (result.flux[:, 0] < 0).all() and (result.flux[:, 1] > 0).all()
    assert result.flux[0, 2] > 0 > result.flux[-1, 2]


def test_dynamic_batches(launch):
    env = np.arange(129, dtype=np.float32)
    points = np.tile(KERNEL_POINTS, (len(env), 1, 1))
    points[:, 3, 2] += env * (3 / 128)
    points[:, 2, 0] += env / 256
    points[:, 4, 1] = -env / 128
    points += (env % 5)[:, None, None]
    gas = np.column_stack((6 + env / 64, 8 + env / 128))
    valves = np.column_stack((0.5 + env / 512, env % 3, env % 2))
    result = _check(launch, points, gas, [[0, 1], [0, -1], [-1, 1]], valves, (env % 7) / 16, 1 + env / 64)
    np.testing.assert_array_equal(result.volume[[0, -1]], [[1, 2], [2, 2]])
    assert result.flux[1, 0] > 0 > result.flux[-1, 0]


def test_disabled_collapsed_and_inverted(launch):
    points = np.tile(KERNEL_POINTS, (7, 1, 1))
    active = np.ones((7, 7), bool)
    active[0, 1] = False
    active[1, 0] = False
    points[2, 4] = points[2, 0]
    points[3, 3, 2] *= -1
    points[4, 4, 2] = np.inf
    points[5, 3, 0] = np.nan
    result = _check(launch, points, [6, 4], [[0, 1], [1, -1]], [1, 0.5], 0.25, 1, active)
    assert result.volume[3, 0] < 0
    np.testing.assert_array_equal(result.node_force[1], 0)


def test_sealed_without_ports(launch):
    _check(launch, KERNEL_POINTS[None], [4, 10], np.empty((0, 2), int), 0, 1, 2)


def test_incoming_not_available_until_next_step(launch):
    result = _check(launch, KERNEL_POINTS[None], [10, 4], [[0, 1], [1, -1]], [1, 5], 1)
    np.testing.assert_allclose(result.transfer, [[8, 4]], atol=BOUND, rtol=BOUND)
    np.testing.assert_allclose(result.gas, [[2, 8]], atol=BOUND, rtol=BOUND)


@pytest.mark.parametrize('reverse', [False, True], ids=['oblique', 'reoriented'])
def test_oblique_faces(launch, reverse):
    points = KERNEL_POINTS @ np.array([[1, 0.25, 0.5], [-0.5, 1, 0], [0.25, -0.5, 1.25]], np.float32)
    faces, sides = FACES.copy(), SIDES.copy()
    if reverse:
        faces[::2] = faces[::2, ::-1]
        sides[::2] = sides[::2, ::-1]
    _check(launch, points[None], [8, 5], [[1, 0], [0, -1]], [0.5, 1], 0.25, 1, faces=faces, sides=sides)


def test_equal_pressure_no_drive(launch):
    result = _check(launch, KERNEL_POINTS[None], [3, 6], [[1, 0], [-1, 1], [0, -1]], 5, 2, 3)
    np.testing.assert_array_equal(result.transfer, 0)
    np.testing.assert_array_equal(result.node_force, 0)


def test_small_pressure_differences(launch):
    delta = np.spacing(np.float32(3))
    points = np.tile(KERNEL_POINTS, (2, 1, 1))
    result = _check(launch, points, [[3 + delta, 6], [3 - delta, 6]], [[0, 1]], 2, 0.5)
    np.testing.assert_array_equal(result.transfer[:, 0], [delta, -delta])


def test_three_chamber_history(launch):
    points = np.vstack((KERNEL_POINTS, KERNEL_POINTS[:4] + 8))[None]
    faces = np.vstack((FACES, FACES[:4] + 5))
    sides = np.vstack((SIDES, [[2, -1]] * 4))
    openings = [[0, 1], [2, 0]]
    first = _check(launch, points, [12, 8, 0], openings, [3, 1], 1, faces=faces, sides=sides)
    np.testing.assert_allclose(first.gas, [[0, 16, 4]], atol=BOUND, rtol=BOUND)
    points[0, 4, 2] = -3
    second = _check(launch, points, first.gas, openings, [3, 1], 0.25, faces=faces, sides=sides)
    assert second.transfer[0, 0] < 0 < second.transfer[0, 1]
    np.testing.assert_allclose(second.gas.sum(), 20, atol=BOUND, rtol=BOUND)
