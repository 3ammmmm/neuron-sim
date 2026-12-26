"""Closed-form cases and an independent all-pairs mass ledger.

Check the same raw particle scenes on both NKI execution levels.
"""

from itertools import combinations
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.sph.transport.sph_phase_transfer.reference import run
from neuron_sim.sph.transport.sph_phase_transfer.reference import run as reference

BOUND = 16 * np.finfo(np.float32).eps


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def reference_scene(dtype, materials, stock, mass=None):
    size = len(stock)
    carrier = np.ones((1, size), dtype) if mass is None else np.array([mass], dtype)
    field = np.zeros((1, size, 3), dtype)
    field[..., 0] = np.arange(size) / 16
    field[..., 1] = stock
    field[..., 2] = 0.125
    return dict(pos=np.zeros((1, size, 3), dtype), material=np.array([materials], np.int32),
                mass=carrier, component_mass=field, component=1, saturation=carrier.copy(),
                partition=np.array([[1, 2, 0.5], [0, 1, 1.5], [0, 0, 1]], dtype),
                smoothing_length=1., rate=1., dt=1., valid=np.ones_like(carrier, bool))


def ledger(pos, material, mass, component_mass, saturation, component, partition, smoothing_length, rate, dt, valid):
    field = component_mass.astype(float)
    net = np.zeros(mass.shape)
    absolute = np.zeros_like(net)
    steps = np.broadcast_to(dt, (len(pos),))
    rows = []
    for env, points in enumerate(pos.astype(float)):
        carrier = mass[env].astype(float)
        stock = field[env, :, component]
        phase = material[env]
        active = valid[env] & np.isfinite(points).all(axis=1) & np.isfinite(carrier) & (carrier > 0)
        edges = []
        for first, second in combinations(np.flatnonzero(active), 2):
            if phase[first] == phase[second]:
                continue
            squared = sum(float(delta) ** 2 for delta in points[first] - points[second])
            if squared >= smoothing_length**2:
                continue
            low, high = sorted((first, second), key=phase.__getitem__)
            ratio = float(partition[phase[low], phase[high]])
            equilibrium = (stock[low] + stock[high]) / (carrier[low] + ratio * carrier[high])
            fraction = min(1., float(steps[env]) * rate * (1 - squared / smoothing_length**2) ** 3)
            change = fraction * (stock[low] - carrier[low] * equilibrium)
            donor, receiver = (low, high) if change > 0 else (high, low)
            edges.append((first, second, donor, receiver, abs(change)))
        row = []
        for first, second, donor, receiver, demand in edges:
            outgoing = sum(edge[4] for edge in edges if edge[2] == donor)
            incoming = sum(edge[4] for edge in edges if edge[3] == receiver)
            room = saturation[env, receiver] - stock[receiver]
            amount = min(demand, stock[donor] * demand / outgoing, room * demand / incoming) if demand else 0.
            row.append((first, second, -amount if first == donor else amount))
            net[env, donor] -= amount
            net[env, receiver] += amount
            absolute[env, donor] += amount
            absolute[env, receiver] += amount
        rows.append(row)
        stock[active] = np.clip(stock[active] + net[env, active], 0, saturation[env, active])
    pairs = np.full((len(pos), max(map(len, rows), default=0), 2), -1, np.int32)
    transfers = np.zeros(pairs.shape)
    for env, row in enumerate(rows):
        for slot, (first, second, amount) in enumerate(row):
            pairs[env, slot] = first, second
            transfers[env, slot] = amount, -amount
    return pairs, transfers, net, absolute, field


def reference_compare(name, actual, expected, scale=None, steps=1, precision=None):
    assert actual.shape == expected.shape
    dtype = actual.dtype if precision is None else precision
    size = abs(expected) if scale is None else scale
    bound = 16 * np.finfo(dtype).eps * steps * (size + 1)
    ratio = np.max(abs(actual.astype(float) - expected) / bound, initial=0.)
    assert ratio <= 1


def reference_check(case, reference=None, steps=1):
    before = {key: value.copy() for key, value in case.items() if isinstance(value, np.ndarray)}
    inputs = case if reference is None else reference
    pairs, transfers, net, absolute, field = ledger(**inputs)
    with np.errstate(all='raise'):
        result = run(**case)
    for key, value in before.items():
        assert value.tobytes() == case[key].tobytes()
    for key in ('component_mass', 'concentration', 'exchange', 'pair_exchange'):
        assert result[key].dtype == case['pos'].dtype
    np.testing.assert_array_equal(result['pair'], pairs, strict=True)
    np.testing.assert_array_equal(result['pair_valid'], pairs[..., 0] >= 0, strict=True)
    actual = result['pair_exchange']
    np.testing.assert_array_equal(actual[..., 0], -actual[..., 1])
    np.testing.assert_array_equal(np.sign(actual), np.sign(transfers))
    reference_compare('pairs', actual, transfers)
    reference_compare('exchange', result['exchange'], net, absolute, steps)
    updated = result['component_mass']
    channel = case['component']
    frozen = np.ones(field.shape, bool)
    frozen[..., channel] = absolute == 0
    assert updated[frozen].tobytes() == before['component_mass'][frozen].tobytes()
    reference_compare('mass', updated, field)
    carrier = case['mass'][..., None].astype(float)
    concentration = np.divide(field, carrier, out=np.zeros_like(field), where=(carrier > 0) & np.isfinite(carrier))
    reference_compare('concentration', result['concentration'], concentration)
    stock = updated[..., channel]
    active = case['valid'] & (case['mass'] > 0) & np.isfinite(case['pos']).all(axis=-1)
    assert np.all((stock[active] >= 0) & (stock[active] <= case['saturation'][active]))
    initial = inputs['component_mass'][..., channel].astype(float)
    remaining = stock.astype(float).sum(axis=1)
    scale = (abs(initial) + abs(field[..., channel])).sum(axis=1)
    reference_compare('conservation', remaining, initial.sum(axis=1), scale, steps, stock.dtype)
    return result, field


@pytest.mark.parametrize('stock', [[0.25, 1], [0.5, 0], [0, 1], [0.375, 1]])
def test_two_particle_equilibrium(dtype, stock):
    case = reference_scene(dtype, [0, 1], stock, [1, 2])
    result, _ = reference_check(case)
    expected = sum(stock) / 5
    reference_compare('equilibrium', result['concentration'][..., 1], np.array([[expected, 2 * expected]]))


def test_reference_shared_receiver(dtype):
    case = reference_scene(dtype, [0, 1, 0], [0.75, 0, 0.375])
    case['saturation'][0, 1] = 0.5625
    result, _ = reference_check(case)
    np.testing.assert_array_equal(result['exchange'], [[-0.375, 0.5625, -0.1875]])


def test_reference_shared_donor(dtype):
    case = reference_scene(dtype, [1, 0, 1], [0, 0.75, 0])
    result, _ = reference_check(case)
    np.testing.assert_array_equal(result['exchange'], [[0.375, -0.75, 0.375]])


def test_joint_limits_and_saturation(dtype):
    case = reference_scene(dtype, [0, 1, 0, 1, 1], [0.75, 0, 0.375, 0, 0.25])
    case['saturation'][0, [1, 4]] = [0.125, 0.25]
    result, _ = reference_check(case)
    assert result['exchange'][0, 4] == 0
    assert result['exchange'][0, 1] == 0.125


def test_reference_no_recycling(dtype):
    case = reference_scene(dtype, [0, 1, 2], [1, 0.25, 0])
    case['saturation'][0, 1] = 0.25
    result, _ = reference_check(case)
    assert result['pair_exchange'][0, 0, 0] == 0
    assert result['exchange'][0, 1] < 0


@pytest.mark.parametrize('size', [0, 1, 6])
def test_no_neighbors(dtype, size):
    case = reference_scene(dtype, [0, 0, 1, 2, -1, 0][:size], [0.5] * size)
    if size == 6:
        case['pos'][0, 2:4, 1] = [1, -2]
        case['valid'][0, 4] = False
        case['mass'][0, 5] = 0
    result, _ = reference_check(case)
    assert result['pair'].shape == (1, 0, 2)


def test_two_steps_rebuild(dtype):
    case = reference_scene(dtype, [2, 0, 1], [0.125, 0.875, 0.25])
    case['pos'][0, :, 0] = [-0.5, 0, 1.25]
    case['dt'] = 0.5
    first, field = reference_check(case)
    case['pos'][0, :, 0] = [-1.5, 0, 0.5]
    case['component_mass'] = first['component_mass']
    second, _ = reference_check(case, dict(case, component_mass=field), 2)
    np.testing.assert_array_equal(first['pair'], [[[0, 1]]])
    np.testing.assert_array_equal(second['pair'], [[[1, 2]]])


def test_batched_cloud(dtype):
    rng = np.random.default_rng(43)
    shape = (129, 9)
    carrier = rng.uniform(0.5, 2, shape).astype(dtype)
    field = rng.uniform(0, 0.5, (*shape, 3)).astype(dtype)
    case = reference_scene(dtype, [], [])
    case.update(pos=rng.uniform(-0.625, 0.625, (*shape, 3)).astype(dtype), mass=carrier,
                material=rng.integers(0, 3, shape), valid=rng.random(shape) > 0.1, component_mass=field,
                component=2, saturation=field[..., 2] + rng.uniform(0, 0.25, shape).astype(dtype),
                dt=np.linspace(0, 3, 129, dtype=dtype), rate=1.25, smoothing_length=0.875)
    case['valid'][1] = False
    case['pos'][2, 0] = np.nan
    result, _ = reference_check(case)
    assert not result['exchange'][0].any()
    assert result['exchange'][128].any()


@pytest.mark.parametrize('key,value', [('component', -1), ('rate', -1), ('dt', np.nan), ('smoothing_length', 0),
                                       ('partition', [[1, 0], [1, 1]]), ('saturation', [[0.25, 1]])])
def test_invalid_inputs(dtype, key, value):
    case = reference_scene(dtype, [0, 1], [0.5, 0])
    case[key] = value
    with pytest.raises(ValueError):
        run(**case)


def kernel_scene(material, stock, mass=None):
    count = len(stock)
    field = np.full((1, count, 3), .125, np.float32)
    field[..., 0] = np.arange(count) / 8
    field[..., 1] = stock
    carrier = np.ones((1, count), np.float32) if mass is None else np.array([mass], np.float32)
    return dict(pos=np.zeros((1, count, 3), np.float32), material=np.array([material], np.int32),
                mass=carrier, component_mass=field, saturation=carrier.copy(), component=1,
                partition=np.array([[0, 2, .5], [-1, 0, 1.5], [-2, -3, 0]], np.float32),
                smoothing_length=1., rate=1., dt=1., valid=np.ones_like(carrier, bool))


def kernel_compare(name, actual, expected, scale=None):
    assert actual.shape == expected.shape
    assert_array_equal(np.isfinite(actual), np.isfinite(expected))
    finite = np.isfinite(expected)
    assert_array_equal(actual[~finite], expected[~finite])
    target = expected[finite].astype(np.float64)
    limit = BOUND * (1 + (abs(target) if scale is None else scale[finite]))
    ratio = abs(actual[finite].astype(np.float64) - target) / limit
    assert ratio.max(initial=0) <= 1, name


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def kernel_check(request, tmp_path):
    from neuron_sim.sph.transport.sph_phase_transfer import kernel

    def execute(case):
        if request.param == 'nki':
            return kernel.run(**case)
        from tests.support.compiled import fresh

        leaf, data = kernel._prepare(**case, G=1)
        compile_trn2 = fresh().compile_trn2

        def compiled(*args):
            folder = tmp_path / str(len(list(tmp_path.iterdir())))
            folder.mkdir()
            neff, outputs = compile_trn2(leaf.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            log = (folder / 'log-neuron-cc.txt').read_text()
            assert '--target trn2' in log and '--lnc 1' in log and 'bir_sim finished' in log
            for index, tile in enumerate(outputs):
                assert_array_equal(tile, np.load(folder / 'sg00' / f'output_{index}-birsim.npy'), strict=True)
            return outputs

        return kernel._launch(leaf, data, compiled)

    def verify(case, previous=None):
        inputs = case if previous is None else dict(case, component_mass=previous['component_mass'])
        expected = reference(**inputs)
        before = case['component_mass'].copy()
        result = execute(case)
        assert_array_equal(before, case['component_mass'], strict=True)
        assert result.keys() == expected.keys()
        for name in ('pair', 'pair_valid'):
            assert_array_equal(result[name], expected[name], strict=True)
        for name in ('pair_exchange', 'exchange', 'component_mass', 'concentration'):
            assert result[name].dtype == expected[name].dtype == np.float32
            kernel_compare(name, result[name], expected[name])
        flux = result['pair_exchange']
        assert_array_equal(flux[..., 0], -flux[..., 1])
        assert_array_equal(np.sign(flux), np.sign(expected['pair_exchange']))
        field = result['component_mass']
        frozen = np.ones_like(field, bool)
        frozen[..., case['component']] = expected['exchange'] == 0
        assert field[frozen].tobytes() == before[frozen].tobytes()
        channel = case['component']
        initial = before[..., channel].astype(float)
        final = field[..., channel].astype(float)
        kernel_compare('conservation', final.sum(axis=1), initial.sum(axis=1), abs(initial).sum(axis=1))
        return result, expected

    return verify


@pytest.mark.parametrize('stock', [[.25, 1], [.5, 0], [0, 1]], ids=['equilibrium', 'forward', 'reverse'])
def test_partition(kernel_check, stock):
    result, _ = kernel_check(kernel_scene([0, 1], stock, [1, 2]))
    low = sum(stock) / 5
    kernel_compare('equilibrium', result['concentration'][..., 1], np.array([[low, 2 * low]]))


def test_kernel_shared_donor(kernel_check):
    result, _ = kernel_check(kernel_scene([1, 0, 1], [0, .75, 0]))
    assert_array_equal(result['exchange'], [[.375, -.75, .375]])


def test_kernel_shared_receiver(kernel_check):
    case = kernel_scene([0, 1, 0], [.75, 0, .375])
    case['saturation'][0, 1] = .5625
    result, _ = kernel_check(case)
    assert_array_equal(result['exchange'], [[-.375, .5625, -.1875]])


def test_joint_saturation(kernel_check):
    case = kernel_scene([0, 1, 0, 1, 1], [.75, 0, .375, 0, .25])
    case['saturation'][0, [1, 4]] = [.125, .25]
    result, _ = kernel_check(case)
    assert_array_equal(result['exchange'][0, [1, 4]], [.125, 0])


def test_kernel_no_recycling(kernel_check):
    case = kernel_scene([0, 1, 2], [1, .25, 0])
    case['saturation'][0, 1] = .25
    result, _ = kernel_check(case)
    assert result['pair_exchange'][0, 0, 0] == 0
    assert result['exchange'][0, 1] < 0


def test_empty_support(kernel_check):
    case = kernel_scene([0, 0, 1, 2, -1, 1, 2], [.5] * 7)
    case['pos'][0, 2:4, 2] = [1, -2]
    case['valid'][0, 4] = False
    case['mass'][0, 5:] = [0, np.inf]
    result, _ = kernel_check(case)
    assert result['pair'].shape == (1, 0, 2)


def test_rebuild(kernel_check):
    case = kernel_scene([2, 0, 0, 1], [.125, .875, .25, .5])
    case['pos'][0, :, 0] = [-.5, 0, 1.25, 3]
    case['dt'] = .5
    first, expected = kernel_check(case)
    assert_array_equal(first['pair'], [[[0, 1]]])
    case['component_mass'] = first['component_mass']
    case['pos'][0, 2, 0] = .375
    case['material'][0, 0] = 0
    case['material'][0, 2] = 1
    second, _ = kernel_check(case, expected)
    assert_array_equal(second['pair'], [[[0, 2], [1, 2]]])


@pytest.mark.parametrize('nenv', [7, 129])
def test_cloud(kernel_check, nenv):
    rng = np.random.default_rng(143)
    shape = (nenv, 6)
    case = kernel_scene([], [])
    field = rng.uniform(0, .5, (*shape, 3)).astype(np.float32)
    case.update(pos=rng.uniform(-.5, .5, (*shape, 3)).astype(np.float32),
                material=rng.integers(0, 3, shape), valid=rng.random(shape) > .1,
                mass=rng.uniform(.5, 2, shape).astype(np.float32), component_mass=field, component=2,
                saturation=field[..., 2] + rng.uniform(0, .25, shape).astype(np.float32),
                smoothing_length=.875, rate=1.25, dt=np.linspace(0, 3, nenv, dtype=np.float32))
    case['valid'][1] = False
    case['pos'][2, 0] = np.nan
    case['mass'][3, :3] = [np.nan, -1, np.inf]
    result, _ = kernel_check(case)
    assert not result['exchange'][0].any()
    assert not result['pair_valid'][1].any()
    assert result['exchange'][-1].any()
