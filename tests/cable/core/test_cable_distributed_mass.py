"""Independent polynomial primitives and absolute nodal momentum balances, then the same dynamic frames through NKI and compiled trn2 instructions."""

from itertools import count
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.cable.core.cable_distributed_mass import reference as numpy_ref
from neuron_sim.cable.core.cable_distributed_mass.reference import run
from tests.support.compiled import fresh


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def check(actual, reference, dtype, scale=None):
    assert actual.dtype == dtype and actual.shape == reference.shape
    bound = 16 * np.finfo(dtype).eps * (1 + (np.abs(reference) if scale is None else scale))
    ratio = np.abs(actual.astype(np.float64) - reference) / bound
    assert np.all(ratio <= 1), ratio.max()


def integrate(grid, table):
    nenv, nnode = grid.shape
    width = np.zeros((nenv, table.shape[1], nnode - 1))
    mass = np.zeros_like(width)
    moment = np.zeros_like(width)
    nodal = np.zeros((*table.shape[:2], nnode))
    for env, points in enumerate(grid.astype(np.float64)):
        for slot, (start, end, first, last) in enumerate(table[env].astype(np.float64)):
            for edge, (left, right) in enumerate(zip(points[:-1], points[1:], strict=True)):
                lower, upper = max(start, left), min(end, right)
                if lower >= upper:
                    continue
                span = upper - lower
                slope = (last - first) / (end - start)
                constant = first + slope * (lower - start)
                integral = constant * span + slope * span**2 / 2
                local = constant * span**2 / 2 + slope * span**3 / 3
                width[env, slot, edge] = span
                mass[env, slot, edge] = integral
                moment[env, slot, edge] = lower * integral + local
                share = ((lower - left) * integral + local) / (right - left)
                nodal[env, slot, edge] += integral - share
                nodal[env, slot, edge + 1] += share
    return width, mass, moment, nodal


def verify(grid, base, velocity, before, after, incoming, outgoing, fixed):
    dtype = velocity.dtype
    old = integrate(grid, before)[-1]
    width, mass, moment, new = integrate(grid, after)
    total = base.astype(np.float64) + new.sum(axis=1)
    speed = velocity.astype(np.float64)
    initial = (base + old.sum(axis=1))[..., None] * speed
    momentum = initial.copy()
    scale = np.abs(initial)
    for slot in range(before.shape[1]):
        change = (new[:, slot] - old[:, slot])[..., None]
        transfer = (np.maximum(change, 0) * incoming[:, slot, None]
                    + np.minimum(change, 0) * outgoing[:, slot, None])
        momentum += transfer
        scale += np.abs(transfer)
    reaction = np.where(fixed[..., None], total[..., None] * speed - momentum, 0)
    expected = np.where(fixed[..., None], speed, momentum / total[..., None])
    saved = velocity.copy()
    with np.errstate(all='raise'):
        result = run(grid, base, velocity, before, after, incoming, outgoing, fixed)
    np.testing.assert_array_equal(velocity, saved, strict=True)
    for actual, reference in zip(result[:7], (width, mass, moment, new.sum(axis=1), total,
                                               np.where(fixed, 0, 1 / total), expected), strict=True):
        check(actual, reference, dtype)
    check(result.fixed_impulse, reaction, dtype, scale + np.abs(total[..., None] * speed))
    final = result.node_mass[..., None] * result.velocity
    check(final, momentum + reaction, dtype, scale + np.abs(reaction))
    np.testing.assert_array_equal(result.fixed_impulse[~fixed], 0)
    np.testing.assert_array_equal(result.inv_mass[fixed], 0)
    unchanged = fixed | (old == new).all(axis=1)
    assert result.velocity[unchanged].tobytes() == saved[unchanged].tobytes()
    np.testing.assert_array_equal(result.fixed_impulse[(old == new).all(axis=1)], 0)
    return result


def test_partial_triangle(dtype):
    velocity = np.zeros((1, 2, 3), dtype=dtype)
    result = run([0, 4], [1, 3], velocity, [[0, 0, 0, 0]], [[0, 2, 0, 6]], [3, -2, 1], 0)
    np.testing.assert_array_equal(result.segment_mass, [[[6]]])
    np.testing.assert_array_equal(result.mass_moment, [[[8]]])
    np.testing.assert_array_equal(result.attached_mass, [[4, 2]])
    np.testing.assert_array_equal(result.velocity, np.array([[[12, -8, 4], [6, -4, 2]]], dtype=dtype) / 5)


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_add_move_remove(dtype, nenv):
    rng = np.random.default_rng(4509)
    grid = np.broadcast_to([0, 0.5, 2, 3.25, 5], (nenv, 5)).astype(dtype)
    grid[:, 2] += rng.uniform(-0.25, 0.25, nenv)
    base = rng.uniform(1, 3, grid.shape).astype(dtype)
    velocity = rng.uniform(-1, 1, (*grid.shape, 3)).astype(dtype)
    fixed = rng.random(grid.shape) < 0.25
    fixed[:, 0] = True
    fixed[:, -1] = False
    empty = np.zeros((nenv, 3, 4), dtype=dtype)
    first = np.broadcast_to([[-1, 2.5, 0, 2], [0.25, 4.75, 1, 0.5], [5, 6, 1, 1]], empty.shape).astype(dtype)
    moved = first.copy()
    moved[:, 0, :2] += rng.uniform(0.5, 2.5, (nenv, 1))
    moved[:, 1, 1] = 0.25
    moved[:, 2] = [3.25, 7, 2, 0]
    before = empty
    for after in (first, moved, moved, empty):
        incoming, outgoing = rng.uniform(-1, 1, (2, nenv, 3, 3)).astype(dtype)
        result = verify(grid, base, velocity, before, after, incoming, outgoing, fixed)
        before, velocity = after, result.velocity
    np.testing.assert_array_equal(result.node_mass, base, strict=True)


def test_equal_mass_exchange(dtype):
    before = [[0, 2, 1, 1], [0, 0, 0, 0]]
    velocity = np.array([[[1, 2, -1], [1, 2, -1]]], dtype=dtype)
    result = run([0, 2], 1, velocity, before, before[::-1], [[9, 9, 9], [3, 0, 1]],
                 [[-1, 2, 1], [7, 7, 7]], [True, False])
    np.testing.assert_array_equal(result.node_mass, [[2, 2]])
    np.testing.assert_array_equal(result.velocity, [[[1, 2, -1], [3, 1, -1]]])
    np.testing.assert_array_equal(result.fixed_impulse, [[[-4, 2, 0], [0, 0, 0]]])


@pytest.mark.parametrize('intervals', [[], [[-2, 0, 1, 1], [3, 4, 1, 1]], [[1, 1, 1, 2]], [[0, 3, 0, 0]]])
def test_zero_coverage_or_density(dtype, intervals):
    table = np.asarray(intervals, dtype=dtype).reshape(-1, 4)
    velocity = np.full((1, 3, 3), -0., dtype=dtype)
    with np.errstate(all='raise'):
        result = run([0, 1, 3], 0, velocity, np.zeros_like(table), table, 5, 2)
    assert result.velocity.tobytes() == velocity.tobytes()
    for value in result[1:]:
        np.testing.assert_array_equal(value, 0)
    if len(table) and table[0, 2]:
        np.testing.assert_array_equal(result.coverage, 0)


def test_refine(dtype):
    table = np.array([[[-1, 4, 0, 2], [1, 3, 2, 0], [2, 6, 1, 1]]], dtype=dtype)
    coarse = np.array([[0, 2, 5]], dtype=dtype)
    _, mass, moment, _ = integrate(coarse, table)
    for grid in (coarse, np.array([[0, 0.125, 1.25, 2, 2.75, 3, 4.5, 5]], dtype=dtype)):
        result = run(grid, 1, np.zeros((*grid.shape, 3), dtype=dtype), table, table, 1, -1)
        check(result.segment_mass.sum(axis=2), mass.sum(axis=2), dtype)
        check(result.mass_moment.sum(axis=2), moment.sum(axis=2), dtype)
        check(result.attached_mass.sum(axis=1), mass.sum(axis=(1, 2)), dtype)
        check((grid * result.attached_mass).sum(axis=1), moment.sum(axis=(1, 2)), dtype)


def test_massless_release(dtype):
    velocity = np.ones((1, 2, 3), dtype=dtype)
    args = ([0, 1], 0, velocity, [[0, 1, 2, 2]], [[0, 0, 0, 0]], 0)
    with pytest.raises(ValueError, match='momentum'):
        run(*args, 0)
    result = run(*args, 1)
    np.testing.assert_array_equal(result.velocity, velocity, strict=True)
    np.testing.assert_array_equal(result.inv_mass, 0)


@pytest.mark.parametrize(('grid', 'interval'), [([0, 0], [0, 1, 1, 1]), ([0, 1], [1, 0, 1, 1]),
                                                ([0, 1], [0, 1, -1, 1]), ([0, 1], [0, 1, 0, np.inf])])
def test_invalid_material_data(dtype, grid, interval):
    with pytest.raises(ValueError):
        run(grid, 1, np.zeros((1, 2, 3), dtype=dtype), [[0, 0, 0, 0]], [interval], 0, 0)


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def launch(request, tmp_path, monkeypatch):
    if request.param == 'nki':
        return lambda kernel, data: kernel.simulate(data)

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    compiler = fresh()
    batches = count()

    def compiled(kernel, data):
        chunks = {name: [] for name in kernel.writes}
        for args in kernel.batches(data):
            folder = tmp_path / str(next(batches))
            folder.mkdir()
            neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                                  simulate_compiled=True)
            size = Path(neff).stat().st_size
            assert size > 0
            stats = compiler.instruction_counts(folder)
            assert stats['TENSOR_TENSOR'] and stats['RECIPROCAL']
            for name, tile in zip(kernel.writes, outputs, strict=True):
                assert tile.dtype == np.float32 and tile.shape[:2] == (128, kernel.G)
                chunks[name].append(tile.reshape(128 * kernel.G, *getattr(data, name).shape[1:]))
        return data.replace(**{name: np.concatenate(parts)[:data.nenv] for name, parts in chunks.items()})

    return compiled


def _check(name, actual, expected, scale=None):
    assert actual.shape == expected.shape and actual.dtype == np.float32
    assert np.isfinite(actual).all()
    target = expected.astype(np.float64)
    bound = 16 * np.finfo(np.float32).eps * (1 + (np.abs(target) if scale is None else scale))
    ratio = np.abs(actual - target) / bound
    assert ratio.max() <= 1, (name, np.unravel_index(ratio.argmax(), ratio.shape), ratio.max())


def _verify(data, result):
    from neuron_sim.cable.core.cable_distributed_mass import kernel as device

    expected = numpy_ref.run(*(getattr(data, key) for key in device.BINDING.reads))
    np.testing.assert_array_equal(result.invalid_momentum, 0)
    for name in expected._fields:
        _check(name, getattr(result, name), getattr(expected, name))
    old, new = (numpy_ref._integrate(data.arc, table)[-1].astype(np.float64) for table in (data.previous, data.current))
    delta = (new - old)[..., None]
    transfer = delta * np.where(delta > 0, data.velocity_in[:, :, None], data.velocity_out[:, :, None])
    initial = (data.base_mass + old.sum(axis=1))[..., None] * data.velocity
    momentum = initial + transfer.sum(axis=1) + expected.fixed_impulse
    scale = np.abs(initial) + np.abs(transfer).sum(axis=1) + np.abs(expected.fixed_impulse)
    _check('momentum', result.node_mass[..., None] * result.velocity, momentum, scale)
    unchanged = data.fixed | (old == new).all(axis=1) | (expected.node_mass == 0)
    assert result.velocity[unchanged].tobytes() == data.velocity[unchanged].tobytes()
    np.testing.assert_array_equal(result.inv_mass[data.fixed], 0)
    np.testing.assert_array_equal(result.fixed_impulse[~data.fixed], 0)
    np.testing.assert_array_equal(result.coverage, expected.coverage, strict=True)


@pytest.mark.simulator
@pytest.mark.parametrize(('case', 'nenv'), [
    ('cross', 1), ('overlap', 7), ('exchange', 3), ('withdraw', 9), ('fixed', 5),
    ('touch', 2), ('unchanged', 4), ('sequence', 7), ('tail', 129),
])
def test_frames(launch, case, nenv):
    from neuron_sim.cable.core.cable_distributed_mass import kernel as device

    rng = np.random.default_rng(145 + nenv)
    grid = np.tile(np.array([-.5, .25, 1.5, 2., 4.], np.float32), (nenv, 1))
    grid[:, 2] += rng.uniform(-.2, .2, nenv)
    base = rng.uniform(1., 3., grid.shape).astype(np.float32)
    velocity = rng.uniform(-1., 1., (*grid.shape, 3)).astype(np.float32)
    velocity[:, 0, 0] = -0.
    fixed = np.zeros_like(base, bool)
    fixed[:, (0, -1)] = case in ('fixed', 'tail', 'sequence')
    incoming = rng.uniform(-2., 2., (nenv, 2, 3)).astype(np.float32)
    outgoing = rng.uniform(-2., 2., incoming.shape).astype(np.float32)
    empty = np.zeros((nenv, 2, 4), np.float32)
    first = empty.copy()
    first[:, 0] = [-1., 2.75, .25, 1.5]
    first[:, 0, 1] += rng.uniform(-.25, .25, nenv)
    overlap = first.copy()
    overlap[:, 1] = [.6, 4.5, 2., .125]
    moved = overlap.copy()
    moved[:, 0, :2] += 1.25
    moved[:, 1, 1] = 1.75
    moved[::2, 1] = [1., 1., 7., 9.]
    previous, frames = empty, [first]
    if case == 'overlap':
        frames = [overlap]
    elif case == 'exchange':
        previous, frames = first, [first[:, ::-1]]
    elif case == 'withdraw':
        previous, frames = overlap, [empty]
    elif case == 'fixed':
        previous, frames = overlap, [moved]
        base[:, 0] = 0
    elif case == 'touch':
        frames = [np.array([[-2., -.5, 1., 2.], [4., 5., .5, 1.]], np.float32)]
        base.fill(0.)
    elif case == 'unchanged':
        previous, frames = overlap, [overlap.copy()]
    elif case == 'sequence':
        frames = [overlap, moved, empty, first]
    elif case == 'tail':
        moved[-1, 1] = [-.45, 3.25, .4, .7]
        previous, frames = overlap, [moved]
    kernel = device.build(grid.shape[1], 2)
    for current in frames:
        data = device._pack(grid, base, velocity, previous, current, incoming, outgoing, fixed)
        result = launch(kernel, data)
        _verify(data, result)
        velocity, previous = result.velocity, current


@pytest.mark.simulator
def test_massless_loss(launch):
    from neuron_sim.cable.core.cable_distributed_mass import kernel as device

    speed = np.zeros((1, 2, 3), np.float32)
    args = ([0, 1], 0, speed, [[0, 1, 1, 1]], [[0, 0, 0, 0]], 0, 1, [True, False])
    result = launch(device.build(2, 1), device._pack(*args))
    np.testing.assert_array_equal(result.invalid_momentum, [[0, 1]])
    np.testing.assert_array_equal(result.fixed_impulse[0, 0], .5)
    with pytest.raises(ValueError, match='massless'):
        numpy_ref.run(*args)


@pytest.mark.simulator
def test_nki_public_run(monkeypatch):
    import nki
    from neuron_sim.cable.core.cable_distributed_mass import kernel as device

    monkeypatch.setattr(numpy_ref, 'run', lambda *args: pytest.fail('unexpected reference dispatch'))
    monkeypatch.setattr(numpy_ref, '_integrate', lambda *args: pytest.fail('unexpected host integration'))
    speed = np.zeros((1, 2, 3), np.float32)
    blank = [[0, 0, 0, 0]]
    triangle = [[0, 2, 0, 6]]
    with patch.object(nki, 'simulate', wraps=nki.simulate) as simulate:
        result = device.run([0, 4], [1, 3], speed, blank, triangle, [3, -2, 1], 0)
        simulate.assert_called_once()
    np.testing.assert_array_equal(result.segment_mass, [[[6]]])
    np.testing.assert_array_equal(result.mass_moment, [[[8]]])
    np.testing.assert_array_equal(result.attached_mass, [[4, 2]])
    with pytest.raises(ValueError, match='massless'):
        device.run([0, 4], 0, speed, triangle, blank, 0, 1)
    empty = np.empty((0, 4), np.float32)
    assert device.run([0, 4], 1, speed, empty, empty, 0, 0).coverage.shape == (1, 0, 1)


@pytest.mark.simulator
def test_nki_rejects_wrong_endpoint(monkeypatch):
    from neuron_sim.cable.core.cable_distributed_mass import kernel as device

    pair = device._pair

    def wrong_endpoint(cx, first, second, low_weight, high_weight):
        return pair(cx, first, first, low_weight, high_weight)

    monkeypatch.setattr(device, '_pair', wrong_endpoint)
    data = device._pack([0, 4], 1, np.zeros((1, 2, 3), np.float32), [[0, 0, 0, 0]], [[0, 2, 0, 6]], 1, 0)
    result = device.build(2, 1).simulate(data)
    with pytest.raises(AssertionError, match='mass_moment'):
        _verify(data, result)
