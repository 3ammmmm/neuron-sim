"""Hand-listed exit/entry events and independent per-slot conservation checks.

The kernel cases compare the physical NKI and trn2 paths to the float32 reference interface.
"""

from math import fsum

import numpy as np
import pytest

from neuron_sim.mpm.domain.mpm_cell_resample.reference import Particles
from neuron_sim.mpm.core.mpm_layout import Layout
from neuron_sim.mpm.core.mpm_open_port.reference import Requests, State, run
from neuron_sim.mpm.core.mpm_quadratic_transfer.reference import run as transfer
from neuron_sim.mpm.core.mpm_open_port import reference

equal = np.testing.assert_array_equal


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


@pytest.fixture
def check(dtype):
    peak = 0.0

    def compare(actual, reference, scale):
        nonlocal peak
        assert actual.dtype == dtype
        ratio = abs(actual.astype(float) - reference) / (16 * np.finfo(dtype).eps * (scale + 1))
        assert np.all(ratio <= 1), ratio
        peak = max(peak, ratio.max(initial=0))

    yield compare


def scene(dtype, capacity, counts, nenv=1):
    layout = Layout(nenv, capacity, (6, 7, 8), 27, dtype)
    rng = np.random.default_rng(45)

    def records(width, offset):
        shape = (nenv, width)

        def real(*tail):
            return rng.uniform(-2, 3, shape + tail).astype(dtype)

        label = np.arange(nenv * width, dtype=np.int32).reshape(shape) + offset
        particles = Particles(np.zeros((*shape, 3), dtype), real(3), abs(real()) + 1, abs(real()) + 2,
                              label, np.ones(shape, bool), real(3, 3), real(3, 3), real(2, 2) + offset)
        return particles, real(2)

    particles, scalar = records(capacity, 0)
    templates, values = records(len(counts), 1000)
    templates.particle_position[:] = [-0.75, 0.25, 0.5]
    state = State(particles, scalar, particles.material.astype(np.int64) + 5, np.full(nenv, -1, np.int64))
    face = np.tile(np.arange(len(counts), dtype=np.int32) % 6, (nenv, 1))
    requests = Requests(templates, values, face, np.tile(np.array(counts, np.int64), (nenv, 1)))
    bounds = np.tile(np.array([[-1, -2, -3], [1, 2, 3]], dtype), (nenv, 1, 1))
    return (layout, state, particles.particle_position.copy(), bounds, np.ones((nenv, 6), bool), requests,
            np.zeros(nenv, np.int64))


def amount(batch, env, slot):
    particle = batch.particles
    mass = float(particle.particle_mass[env, slot])
    return mass * np.r_[1., particle.particle_velocity[env, slot].astype(float), batch.scalar[env, slot]]


def audit(args, result, env, exits, entries, check):
    layout, original, _, _, _, requests, step = args
    new = result.state
    equal(new.last_step, step)
    equal(result.duplicate, original.last_step == step)
    equal([(slot, face) for slot, face in enumerate(result.exit_face[env]) if face != -1], exits)
    equal([(slot, row) for slot, row in enumerate(result.entry_request[env]) if row != -1], entries)
    remaining = requests.count[env].copy()
    outgoing = np.zeros((6, 6))
    incoming = np.zeros((6, 6))
    scales = np.zeros((2, 6, 6))
    for slot, face in exits:
        carried = amount(original, env, slot)
        outgoing[face] += carried
        scales[0, face] += abs(carried)
    for _, row in entries:
        remaining[row] -= 1
        face = requests.face[env, row]
        carried = amount(requests, env, row)
        incoming[face] += carried
        scales[1, face] += abs(carried)
    equal(result.remaining[env], remaining)
    for ledger, expected, scale in zip((result.outgoing, result.incoming), (outgoing, incoming), scales, strict=True):
        actual = np.column_stack((ledger.mass[env], ledger.momentum[env], ledger.scalar[env]))
        check(actual, expected, scale)
        equal(actual[scale == 0], 0)

    active = []
    balance = [amount(requests, env, row) for _, row in entries]
    balance.extend(-amount(original, env, slot) for slot, _ in exits)
    retired, claimed = dict(exits), dict(entries)
    for slot in range(layout.nparticle):
        if original.particles.particle_valid[env, slot]:
            balance.append(amount(original, env, slot))
        if slot in claimed:
            source, index = requests, claimed[slot]
        elif original.particles.particle_valid[env, slot] and slot not in retired:
            source, index = original, slot
        else:
            source, index = None, None
        if source is not None:
            active.append(slot)
            balance.append(-amount(new, env, slot))
        for name in Particles._fields:
            expected = 0 if source is None else getattr(source.particles, name)[env, index]
            actual = getattr(new.particles, name)
            assert actual.dtype == getattr(original.particles, name).dtype
            equal(actual[env, slot], expected)
        equal(new.scalar[env, slot], 0 if source is None else source.scalar[env, index])
        equal(new.generation[env, slot], original.generation[env, slot] + int(slot in claimed))
    equal(result.active_count[env], len(active))
    equal(result.active_slot[env], active + [-1] * (layout.nparticle - len(active)))
    for terms in zip(*balance, strict=True):
        assert fsum(terms) == 0


@pytest.mark.parametrize('capacity,valid,counts,entries', [
    (0, [], [4], []),
    (3, [], [], []),
    (4, [0, 1, 2, 3], [2], []),
    (5, [], [0, 2, 1], [(0, 1), (1, 1), (2, 2)]),
    (5, [1, 4], [1, 3, 2], [(0, 0), (2, 1), (3, 1)]),
    (2, [], [2**62, 2**62], [(0, 0), (1, 0)]),
])
def test_reference_capacity(dtype, check, capacity, valid, counts, entries):
    args = scene(dtype, capacity, counts)
    particles = args[1].particles
    particles.particle_valid[:] = False
    particles.particle_valid[:, valid] = True
    particles.history[~particles.particle_valid] = np.nan
    result = run(*args)
    audit(args, result, 0, [], entries, check)
    equal(result.crossings, False)
    assert np.isnan(particles.history[~particles.particle_valid]).all()


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_events(dtype, check, nenv):
    args = scene(dtype, 10, [2, 1, 3, 1], nenv)
    _, state, before, bounds, opened, requests, _ = args
    position = state.particles.particle_position
    position[:] = [[-2, 0, 0], [2, 0, 0], [0, -4, 0], [0, 4, 0], [0, 0, -6], [0, 0, 6],
                   [2, -8, 0], [4, 3, -4], [0, 0, 0], [-5, 0, 0]]
    before[:, 9, 0] = -2
    before[:, 8, 1] = 4
    shift = np.arange(nenv, dtype=dtype)[:, None, None]
    bounds += shift
    position += shift
    before += shift
    opened[1::2, 2] = False
    requests.particles.particle_valid[:, 1] = False
    requests.face[:, 3] = 5
    for array in (*state.particles, state.scalar, state.generation, *requests.particles, requests.count):
        array.flags.writeable = False
    result = run(*args)
    expected = np.zeros((10, 6), bool)
    expected[:6] = np.eye(6, dtype=bool)
    expected[6, [1, 2]] = True
    expected[7, [1, 3, 4]] = True
    for env in range(nenv):
        equal(result.crossings[env], expected)
        if env % 2:
            exits = [(0, 0), (1, 1), (3, 3), (4, 4), (5, 5), (7, 1)]
            entries = [(0, 0), (1, 0), (3, 3)]
        else:
            exits = [(0, 0), (1, 1), (2, 2), (3, 3), (4, 4), (5, 5), (6, 2), (7, 1)]
            entries = [(0, 0), (1, 0), (2, 2), (3, 2), (4, 2), (5, 3)]
        audit(args, result, env, exits, entries, check)


def test_three_steps(dtype, check):
    args = scene(dtype, 3, [2, 2])
    layout, state, before, bounds, opened, requests, step = args
    state.particles.particle_position[0, 1, 0] = 3
    state.particles.particle_valid[0, 2] = False
    first = run(*args)
    audit(args, first, 0, [(1, 1)], [(1, 0), (2, 0)], check)
    before = first.state.particles.particle_position.copy()
    moved = before.copy()
    moved[0, 2] = [0.5, 3, 0]
    state = first.state._replace(particles=first.state.particles._replace(particle_position=moved))
    requests = requests._replace(count=first.remaining)
    args = layout, state, before, bounds, opened, requests, step + 1
    second = run(*args)
    audit(args, second, 0, [(2, 3)], [(2, 1)], check)
    before = second.state.particles.particle_position.copy()
    moved = before.copy()
    moved[0, :, 2] = -5
    state = second.state._replace(particles=second.state.particles._replace(particle_position=moved))
    args = layout, state, before, bounds, opened, requests._replace(count=second.remaining), step + 2
    third = run(*args)
    audit(args, third, 0, [(0, 4), (1, 4), (2, 4)], [(0, 1)], check)
    equal(third.state.generation, [[6, 7, 9]])
    particles = third.state.particles
    grid = transfer(particles.particle_position, particles.particle_mass, particles.particle_velocity,
                    particles.particle_valid, np.full(3, -3, dtype), dtype(1), layout.grid_shape, dtype(0))
    equal(grid.node_index[:, 1:], -1)
    mass = float(requests.particles.particle_mass[0, 1])
    check(grid.grid_mass.sum(axis=1), mass, mass)


def test_duplicate(dtype, check):
    args = scene(dtype, 3, [1, 2], 2)
    layout, state, before, bounds, opened, requests, step = args
    state.particles.particle_position[:, 0, 0] = -3
    first = run(*args)
    next_state = first.state
    next_state.particles.particle_position[:, 0, 0] = -3
    next_state.particles.particle_valid[:, 2] = False
    for field in (*next_state.particles, next_state.scalar):
        field[:, 2] = 0
    args = layout, next_state, before, bounds, opened, requests._replace(count=first.remaining), step + [0, 1]
    result = run(*args)
    audit(args, result, 0, [], [], check)
    equal(result.crossings[0], False)
    audit(args, result, 1, [(0, 0)], [(0, 1), (2, 1)], check)


def test_replay_with_free_slots(dtype, check):
    args = scene(dtype, 4, [1])
    layout, state, before, bounds, opened, requests, step = args
    before[0, 0] = [-0.75, 1.75, 0]
    state.particles.particle_position[0, 0] = [4, 3, 0]
    state.particles.particle_valid[:, 1:3] = False
    first = run(*args)
    audit(args, first, 0, [(0, 3)], [(0, 0)], check)
    replay = layout, first.state, before, bounds, opened, requests, step
    audit(replay, run(*replay), 0, [], [], check)


def test_boundary_and_ties(dtype, check):
    args = scene(dtype, 512, [])
    _, state, before, *_ = args
    before[0, 0, 2] = 3
    state.particles.particle_position[0, :4] = [[0, 0, 4], [1, 2, 3], [-2, 4, -6], [0, 0, -3]]
    axis = np.linspace(-0.9, 0.9, 508, dtype=dtype)
    before[0, 4:, 0] = axis
    state.particles.particle_position[0, 4:, 0] = 2 * axis
    exits = [(0, 5), (2, 0)] + [(index, int(start > 0)) for index, start in enumerate(axis, 4) if abs(start) > 0.5]
    assert np.min(abs(abs(axis) - 0.5)) > 16 * np.finfo(dtype).eps
    result = run(*args)
    audit(args, result, 0, exits, [], check)
    equal(result.crossings[0, 2], [True, False, False, True, True, False])


def test_bad_input(dtype):
    layout, state, before, bounds, opened, requests, step = scene(dtype, 2, [1])
    with pytest.raises(ValueError, match='shape'):
        run(Layout(1, 1, layout.grid_shape, dtype=dtype), state, before, bounds, opened, requests, step)
    with pytest.raises(TypeError, match='expected'):
        run(layout, state, before, bounds, opened, requests._replace(scalar=requests.scalar.astype(int)), step)
    with pytest.raises(ValueError, match='stale'):
        run(layout, state._replace(last_step=step + 1), before, bounds, opened, requests, step)
    state.particles.particle_valid[:] = False
    state.generation[0, 0] = np.iinfo(np.int64).max
    with pytest.raises(OverflowError, match='generation'):
        run(layout, state, before, bounds, opened, requests, step)
    equal(state.particles.particle_valid, False)
    equal(requests.count, [[1]])


@pytest.fixture(params=['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def settle(request, tmp_path, monkeypatch):
    from neuron_sim.mpm.core.mpm_open_port import kernel as device
    from neuron_sim.runtime.conv import CAPACITY

    calls = []
    if request.param == 'trn2':
        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        from nki import _config
        from tests.support.compiled import compile_trn2

        from tests.support.chip_probe import resources

    def launch(kernel, *args):
        assert 0 < kernel.sbuf_peak <= CAPACITY
        calls.append(kernel.segment)
        if request.param == 'nki':
            return kernel.simulate_batch(*args)
        folder = tmp_path / str(len(calls))
        folder.mkdir()
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
            _, result = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        stats = resources(folder)
        assert stats['neff_bytes'] > 0
        assert 0 < stats['sbuf_bytes_per_partition'] <= CAPACITY
        assert stats['instructions']['DMA'] == kernel.instructions['DMA']
        return result

    def compare(*args):
        expected = reference.run(*args)
        start = len(calls)
        with monkeypatch.context() as patch:
            patch.setattr(reference, 'run', lambda *_: pytest.fail('device called reference'))
            actual = device.run(*args, launch=launch)
        assert calls[start:] == ['mpm_open_port'] * ((args[0].nenv + 127) // 128)
        for left, right in zip((*actual.state.particles, *actual.state[1:], *actual[1:6], *actual[8:]),
                               (*expected.state.particles, *expected.state[1:], *expected[1:6], *expected[8:]),
                               strict=True):
            np.testing.assert_array_equal(left, right, strict=True)
        entry = expected.entry_request
        env, slot = np.nonzero(entry >= 0)
        ports = np.full_like(entry, -1)
        ports[env, slot] = args[5].face[env, entry[env, slot]]
        _ledger(actual.outgoing, expected.outgoing, args[1], expected.exit_face)
        _ledger(actual.incoming, expected.incoming, expected.state, ports)
        return actual

    return compare


def _ledger(actual, expected, state, ports):
    env, slot = np.nonzero(ports >= 0)
    mass = state.particles.particle_mass[env, slot].astype(float)
    values = np.column_stack((np.ones(len(env)), state.particles.particle_velocity[env, slot], state.scalar[env, slot]))
    scale = np.zeros((*expected.mass.shape, values.shape[1]))
    np.add.at(scale, (env, ports[env, slot]), abs(mass[:, None] * values))
    assert all(value.dtype == np.float32 for value in actual)
    observed, target = (np.dstack(ledger).astype(float) for ledger in (actual, expected))
    ratio = abs(observed - target) / (16 * np.finfo(np.float32).eps * (scale + 1))
    assert np.all(ratio <= 1), ratio.max()
    np.testing.assert_array_equal(observed[scale == 0], 0.)
    return ratio.max()


@pytest.mark.simulator
@pytest.mark.parametrize('size,counts,live', [
    (0, [2], []), (3, [], []), (4, [3], [0, 1, 2, 3]), (5, [1, 3, 2], [1, 4]),
    (6, [0, 2, 1], []), (2, [2**62, 2**62], []),
], ids=['zero_capacity', 'no_requests', 'no_events', 'claim_order', 'underfill', 'large_balance'])
def test_kernel_capacity(settle, size, counts, live):
    args = scene(np.float32, size, counts)
    _, state, _, _, _, requests, step = args
    state.particles.particle_valid[:] = False
    state.particles.particle_valid[:, live] = True
    state.particles.history[~state.particles.particle_valid] = np.nan
    state.generation[:] = 2**48 - 1
    requests.particles.material[:] = -2**30 + 37
    step[:] = 2**55 + 1
    result = settle(*args)
    if live == [1, 4]:
        np.testing.assert_array_equal(result.entry_request, [[0, -1, 1, 1, -1]])


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [7, 129])
def test_crossings(settle, nenv):
    args = scene(np.float32, 10, [2, 1, 3, 1], nenv)
    _, state, before, bounds, opened, requests, _ = args
    after = state.particles.particle_position
    after[:] = [[-2, 0, 0], [2, 0, 0], [0, -4, 0], [0, 4, 0], [0, 0, -6], [0, 0, 6],
                [2, -8, 0], [4, 3, -4], [0, 0, 0], [-5, 0, 0]]
    before[:, 9, 0] = -2
    shift = np.arange(nenv, dtype=np.float32)[:, None, None]
    for array in (bounds, after, before):
        array += shift
    opened[1::2, 2] = False
    requests.particles.particle_valid[:, 1] = False
    requests.face[:, 3] = 5
    requests.face[::3, 2] = -1
    requests.face[1::3, 2] = 6
    requests.count[-1, 0] = 0
    after[-1, 0, :] = nenv - 1
    result = settle(*args)
    np.testing.assert_array_equal(result.exit_face[1, 6], -1)
    assert result.exit_face[-1, 0] == -1 and result.entry_request[-1, 0] == -1


@pytest.mark.simulator
def test_replay_and_carry(settle):
    layout, state, before, bounds, opened, requests, step = scene(np.float32, 4, [2, 2], 3)
    state.particles.particle_valid[:, 2] = False
    state.particles.particle_position[:, 1, 0] = 3
    step[:] = 2**54
    first = settle(layout, state, before, bounds, opened, requests, step)
    before = first.state.particles.particle_position.copy()
    first.state.particles.particle_position[:, 0, 1] = 5
    first.state.particles.particle_valid[:, 3] = False
    requests = requests._replace(count=first.remaining)
    requests.face[:, 1] = 4
    step[1:] += 1
    second = settle(layout, first.state, before, bounds, opened, requests, step)
    np.testing.assert_array_equal(second.duplicate, [True, False, False])
    np.testing.assert_array_equal(second.remaining[:, 1], [2, 0, 0])


@pytest.mark.simulator
def test_tie_and_closed_first(settle):
    args = scene(np.float32, 3, [1], 120)
    _, state, before, bounds, opened, _, _ = args
    state.particles.particle_position[0] = [[2, 4, 6], [2, 8, 0], [-2, 0, 0]]
    before[0, 2, 0] = -1
    opened[0, 1] = False
    opened[0, 3] = False
    bounds[1, 1, 1] = 41
    state.particles.particle_position[1, 0] = [2, 82, 0]
    result = settle(*args)
    np.testing.assert_array_equal(result.exit_face[:2], [[5, -1, 0], [1, -1, -1]])


@pytest.mark.simulator
def test_scaled_crossings(settle):
    args = scene(np.float32, 4, [2], 3)
    _, state, _, bounds, opened, _, _ = args
    scales = np.array([[2.**80] * 3, [2.**-80] * 3, [2.**80, 1., 2.**-80]], np.float32)
    bounds *= scales[:, None, :]
    after = state.particles.particle_position
    after[:] = [[-4, 4, 0], [2, -8, 0], [-2, 4, -12], [4, -4, 6]]
    after *= scales[:, None, :]
    opened[:, 1] = False
    result = settle(*args)
    np.testing.assert_array_equal(result.exit_face, [[0, 2, 4, -1]] * 3)


@pytest.mark.simulator
def test_many_to_one(settle):
    layout, state, before, bounds, opened, requests, step = scene(np.float32, 13, [4, 7, 8], 7)
    rng = np.random.default_rng(145)

    def vary(batch):
        shape = batch.particles.particle_valid.shape
        history = rng.standard_normal((*shape, 5), dtype=np.float32)
        return batch._replace(particles=batch.particles._replace(history=history),
                              scalar=rng.standard_normal((*shape, 3), dtype=np.float32))

    state, requests = vary(state), vary(requests)
    state.particles.particle_position[..., 2] = -5
    state.particles.particle_valid[::2, ::3] = False
    state.particles.particle_velocity[~state.particles.particle_valid] = np.nan
    requests.face[:] = 3
    requests.count[1::2, 0] = 0
    settle(layout, state, before, bounds, opened, requests, step)
