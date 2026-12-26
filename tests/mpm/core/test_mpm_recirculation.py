"""Hand-scheduled port events and independent world-space inventories.

The kernel cases compare every reference output on both device simulators, including carried transactions.
"""

import numpy as np
import pytest

from neuron_sim.mpm.core.mpm_open_port import reference as port
from neuron_sim.mpm.core.mpm_recirculation import reference as loop
from neuron_sim.mpm.domain.mpm_cell_resample.reference import Particles
from neuron_sim.mpm.core.mpm_layout import Layout
from neuron_sim.mpm.core.mpm_recirculation import reference as numpy_ref
from tests.mpm.domain.test_mpm_cell_resample import compiled as compiled

equal = np.testing.assert_array_equal


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


@pytest.fixture
def check(dtype):
    peak = 0.0

    def compare(actual, expected, scale=None):
        nonlocal peak
        assert actual.dtype == dtype
        expected = np.asarray(expected, float)
        bound = 16 * np.finfo(dtype).eps * (1 + (abs(expected) if scale is None else scale))
        ratio = abs(actual.astype(float) - expected) / bound
        assert np.all(ratio <= 1), ratio
        peak = max(peak, ratio.max(initial=0))

    yield compare


def scene(dtype, nenv=1, capacity=4):
    layout = Layout(nenv, 4, (4, 4, 4), 27, dtype)
    shape = (nenv, 4)
    rng = np.random.default_rng(74)

    def real(*tail):
        return rng.uniform(0.1, 0.9, (*shape, *tail)).astype(dtype)

    particles = Particles(real(3), real(3) * 4, real(), real(), np.tile(np.array([1, 3, 1, 2], np.int32), (nenv, 1)),
                          np.ones(shape, bool), real(3, 3), real(3, 3), real(2, 3))
    domain = port.State(particles, real(2), np.zeros(shape, np.int64), np.full(nenv, -1, np.int64))
    bounds = np.broadcast_to(np.array([[0] * 3, [1] * 3], dtype), (nenv, 2, 3))
    ports = loop.Ports(np.tile(np.array([-1, 2, -1, -1, -1, 4], np.int32), (nenv, 1)),
                       np.tile(np.array([0, 3, 0, 0, 0, 1], np.int64), (nenv, 1)),
                       np.zeros((nenv, 6, 3), dtype), np.tile(np.eye(3, dtype=dtype), (nenv, 6, 1, 1)),
                       np.zeros((nenv, 6, 3), dtype))
    ports.origin[:, [1, 2], 0] = 1
    ports.origin[:, 5, 2] = 1
    ports.basis[:, 2] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    ports.velocity[:, 1, 0] = 1
    ports.velocity[:, 2, 1] = 2
    return layout, loop.initialize(domain, capacity), bounds, ports


def advance(scene, step, exits=()):
    layout, state, bounds, ports = scene
    position = state.domain.particles.particle_position
    before = position.copy()
    for slot, axis in exits:
        position[:, slot, axis] = 1.25
    return loop.run(layout, state, before, bounds, ports, np.broadcast_to(np.int64(step), (layout.nenv,)))


def test_event_table(dtype, check):
    layout, state, bounds, ports = scene(dtype)
    initial = state.domain
    records = initial.particles
    velocity = records.particle_velocity[0].astype(float)
    mass = records.particle_mass[0].astype(float)
    expected_position = records.particle_position[0].astype(float)
    returned = velocity.copy()
    for slot in (0, 2):
        expected_position[slot, :2] = 1 - expected_position[slot, 1], 0.25
        returned[slot, :2] = -velocity[slot, 1], velocity[slot, 0] + 1
    expected_position[[1, 3], 2] = 0.25
    table = [
        (0, [(0, 0), (1, 2), (2, 0)], [-1, -1, -1, 3], [1, 0, 2], [1, 3, 3], [-1]*4),
        (1, [(3, 2)], [1, -1, -1, -1], [0, 2, 3], [3, 3, 3], [4, -1, -1, -1]),
        (2, [], [1, 4, 5, 6], [0, 2, 3], [3, 3, 3], [-1]*4),
        (3, [], [1, 4, 5, 6], [0, 2, 3], [3, 3, 3], [-1]*4),
        (4, [], [1, 4, 0, 2], [3], [3], [-1, -1, 2, 2]),
        (5, [], [1, 3, 0, 2], [], [], [-1, 4, -1, -1]),
        (6, [], [1, 3, 0, 2], [], [], [-1]*4),
    ]
    generations = np.zeros(4, np.int64)
    for step, exits, active, waiting, deadlines, entries in table:
        if step == 1:
            ports.delay[:, 5] = 2
            ports.velocity[:, 2] = 20
        if step == 2:
            state.identity[0, 1:] = [4, 5, 6]
            state.domain.particles.particle_valid[0, 1:] = True
            state.domain.particles.particle_mass[0, 1:] = 2
            state.domain.particles.particle_velocity[0, 1:] = [1, -1, 2]
        for slot in {4: [2, 3], 5: [1]}.get(step, []):
            state.domain.particles.particle_valid[0, slot] = False
        result = advance((layout, state, bounds, ports), step, exits)
        state = result.state
        queue = state.queue
        equal(state.identity[0], active)
        equal(queue.identity[0], waiting + [-1] * (4 - len(waiting)))
        equal(queue.due[0], deadlines + [-1] * (4 - len(waiting)))
        equal(queue.particles.particle_valid[0], np.arange(4) < len(waiting))
        equal(state.domain.particles.particle_valid[0], np.array(active) >= 0)
        equal(result.entry_face[0], entries)
        generations += np.array(entries) >= 0
        equal(state.domain.generation[0], generations)
        faces = np.full(4, -1)
        for slot, axis in exits:
            faces[slot] = 2 * axis + 1
        equal(result.exit_face[0], faces)
        equal(queue.outlet[0, :len(waiting)], [1 if label in (0, 2) else 5 for label in waiting])
        equal(queue.inlet[0, :len(waiting)], [2 if label in (0, 2) else 4 for label in waiting])
        for batch, labels in ((state.domain, active), (queue, waiting)):
            for slot, label in enumerate(labels):
                if not 0 <= label < 4:
                    continue
                for field in ('particle_mass', 'material', 'volume', 'affine', 'deformation_gradient', 'history'):
                    equal(getattr(batch.particles, field)[0, slot], getattr(records, field)[0, label])
                equal(batch.scalar[0, slot], initial.scalar[0, label])
                if step or label != 3:
                    check(batch.particles.particle_position[0, slot], expected_position[label])
                    check(batch.particles.particle_velocity[0, slot], returned[label])
        blockers = sum(label >= 4 for label in active)
        originals = [label for label in active if 0 <= label < 4]
        inside = (mass[originals, None] * returned[originals]).sum(0) + blockers * np.array([2, -2, 4])
        transit = mass[waiting, None] * velocity[waiting]
        check(queue.momentum[0, :len(waiting)], transit)
        check(result.domain.mass[0], mass[originals].sum() + 2 * blockers)
        check(result.domain.momentum[0], inside)
        check(result.queued.mass[0], mass[waiting].sum())
        check(result.queued.momentum[0], transit.sum(0))
        impulse = (mass[[0, 2], None] * (returned - velocity)[[0, 2]]).sum(0)
        check(result.external.momentum[0], impulse if step == 4 else np.zeros(3))
        equal(result.external.mass, 0)
        check(result.domain.mass + result.queued.mass, mass.sum() + 2 * blockers)
        total = (mass[:, None] * velocity).sum(0) + blockers * np.array([2, -2, 4])
        check(result.domain.momentum[0] + result.queued.momentum[0], total + (impulse if step >= 4 else 0))


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_async_replay(dtype, check, nenv):
    layout, state, bounds, ports = scene(dtype, nenv)
    env = np.arange(nenv)
    ports.delay[:, 1] = env % 3
    ports.delay[:, 5] = 2 - env % 3
    start = env * 10
    mass = state.domain.particles.particle_mass.astype(float)
    for offset in (0, 1, 2, 7):
        exits = [(0, 0), (1, 2)] if offset == 0 else []
        result = advance((layout, state, bounds, ports), start + offset, exits)
        state = result.state
        for row in env:
            order = [[0, 1], [0, 1], [1, 0]][row % 3]
            count = sum(delay <= offset for delay in (row % 3, 2 - row % 3))
            equal(state.identity[row], order[:count] + [-1] * (2 - count) + [2, 3])
            equal(state.queue.identity[row], order[count:] + [-1] * (2 + count))
        replay = advance((layout, state, bounds, ports), start + offset)
        equal(replay.duplicate, True)
        equal(replay.entry_face, -1)
        equal(replay.exit_face, -1)
        equal(replay.external.momentum, 0)
        for old, new in ((state.domain.particles, replay.state.domain.particles),
                         (state.queue.particles, replay.state.queue.particles),
                         (state.queue[1:], replay.state.queue[1:]), (state.domain[1:], replay.state.domain[1:])):
            for left, right in zip(old, new, strict=True):
                equal(left, right)
                assert not np.shares_memory(left, right)
        resident = np.column_stack((env % 3 <= offset, 2 - env % 3 <= offset, np.ones((nenv, 2), bool)))
        check(replay.domain.mass, (mass * resident).sum(1))
        check(replay.queued.mass, (mass * ~resident).sum(1))


@pytest.mark.parametrize('delay', [0, 2])
def test_cycles(dtype, check, delay):
    layout, state, bounds, ports = scene(dtype, capacity=1 if delay else 0)
    ports.delay[:, 5] = delay
    initial = state.domain.particles
    scalar = state.domain.scalar.astype(float)
    mass = initial.particle_mass.astype(float)
    momentum = mass[..., None] * initial.particle_velocity.astype(float)
    for cycle in range(8):
        for offset in range(delay + 1):
            step = cycle * (delay + 1) + offset
            result = advance((layout, state, bounds, ports), step, [] if offset else [(2, 2)])
            state = result.state
            equal(state.domain.generation[0], [0, 0, cycle + (offset == delay), 0])
            equal(state.identity[0, 2], 2 if offset == delay else -1)
            equal(result.external.momentum, 0)
            check(result.domain.mass + result.queued.mass, mass.sum(1))
            check(result.domain.momentum + result.queued.momentum, momentum.sum(1))
            for flux, face, fired in ((result.outgoing, 5, offset == 0), (result.incoming, 4, offset == delay)):
                mask = np.arange(6) == (face if fired else -1)
                check(flux.mass[0], mask * mass[0, 2])
                check(flux.momentum[0], mask[:, None] * momentum[0, 2])
                check(flux.scalar[0], mask[:, None] * mass[0, 2] * scalar[0, 2])
        equal(state.domain.particles.particle_position[0, 2, 2], 0.25)
        equal(state.domain.particles.history, initial.history)


def test_full_queue_and_mixed_steps(dtype):
    layout, state, bounds, ports = scene(dtype, 3, capacity=1)
    ports.delay[:, 1] = [3, 1, 1]
    first = advance((layout, state, bounds, ports), 0, [(3, 0)])
    equal(first.state.queue.identity, [[3], [3], [3]])
    ports.delay[:, 5] = 0
    result = advance((layout, first.state, bounds, ports), [1, 1, 0], [(0, 2)])
    equal(result.duplicate, [False, False, True])
    equal(result.state.identity, [[0, 1, 2, -1], [3, 1, 2, 0], [0, 1, 2, -1]])
    equal(result.state.queue.identity, [[3], [-1], [3]])
    equal(result.state.queue.due, [[3], [-1], [1]])
    equal(result.entry_face, [[4, -1, -1, -1], [2, -1, -1, 4], [-1]*4])
    equal(result.state.domain.generation, [[1, 0, 0, 0], [1, 0, 0, 1], [0]*4])
    equal(first.state.queue.identity, [[3], [3], [3]])
    result.state.queue.particles.history[:] = -10
    equal(first.state.queue.particles.history[:, 0], state.domain.particles.history[:, 3])


def test_two_moving_frames(dtype, check):
    layout, state, bounds, ports = scene(dtype, 7)
    ports.basis[:, 1] = [[0, 0, 1], [1, 0, 0], [0, 1, 0]]
    ports.basis[:, 2] = [[1, 0, 0], [0, 0, 1], [0, -1, 0]]
    ports.origin[:, 2] = [0, 0, 1]
    ports.delay[:, 1] = 0
    ports.velocity[:, 1] = [1, 2, 3]
    ports.velocity[:, 2] = [4, 5, 6]
    particles = state.domain.particles
    position = particles.particle_position[:, 0].astype(float)
    velocity = particles.particle_velocity[:, 0].astype(float)
    mass = particles.particle_mass[:, 0, None].astype(float)
    expected = np.column_stack((velocity[:, 1] + 2, velocity[:, 0] + 4, 9 - velocity[:, 2]))
    result = advance((layout, state, bounds, ports), 0, [(0, 0)])
    active = result.state.domain.particles
    check(active.particle_position[:, 0], np.column_stack((position[:, 1], np.full(7, .25), 1 - position[:, 2])))
    check(active.particle_velocity[:, 0], expected)
    check(result.outgoing.momentum[:, 1], mass * velocity)
    check(result.incoming.momentum[:, 2], mass * expected)
    check(result.external.momentum, mass * (expected - velocity), mass * (abs(expected) + abs(velocity)))
    equal(result.state.queue.particles.particle_valid, False)


def test_closed_first_and_invalid_slots(dtype):
    layout, state, bounds, ports = scene(dtype)
    particles = state.domain.particles
    before = np.full_like(particles.particle_position, 0.5)
    particles.particle_valid[0, 3] = False
    particles.particle_position[0] = [[1.2, -1, 0.5], [1.5, 0.5, 1.5], [1, 1, 1], [np.nan]*3]
    particles.particle_mass[0, 3] = np.nan
    result = loop.run(layout, state, before, bounds, ports, np.array([0]))
    equal(result.exit_face, [[-1, 1, -1, -1]])
    equal(result.state.queue.identity, [[1, -1, -1, -1]])
    equal(result.state.domain.particles.particle_mass[0, 3], 0)
    assert np.isfinite(result.domain.mass).all()


@pytest.mark.parametrize('problem', ['capacity', 'delay', 'stale', 'overflow', 'identity', 'precision'])
def test_reject_atomic(dtype, problem):
    layout, state, bounds, ports = scene(dtype, capacity=0)
    step = np.array([1])
    error = ValueError
    if problem == 'delay':
        ports.delay[:, 1] = -1
    elif problem == 'stale':
        state.domain.last_step[:] = 2
    elif problem == 'overflow':
        step[:] = np.iinfo(np.int64).max
        error = OverflowError
    elif problem == 'identity':
        state.identity[:, 1] = 0
    elif problem == 'precision':
        ports = ports._replace(origin=ports.origin.astype(np.float16))
        error = TypeError
    position = state.domain.particles.particle_position
    before = position.copy()
    position[:, 0, 0] = 1.5
    with pytest.raises(error, match={'capacity': 'capacity', 'delay': 'delay', 'stale': 'stale',
                                     'identity': 'identity'}.get(problem)):
        loop.run(layout, state, before, bounds, ports, step)
    equal(state.domain.particles.particle_valid, True)
    equal(state.domain.generation, 0)
    equal(position[:, 0, 0], 1.5)


def compare(actual, expected):
    if isinstance(expected, tuple):
        assert actual._fields == expected._fields
        return max(compare(got, want) for got, want in zip(actual, expected, strict=True))
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    if expected.dtype != np.float32:
        np.testing.assert_array_equal(actual, expected)
        return 0.
    finite = np.isfinite(expected)
    np.testing.assert_array_equal(actual[~finite], expected[~finite])
    ref = expected[finite].astype(float)
    error = abs(actual[finite].astype(float) - ref) / (16 * np.finfo(np.float32).eps * (1 + abs(ref)))
    assert np.all(error <= 1), error.max()
    return error.max(initial=0.)


@pytest.fixture(scope='module')
def program():
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.mpm.core.mpm_recirculation import kernel as device

    kernel = device.build(nparticle=4, capacity=4, nhistory=6, nscalar=2)
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    return kernel


@pytest.fixture(params=['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def kernel_check(request, program, compiled):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.mpm.core.mpm_recirculation import kernel as device

    def launch(case, step, exits=(), error=None, bad=False):
        layout, state, bounds, ports = case
        capacity = state.queue.due.shape[1]
        kernel = program if capacity == 4 else device.build(nparticle=4, capacity=capacity, nhistory=6, nscalar=2)
        position = state.domain.particles.particle_position
        before = position.copy()
        for slot, axis in exits:
            position[:, slot, abs(axis)] = -.25 if axis < 0 else 1.25
        steps = np.broadcast_to(np.int64(step), (layout.nenv,))
        args = layout, state, before, bounds, ports, steps
        if error:
            with pytest.raises(error[0], match=error[1]):
                numpy_ref.run(*args)
        else:
            expected = numpy_ref.run(*args)
        data = device.bind(*args)
        chunks = []
        for inputs in kernel.batches(data):
            if request.param == 'nki':
                with _testing.simulator_only():
                    outputs = kernel.simulate_batch(*inputs)
            else:
                outputs = compiled(kernel, inputs)
            assert len(outputs) == len(kernel.writes)
            assert all(port.shape[:2] == (128, 1) and port.dtype == np.float32 for port in outputs)
            chunks.append(outputs)
        assert len(chunks) == (layout.nenv + 127) // 128
        fields = {name: np.concatenate(parts)[:layout.nenv].reshape(getattr(data, name).shape)
                  for name, parts in zip(kernel.writes, zip(*chunks, strict=True), strict=True)}
        if error:
            for name in kernel.writes[:4]:
                np.testing.assert_array_equal(fields[name], getattr(data, name))
            with pytest.raises(error[0], match=error[1]):
                device.unpack(state, data.replace(**fields))
            return
        np.testing.assert_array_equal(fields['status'][:, 4], bad)
        actual = device.unpack(state, data.replace(**fields))
        compare(actual, expected)
        return actual

    return launch


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_dynamic(kernel_check, nenv):
    case = scene(np.float32, nenv)
    layout, state, bounds, ports = case
    ports.delay[:, 1] = np.arange(nenv) % 3
    ports.delay[:, 5] = 0
    steps = np.arange(nenv) + 65535
    result = kernel_check(case, steps, [(0, 0), (1, 2), (2, 0)])
    np.testing.assert_array_equal(result.entry_face[0], [2, 4, 2, -1])
    ports.velocity[:, 2] = 50
    later = kernel_check((layout, result.state, bounds, ports), steps + 2)
    np.testing.assert_array_equal(later.state.queue.identity, -1)
    np.testing.assert_array_equal(later.state.domain.generation[:, :3], 1)


@pytest.mark.simulator
def test_stable_ties(kernel_check):
    layout, state, bounds, ports = case = scene(np.float32, 7)
    first = kernel_check(case, 1, [(3, 0), (2, 0)])
    ports.delay[:, 5] = 0
    second = kernel_check((layout, first.state, bounds, ports), 4, [(0, 2), (1, 2)])
    np.testing.assert_array_equal(second.state.identity[0], [2, 3, 0, 1])


@pytest.mark.simulator
def test_backlog(kernel_check):
    layout, state, bounds, ports = case = scene(np.float32)
    state = kernel_check(case, 0, [(0, 0), (1, 2), (2, 0)]).state
    state.domain.particles.particle_valid[:, :3] = True
    state.identity[:, :3] = [4, 5, 6]
    for step, released, waiting in [(3, [], [1, 0, 2, -1]), (4, [2], [0, 2, -1, -1]), (5, [0, 1], [-1]*4)]:
        state.domain.particles.particle_valid[:, released] = False
        state = kernel_check((layout, state, bounds, ports), step).state
        np.testing.assert_array_equal(state.queue.identity[0], waiting)
    np.testing.assert_array_equal(state.identity[0], [0, 2, 1, 3])


@pytest.mark.simulator
def test_replay(kernel_check):
    layout, state, bounds, ports = case = scene(np.float32, 7)
    ports.delay[:, 1] = 0
    state = kernel_check(case, 0, [(0, 0)]).state
    repeated = kernel_check((layout, state, bounds, ports), np.arange(7) % 2, [(0, 0)])
    np.testing.assert_array_equal(repeated.state.domain.generation[:, 0], 1 + np.arange(7) % 2)
    np.testing.assert_array_equal(repeated.incoming.mass[::2], 0)
    again = kernel_check((layout, repeated.state, bounds, ports), 2)
    np.testing.assert_array_equal(again.entry_face, -1)
    np.testing.assert_array_equal(again.state.domain.generation, repeated.state.domain.generation)


@pytest.mark.simulator
def test_wide_records(kernel_check):
    layout, state, bounds, ports = case = scene(np.float32, 7)
    state.domain.particles.material[:] = [-2147483648, -1, 2147483647, 100000001]
    state.identity[:] += (1 << 61) + 11
    state.domain.generation[:] = (1 << 48) - 1
    ports.delay[:, 5] = (1 << 32) + 1
    ports.delay[:, 1] = (1 << 32) + 2
    start = (1 << 54) - 1
    first = kernel_check(case, start, [(0, 0), (1, 2)])
    next_step = start + (1 << 32) + 1
    second = kernel_check((layout, first.state, bounds, ports), next_step)
    np.testing.assert_array_equal(second.state.identity[:, 0], (1 << 61) + 12)
    final = kernel_check((layout, second.state, bounds, ports), next_step + 1)
    np.testing.assert_array_equal(final.state.domain.generation[:, :2], 1 << 48)


@pytest.mark.simulator
def test_closed_corner(kernel_check):
    layout, state, bounds, ports = case = scene(np.float32, 7)
    state.domain.particles.particle_position[:, :2] = [[.5, .9, .5], [.5, .5, .5]]
    state.domain.particles.particle_valid[:, 2] = False
    state.domain.particles.particle_velocity[:, 2] = np.nan
    result = kernel_check(case, 1, [(0, 0), (0, 1), (1, 0), (1, 2)])
    np.testing.assert_array_equal(result.exit_face[0], [-1, 1, -1, -1])


@pytest.mark.simulator
def test_moving_frames(kernel_check):
    layout, state, bounds, ports = case = scene(np.float32, 7)
    ports.delay[:] = 0
    ports.basis[:, 1] = [[.6, -.8, 0], [.8, .6, 0], [0, 0, 1]]
    ports.basis[:, 2] = [[1, 0, 0], [0, .6, -.8], [0, .8, .6]]
    ports.origin[:, 2] = [.1, .2, .3]
    ports.velocity[:, 1] = [-.7, -.1, .5]
    result = kernel_check(case, 5, [(0, 0), (1, 0), (2, 2)])
    assert result.external.momentum.any()


@pytest.mark.simulator
def test_lower_faces(kernel_check):
    case = scene(np.float32, 7)
    case[3].inlet[:, [2, 4]] = [3, 5]
    result = kernel_check(case, 0, [(1, -1), (3, -2)])
    np.testing.assert_array_equal(result.entry_face[0], [-1, 3, -1, 5])


@pytest.mark.simulator
def test_zero_capacity(kernel_check):
    case = scene(np.float32, 7, capacity=0)
    case[3].delay[:] = 0
    result = kernel_check(case, 1, [(0, 0), (1, 2)])
    assert result.state.queue.identity.shape == (7, 0)
    np.testing.assert_array_equal(result.state.domain.generation[0], [1, 1, 0, 0])


@pytest.mark.simulator
def test_outside_start(kernel_check):
    case = scene(np.float32, 7)
    case[1].domain.particles.particle_position[:, 1, 1] = -1
    result = kernel_check(case, 0, [(1, 0)])
    np.testing.assert_array_equal(result.exit_face, -1)


@pytest.mark.simulator
def test_nonfinite_isolation(kernel_check):
    case = scene(np.float32, 7)
    case[1].domain.particles.history[2, 1, 0, 0] = np.nan
    result = kernel_check(case, 0, [(1, 0)], bad=np.arange(7) == 2)
    assert np.isnan(result.state.queue.particles.history[2, 0, 0, 0])


@pytest.mark.simulator
def test_idle(kernel_check):
    case = scene(np.float32, 7)
    case[1].domain.particles.particle_valid[:] = False
    result = kernel_check(case, 1)
    np.testing.assert_array_equal(result.state.identity, -1)
    np.testing.assert_array_equal(result.domain.mass, 0)


@pytest.mark.simulator
def test_full_queue(kernel_check):
    layout, state, bounds, ports = case = scene(np.float32, 7)
    state = kernel_check(case, 0, [(slot, 0) for slot in range(4)]).state
    state.domain.particles.particle_valid[:] = True
    state.domain.particles.particle_position[:] = .5
    state.identity[:] = [4, 5, 6, 7]
    kernel_check((layout, state, bounds, ports), 1, [(0, 0)], (ValueError, 'queue needs capacity 5'))


@pytest.mark.simulator
@pytest.mark.parametrize('counter', ['release', 'generation'])
def test_exhausted(kernel_check, counter):
    case = scene(np.float32)
    maximum = np.iinfo(np.int64).max
    if counter == 'generation':
        case[1].domain.generation[:, 0] = maximum
        case[3].delay[:] = 0
    kernel_check(case, maximum, [(0, 0)], (OverflowError, counter))
