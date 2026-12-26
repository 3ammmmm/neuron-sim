"""Independent stock, impulse and single-edge checks for open PBD frames, and the same open frames exercised
in NKI and in the compiled trn2 program.
"""

import numpy as np
import pytest

from neuron_sim.pbd.core.pbd_batch_state.reference import Binding, initialize
from neuron_sim.pbd.boundary.pbd_mass_ports.reference import pbd_mass_ports
from neuron_sim.pbd.boundary.pbd_mass_ports.reference import pbd_mass_ports as reference
from tests.support.chip_probe import resources

TOL = 16 * np.finfo(np.float32).eps


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def check(actual, expected, scale=None):
    expected = np.asarray(expected, np.float64)
    assert actual.shape == expected.shape
    bound = 16 * np.finfo(actual.dtype).eps * (1 + (abs(expected) if scale is None else scale))
    ratio = abs(actual.astype(np.float64) - expected) / bound
    maximum = ratio.max(initial=0)
    assert maximum <= 1


def batch(dtype, nenv, mass, edges=(), fixed=()):
    count = len(mass)
    position = np.zeros((count, 3), dtype)
    position[:, 0] = 2 * np.arange(count)
    inverse = 1 / np.array(mass, dtype)
    inverse[list(fixed)] = 0
    binding = Binding(np.arange(count), position, np.zeros_like(position), inverse, np.arange(len(edges)),
                      np.array(edges, int).reshape(-1, 2), np.ones(len(edges), dtype), np.full(len(edges), .25, dtype))
    return initialize(binding, nenv), np.tile(np.array(mass, dtype), (nenv, 1))


def advance(state, mass, slots=(), amounts=(), speed=None, **kwargs):
    shape = (len(mass), len(slots))
    node = np.broadcast_to(np.asarray(slots, int), shape)
    flow = np.broadcast_to(np.asarray(amounts, mass.dtype), shape)
    incoming = np.broadcast_to(np.asarray(0 if speed is None else speed, mass.dtype), (*shape, 3))
    return pbd_mass_ports(state, mass, kwargs.pop('timestep', .5), np.zeros_like(state.position),
                          kwargs.pop('iterations', 1), node, flow, incoming, minimum_mass=.5, **kwargs)


@pytest.mark.parametrize('amounts', [(), (0,), (1.25,), (-.75,), (-5,), (-1, -3), (1, -1),
                                     (2, -4, -2, .75), (-2, .75, 2, -4)])
def test_stock_and_carried_momentum(dtype, amounts):
    state, mass = batch(dtype, 1, [2])
    state.velocity[:] = [2, -1, .5]
    incoming = np.arange(3 * len(amounts)).reshape(-1, 3) - 3
    result = advance(state, mass, [0] * len(amounts), amounts, incoming)
    demand = -sum(min(value, 0) for value in amounts)
    fraction = 1.5 / demand if demand > 1.5 else 1
    accepted = np.array([value if value > 0 else value * fraction for value in amounts])
    old = state.velocity.astype(float)
    momentum = accepted[:, None] * np.where(accepted[:, None] > 0, incoming, old[0, 0])
    final = 2 + accepted.sum()
    speed = (2 * old + momentum.sum(axis=0)) / final
    for value in (*result[1:-1], *result.state[1:4], result.restore.velocity):
        assert value.dtype == dtype
    check(result.accepted, accepted[None])
    check(result.remainder, (amounts - accepted)[None])
    check(result.momentum, momentum[None])
    check(result.mass, [[final]])
    check(result.inv_mass, [[1 / final]])
    check(result.mixed_velocity, speed)
    check(result.state.velocity, speed)
    check(result.state.position, .5 * speed)
    np.testing.assert_array_equal(mass, [[2]])
    np.testing.assert_array_equal(state.velocity, [[[2, -1, .5]]])


@pytest.mark.parametrize('amount', [2, -1.5, 0])
@pytest.mark.parametrize('anchor', [True, False])
def test_project_new_weights(dtype, amount, anchor):
    state, mass = batch(dtype, 1, [2, 1], [(0, 1)], [1] if anchor else [])
    result = advance(state, mass, [0], [amount], iterations=3)
    left = 1 / (2 + amount)
    right = 0 if anchor else 1
    tension = 1 / (left + right + 1)
    shift = np.array([[[left * tension, 0, 0], [-right * tension, 0, 0]]])
    check(result.state.position, state.position + shift)
    check(result.state.velocity, 2 * shift)
    check(result.state.multiplier, [[-tension]])
    check(result.inv_mass, [[left, right]])
    reaction = np.zeros_like(shift)
    if anchor:
        reaction[0, 1, 0] = 2 * tension
        np.testing.assert_array_equal(result.state.position[:, 1], state.position[:, 1])
        np.testing.assert_array_equal(result.state.velocity[:, 1], 0)
    check(result.constraint_reaction, reaction)
    np.testing.assert_array_equal(result.state.history_valid, True)


def test_anchor_exchange(dtype):
    state, mass = batch(dtype, 1, [1, 2], [(0, 1)], [0, 1])
    result = advance(state, mass, [1, 1, 0], [-5, 2, -1], [[9, 7, 3], [1, -2, 3], [5, 6, 7]])
    np.testing.assert_array_equal(result.mass, [[.5, 2.5]])
    np.testing.assert_array_equal(result.inv_mass, 0)
    np.testing.assert_array_equal(result.momentum, [[[0, 0, 0], [2, -4, 6], [0, 0, 0]]])
    np.testing.assert_array_equal(result.port_reaction, [[[0, 0, 0], [-2, 4, -6]]])
    np.testing.assert_array_equal(result.constraint_reaction, 0)
    np.testing.assert_array_equal(result.state.velocity, 0)
    np.testing.assert_array_equal(result.state.position, state.position)
    np.testing.assert_array_equal(result.state.history_valid, False)


def test_local_history_and_resume(dtype):
    state, mass = batch(dtype, 3, [1, 1, 1], [(0, 1), (1, 2)])
    first = advance(state, mass)
    check(first.state.multiplier, np.tile([-1 / 3, -4 / 9], (3, 1)))
    second = advance(first.state, first.mass, [0, 1], [[1, 0], [0, 1], [0, 0]], timestep=.25,
                     constraint_valid=np.array([[1, 1], [1, 1], [1, 0]], bool))
    check(second.initial_multiplier, [[0, -1 / 9], [0, 0], [-1 / 12, 0]])
    predicted_left = 1 / 3 + .25 * (2 / 3) / 2
    seeded_middle = 2 + 1 / 6 + 1 / 9
    check(second.state.multiplier[:1, :1], [[-(seeded_middle - predicted_left - 1) / 5.5]])
    np.testing.assert_array_equal(second.state.history_valid, [[1, 1], [1, 1], [1, 0]])
    third = advance(second.state, second.mass, iterations=0)
    np.testing.assert_array_equal(third.inv_mass, [[.5, 1, 1], [1, .5, 1], [1, 1, 1]])
    np.testing.assert_array_equal(third.state.history_valid, False)
    np.testing.assert_array_equal(third.state.multiplier, 0)
    np.testing.assert_array_equal(first.state.history_valid, True)


def test_floor_and_equal_exchange(dtype):
    state, mass = batch(dtype, 1, [.5, 2], [(0, 1)])
    state.velocity[0, 1] = [1, 0, 0]
    result = advance(state, mass, [0, 1, 1], [-1, -1, 1], [[np.nan] * 3, [9] * 3, [-1, 0, 0]])
    np.testing.assert_array_equal(result.mass, mass)
    np.testing.assert_array_equal(result.remainder, [[-1, 0, 0]])
    np.testing.assert_array_equal(result.momentum, [[[0, 0, 0], [-1, 0, 0], [-1, 0, 0]]])
    np.testing.assert_array_equal(result.mixed_velocity, 0)
    np.testing.assert_array_equal(result.predicted_position, state.position)


def test_rotating_pair(dtype):
    state, mass = batch(dtype, 1, [1, 2], [(0, 1)])
    state.velocity[0, 1, 1] = 3
    result = advance(state, mass, [0], [1])
    direction = np.array([.8, .6, 0])
    tangent = np.array([-.6, .8, 0])
    shift = .375 * direction
    check(result.state.position, [[shift, [2, 1.5, 0] - shift]])
    relative = .3 * direction + (6 / 1.75) * tangent
    center_speed = np.array([0, 1.5, 0])
    check(result.state.velocity, [[center_speed - relative / 2, center_speed + relative / 2]])
    check(result.restore.angular_delta, [[0, 0, 1.8]])
    check(result.restore.angular_residual, [[0, 0, 0]])


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_open_budget(dtype, nenv):
    state, mass = batch(dtype, nenv, [2, 1, 3, 1], [(0, 1), (1, 2), (2, 3)], [3])
    state.position[:, 1, 1] = 1
    state.position[:, 2, 2] = 1
    rng = np.random.default_rng(82)
    state.velocity[:, :3] = rng.uniform(-1, 1, (nenv, 3, 3))
    acceleration = rng.uniform(-1, 1, state.velocity.shape).astype(dtype)
    slots = rng.integers(0, 4, (nenv, 8))
    flow = rng.choice([-.875, -2, -.25, .5, 1.25], slots.shape).astype(dtype)
    speed = rng.uniform(-1, 1, (*slots.shape, 3)).astype(dtype)
    result = pbd_mass_ports(state, mass, .5, acceleration, 2, slots, flow, speed, minimum_mass=.5)
    expected = mass.astype(float)
    impulses = expected[..., None] * state.velocity
    accepted = flow.astype(float)
    carried = np.zeros_like(speed, float)
    for env in range(nenv):
        for slot in range(4):
            ports = np.flatnonzero(slots[env] == slot)
            demand = sum(-float(flow[env, port]) for port in ports if flow[env, port] < 0)
            stock = expected[env, slot] - .5
            for port in ports:
                amount = float(flow[env, port])
                if amount < 0 and demand > stock:
                    amount *= stock / demand
                accepted[env, port] = amount
                source = speed[env, port] if amount > 0 else state.velocity[env, slot]
                carried[env, port] = amount * source.astype(float)
                expected[env, slot] += amount
                impulses[env, slot] += carried[env, port]
    check(result.accepted, accepted)
    check(result.remainder, flow - accepted)
    check(result.momentum, carried)
    check(result.mass, expected)
    support = np.zeros_like(impulses)
    support[:, 3] = -impulses[:, 3]
    check(result.port_reaction, support)
    impulses += support
    check(result.mixed_velocity, impulses / expected[..., None])
    impulses[:, :3] += .5 * expected[:, :3, None] * acceleration[:, :3]
    check(result.predicted_position, state.position + .5 * impulses / expected[..., None])
    np.testing.assert_array_equal(result.state.velocity[:, 3], 0)
    np.testing.assert_array_equal(result.constraint_reaction[:, :3], 0)
    impulses += result.constraint_reaction.astype(float)
    final = result.mass.astype(float)[..., None] * result.state.velocity
    angular = np.cross(state.position, impulses), np.cross(result.state.position, final)
    for before, after in ((impulses, final), angular):
        target = before.sum(axis=1)
        bound = 16 * np.finfo(dtype).eps * 2 * (1 + abs(before).sum(axis=1))
        ratio = abs(after.sum(axis=1) - target) / bound
        assert ratio.max() <= 1


def _compiled(monkeypatch, tmp_path, iterations):
    from nki import _config

    from neuron_sim.pbd.boundary.pbd_mass_ports import kernel as device

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
    from tests.support.compiled import compile_trn2

    def launch(kernel, *inputs):
        folder = tmp_path / str(len(list(tmp_path.iterdir())))
        folder.mkdir()
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
            _, outputs = compile_trn2(kernel.function, *inputs, artifacts_dir=str(folder), simulate_compiled=True)
        stats = resources(folder)
        assert stats['neff_bytes'] > 0 and 0 < stats['sbuf_bytes_per_partition'] <= device.conv.CAPACITY
        unused = () if iterations else ('old_timestep', 'multiplier', 'history_valid', 'constraint_valid')
        assert stats['instructions']['DMA'] == len(set(kernel.reads) - set(unused)) + len(kernel.writes)
        return outputs

    monkeypatch.setattr(device.conv.Kernel, 'simulate_batch', launch)


def _inputs(case, nenv):
    rng = np.random.default_rng(182)
    points = np.array([[0, 0, 0], [1.25, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]], np.float32)
    edges = np.array([[0, 1], [2, 3]])
    inverse = np.ones(5, np.float32)
    inverse[0] = 0
    if case == 'chain':
        edges[:] = [[2, 1], [1, 0]]
    elif case == 'locked':
        inverse.fill(0)
    binding = Binding(np.arange(5), points, np.zeros_like(points), inverse, np.arange(2), edges,
                      np.array([1, 1.25], np.float32), np.array([.25, .125], np.float32))
    state = initialize(binding, nenv)
    state.velocity[:] = rng.uniform(-.18, .18, state.velocity.shape)
    state.velocity[:, 0] = 0
    state.multiplier[:] = [-.05, .025]
    state.history_valid[:] = True
    state.timestep[:] = .5
    mass = np.full((nenv, 5), 1.5, np.float32)
    mass[:, 1] = rng.uniform(1.25, 1.75, nenv)
    valid = np.ones_like(state.history_valid)
    acceleration = rng.uniform(-.1, .1, state.position.shape).astype(np.float32)
    targets = np.tile([1, 1, 1, 4], (nenv, 1))
    request = np.tile(np.array([-.75, -.125, .25, .5], np.float32), (nenv, 1))
    if case == 'chain':
        targets[:] = [4, 4, 3, 3]
        state.history_valid[1::2] = False
    elif case == 'budget':
        request[:] = [-2, -3, 1, -.25]
        mass[0, 1] = .5
    elif case == 'anchor':
        targets[:] = [0, 0, 0, 1]
        request[:] = [1, -.75, -1.5, .75]
        state.velocity[:, 0] = 5
    elif case == 'inactive':
        request.fill(0)
        valid[::2, 0] = False
        state.history_valid[1::2, 1] = False
    elif case == 'balanced':
        request[:] = [-.25, -.25, .5, 0]
    elif case == 'tail':
        targets[:] = rng.integers(0, 5, targets.shape)
        request[:] = rng.uniform(-1, 1, request.shape)
        valid[1::3, 1] = False
        targets[-1] = [4, 4, 4, 0]
        request[-1] = [-2, -1, .25, 1]
    elif case == 'empty':
        targets, request = targets[:, :0], request[:, :0]
    incoming = rng.uniform(-.5, .5, (*targets.shape, 3)).astype(np.float32)
    incoming[request <= 0] = np.nan
    return state, mass, acceleration, targets, request, incoming, valid


def _check(actual, expected, state, stock, targets, request):
    for group, want, names in ((actual, expected, expected._fields[1:-1]),
                               (actual.state, expected.state, expected.state._fields[1:]),
                               (actual.restore, expected.restore, expected.restore._fields)):
        for name in names:
            got, ref = getattr(group, name), getattr(want, name)
            assert got.shape == ref.shape and got.dtype == ref.dtype
            if ref.dtype != np.float32:
                np.testing.assert_array_equal(got, ref)
                continue
            assert np.isfinite(got).all()
            error = abs(got.astype(float) - ref)
            ratio = error / (TOL * (1 + abs(ref.astype(float))))
            if ratio.size:
                index = np.unravel_index(ratio.argmax(), ratio.shape)
                assert ratio[index] <= 1, (name, index, got[index], ref[index], ratio[index])
    fixed = state.binding.inv_mass == 0
    for name in ('position', 'velocity'):
        np.testing.assert_array_equal(getattr(actual.state, name)[:, fixed].view('u4'),
                                      getattr(expected.state, name)[:, fixed].view('u4'))
    np.testing.assert_array_equal(actual.initial_multiplier[expected.initial_multiplier == 0], 0)
    np.testing.assert_array_equal(actual.state.multiplier[~expected.state.history_valid], 0)
    np.testing.assert_array_equal(actual.accepted[request == 0], 0)
    np.testing.assert_array_equal(actual.mass.view('u4'), expected.mass.view('u4'))
    np.testing.assert_array_equal(actual.inv_mass[:, fixed].view('u4'), 0)
    np.testing.assert_array_equal(actual.restore.correction[:, fixed].view('u4'), 0)
    np.testing.assert_array_equal(actual.port_reaction[:, ~fixed].view('u4'), 0)
    np.testing.assert_array_equal(actual.constraint_reaction[:, ~fixed].view('u4'), 0)
    assert np.all(actual.mass >= .5)
    ledger = stock.astype(float)
    np.add.at(ledger, (np.arange(len(stock))[:, None], targets), actual.accepted)
    np.testing.assert_allclose(actual.mass, ledger, atol=TOL, rtol=TOL)
    np.testing.assert_allclose(actual.accepted + actual.remainder, request, atol=TOL, rtol=TOL)


@pytest.mark.parametrize('backend', [pytest.param('nki', marks=pytest.mark.simulator),
                                     pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize(('case', 'nenv'), [('shared', 1), ('budget', 7), ('anchor', 7), ('inactive', 7),
                                           ('balanced', 7), ('empty', 1), ('switch', 7), ('tail', 129),
                                           ('chain', 7), ('locked', 1)])
def test_exchange(backend, case, nenv, monkeypatch, tmp_path):
    from neuron_sim.pbd.boundary.pbd_mass_ports import kernel as device

    iterations = 0 if case == 'empty' else 2
    if backend == 'trn2':
        _compiled(monkeypatch, tmp_path, iterations)
    state, mass, acceleration, targets, request, inflow, valid = _inputs(case, nenv)
    ref_state, ref_mass = state, mass
    for frame in range(2 if case == 'switch' else 1):
        if frame:
            targets[:] = [2, 2, 2, 3]
            request *= -1
            inflow[request > 0] = [.25, -.5, .125]
            inflow[request <= 0] = np.nan
        args = (.5 if frame else .375, acceleration, iterations, targets, request, inflow)
        options = dict(minimum_mass=.5, constraint_valid=valid)
        expected = reference(ref_state, ref_mass, *args, **options)
        actual = device.pbd_mass_ports(state, mass, *args, **options)
        _check(actual, expected, state, mass, targets, request)
        if case == 'switch':
            assert np.all(actual.initial_multiplier[:, frame] == 0)
            assert np.all(actual.initial_multiplier[:, 1 - frame] != 0)
        ref_state, ref_mass = expected.state, expected.mass
        state, mass = actual.state, actual.mass


@pytest.mark.simulator
@pytest.mark.parametrize('bad', [-1, 5])
def test_invalid_slot(bad):
    from neuron_sim.pbd.boundary.pbd_mass_ports import kernel as device

    state, mass, acceleration, targets, request, inflow, valid = _inputs('shared', 1)
    targets[0, 1] = bad
    for implementation in (reference, device.pbd_mass_ports):
        with pytest.raises(ValueError, match='invalid port'):
            implementation(state, mass, .5, acceleration, 1, targets, request, inflow, minimum_mass=.5)
