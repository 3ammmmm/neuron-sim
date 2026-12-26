"""Resident sleep: independent connected components and one-shot wake events.

Resident sleep forks; the reference device is only the public v2 archive carrier, never a stepper.
"""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest

from neuron_sim.runtime import launcher, plan, step_extension
from neuron_sim.solver.sleep import step_sleep
from neuron_sim.io.checkpoint.checkpoint_step_extension import restore_state, save_state
from neuron_sim.sim import Sim
from neuron_sim.io.checkpoint.state_archive import STATE_FIELDS
from tests.support.cases.sleep_compare_frames import DT, PARAMS, XML, frames, initial, replay
from tests.support.cases import sleep_restart
from tests.solver.sleep.test_sleep_checkpoint_step import _same
from tests.support import extension_case_runner as gate

pytestmark = pytest.mark.chip

SEGMENTS = [step_sleep.BINDING.segment]
DURATION = PARAMS['sleep_duration']
MOTION = ('xpos', 'xquat', 'qvel', 'qacc_warmstart', 'solver_seed')


def _ports(values):
    return {'sleep_' + name: value for name, value in values.items()}


def reference(entry):
    state = {name.removeprefix('sleep_'): value for name, value in entry.items() if name.startswith('sleep_')}
    for values, limit in ((np.linalg.norm(state['qvel'][..., :3], axis=-1), PARAMS['linear_threshold']),
                          (np.linalg.norm(state['qvel'][..., 3:], axis=-1), PARAMS['angular_threshold']),
                          (state['quiet_time'] + DT, DURATION)):
        near = abs(values - limit) < gate.EPS * (abs(limit) + 1)
        assert not near.any(), f'unexpected boundary points: {near.sum()}'
    expected = replay(state)
    rules = {name: dict(kind='float' if name in MOTION else 'exact') for name in expected}
    return _ports(expected) | {'time': entry['time'] + DT}, _ports(rules) | {'time': dict(kind='exact')}


def cases(capability, seed):
    if capability != 'sleep':
        raise ValueError('expected sleep')
    nenv = 129
    rows = np.arange(nenv)
    state = initial(nenv)
    target = np.random.default_rng(seed).choice([0, 5], nenv)
    pulse, request = rows[::4], rows[1::4]
    asleep = rows % 4 < 2
    state['sleeping'][asleep] = True
    state['quiet_time'][asleep] = DURATION
    force = np.zeros_like(state['qvel'])
    force[pulse, target[pulse], :3] = [.5, -.25, .125]
    wake = np.zeros_like(state['sleeping'])
    wake[request, target[request]] = True
    state.update(xfrc_applied=force, wake_request=wake, reset=rows % 12 == 11)
    setup = Sim(XML, nenv)
    step_sleep.enable(setup, nbody=6, nedge=4, **PARAMS, **state)
    bridge = state['edges'].copy()
    bridge[rows % 8 < 2, 0] = [4, 3]
    acceleration = np.zeros_like(force)
    acceleration[request, :, 1] = .25
    drives = [dict(sleep_qacc=acceleration), dict(sleep_qacc=np.zeros_like(force)),
              dict(sleep_edges=bridge), dict(sleep_edges=state['edges']), {}, {}, {}, {}]
    yield dict(name='staggered_chains', capability=capability, source=XML, nenv=nenv,
               segments=SEGMENTS, models={}, extensions=plan.declarations(setup._model),
               initial=_ports(state), inputs=dict(time=np.zeros(nenv, np.float32)), frames=drives,
               outputs=[*step_sleep.BINDING.writes, 'time'], reference=reference)


def _check(entry, actual):
    expected, rules = reference(entry)
    checks = gate.compare(actual, expected, rules, len(entry['time']))
    frozen = ~expected['sleep_active']
    for field in MOTION:
        name = 'sleep_' + field
        assert actual[name][frozen].tobytes() == expected[name][frozen].tobytes(), name
    return max(check.get('max_ratio', 0) for check in checks.values())


@pytest.fixture(scope='module', params=[7, 129])
def trajectory(request):
    nenv = request.param
    sim = Sim(XML, nenv, device='trn')
    step_sleep.enable(sim, nbody=6, nedge=4, **PARAMS, **initial(nenv))
    previous = step_sleep.read(sim)
    sim.step()
    sim.reset()
    records = []
    local = independent = 0.
    for number, events, baseline in frames(nenv):
        updates = {name: value for name, value in events.items() if name == 'qacc' or value.any()}
        step_sleep.write(sim, **updates)
        entry = step_sleep.read(sim)
        for name, value in (previous | updates).items():
            assert entry[name].tobytes() == value.tobytes(), (number, name)
        entry = _ports(entry) | sim.read('time')
        np.testing.assert_array_equal(entry['time'], (number - 1) * DT)
        sample = gate.measure(sim, nenv, SEGMENTS)
        assert sample['accounting']['host_copies'] == 0
        previous = step_sleep.read(sim)
        actual = _ports({name: previous[name] for name in baseline}) | sim.read('time')
        local = max(local, _check(entry, actual))
        for name in MOTION:
            want = baseline[name].astype(float)
            error = abs(previous[name] - want) / (gate.EPS * (1 + abs(want)))
            independent = max(independent, float(error.max()))
        records.append((entry, actual))
    yield records, sim
    launcher.set_recorder(None)


def test_staggered_clocks(trajectory):
    records, _ = trajectory
    rows = np.arange(len(records[0][0]['time']))[:, None]
    labels = np.broadcast_to(np.arange(6) % 2, (len(rows), 6))
    for number, (_, actual) in enumerate(records[:4], 1):
        elapsed = ((rows + labels) % 3 + number) * DT
        np.testing.assert_array_equal(actual['sleep_body_island'], labels)
        np.testing.assert_array_equal(actual['sleep_nisland'], 2)
        np.testing.assert_array_equal(actual['sleep_quiet_time'], np.minimum(elapsed, DURATION))
        np.testing.assert_array_equal(actual['sleep_active'], elapsed < DURATION)
        np.testing.assert_array_equal(actual['sleep_sleeping'], elapsed >= DURATION)


@pytest.mark.parametrize('start', [5, 12])
def test_connected_wake(trajectory, start):
    records, _ = trajectory
    for number in range(start, start + 3):
        entry, actual = records[number - 1]
        rows = np.arange(len(entry['time']))[:, None]
        chain = (rows + (start == 12)) % 2
        selected = (rows % 3 == number - start) & (np.arange(6) % 2 == chain)
        for name in ('sleep_wake', 'sleep_first_awake'):
            np.testing.assert_array_equal(actual[name], selected)
        np.testing.assert_array_equal(actual['sleep_active'][selected], True)
        np.testing.assert_array_equal(actual['sleep_quiet_time'][selected], 0)
        for name in ('sleep_wake_request', 'sleep_xfrc_applied', 'sleep_reset'):
            assert not actual[name].any()
    settled = records[start + 5][1]
    np.testing.assert_array_equal(settled['sleep_sleeping'], True)
    np.testing.assert_array_equal(settled['sleep_quiet_time'], DURATION)


@pytest.mark.parametrize('number,field,index,value', [
    (5, 'sleep_wake', (0, 1), True),
    (2, 'sleep_quiet_time', (0, 0), 0),
    (6, 'sleep_qvel', (0, 0, 0), DT / 2),
    (13, 'sleep_wake_request', (0, 5), True),
])
def test_reject_corruption(trajectory, number, field, index, value):
    records, _ = trajectory
    entry, actual = records[number - 1]
    changed = actual | {field: actual[field].copy()}
    changed[field][index] = value
    with pytest.raises(ValueError, match=field):
        _check(entry, changed)


def test_duplicate_force_on_chip(trajectory):
    records, sim = trajectory
    pulse = records[4][0]['sleep_xfrc_applied']
    sim.write(sleep_xfrc_applied=pulse)
    sim.step()
    entry = _ports(step_sleep.read(sim)) | sim.read('time')
    assert not entry['sleep_xfrc_applied'].any()
    sim.write(sleep_xfrc_applied=pulse)
    gate.measure(sim, len(pulse), SEGMENTS)
    with pytest.raises(ValueError, match='sleep_(quiet_time|wake|qvel|xpos)'):
        _check(entry, sim.read(*step_sleep.BINDING.writes, 'time'))


SEGMENTS_SLEEP_CHECKPOINT = ['step_sleep']
PENDING = sleep_restart.EVENT - 1
BASE = ('time', 'qpos', 'qvel', 'qfrc_applied', 'xfrc_applied')


def _ports_sleep_checkpoint(state):
    return {'sleep_' + name: value for name, value in state.items()}


def _snapshot(sim):
    return sim.read(*STATE_FIELDS) | step_extension.read_state(sim)


def _ordered(state, rows):
    return {name: value[rows] for name, value in state.items()}


def _bind(state, extensions, device):
    sim = Sim(sleep_restart.XML, len(state['time']), device, np.float32)
    step_extension.enable(sim, *extensions, **{key: value for key, value in state.items() if key.startswith('sleep_')})
    sim.write(**{name: state[name] for name in BASE})
    _same(_snapshot(sim), state, 'bind')
    return sim


def _archive(path, state, extensions, rows):
    ids = 101 + 7 * np.arange(len(rows))
    carrier = _bind(state, extensions, 'reference')
    save_state(carrier, path, env_ids=ids)
    target = sleep_restart.make_sim(len(rows), np.float32)
    restore_state(target, path, env_ids=ids[rows])
    restored = _snapshot(target)
    _same(restored, _ordered(state, rows), 'restore')
    return restored


def _advance(sim, rows, step, *, pending=False):
    if not pending:
        step_sleep.write(sim, **sleep_restart.inputs(step, rows, np.float32))
    expected = replay(step_sleep.read(sim)) | {'time': sim.read('time')['time'] + sleep_restart.DT}
    sample = gate.measure(sim, len(rows), SEGMENTS_SLEEP_CHECKPOINT)
    assert sample['accounting']['host_copies'] == 0
    state = step_sleep.read(sim) | sim.read('time')
    _same({key: state[key] for key in expected}, expected, step)
    return _ordered(state, np.argsort(rows))


def _live(nenv, rows, folder):
    live = sleep_restart.make_sim(nenv, np.float32, 'trn')
    extensions = plan.declarations(live._model)
    initial = _snapshot(live)
    live.step()
    live.reset()
    _same(_snapshot(live), initial, 'warmup')
    original, forks = {}, {}
    order = np.arange(nenv)
    for step in range(1, sleep_restart.LAST + 1):
        original[step] = _advance(live, order, step, pending=step == sleep_restart.EVENT)
        sleep_restart.check_frame(original[step], step, nenv, np.float32)
        if step == PENDING:
            events = sleep_restart.inputs(sleep_restart.EVENT, order, np.float32)
            step_sleep.write(live, **events)
            _same(step_sleep.read(live) | live.read('time'), original[step] | events, 'pending')
        if step in sleep_restart.CUTS.values():
            forks[step] = _archive(folder / str(step), _snapshot(live), extensions, rows)
    return extensions, initial, original, forks


def _replay(extensions, state, rows, cut):
    sim = _bind(state, extensions, 'trn')
    sim.step()
    sim.reset()
    sim.write(**{name: state[name] for name in BASE})
    _same(_snapshot(sim), state, 'reset')
    frames = {}
    for step in range(cut + 1, sleep_restart.LAST + 1):
        frames[step] = _advance(sim, rows, step, pending=cut == PENDING and step == sleep_restart.EVENT)
    return frames


def _expected(step, rows):
    frame = sleep_restart.expected(step, len(rows), np.float32)
    time = frame.pop('time')
    frame['reset'] = np.zeros(len(rows), bool)
    return _ordered(_ports_sleep_checkpoint(frame) | {'time': time}, rows)


def _case(name, extensions, state, rows, cut):
    stop = sleep_restart.LAST if cut == PENDING else PENDING
    drives = [_ports_sleep_checkpoint(sleep_restart.inputs(step, rows, np.float32)) if step != sleep_restart.EVENT
              else {} for step in range(cut + 1, stop + 1)]

    def reference(entry):
        step = int(entry['time'][0] / sleep_restart.DT) + 1
        assert cut < step <= stop
        ports = {key.removeprefix('sleep_'): value for key, value in entry.items() if key.startswith('sleep_')}
        expected = _ports_sleep_checkpoint(replay(ports)) | {'time': entry['time'] + sleep_restart.DT}
        _same(expected, _expected(step, rows), step)
        return expected, {key: {'kind': 'exact'} for key in expected}

    return dict(name=name, capability='sleep_checkpoint', source=sleep_restart.XML, nenv=len(rows),
                segments=SEGMENTS_SLEEP_CHECKPOINT, models={}, extensions=extensions, frames=drives,
                initial={key: value for key, value in state.items() if key.startswith('sleep_')},
                inputs={key: state[key] for key in BASE}, outputs=list(_expected(stop, rows)), reference=reference)


def _orders(capability, seed):
    if capability != 'sleep_checkpoint':
        raise ValueError('expected sleep_checkpoint')
    order = np.arange(129)
    return order, np.random.default_rng(seed).permutation(order)


def archive_cases(capability, seed):
    order, shuffled = _orders(capability, seed)
    initial = sleep_restart.make_sim(len(order), np.float32)
    extensions = plan.declarations(initial._model)
    state = step_extension.read_state(initial) | initial.read(*BASE)
    yield _case('continuous', extensions, state, order, 0)
    for name, cut in sleep_restart.CUTS.items():
        start = _ordered(state, shuffled) | _expected(cut, shuffled)
        for step in range(1, cut + 1):
            start.update(_ports_sleep_checkpoint(sleep_restart.inputs(step, shuffled, np.float32)))
        if cut == PENDING:
            start.update(_ports_sleep_checkpoint(sleep_restart.inputs(sleep_restart.EVENT, shuffled, np.float32)))
        yield _case(name, extensions, start, shuffled, cut)


def cases_sleep_checkpoint(capability, seed):
    order, rows = _orders(capability, seed)
    with TemporaryDirectory() as folder:
        extensions, initial, original, forks = _live(len(rows), rows, Path(folder))
    yield _case('continuous', extensions, initial, order, 0)
    for name, cut in sleep_restart.CUTS.items():
        resumed = _replay(extensions, forks[cut], rows, cut)
        for step, frame in resumed.items():
            sleep_restart.check_frame(frame, step, len(rows), np.float32)
            _same(frame, original[step], step)
        yield _case(name, extensions, forks[cut], rows, cut)


@pytest.fixture(scope='module', params=[1, 7, 129])
def trajectory_sleep_checkpoint(request, tmp_path_factory):
    rows = np.arange(request.param)[::-1]
    extensions, _, original, forks = _live(len(rows), rows, tmp_path_factory.mktemp('sleep'))
    yield extensions, rows, original, forks
    launcher.set_recorder(None)


@pytest.mark.parametrize('cut', sleep_restart.CUTS.values(), ids=sleep_restart.CUTS)
def test_fork(trajectory_sleep_checkpoint, cut):
    extensions, rows, original, forks = trajectory_sleep_checkpoint
    resumed = _replay(extensions, forks[cut], rows, cut)
    first = np.full((len(rows), 6), -1)
    for step, frame in resumed.items():
        sleep_restart.check_frame(frame, step, len(rows), np.float32)
        _same(frame, original[step], step)
        first[(first < 0) & frame['first_awake']] = step
    np.testing.assert_array_equal(first, np.tile([-1, -1] + [sleep_restart.EVENT] * 4, (len(rows), 1)))


def test_isolated_claims(trajectory_sleep_checkpoint):
    extensions, rows, _, forks = trajectory_sleep_checkpoint
    state = forks[PENDING]
    left, right = (_bind(state, extensions, 'trn') for _ in range(2))
    left.step()
    right.step()
    for sim in (left, right):
        sim.reset()
        sim.write(**{name: state[name] for name in BASE})
    events = sleep_restart.inputs(sleep_restart.EVENT, rows, np.float32)
    step_sleep.write(left, **{name: np.zeros_like(value) for name, value in events.items()})
    missed = _advance(left, rows, sleep_restart.EVENT, pending=True)
    assert not missed['first_awake'].any()
    with pytest.raises(AssertionError, match='quiet_time'):
        sleep_restart.check_frame(missed, sleep_restart.EVENT, len(rows), np.float32)
    _same(_snapshot(right), state, 'sibling')
    claimed = _advance(right, rows, sleep_restart.EVENT, pending=True)
    sleep_restart.check_frame(claimed, sleep_restart.EVENT, len(rows), np.float32)
    step_sleep.write(right, **events)
    duplicate = _advance(right, rows, sleep_restart.EVENT + 1)
    assert np.any(duplicate['qvel'] != claimed['qvel'])
    with pytest.raises(AssertionError):
        sleep_restart.check_frame(duplicate, sleep_restart.EVENT + 1, len(rows), np.float32)
    _same(_ordered(step_sleep.read(left) | left.read('time'), np.argsort(rows)), missed, 'shared history')
