"""Public Trainium sleep advance, resident history and one-shot events."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from neuron_sim.runtime import launcher
from neuron_sim.solver.sleep import step_sleep
from neuron_sim.runtime.flags import bit
from neuron_sim.sim import Sim
from neuron_sim.solver.sleep.sleep_commit.reference import SleepState
from tests.support.cases.sleep_step_reference import sleep_step
from tests.solver.sleep.test_step_sleep_behaviour import DT, PARAMS, XML
from tests.support.extension_case_runner import measure

pytestmark = pytest.mark.chip

LABELS = np.array([0, 1, 0, 1, 0, 1])
TICKS = (np.arange(7)[:, None] + LABELS) % 4


@pytest.fixture(scope='module')
def resident():
    sim = Sim(XML, 7, 'trn')
    edges = np.array([[2, 4], [3, 5], [0, 2], [1, 3]], np.int32)
    timers = TICKS.astype(np.float32) * DT
    timers[:, 2] += DT
    step_sleep.enable(sim, nbody=6, nedge=4, **PARAMS, quiet_time=timers,
                      edges=np.broadcast_to(edges, (7, 4, 2)), valid=np.ones((7, 4), bool),
                      inv_mass=np.full((7, 6), 0.5, np.float32),
                      inv_inertia=np.broadcast_to(np.eye(3, dtype=np.float32), (7, 6, 3, 3)))
    sim.step()
    yield sim
    launcher.set_recorder(None)


@pytest.fixture
def sim(resident):
    resident.reset()
    return resident


def _step(sim):
    sample = measure(sim, 7, ['step_sleep'])
    steps = sample['plan']['steps']
    advance, = [step for step in steps if step['segment'] == 'step_sleep']
    assert advance is steps[-1] and len(advance['launches']) == 1
    assert sample['accounting']['host_copies'] == 0
    return step_sleep.read(sim)


def _check_frame(before, after):
    state = SleepState(*(before[name] for name in SleepState._fields))
    frame = sleep_step(state, before['quiet_time'], before['edges'], before['valid'],
                       before['xfrc_applied'], before['inv_mass'], before['inv_inertia'], dt=DT, **PARAMS)
    expected = dict(frame.state._asdict(), quiet_time=frame.quiet_time, body_island=frame.body_island,
                    active=frame.active, wake=frame.wake, first_awake=frame.first_awake,
                    solver_seed=frame.seed, flags=frame.flags)
    for name, value in expected.items():
        equal(after[name], value, strict=True, err_msg=name)
    equal(after['nisland'], 2)
    equal(after['xfrc_applied'], 0)


@pytest.fixture(scope='module')
def frames(resident):
    resident.reset()
    result = []
    for index in range(7):
        if index == 4:
            pulse = np.zeros((7, 6, 6), np.float32)
            pulse[[0, 2], 4, 0] = 8
            pulse[5, 1, 0] = -4
            step_sleep.write(resident, xfrc_applied=pulse)
            pulse.fill(0)
        before = step_sleep.read(resident)
        after = _step(resident)
        _check_frame(before, after)
        result.append(after)
    equal(resident.read('time')['time'], 7 * DT)
    return result


@pytest.mark.parametrize('index', range(4))
def test_staggered_sleep(frames, index):
    ticks = TICKS + index + 1
    equal(frames[index]['quiet_time'], np.minimum(ticks * DT, PARAMS['sleep_duration']))
    equal(frames[index]['sleeping'], ticks >= 4)
    equal(frames[index]['active'], ticks < 4)
    equal(frames[index]['first_awake'], False)


def test_first_wake(frames):
    targets = np.array([0, -1, 0, -1, -1, 1, -1])
    for name in ('first_awake', 'active', 'wake'):
        equal(frames[4][name], targets[:, None] == LABELS)
    equal(frames[4]['solver_seed'], 0)
    equal(frames[4]['xpos'][0, :, 0], [0, 0, 0, 0, 4 * DT**2, 0])
    equal(frames[4]['xpos'][5, 1, 0], -2 * DT**2)


def test_no_replayed_force(frames):
    for index in (5, 6):
        equal(frames[index]['first_awake'], False)
        equal(frames[index]['wake'], False)
        equal(frames[index]['qvel'][0, 4, 0], 4 * DT)
        equal(frames[index]['xpos'][0, 4, 0], (index - 3) * 4 * DT**2)
    equal(frames[5]['solver_seed'][0, 4, 0], 4)


def test_untouched_components(frames):
    for frame in frames[4:]:
        equal(frame['sleeping'][[1, 3, 4, 6]], True)
        equal(frame['quiet_time'][[0, 2], 1::2], PARAMS['sleep_duration'])
        equal(frame['active'][5, ::2], False)
        equal(frame['xpos'][5, ::2], 0)


def test_detect_missing_history(sim):
    initial = step_sleep.read(sim)
    first = _step(sim)
    step_sleep.write(sim, quiet_time=initial['quiet_time'])
    stale = _step(sim)
    with pytest.raises(AssertionError, match='sleeping|quiet_time'):
        _check_frame(first, stale)


def test_detect_duplicate_force(sim):
    sim.step(4)
    pulse = np.zeros((7, 6, 6), np.float32)
    pulse[0, 4, 0] = 8
    step_sleep.write(sim, xfrc_applied=pulse)
    first = _step(sim)
    equal(first['xfrc_applied'], 0)
    step_sleep.write(sim, xfrc_applied=pulse)
    duplicate = _step(sim)
    equal(duplicate['qvel'][0, 4, 0], 8 * DT)
    with pytest.raises(AssertionError, match='xpos'):
        _check_frame(first, duplicate)


def test_split_and_reconnect(sim):
    sim.step(4)
    valid = np.ones((7, 4), bool)
    valid[1, 3] = False
    request = np.zeros((7, 6), bool)
    request[1, 5] = True
    step_sleep.write(sim, valid=valid, wake_request=request)
    split = _step(sim)
    equal(split['body_island'][1], [0, 1, 0, 2, 0, 2])
    equal(split['active'][1], [False, False, False, True, False, True])
    equal(split['wake_request'], False)
    sim.write(sleep_valid=np.ones_like(valid))
    joined = _step(sim)
    equal(joined['first_awake'][1], [False, True, False, False, False, False])
    equal(joined['nisland'], 2)


def test_selected_write_checks_ids(sim):
    edges = step_sleep.read(sim)['edges']
    with pytest.raises(ValueError, match=r'sim.write: sleep: edges\[0, 0, 0\] = 99 .*nbody=6'):
        sim.write(sleep_edges=np.full((1, 4, 2), 99, np.int32), env_ids=[0])
    equal(step_sleep.read(sim)['edges'], edges)
    far = edges[2:3].copy()
    far[0, 1] = 99
    cleared = np.ones((1, 4), bool)
    cleared[0, 1] = False
    sim.write(sleep_edges=far, sleep_valid=cleared, env_ids=[2])
    with pytest.raises(ValueError, match=r'edges\[0, 1, 0\] = 99 of a slot with valid True'):
        sim.write(sleep_valid=np.ones((1, 4), bool), env_ids=[2])
    sim.write(sleep_edges=edges[2:3], sleep_valid=np.ones((1, 4), bool), env_ids=[2])
    equal(step_sleep.read(sim)['edges'], edges)
    equal(step_sleep.read(sim)['valid'][2], True)


def test_forward_and_multistep(sim):
    sim.step(4)
    request = np.zeros((7, 6), bool)
    request[3, 2] = True
    sim.write(sleep_wake_request=request)
    sim.forward()
    equal(sim.read('sleep_wake_request')['sleep_wake_request'], request)
    sim.step(3)
    result = step_sleep.read(sim)
    equal(result['wake_request'], False)
    equal(result['first_awake'], False)
    equal(result['quiet_time'][3, ::2], 2 * DT)
    equal(result['quiet_time'][3, 1::2], PARAMS['sleep_duration'])


def test_reset_event(sim):
    sim.step(4)
    step_sleep.write(sim, reset=np.arange(7) == 3)
    cleared = _step(sim)
    equal(cleared['reset'], False)
    equal(cleared['active'], False)
    equal(cleared['sleeping'], np.broadcast_to((np.arange(7) != 3)[:, None], (7, 6)))
    equal(_step(sim)['quiet_time'][3], DT)


def test_selected_events_after_swap(sim):
    sim.step(5)
    before = step_sleep.read(sim)
    equal(before['sleeping'], True)
    request = np.zeros((3, 6), bool)
    request[0, 3] = True
    pulse = np.zeros((3, 6, 6), np.float32)
    pulse[1, 2, 0] = 8
    sim.write(env_ids=[6, 0, 3], sleep_wake_request=request, sleep_xfrc_applied=pulse,
              sleep_reset=np.array([False, False, True]))
    first = _step(sim)
    expected = np.zeros((7, 6), bool)
    expected[6] = LABELS == 1
    expected[0] = LABELS == 0
    equal(first['first_awake'], expected)
    equal(first['active'], expected)
    displacement = np.zeros_like(before['xpos'])
    displacement[0, 2, 0] = 4 * DT**2
    equal(first['xpos'], before['xpos'] + displacement)
    equal(first['sleeping'][3], False)
    for name in ('wake_request', 'xfrc_applied', 'reset'):
        equal(first[name], 0)
    second = _step(sim)
    _check_frame(first, second)
    equal(second['first_awake'], False)
    equal(second['quiet_time'][6, 1::2], DT)
    equal(second['quiet_time'][3], DT)
    equal(second['qvel'][0, 2, 0], 4 * DT)
    equal(second['xpos'], before['xpos'] + 2 * displacement)
    untouched = [1, 2, 4, 5]
    for frame in (first, second):
        for name, value in before.items():
            equal(frame[name][untouched], value[untouched], strict=True, err_msg=name)


def test_held_event_retry(sim):
    sim.step(4)
    flags = np.zeros(7, np.int32)
    flags[2] = 1 << bit('BAD_STATE')
    pulse = np.zeros((7, 6, 6), np.float32)
    pulse[[1, 2], 4, 0] = 8
    step_sleep.write(sim, flags=flags, xfrc_applied=pulse)
    held = _step(sim)
    equal(held['xfrc_applied'][1], 0)
    equal(held['xfrc_applied'][2], pulse[2])
    equal(held['active'][2], False)
    step_sleep.write(sim, flags=np.zeros_like(flags))
    retry = _step(sim)
    equal(retry['first_awake'][2], LABELS == 0)
    equal(retry['xpos'][[1, 2], 4, 0], [8 * DT**2, 4 * DT**2])
    equal(retry['xfrc_applied'], 0)


def test_input_validation_and_snapshots(sim):
    request = np.ones((7, 6), bool)
    with pytest.raises(ValueError, match='xfrc_applied'):
        step_sleep.write(sim, wake_request=request, xfrc_applied=np.zeros((7, 6, 6), np.float64))
    with pytest.raises(ValueError, match='active'):
        step_sleep.write(sim, active=request)
    with pytest.raises(ValueError, match='not writable'):
        sim.write(sleep_sleeping=request)
    equal(step_sleep.read(sim)['wake_request'], False)
    step_sleep.write(sim, wake_request=request)
    request.fill(False)
    step_sleep.read(sim)['wake_request'].fill(False)
    equal(sim.read('sleep_wake_request')['sleep_wake_request'], True)
