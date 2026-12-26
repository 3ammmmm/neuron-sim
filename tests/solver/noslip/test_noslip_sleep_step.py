"""Join the two public advances at the velocity boundary between the noslip step and the sleep decision."""

from copy import copy
from types import SimpleNamespace
from unittest.mock import patch

import mujoco
import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from neuron_sim.runtime import launcher
from neuron_sim.solver.noslip import step_noslip
from neuron_sim.solver.sleep import step_sleep
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.sim import Sim
from tests.chip.contact.test_broadphase import segment_resources
from tests.solver.noslip import test_noslip_sleep_order as order
from tests.support.cases import noslip_step_reference as contact
from tests.solver.sleep import test_step_sleep_behaviour as activity
from tests.constraint.core.test_efc_jac import compile_program

CASES = ((.14, None, False), (0., None, True), (-.32, 0, False), (-.32, 0, True),
         (-.32, 2, True), (7 / 48 - 1 / 8192, None, False), (7 / 48 + 1 / 8192, None, True))
LEAVES = ('solve_newton', 'noslip_step', 'integrate_euler', 'step_sleep')


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=[pytest.mark.simulator, pytest.mark.compiled])])
def backend(request, tmp_path_factory):
    from nki import _config

    from neuron_sim.runtime import conv as _conv

    original = _conv.Kernel.simulate_batch
    trace = SimpleNamespace(launches=[], selected=LEAVES)

    def launch(kernel, *args):
        if kernel.segment not in trace.selected:
            return original(kernel, *args)
        trace.launches.append(kernel.segment)
        assert kernel.G == 1 and 0 < kernel.sbuf_peak <= _conv.CAPACITY
        if request.param == 'nki':
            return original(kernel, *args)
        folder = tmp_path_factory.mktemp(kernel.segment)
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
            outputs, _, _ = compile_program(kernel, args, folder)
        assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
        stats = segment_resources(folder)
        assert 0 < stats['sbuf_bytes_per_partition'] <= _conv.CAPACITY
        return outputs

    with patch.object(_conv.Kernel, 'simulate_batch', launch):
        yield trace
    launcher.set_recorder(None)


def _motion(count):
    model, _ = contact._scene('rest', np.float32)
    model.opt.iterations, model.opt.ls_iterations = 3, 4
    model.opt.timestep = activity.DT
    model.opt.gravity[2] = -.875
    model.geom_solref[:, 0] = .5
    model.geom_solimp[:, :2] = .875
    model.geom_friction[:, 0] = 2
    sim = Sim(model, count, 'sim')
    step_noslip.enable(sim, iterations=1)
    position = np.zeros((count, 3), np.float32)
    position[:, 2] = -.02734375
    velocity = np.zeros_like(position)
    velocity[:, 0] = [CASES[lane % len(CASES)][0] for lane in range(count)]
    sim.write(qpos=position, qvel=velocity)
    return model, sim


def _check_motion(model, entry, plain, actual, sim):
    enabled = copy(model)
    enabled.opt.noslip_iterations = 1
    layout = make_constraint_layout(sim._model)
    ratios = []
    for lane in range(entry.nenv):
        state = mujoco.MjData(model)
        for name in ('qpos', 'qvel', 'qacc_warmstart'):
            getattr(state, name)[:] = getattr(entry, name)[lane]
        state.time = entry.time[lane]
        for options, result in ((model, plain), (enabled, actual)):
            source, expected = contact.c_reference(options, state, np.float32)
            fields = {name: value[lane:lane + 1] for name, value in vars(result).items()
                      if isinstance(value, np.ndarray)}
            fields.update(efc_type=layout.efc_type[None], efc_id=layout.efc_id[None])
            view = SimpleNamespace(dtype=result.dtype, **fields)
            rows = contact._rows(options, source, view)
            contact._check_solve(options, source, view, rows)
            whole = copy(expected)
            mujoco.mj_Euler(options, whole)
            contact._fields(view, whole, 'step', ('qpos', 'qvel', 'time'))
            ratios.append(contact._ratio('velocity', view.qvel[0], whole.qvel, np.float32))
            expected.qacc[:] = view.qacc[0]
            mujoco.mj_Euler(options, expected)
            contact._fields(view, expected, 'integrate_euler', ('qpos', 'qvel', 'time', 'qacc_warmstart'))
    equal(plain.efc_active, actual.efc_active)
    equal(actual.overflow_count, 0)
    equal(actual.flags, 0)
    equal(actual.qacc_warmstart, actual.qacc)


def _advance(model, sim, trace):
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    exits = []
    original = _conv.Kernel.simulate

    def capture(kernel, data):
        result = original(kernel, data)
        if kernel.segment == 'solve_newton':
            exits.append(result)
        return result

    entry = sim._data
    trace.launches.clear()
    trace.selected = LEAVES[:3]
    with patch.object(_conv.Kernel, 'simulate', capture), _testing.simulator_only():
        sim.step()
        records = launcher.last_run()['steps']
        assert [item['segment'] for item in records[-3:]] == ['step_noslip', 'check_state', 'integrate_euler']
        solved, = exits
        seed = sim._data.replace(qpos=entry.qpos, qvel=entry.qvel, time=entry.time,
                                 **{name: getattr(solved, name) for name in step_noslip.SOLVE.writes})
        plain = launcher.run_segment(sim._model, seed, 'integrate_euler', device='sim')
    batches = (entry.nenv + 127) // 128
    assert trace.launches == [name for name in (*LEAVES[:3], 'integrate_euler') for _ in range(batches)]
    equal(solved.efc_active, sim._data.efc_active)
    _check_motion(model, entry, plain, sim._data, sim)
    return plain.qvel, sim.read('qvel')['qvel']


def _start(count):
    sim = Sim(activity.XML, count, 'sim')
    _, params = order.sleep._scene(count, np.float32)
    assert params.pop('dt') == activity.DT
    params['inv_mass'].fill(1)
    params['valid'] &= np.array([CASES[lane % len(CASES)][2] for lane in range(count)])[:, None]
    step_sleep.enable(sim, nbody=6, nedge=5, **params)
    return sim


def _decide(sim, velocity, pulse, trace):
    step_sleep.write(sim, qvel=velocity, xfrc_applied=pulse)
    entry = step_sleep.read(sim)
    state = activity.SleepState(*(entry[name] for name in activity.SleepState._fields))
    expected = activity.sleep_step(state, entry['quiet_time'], entry['edges'], entry['valid'], pulse,
                                   entry['inv_mass'], entry['inv_inertia'], dt=activity.DT, **activity.PARAMS)
    trace.launches.clear()
    trace.selected = ('step_sleep',)
    result = activity._step(sim)
    batches = (len(velocity) + 127) // 128
    assert trace.launches == ['step_sleep'] * batches
    activity._compare(result, expected)
    return result


def _compare(result, lane, frame):
    for field, expected in (('quiet_time', frame.timers), ('body_island', frame.labels),
                            ('active', frame.active), ('sleeping', ~frame.active), ('wake', frame.wake)):
        equal(result[field][lane], expected[0], strict=True, err_msg=field)
    equal(result['nisland'][lane], len(np.unique(frame.labels)))
    equal(result['flags'][lane], 0)
    equal(result['xfrc_applied'][lane], 0)


@pytest.fixture(scope='module')
def trajectory(backend):
    count = len(CASES)
    model, sim = _motion(count)
    sleep = _start(count)
    frames = []
    for index in range(14):
        previous = step_sleep.read(sleep)
        frozen = previous['sleeping'][:, 0]
        entry = sim.read('time')
        if frozen.all():
            before = after = None
        else:
            before, after = _advance(model, sim, backend)
            previous['qvel'][~frozen, 0, :3] = after[~frozen]
            previous['xpos'][~frozen, 0] = sim.read('qpos')['qpos'][~frozen]
            step_sleep.write(sleep, xpos=previous['xpos'])
        pulse = np.zeros_like(previous['qvel'])
        if index == 7:
            for lane, (_, target, _) in enumerate(CASES):
                if target is not None:
                    assert frozen[lane]
                    pulse[lane, target, 0] = 1.5 if target == 0 else .25
        result = _decide(sleep, previous['qvel'], pulse, backend)
        equal(result['first_awake'], previous['sleeping'] & result['active'])
        equal(result['qvel'][result['sleeping']], 0)
        equal(result['qvel'][result['active']], (previous['qvel'] + activity.DT * pulse)[result['active']])
        reset = frozen | result['sleeping'][:, 0]
        position, time = sim._data.qpos.copy(), sim._data.time.copy()
        position[frozen] = result['xpos'][frozen, 0]
        time[frozen] = entry['time'][frozen]
        warm = sim._data.qacc_warmstart.copy()
        warm[reset] = 0
        sim._data = sim._data.replace(qacc_warmstart=warm)
        sim.write(qpos=position, qvel=result['qvel'][:, 0, :3], time=time)
        frames.append((before, after, result))
    return frames


@pytest.mark.parametrize('lane', range(len(CASES)))
def test_history(trajectory, lane, record_property):
    reference = order._history(np.float32, *CASES[lane])
    ratios = []
    limit = activity.PARAMS['linear_threshold']
    band = 16 * np.finfo(np.float32).eps * (1 + limit)
    points = 0
    for (before, after, result), frame in zip(trajectory, reference, strict=True):
        _compare(result, lane, frame)
        if frame.motion is not None:
            points += int(abs(np.linalg.norm(frame.motion.after) - limit) <= band)
            for value, expected in ((before, frame.motion.before), (after, frame.motion.after)):
                ratios.append(np.max(abs(value[lane].astype(float) - expected) /
                                     (16 * np.finfo(np.float32).eps * (1 + abs(expected)))))
    record_property('independent_velocity_ratio', float(max(ratios)))
    record_property('threshold_points', points)
    assert points == 0


def test_asynchronous(trajectory):
    before, after, first = trajectory[0]
    limit = activity.PARAMS['linear_threshold']
    assert np.linalg.norm(after[0]) < limit < np.linalg.norm(before[0])
    assert first['quiet_time'][0, 0] == activity.DT and first['quiet_time'][2, 0] == 0
    assert trajectory[3][2]['sleeping'][0, 0] and trajectory[3][2]['active'][2, 0]
    assert trajectory[6][2]['sleeping'].all()
    equal(trajectory[7][2]['wake'].sum(axis=1), [0, 0, 1, 3, 3, 0, 0])
    assert not trajectory[8][2]['wake'].any() and trajectory[-1][2]['sleeping'].all()


@pytest.mark.parametrize('count', [1, 129])
def test_batch(backend, count):
    model, sim = _motion(count)
    sleep = _start(count)
    _, after = _advance(model, sim, backend)
    velocity = step_sleep.read(sleep)['qvel']
    velocity[:, 0, :3] = after
    result = _decide(sleep, velocity, np.zeros_like(velocity), backend)
    refs = [order._history(np.float32, *case)[0] for case in CASES[:count]]
    for lane in range(count):
        _compare(result, lane, refs[lane % len(CASES)])


@pytest.mark.parametrize('fault', ['uncorrected', 'twice'])
def test_reject(trajectory, backend, fault):
    before, after, _ = trajectory[0]
    sleep = _start(1)
    velocity = step_sleep.read(sleep)['qvel']
    velocity[0, 0, :3] = before[0] if fault == 'uncorrected' else after[0]
    result = _decide(sleep, velocity, np.zeros_like(velocity), backend)
    if fault == 'twice':
        result = _decide(sleep, result['qvel'], np.zeros_like(velocity), backend)
    reference = order._history(np.float32, *CASES[0])[0]
    with pytest.raises(AssertionError, match='quiet_time'):
        _compare(result, 0, reference)
