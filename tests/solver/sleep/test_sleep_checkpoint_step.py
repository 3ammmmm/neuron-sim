"""Public Sim checkpoints against uninterrupted execution and the reference free motion."""

from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from neuron_sim import ops
from neuron_sim.runtime import launcher
from neuron_sim.solver.sleep import step_sleep
from neuron_sim.io.checkpoint.checkpoint_step_extension import restore_state, save_state
from neuron_sim.sim import Sim
from tests.support.cases import sleep_checkpoint_reference as reference
from tests.pbd.core.test_pbd_pin_transition import _compile
from tests.solver.sleep.test_step_sleep_behaviour import PARAMS, XML


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=[pytest.mark.simulator, pytest.mark.compiled])])
def backend(request, tmp_path_factory):
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    simulate = _conv.Kernel.simulate_batch
    replay = None
    launches = 0

    def launch(kernel, *args):
        nonlocal replay, launches
        if kernel.segment != 'step_sleep':
            return simulate(kernel, *args)
        launches += 1
        assert kernel.G == 1 and 0 < kernel.sbuf_peak <= _conv.CAPACITY
        if request.param == 'nki':
            return simulate(kernel, *args)
        if replay is None:
            ports = {'sleep_edges': 'port0', 'sleep_valid': 'port1'}
            names = tuple(ports.get(name, name.removeprefix('sleep_')) for name in kernel.input_names)
            physical = replace(kernel, reads=names)
            first, replay = _compile(physical, args, tmp_path_factory.mktemp('sleep_restart'))
            outputs = replay(*args)
            for actual, expected in zip(outputs, first, strict=True):
                equal(actual, expected, strict=True)
            return outputs
        return replay(*args)

    def advance(sim, count):
        before = launches
        with _testing.simulator_only():
            sim.step()
        assert launches - before == (count + 127) // 128
        steps = launcher.last_run()['steps']
        assert [item['segment'] for item in steps].count('step_sleep') == 1
        assert steps[-1]['kernel_module'] == ops.label('step_sleep', 'kernel')
        assert steps[-1]['executed'] == 'simulator'

    with patch.object(_conv.Kernel, 'simulate_batch', launch):
        yield advance
    launcher.set_recorder(None)


def _new(count, **initial):
    sim = Sim(XML, count, 'sim', np.float32)
    step_sleep.enable(sim, nbody=5, nedge=4, **PARAMS, **initial)
    return sim


def _snapshot(sim, order):
    fields = step_sleep.read(sim)
    fields.update({'base_' + name: value for name, value in sim.read('time', 'qpos', 'qvel').items()})
    return {name: value[order] for name, value in fields.items()}


def _step(sim, advance, rows, step):
    if step in (5, 8):
        valid = np.tile([True, True, step == 8, True], (len(rows), 1))
        step_sleep.write(sim, valid=valid)
    if step in (6, 9):
        force = np.zeros((len(rows), 5, 6), np.float32)
        enabled = rows % 5 != 4
        if step == 6:
            hit = enabled & (rows % 3 != 2)
            force[hit, rows[hit] % 3, 0] = 8
        else:
            force[enabled, 4, 1] = -4
        step_sleep.write(sim, xfrc_applied=force)
    advance(sim, len(rows))
    return _snapshot(sim, np.argsort(rows))


def _check(actual, frame, step):
    expected = dict(quiet_time=frame.quiet_time, active=frame.active, first_awake=frame.first_awake,
                    wake=frame.wake, solver_seed=frame.seed, flags=frame.flags, **frame.state._asdict())
    for name, value in expected.items():
        equal(actual[name], value, strict=True, err_msg=f'{step}: {name}')
    labels = actual['body_island']
    equal(labels[:, :, None] == labels[:, None, :],
          frame.body_island[:, :, None] == frame.body_island[:, None, :])
    equal(actual['nisland'], 2 if step < 8 else 1)
    equal(actual['xfrc_applied'], 0)
    equal(actual['wake_request'], False)
    equal(actual['base_time'], step * reference.DT)


@pytest.fixture(scope='module', params=[1, 7, 129])
def history(request, backend, tmp_path_factory):
    rows = np.arange(request.param)
    initial = reference._scene(len(rows), np.float32)
    edges = np.searchsorted(reference.BODY, initial.edges).astype(np.int32)
    sim = _new(len(rows), **initial.state._asdict(), quiet_time=initial.quiet_time,
               edges=edges, valid=initial.valid, inv_mass=np.full_like(initial.quiet_time, 0.5),
               inv_inertia=np.tile(np.eye(3, dtype=np.float32), (len(rows), 5, 1, 1)))
    folder = tmp_path_factory.mktemp('archives')
    record = initial
    frames = {}
    for step in range(1, 11):
        record, frame = reference._advance(record, step)
        reference._check(initial, record, frame, step)
        actual = _step(sim, backend, rows, step)
        _check(actual, frame, step)
        frames[step] = actual, frame
        if step in (3, 4, 5):
            save_state(sim, folder / str(step), env_ids=initial.env_id)

    def restart(cut):
        restored = _new(len(rows))
        restore_state(restored, folder / str(cut), env_ids=initial.env_id[::-1])
        _same(_snapshot(restored, rows[::-1]), frames[cut][0], cut)
        return restored

    return restart, rows[::-1], frames


def _same(actual, expected, step):
    assert actual.keys() == expected.keys()
    for name, value in expected.items():
        equal(actual[name], value, strict=True, err_msg=f'{step}: {name}')


@pytest.mark.parametrize('cut', [3, 4, 5], ids=['accumulating', 'asleep', 'before-force'])
def test_restart(history, backend, cut):
    restart, rows, frames = history
    sim = restart(cut)
    for step in range(cut + 1, 11):
        actual = _step(sim, backend, rows, step)
        continuous, frame = frames[step]
        _check(actual, frame, step)
        _same(actual, continuous, step)


@pytest.mark.parametrize('cut', [3, 4], ids=['lost-counter', 'false-wake'])
def test_corrupt_history(history, backend, cut):
    restart, rows, frames = history
    sim = restart(cut)
    if cut == 3:
        timers = step_sleep.read(sim)['quiet_time']
        timers[-1, [1, 3]] = 0
        step_sleep.write(sim, quiet_time=timers)
    else:
        request = np.zeros((len(rows), 5), bool)
        request[-1, 0] = True
        step_sleep.write(sim, wake_request=request)
    actual = _step(sim, backend, rows, cut + 1)
    continuous, frame = frames[cut + 1]
    with pytest.raises(AssertionError, match='quiet_time'):
        _check(actual, frame, cut + 1)
    equal(actual['active'][0], np.arange(5) % 2 == 1 if cut == 3 else np.isin(np.arange(5), [0, 2]))
    equal(actual['first_awake'][0], actual['active'][0] & (cut == 4))
    for name, value in continuous.items():
        equal(actual[name][1:], value[1:], strict=True, err_msg=name)
