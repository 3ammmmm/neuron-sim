"""The fourth RK4 evaluation is at the next time, not at the next state."""

import subprocess
from importlib.util import find_spec
from inspect import signature
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.runtime import loader, plan
from tests.support import fixtures as testing
from neuron_sim.rigid.core.acceleration import reference as acceleration
from neuron_sim.rigid.core.passive import reference as passive
from tests.support.chip_probe import resources
from tests.rigid.integrators.test_rk4_stage_passive_acceleration import XML, _reference
from tests.rigid.integrators.test_rk4_stage_passive_acceleration import reference as reference
from tests.constraint.core.test_efc_jac import compile_program

STATE = ('qpos', 'qvel', 'time')
FORCES = passive.BINDING.writes + acceleration.BINDING.writes
equal = np.testing.assert_array_equal


def _compile(leaf, args, folder):
    from nki import _config

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.rigid.integrators import rk4_plan as _rk4_plan

    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
        first, _, _ = compile_program(leaf, args, folder)
    report = resources(folder)
    assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
    log = (folder / 'log-neuron-cc.txt').read_text()
    assert '--target trn2' in log and 'bir_sim finished' in log
    work = folder / 'sg00'
    graph, = work.glob('bir_debug.*after-hbm_usage*.json')
    root = Path(find_spec('neuronxcc').origin).parent
    inputs = [work / f'{key}.npy' for key in list(signature(leaf.function.func).parameters)[:len(args)]]
    outputs = [work / f'value_output_{index}-birsim.npy' for index in range(len(_rk4_plan._outputs(leaf)))]

    def replay(*ports):
        for path, value in zip(inputs, ports, strict=True):
            assert path.is_file(), path
            np.save(path, value)
        for path in outputs:
            path.unlink()
        subprocess.run([root / 'starfish/bin/walrus_driver', '-i', graph, '--pass=bir_sim',
                        '--enable-birsim=true', '--mem-mode=physical', '--enable-check-outputs=false',
                        f'--program-dir={folder}', f'--act-root-json={root}/pwp/pwp_bin_trainium/act_info.json',
                        '--jobs=1'], cwd=work, check=True, capture_output=True, timeout=60)
        return tuple(np.load(path) for path in outputs)

    return first, replay


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def engine(request, tmp_path_factory):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.rigid.integrators import rk4_plan as _rk4_plan
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.rigid.integrators.integrate_rk4 import kernel as integrate_rk4

    mjm = loader.compile_source(XML)
    model = loader.put_model(mjm).cast(np.float32)
    prefix = [ops.locate(step.name, 'kernel').build(model)
              for step in plan.build_plan(model, through='acceleration').steps]
    integration = integrate_rk4.build(model)
    programs = {}

    def launch(leaf, *args):
        assert 0 < leaf.sbuf_peak <= _conv.CAPACITY
        if request.param == 'nki':
            with _testing.simulator_only():
                return leaf.simulate_batch(*args)
        key = id(leaf)
        if key not in programs:
            result, programs[key] = _compile(leaf, args, tmp_path_factory.mktemp(leaf.segment))
            return result
        return programs[key](*args)

    def forward(data):
        for leaf in prefix:
            data = data.replace(**_rk4_plan._bind(leaf, data, launch))
        return data.replace(qacc=data.qacc_smooth)

    def step(data):
        stages = [forward(data)]
        bind = _rk4_plan._bind

        def trace(leaf, source, execute, **ports):
            if leaf.segment == 'rk4_stage_state':
                equal(ports['position_rate'], stages[-1].qvel)
                equal(ports['previous_qacc'], stages[-1].qacc_smooth)
                for key in STATE:
                    equal(getattr(source, key), getattr(data, key))
            result = bind(leaf, source, execute, **ports)
            if leaf.segment == 'acceleration':
                stages.append(source.replace(**result))
            if leaf.segment in ('rk4_finish', 'rk4_commit'):
                equal(ports['previous_qacc'], np.stack([stage.qacc_smooth for stage in stages], axis=1))
                if leaf.segment == 'rk4_finish':
                    equal(ports['position_rate'], np.stack([stage.qvel for stage in stages], axis=1))
            return result

        with patch.object(_rk4_plan, '_bind', trace):
            final = integration.run(stages[0], launch)
        assert len(stages) == 4
        return stages, final

    return mjm, model, forward, step


@pytest.fixture(scope='module', params=[1, 7, 129])
def chain(engine, request):
    _, model, _, step = engine
    offset = np.arange(request.param, dtype=np.float32)[:, None] / 4096
    initial = loader.make_data(model, request.param, np.float32).replace(
        qpos=offset + np.array([.5, -.75], np.float32), qvel=offset + np.array([.75, 5.], np.float32),
        qfrc_applied=offset + np.array([-.5, .75], np.float32), time=.25 + offset[:, 0])
    first = step(initial)
    loads = {'hold': initial.qfrc_applied, 'change': initial.qfrc_applied + np.array([3., -2.], np.float32)}
    second = {name: step(first[1].replace(qfrc_applied=load)) for name, load in loads.items()}
    return initial, first, loads, second


def _fields(data, names):
    return {name: getattr(data, name) for name in names}


def _check(data, expected, segment='integrate_rk4'):
    testing.assert_fields(_fields(data, expected), expected, segment, dtype=np.float32)


def _check_commit(final, frames, label):
    expected = {key: np.stack([getattr(frame, key) for frame in frames]) for key in STATE}
    _check(final, expected)


def _check_step(mjm, result, load):
    stages, final = result
    start = stages[0]
    dt = mjm.opt.timestep
    for stage in [*stages, final]:
        equal(stage.qfrc_applied, load)
    for previous, current, duration in zip(stages[:-1], stages[1:], (dt / 2, dt / 2, dt), strict=True):
        _check(current, dict(qpos=start.qpos.astype(np.float64) + duration * previous.qvel,
                             qvel=start.qvel.astype(np.float64) + duration * previous.qacc_smooth,
                             time=start.time + duration))
    velocity, acc = (np.average(np.stack([getattr(stage, name) for stage in stages]).astype(np.float64),
                                axis=0, weights=[1, 2, 2, 1]) for name in ('qvel', 'qacc_smooth'))
    _check(final, dict(qpos=start.qpos + dt * velocity, qvel=start.qvel + dt * acc, time=start.time + dt))
    weighted = sum(weight * stage.qacc_smooth for weight, stage in zip((1/6, 1/3, 1/3, 1/6), stages, strict=True))
    equal(final.qacc, weighted)
    equal(final.qacc_warmstart, stages[-1].qacc_smooth)


@pytest.mark.parametrize('branch', ['hold', 'change'])
def test_chained_steps(engine, chain, branch):
    mjm, *_ = engine
    initial, first, loads, second = chain
    frames, _ = _reference(mjm, initial)
    for result, load in ((first, initial.qfrc_applied), (second[branch], loads[branch])):
        _check_step(mjm, result, load)
        for frame, force in zip(frames, load, strict=True):
            frame.qfrc_applied[:] = force
            mujoco.mj_step(mjm, frame)
        _check_commit(result[1], frames, 'chain')
    for key in STATE:
        equal(getattr(second[branch][0][0], key), getattr(first[1], key))
    equal(second[branch][1].time, initial.time + 2 * mjm.opt.timestep)


@pytest.mark.parametrize('branch', ['first', 'hold', 'change'])
def test_same_frame_replay(engine, chain, reference, branch):
    mjm, model, _, step = engine
    initial, first, loads, second = chain
    kernel_compare, bounds = reference
    stages, final = first if branch == 'first' else second[branch]
    if branch != 'first':
        clean = loader.make_data(model, initial.nenv, np.float32).replace(
            **_fields(first[1], STATE), qfrc_applied=loads[branch])
        replay, end = step(clean)
        for actual, fresh in zip(stages, replay, strict=True):
            for name in STATE + FORCES:
                equal(getattr(actual, name), getattr(fresh, name), err_msg=name)
        for name in STATE + ('qacc', 'qacc_warmstart'):
            equal(getattr(final, name), getattr(end, name), err_msg=name)
    for stage in stages:
        frames, _ = _reference(mjm, stage)
        for module in (passive, acceleration):
            name = module.BINDING.segment
            segment = kernel_compare.seglib.get(name)
            snapshots = [kernel_compare.runner.snapshot(segment, mjm, frame, None) for frame in frames]
            case = kernel_compare.runner.Case(segment, name, 'rk4_boundary', XML, '', stage.nenv, 0, 1, 1,
                                              mjm, mjm, frames, snapshots, {})
            actual = _fields(stage, segment.writes)
            numpy_ref = _fields(module.run(model, stage), segment.writes)
            for checks in (kernel_compare.kernel_vs_reference(case, actual, numpy_ref, bounds),
                           kernel_compare.runner.compare(case, actual, bounds, 'float32', np.float32)):
                assert {check.field.split(':')[-1] for check in checks} == set(segment.writes)
                assert all(check.ok for check in checks), [check.line() for check in checks]
    frames, _ = _reference(mjm, stages[0])
    for frame in frames:
        mujoco.mj_step(mjm, frame)
    _check_commit(final, frames, 'same entry')


def test_load_switch(chain):
    _, _, _, second = chain
    held, changed = (second[name][0][0] for name in ('hold', 'change'))
    for key in STATE + passive.BINDING.writes:
        equal(getattr(held, key), getattr(changed, key))
    for key in acceleration.BINDING.writes:
        assert np.all(np.any(getattr(held, key) != getattr(changed, key), axis=1))


def test_reject_stale_derivative(engine, chain):
    mjm, *_ = engine
    _, (stages, committed), _, second = chain
    trial = stages[-1]
    equal(trial.time, committed.time)
    with pytest.raises(AssertionError, match='^qvel:'):
        _check(trial, {'qvel': committed.qvel})
    for result in second.values():
        current = result[0][0]
        frames, _ = _reference(mjm, current)
        for name, segment in [('qfrc_damper', 'passive'), ('qacc_smooth', 'acceleration')]:
            expected = np.stack([getattr(frame, name) for frame in frames])
            with pytest.raises(AssertionError, match=f'^{name}:'):
                _check(trial, {name: expected}, segment)
        wrong = current.replace(qpos=current.qpos + (.5 * mjm.opt.timestep) * trial.qvel)
        with pytest.raises(AssertionError, match='^qpos:'):
            _check(wrong, {'qpos': current.qpos + (.5 * mjm.opt.timestep) * current.qvel})


def test_reject_trial_position(engine, chain):
    _, _, forward, _ = engine
    _, (stages, committed), _, second = chain
    wrong = forward(committed.replace(qpos=stages[-1].qpos))
    current = second['hold'][0][0]
    equal(wrong.qfrc_damper, current.qfrc_damper)
    for key, segment in [('qpos', 'integrate_rk4'), ('qfrc_spring', 'passive'), ('qacc_smooth', 'acceleration')]:
        with pytest.raises(AssertionError, match=f'^{key}:'):
            _check(wrong, _fields(current, (key,)), segment)


def test_reject_double_clock(engine, chain):
    mjm, *_ = engine
    initial, (_, committed), _, _ = chain
    wrong = committed.replace(time=committed.time + mjm.opt.timestep)
    with pytest.raises(AssertionError, match='^time:'):
        _check(wrong, {'time': initial.time + mjm.opt.timestep})
