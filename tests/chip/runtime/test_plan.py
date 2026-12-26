"""Measure both public step routes. Pytest writes reports only under tmp_path_factory."""

import json
from copy import deepcopy

import numpy as np
import pytest

from neuron_sim.runtime import plan
from neuron_sim.sim import Sim
from tests.support.cases import integrators_sequence as seq
from tests.support import extension_case_runner

pytestmark = pytest.mark.chip


def check_launches(sample, segment):
    steps = sample['plan']['steps']
    names = [step['segment'] for step in steps]
    assert [name for name in names if name.startswith('integrate_')] == [segment], 'wrong integrator'
    assert names[-1] == segment
    for step in steps[:-1]:
        assert [event['kernel'] for event in step['launches']] == [step['segment']]
    kernels = [event['kernel'] for event in steps[-1]['launches']]
    if segment == 'integrate_rk4':
        assert kernels[0] == 'rk4_snapshot' and kernels[-2:] == ['rk4_finish', 'rk4_commit'], 'missing RK4 commit'
        assert kernels.count('rk4_commit') == kernels.count('rk4_finish') == 1
        assert kernels.count('rk4_stage_state') == kernels.count('acceleration') == 3
        assert not any(name.startswith('integrate_') for name in kernels)
    else:
        assert kernels == [segment], 'missing implicit commit'
    extension_case_runner.check_step(sample, seq.NENV, ('kinematics', 'actuation', 'acceleration', segment))
    accounting = sample['accounting']
    assert accounting['host_segments'] == accounting['host_copies'] == 0
    assert all(fraction == 1 for fraction in accounting['chip_fraction'].values())


def values(fields):
    return {name: value.tolist() for name, value in fields.items()}


def run_level(sim, source, segment, inputs, schedule):
    sim.reset()
    sim.write(**inputs)
    previous = inputs | {'qacc_warmstart': np.zeros_like(inputs['qvel'])}
    independent = seq.c_rows(source, previous)
    other = seq.model('RK4' if segment == 'integrate_implicit' else 'IMPLICITFAST')
    frames = []
    for index, ctrl in enumerate(seq.controls()):
        sim.write(ctrl=ctrl)
        entry = sim.read(*seq.STATE, 'ctrl')
        for name, expected in (previous | {'ctrl': ctrl}).items():
            assert entry[name].tobytes() == expected.tobytes(), (index, name)
        sample = extension_case_runner.measure(sim, seq.NENV, [segment])
        check_launches(sample, segment)
        assert [step['segment'] for step in sample['plan']['steps']] == [step.name for step in schedule.steps]
        actual = sim.read(*seq.OUTPUTS)
        np.testing.assert_array_equal(actual['time'], entry['time'] + source.opt.timestep)
        for name in ('qpos', 'qvel', 'qacc_warmstart'):
            assert not np.array_equal(entry[name], actual[name]), (index, name)
        reference = seq.advance(source, seq.c_rows(source, entry), ctrl)
        alternate = seq.advance(other, seq.c_rows(other, entry), ctrl)
        wrong = seq.metrics.check_array('qpos', actual['qpos'], alternate['qpos'],
                                        *seq.RULES.lookup(segment, 'qpos', 'float32'), np.float32)
        assert not wrong.ok, 'indistinguishable integrators'
        sample.update(frame=index, entry=values(entry), actual=values(actual), wrong_qpos_ratio=wrong.err / wrong.tol,
                      replay_c=seq.ratios(actual, reference, segment),
                      replay_reference=seq.ratios(actual, seq.replay(sim._model, entry, segment), segment,
                                                  numpy_ref=True),
                      independent_c=seq.ratios(actual, seq.advance(source, independent, ctrl)))
        frames.append(sample)
        previous = {name: actual[name] for name in seq.STATE}
    return frames


@pytest.fixture(scope='module')
def reports(tmp_path_factory):
    folder = tmp_path_factory.mktemp('integrators')
    results = {level: dict(level=level, device='trn', entry='Sim.step', xml=seq.XML, cases={}) for level in (3, 4)}
    for mode, segment in seq.MODES.items():
        source, inputs = seq.model(mode), seq.initial()
        sim, allocations = extension_case_runner.warm_up(dict(source=source, nenv=seq.NENV, inputs=inputs))
        schedule = plan.build_plan(sim._model)
        assert [step.name for step in schedule.steps if step.stage == 'integrate'] == [segment]
        for report in results.values():
            frames = run_level(sim, source, segment, inputs, schedule)
            report['cases'][mode] = dict(nenv=seq.NENV, integrator=int(source.opt.integrator), segment=segment,
                                         warmup_allocations=allocations, frames=frames)
    for level, report in results.items():
        path = folder / f'integrators_l{level}.json'
        path.write_text(json.dumps(report, allow_nan=False, indent=2) + '\n')
    return results


@pytest.mark.parametrize('level', [3, 4])
@pytest.mark.parametrize('mode', seq.MODES)
def test_continuous_step(reports, level, mode):
    frames = reports[level]['cases'][mode]['frames']
    assert len(frames) >= 3
    for frame in frames:
        check_launches(frame, seq.MODES[mode])
        assert frame['wrong_qpos_ratio'] > 1


def test_wrong_integrator(reports):
    sample = reports[3]['cases']['IMPLICITFAST']['frames'][0]
    with pytest.raises(AssertionError, match='wrong integrator'):
        check_launches(sample, 'integrate_rk4')


def test_missing_commit(reports):
    sample = deepcopy(reports[4]['cases']['RK4']['frames'][1])
    sample['plan']['steps'][-1]['launches'].pop()
    with pytest.raises(AssertionError, match='missing RK4 commit'):
        check_launches(sample, 'integrate_rk4')


def test_full_implicit_rejected():
    with pytest.raises(NotImplementedError, match='integrator IMPLICIT$'):
        Sim(seq.model('IMPLICIT'), device='trn')
