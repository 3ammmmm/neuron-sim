"""Loaded implicit PD through the public resident step, with same-entry replay."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import launcher, loader
from neuron_sim.actuation.pd import step_implicit_pd
from neuron_sim.sim import Sim
from neuron_sim.actuation.pd.implicit_pd_loaded_step.static import BINDING
from tests.support.cases import implicit_pd_sequence as sequence
from tests.support import extension_case_runner as gate
from tests.support.score_merge import SOLVER, SpecialtyResult
from tests.support.segment_chip_measure import harness_path, metrics

pytestmark = pytest.mark.chip

TARGETS = ('pd_target_length', 'pd_target_velocity')
DRIVES = (*TARGETS, 'qfrc_applied')
OUTPUTS = ('actuator_force', 'qfrc_actuator', 'qacc', 'qpos', 'qvel', 'time', 'qfrc_applied',
           'pd_valid', 'pd_last_force', 'pd_last_error', 'pd_last_target_velocity', 'qfrc_constraint')


def reference(entry):
    inputs = entry | {name: entry[name][:, None] for name in DRIVES}
    _, state, values = next(sequence.replay(inputs))
    timestep = loader.compile_source(sequence.SOURCE).opt.timestep
    load = entry['qfrc_applied']
    acceleration = np.matvec(entry['mass_response'], values['qfrc_actuator'] + load)
    expected = {name: values[name] for name in ('actuator_force', 'qfrc_actuator', 'qpos', 'qvel')}
    expected.update(qacc=acceleration, time=entry['time'] + timestep, qfrc_applied=load,
                    pd_valid=np.ones_like(load, bool), pd_last_force=values['actuator_force'],
                    pd_last_error=entry['pd_target_length'] - state.actuator_length,
                    pd_last_target_velocity=entry['pd_target_velocity'])
    rules = {name: dict(kind='float') for name in expected}
    rules['actuator_force'] = rules['pd_last_force'] = sequence._solve_rule(state, timestep)
    for name in ('time', 'qfrc_applied', 'pd_valid', 'pd_last_target_velocity'):
        rules[name] = dict(kind='exact')
    return expected, rules


def score(*, level, frame, entry, actual):
    model = mujoco.MjModel.from_xml_string(sequence.SOURCE)
    expected, _ = reference(entry)
    with harness_path():
        table = metrics.Tolerances.load()
        for env, time in enumerate(entry['time']):
            data = mujoco.MjData(model)
            data.time = time
            for name in ('qpos', 'qvel', 'qfrc_applied', 'qacc_warmstart'):
                getattr(data, name)[:] = entry[name][env]
            data.ctrl[:] = expected['actuator_force'][env]
            mujoco.mj_fwdPosition(model, data)
            mujoco.mj_fwdVelocity(model, data)
            mujoco.mj_fwdActuation(model, data)
            mujoco.mj_fwdAcceleration(model, data)
            rows = metrics.check_solve(model, data, 'solve_newton@validation', table, level='float32',
                                       qacc=actual['qacc'][env], qfrc_constraint=actual['qfrc_constraint'][env])
            yield SpecialtyResult(level, frame, SOLVER, rows, env)


def cases(capability, seed):
    if capability != 'implicit_pd':
        raise ValueError('expected implicit_pd')
    source = loader.compile_source(sequence.SOURCE)
    extension = step_implicit_pd.extension(loader.put_model(source))
    for nenv in (1, 7, 128, 129):
        inputs = sequence.sequence_inputs(nenv, seed)
        response = inputs['mass_response']
        response[:, [0, 1], [0, 1]] = 1 / source.body_mass[1:]
        mask = np.ones_like(inputs['qvel'], bool)
        initial = dict(mass_response=response, pd_kp=inputs['pd_kp'], pd_kd=inputs['pd_kd'],
                       pd_enabled=mask, pd_selected=mask.copy())
        frames = [{name: inputs[name][:, index].copy() for name in DRIVES}
                  for index in range(len(sequence.FRAMES))]
        yield dict(name=f'loaded_pd_{nenv}', capability=capability, source=sequence.SOURCE, nenv=nenv,
                   segments=[BINDING.segment], models={}, extensions=(extension,), initial=initial,
                   inputs=dict(qpos=inputs['qpos'], qvel=inputs['qvel'], time=np.zeros(nenv, np.float32)),
                   frames=frames, read_inputs=['qacc_warmstart'], outputs=OUTPUTS, reference=reference,
                   specialty={SOLVER: ('qacc', 'qfrc_constraint')}, score=score)


@pytest.fixture(scope='module')
def live():
    case = list(cases('implicit_pd', 941))[-1]
    sim = Sim(case['source'], nenv=case['nenv'], device='trn')
    step_implicit_pd.enable(sim, **case['initial'])
    sim.step()
    sim.reset()
    sim.write(**case['inputs'])
    samples = []
    for frame in case['frames']:
        step_implicit_pd.set_inputs(sim, **{name: frame[name] for name in TARGETS})
        sim.write(qfrc_applied=frame['qfrc_applied'])
        entry = sim.read(*gate._entry_fields(case))
        for name, value in frame.items():
            np.testing.assert_array_equal(entry[name], value)
        gate.measure(sim, case['nenv'], case['segments'])
        samples.append((entry, sim.read(*OUTPUTS)))
    yield case, samples, sim
    launcher.set_recorder(None)


def test_public_target_and_load_sequence(live):
    case, samples, _ = live
    trajectory = case['inputs'] | case['initial'] | {
        name: np.stack([frame[name] for frame in case['frames']], axis=1) for name in DRIVES}
    independent, _ = sequence.reference(trajectory)
    peak = 0.
    for frame, (entry, actual) in zip(sequence.FRAMES, samples, strict=True):
        expected, rules = reference(entry)
        gate.compare({name: actual[name] for name in rules}, expected, rules, case['nenv'])
        np.testing.assert_array_equal(actual['qfrc_actuator'][:, 1], 0)
        for name in ('actuator_force', 'qfrc_actuator', 'qpos', 'qvel'):
            want = independent[f'{frame}_{name}'].astype(float)
            peak = max(peak, np.max(abs(actual[name] - want) / (gate.EPS * (1 + abs(want)))))


@pytest.mark.parametrize('field', DRIVES)
def test_reject_wrong_prediction(live, field):
    case, samples, sim = live
    entry, _ = samples[0]
    sim.reset()
    sim.write(**case['inputs'])
    sim.write(**(case['frames'][0] | {field: np.zeros_like(entry[field])}))
    gate.measure(sim, case['nenv'], case['segments'])
    expected, rules = reference(entry)
    with pytest.raises(ValueError, match='actuator_force: error/bound'):
        gate.compare(sim.read(*rules), expected, rules, case['nenv'])


def test_reject_double_load(live):
    case, samples, _ = live
    entry, actual = samples[1]
    expected, rules = reference(entry)
    faulty = {name: actual[name] for name in rules}
    faulty['qacc'] = actual['qacc'] + np.matvec(entry['mass_response'], entry['qfrc_applied'])
    with pytest.raises(ValueError, match='qacc: error/bound'):
        gate.compare(faulty, expected, rules, case['nenv'])
    rows = list(score(level='3', frame=1, entry=entry, actual=actual | faulty))
    assert any(not row.ok and row.field == 'solve:qacc' for item in rows for row in item.result)
