"""Continuous Trainium drive replacement, with separate entrance and trajectory checks."""

import numpy as np
import pytest

from neuron_sim.runtime import launcher, loader
from neuron_sim.actuation.drives import step_general_drive
from tests.support import fixtures as testing
from neuron_sim.sim import Sim
from tests.support.cases import general_drive_sequence as drive
from tests.support import extension_case_runner as gate
from tests.support.segment_chip_measure import metrics

pytestmark = pytest.mark.chip

SEGMENT = step_general_drive.BINDING.segment
OUTPUTS = (*drive.OUTPUTS, 'qacc', 'qacc_warmstart')
BATCHES = (1, 7, 31, 64, 127, 128, 129, 256)


def reference(entry):
    target = drive.advance(entry)
    expected, rules = drive.criteria(target)
    for name in ('qacc', 'qacc_warmstart'):
        expected[name] = target['qacc'].astype(np.float32)
        rules[name] = dict(kind='float')
    return expected, rules


def cases(capability, seed):
    for index, nenv in enumerate(BATCHES):
        initial, controls = drive.sequence(seed + index, nenv)
        yield dict(name=f'mixed_{nenv}', capability=capability, source=drive.XML, nenv=nenv,
                   inputs=initial, frames=tuple(dict(ctrl=ctrl) for ctrl in controls),
                   extensions=(step_general_drive.EXTENSION,), segments=(SEGMENT,),
                   outputs=OUTPUTS, reference=reference)


def check_dispatch(plan, nenv, forward):
    names = [step['segment'] for step in plan['steps']]
    assert plan['nstep'] == int(not forward) and plan['execution'] == 'chip'
    assert 'actuation' not in names and names.count(SEGMENT) == 1
    index = names.index(SEGMENT)
    assert names.index('transmission') < index < names.index('acceleration')
    assert names.count('integrate_euler') == int(not forward)
    launches = plan['steps'][index]['launches']
    assert all(event['executed'] == 'chip' and event['kernel'] == SEGMENT for event in launches)
    assert [event['nenv'] for event in launches] == [min(128, nenv - start) for start in range(0, nenv, 128)]


def check_replay(entry, actual, forward=False):
    expected, rules = reference(entry)
    if forward:
        for name in (*drive.STATE, 'qacc_warmstart'):
            expected[name] = entry[name]
            rules[name] = dict(kind='exact')
    return gate.compare(actual, expected, rules, len(entry['act']))


def trajectory_ratios(actual, target, tolerances):
    ratios = {}
    for name in set(OUTPUTS) - {'ctrl'}:
        field = 'qacc' if name == 'qacc_warmstart' else name
        segment = 'step' if name in drive.STATE else 'forward'
        if name == 'actuator_force':
            floor, tolerance = 1., gate.EPS
        else:
            floor, tolerance = tolerances.lookup(segment, field, 'float32')
        value = target[field]
        ratios[name] = float(np.max(abs(actual[name] - value) / ((abs(value) + floor) * tolerance)))
    return ratios


@pytest.fixture(scope='module')
def measured():
    from neuron_sim.actuation.core.general_drive_step import kernel as general_drive_step

    nenv = 129
    initial, controls = drive.sequence(921, nenv)
    model = loader.put_model(loader.compile_source(drive.XML)).cast(np.float32)
    inputs = set(general_drive_step.build(model).input_names) - {'ctrl', 'act'}
    runs = {}
    for level in ('3', '4'):
        sim = Sim(drive.XML, device='trn', nenv=nenv, dtype=np.float32)
        step_general_drive.enable(sim)
        sim.write(**initial, ctrl=controls[1])
        sim.step()
        sim.reset()
        sim.write(**initial)
        frames = runs[level] = []
        previous = initial
        for ctrl in controls:
            sim.write(ctrl=ctrl)
            entry = sim.read(*drive.STATE, 'ctrl', 'qacc_warmstart')
            for name, value in dict(previous, ctrl=ctrl).items():
                np.testing.assert_array_equal(entry[name], value, strict=True)
            first = None
            for _ in range(2):
                sim.forward()
                check_dispatch(launcher.last_run(), nenv, True)
                forward = sim.read(*OUTPUTS)
                check_replay(entry, forward, True)
                if first is not None:
                    for name in OUTPUTS:
                        np.testing.assert_array_equal(forward[name], first[name], strict=True)
                else:
                    first = forward
            ports = sim.read(*inputs)
            sample = gate.measure(sim, nenv, (SEGMENT,))
            check_dispatch(sample['plan'], nenv, False)
            actual = sim.read(*OUTPUTS)
            check_replay(entry, actual)
            for name in ('act_dot', 'actuator_force', 'qfrc_actuator', 'qacc'):
                np.testing.assert_array_equal(actual[name], forward[name], strict=True)
            frames.append((entry, ports, actual))
            previous = {name: actual[name] for name in (*drive.STATE, 'qacc_warmstart')}
    yield runs, sim
    launcher.set_recorder(None)


@pytest.fixture(scope='module')
def live(measured):
    return measured[0]


@pytest.mark.parametrize('level', ['3', '4'])
@pytest.mark.parametrize('index', range(7))
def test_same_entrance(live, level, index):
    entry, ports, actual = live[level][index]
    model = loader.put_model(loader.compile_source(drive.XML)).cast(np.float32)
    data = loader.make_data(model, len(entry['act']), np.float32)
    probe = data.replace(**entry, **ports)
    result = launcher.run_segment(model, probe, SEGMENT, device='reference')
    want = {name: getattr(result, name) for name in step_general_drive.BINDING.writes}
    rules = {name: dict(kind='float') for name in want}
    gate.compare({name: actual[name] for name in want}, want, rules, data.nenv)
    target = drive.advance(entry)
    testing.assert_fields(actual, {name: target[name] for name in ('qpos', 'qvel', 'time')} |
                          {'qacc_warmstart': target['qacc']}, 'integrate_euler', dtype=np.float32)
    testing.assert_fields(actual, {'qacc': target['qacc']}, 'forward', dtype=np.float32)


@pytest.mark.parametrize('level', ['3', '4'])
def test_live_history(live, level):
    frames = live[level]
    tolerances = metrics.Tolerances.load()
    independent = {name: frames[0][0][name].astype(float) for name in drive.STATE}
    maxima = {}
    for entry, _, actual in frames:
        independent = drive.advance(dict(independent, ctrl=entry['ctrl']))
        for name, ratio in trajectory_ratios(actual, independent, tolerances).items():
            maxima[name] = max(maxima.get(name, 0.), ratio)
    rise, cancel, reverse = (frame[2] for frame in frames[1:4])
    assert np.all(rise['act'][:, 1] == .5) and np.all(rise['qfrc_actuator'] == 1)
    assert np.all(abs(cancel['qfrc_actuator']) < 1) and np.all(reverse['qfrc_actuator'] == -1)
    assert np.all(frames[-1][2]['ctrl'] == 0) and np.any(frames[-1][2]['act_dot'] != 0)


@pytest.mark.parametrize('fault', ['swap', 'double', 'stale'])
def test_reject_fault(measured, fault):
    runs, sim = measured
    frames = runs['4']
    entry = frames[2][0]
    sim.reset()
    sim.write(**{name: entry[name] for name in (*drive.STATE, 'ctrl')})
    if fault == 'swap':
        sim.write(act=entry['act'][:, ::-1].copy())
    elif fault == 'stale':
        sim.write(ctrl=frames[1][0]['ctrl'])
    sim.step()
    if fault == 'double':
        sim.write(**{name: entry[name] for name in ('qpos', 'qvel', 'time')})
        sim.step()
    field = 'act' if fault == 'double' else 'act_dot'
    expected, rules = reference(entry)
    with pytest.raises(ValueError, match=f'{field}: error/bound'):
        gate.compare(sim.read(field), {field: expected[field]}, {field: rules[field]}, len(entry['act']))
