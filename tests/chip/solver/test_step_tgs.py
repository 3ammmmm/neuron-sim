"""Resident TGS: one joint/contact sweep chain and one public commit per frame."""

from functools import partial

import numpy as np
import pytest

from neuron_sim.runtime import launcher
from neuron_sim.solver.tgs import step_tgs
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.sim import Sim
from neuron_sim.solver.tgs.tgs_integrated_solve import reference as tgs_integrated_solve
from tests.support.cases import tgs_sequence as sequence
from tests.support import extension_case_runner

pytestmark = pytest.mark.chip

SEGMENTS = ('tgs_entry', 'tgs_substep', 'tgs_integrated_solve')
OUTPUTS = (*sequence.OUTPUTS, 'efc_active', 'efc_force', 'qacc', 'qacc_warmstart', 'qfrc_constraint')


def wrench(inputs, substeps):
    """Concentrate the frame impulse on the first substep of the two unit-mass bodies."""
    load = np.zeros((len(inputs['time']), 3, 6), np.float32)
    load[:, 1, 2] = inputs['qfrc_applied'][:, 2] * substeps
    load[:, 2, 0] = inputs['ctrl'][:, 0] * substeps
    return load


def replay(entry, substeps):
    inputs = {name: entry[name] for name in sequence.OUTPUTS}
    load = entry['xfrc_applied'] / substeps
    force = np.zeros_like(entry['qvel'])
    force[:, 2] = load[:, 1, 2]
    inputs.update(qfrc_applied=force, ctrl=load[:, 2, :1])
    return next(sequence.sequence(inputs, substeps, frames=1))


def reference(entry, substeps):
    frame = replay(entry, substeps)
    values = {name: getattr(frame.result, name) for name in OUTPUTS}
    values['efc_active'] = frame.entry.efc_active
    values['time'] = frame.clock[:, -1]
    dt = frame.clock[:, -1:] - frame.clock[:, :1]
    acceleration = (values['qvel'] - entry['qvel']) / dt
    values.update(qacc=acceleration, qacc_warmstart=acceleration)
    rules = {name: dict(kind='float') for name in OUTPUTS}
    for name in ('efc_active', 'time'):
        rules[name] = dict(kind='exact')
    for name in ('qacc', 'qacc_warmstart'):
        rules[name] = dict(kind='sum', terms=[values['qvel'] / dt, -entry['qvel'] / dt], rounds=1)
    return values, rules


def batch_case(source, order, suffix):
    steps = source['substeps']
    initial = {name: value[order] for name, value in source['inputs'].items()}
    frames = [dict(xfrc_applied=wrench(frame.inputs, steps)) for frame in source['sequence'](initial)]
    extension = step_tgs.tgs(substeps=steps, iterations=source['iterations'], load_steps=(0,))
    return dict(capability=source['capability'], name=source['name'] + suffix, source=source['source'],
                nenv=len(order), inputs={name: initial[name] for name in sequence.OUTPUTS}, frames=frames,
                extensions=(extension,), segments=SEGMENTS, outputs=OUTPUTS, models={}, substeps=steps,
                read_inputs=('qacc_warmstart', 'efc_force'), reference=partial(reference, substeps=steps))


def cases(capability, seed):
    if capability != 'tgs':
        raise ValueError(capability)
    for source in sequence.cases(capability, seed):
        for index, batch in enumerate(source['batches']):
            yield batch_case(source, batch, f'_batch{index}')


def check_route(sample, count, steps):
    route = [stage['segment'] for stage in sample['plan']['steps']]
    assert route.index('contact_assemble') < route.index('constraint_assemble') < route.index('acceleration')
    assert route[route.index('acceleration') + 1:] == ['tgs_integrated_solve', 'check_state']
    assert route.count('tgs_integrated_solve') == 1
    assert not any(name.startswith('integrate_') for name in route)
    batches = (count + 127) // 128
    launches = sample['plan']['steps'][-2]['launches']
    expected = ['tgs_entry', *(['tgs_substep'] * steps), 'tgs_integrated_solve']
    main = len(expected) * batches
    assert [event['kernel'] for event in launches[:main]] == [name for name in expected for _ in range(batches)]
    assert [event['nenv'] for event in launches[:main]] == [min(128, count - start)
        for _ in expected for start in range(0, count, 128)]
    commits = launches[main:]
    if count % 128:
        assert {event['path'] for event in commits} == {f'commit/{name}/0' for name in (*OUTPUTS, 'solver_niter')
                                                       if name != 'efc_active'}
        assert all(event['kernel'] == 'resident_splice' and event['nenv'] == count % 128 for event in commits)
    else:
        assert not commits
    assert sample['accounting']['totals']['bytes_out'] == 0


def assembled_reference(sim, model, entry, frame, steps):
    """Sim.reset populates only fixed row IDs; the resident plan specializes the full layout."""
    fields = set(tgs_integrated_solve.BINDING.reads) - {'act', 'act_dot', *sequence.OUTPUTS}
    assembled = sim.read(*fields)
    layout = make_constraint_layout(model)
    fixed = layout.ne + layout.nf + layout.nl
    for name in ('efc_type', 'efc_id'):
        np.testing.assert_array_equal(assembled[name][:, :fixed], getattr(frame.entry, name)[:, :fixed])
        assembled[name][:, fixed:] = getattr(layout, name)[fixed:]
    dt = model.opt.timestep / steps
    assembled['cvel'][..., 3:] += dt * entry['xfrc_applied'][..., :3]
    data = frame.entry.replace(**assembled)
    result, trace = tgs_integrated_solve.solve(model, data, steps, sequence.ITERATIONS)
    np.testing.assert_array_equal(trace.end + entry['time'][:, None], frame.clock[:, 1:])
    names = ('qpos', 'qvel', 'qfrc_constraint')
    extension_case_runner.compare(sim.read(*names), {name: getattr(result, name) for name in names},
                                  {name: dict(kind='float') for name in names}, data.nenv)


@pytest.mark.parametrize('indices', [(0, 0), (-1,), (2,), (True,)])
def test_invalid_load_steps(indices):
    with pytest.raises(ValueError, match='load steps'):
        step_tgs.tgs(substeps=2, load_steps=indices)


@pytest.fixture
def chip():
    yield
    launcher.set_recorder(None)


@pytest.mark.parametrize('steps,count', [(2, 1), (4, 129)])
def test_public_commit(chip, steps, count):
    source = next(case for case in sequence.cases('tgs', 915) if case['substeps'] == steps and case['nenv'] == 129)
    case = batch_case(source, np.concatenate(source['batches'])[-count:], '')
    inputs = case['inputs']
    model, _ = sequence.scene(count, np.float32)
    sim = Sim(case['source'], count, device='trn')
    step_tgs.enable(sim, substeps=steps, iterations=sequence.ITERATIONS, load_steps=(0,))
    sim.write(**inputs, **case['frames'][0])
    sim.step()
    sim.reset()
    sim.write(**inputs)
    for value in sim.read(*case['read_inputs']).values():
        np.testing.assert_array_equal(value, 0)
    previous = inputs
    independent = inputs
    for index, drive in enumerate(case['frames']):
        load = drive['xfrc_applied']
        sim.write(xfrc_applied=load)
        entry = sim.read(*sequence.OUTPUTS, *case['read_inputs'], 'xfrc_applied')
        for name, value in previous.items():
            np.testing.assert_array_equal(entry[name], value)
        np.testing.assert_array_equal(entry['xfrc_applied'], load)
        frame = replay(entry, steps)
        if index in (0, 2):
            assert np.any(frame.exit.trace.arm[:, :, 0] != frame.exit.trace.arm[:, :, -1])
            assert np.any(frame.contact_sum[:, :, -1]) and np.any(frame.joint_sum[:, :, -1])
        sim.step()
        sample = dict(plan=launcher.last_run(), accounting=sim.accounting())
        assert sample['plan']['device'] == 'trn' and sample['plan']['execution'] == 'chip'
        for stage in sample['plan']['steps']:
            assert stage['executed'] == 'chip' and stage['uploads'] == stage['bytes_in'] == 0
            for event in stage['launches']:
                assert event['executed'] == 'chip' and event['seconds'] > 0
                assert 0 < event['sbuf_peak'] <= 212984 and sum(event['instructions'].values()) > 0
        check_route(sample, count, steps)
        actual = sim.read(*OUTPUTS)
        sim.read('solver_niter')['solver_niter']
        expected, rules = reference(entry, steps)
        extension_case_runner.compare(actual, expected, rules, count)
        if index == 0:
            with pytest.raises(ValueError, match='time: bit mismatch'):
                extension_case_runner.compare(actual | dict(time=actual['time'] + model.opt.timestep), expected,
                                              rules, count)
            unloaded = entry | dict(xfrc_applied=np.zeros_like(load))
            with pytest.raises(ValueError, match='error/bound'):
                extension_case_runner.compare(actual, *reference(unloaded, steps), count)
        assembled_reference(sim, model, entry, frame, steps)
        np.testing.assert_array_equal(actual['qacc_warmstart'], actual['qacc'])
        np.testing.assert_array_equal(actual['qacc'], (actual['qvel'] - entry['qvel']) / model.opt.timestep)
        still = entry['qpos'][:, 2] == .75
        for name in ('qpos', 'qvel'):
            np.testing.assert_array_equal(actual[name][still], entry[name][still])
        independent = replay(independent | dict(xfrc_applied=load), steps).next_inputs
        previous = {name: actual[name] for name in (*sequence.OUTPUTS, *case['read_inputs'])}
