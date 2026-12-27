"""Continuous public PGS steps, with C assembly and fixed-round replay at each entry."""

from dataclasses import replace
from functools import partial
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import launcher, loader, plan
from neuron_sim.solver.pgs import step_pgs
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.sim import Sim
from neuron_sim.solver.pgs.pgs_solve.static import BINDING, EXTENSION, HISTORY
from neuron_sim.primitives.support import reference as _support
from neuron_sim.solver.pgs.pgs_solve import reference as pgs_solve
from neuron_sim.rigid.core.solve_m import reference as solve_m
from tests.support.cases import pgs_sequence as sequence
from tests.support import extension_case_runner as gate
from tests.support.frame_scoring import CONTACT
from tests.support.score_merge import MATCH, SpecialtyResult
from tests.support.segment_chip_measure import harness_path, metrics, mjref

pytestmark = pytest.mark.chip

DT = np.float32(.0625)
STATE = ('qpos', 'qvel', 'time', 'qacc_warmstart')
ASSEMBLY = tuple(name for name in BINDING.reads
                 if name not in (*HISTORY, *CONTACT, 'qvel', 'efc_type', 'efc_id', 'cinert'))
OUTPUTS = (*BINDING.writes, *STATE, *ASSEMBLY, *CONTACT)


def match_contacts(xml, entry, actual):
    source = mujoco.MjModel.from_xml_string(xml)
    dtype = entry['qpos'].dtype
    if dtype == np.float32:
        values = {name: entry[name][:, None] for name in ('qpos', 'qvel', 'qfrc_applied')}
        source, states = sequence.assemble(mjref.round_model_f32(source), values, 0)
        expected = [mjref.contacts(source, state) for state in states]
        replay = [metrics.replay32_source(source, state.geom_xpos, state.geom_xmat, contacts)
                  for state, contacts in zip(states, expected, strict=True)]
    else:
        expected, replay = [], None
        for pose in entry['qpos']:
            state = mujoco.MjData(source)
            state.qpos[:] = pose
            mujoco.mj_fwdPosition(source, state)
            contacts = mjref.contacts(source, state)
            selected = np.argsort(contacts['dist'], kind='stable')[:actual['contact_geom'].shape[1]]
            expected.append({name: value[selected] for name, value in contacts.items()})
    with harness_path():
        return metrics.match_contacts(source, expected, actual, 'contact_assemble', metrics.Tolerances.load(),
                                      dtype.name, dtype, params=True, replay=replay)


def initial_ports(xml, entry):
    source = mjref.round_model_f32(mujoco.MjModel.from_xml_string(xml))
    model = step_pgs.with_pgs(loader.put_model(source)).cast(np.float32)
    layout = make_constraint_layout(model)
    data = loader.make_data(model, len(entry['time']), np.float32)
    ports = launcher.bind_batch(model, data, **{name: entry[name] for name in HISTORY})
    ports = ports.replace(efc_type=np.broadcast_to(layout.efc_type, data.efc_type.shape),
                          efc_id=np.broadcast_to(layout.efc_id, data.efc_id.shape),
                          **{name: entry[name] for name in (*STATE, 'qfrc_applied')})
    return model, ports


def solve_reference(model, ports):
    """In this scene each ball contributes just its normal row, on its own slide."""
    frame = sequence.replay(model, ports)
    result = frame.exit
    rounds = model.opt.iterations
    scans = [frame.restored]
    for count in range(1, rounds):
        shorter = replace(model, opt=replace(model.opt, iterations=count))
        scans.append(pgs_solve.run(shorter, ports))
    scans.append(result)
    impulses = np.stack([np.concatenate((scan.pgs_impulse, scan.pgs_contact_impulse[..., 0]), axis=1)
                         for scan in scans])
    change = np.diff(impulses.astype(float), axis=0, prepend=0.)
    forces = (change[..., None] * ports.efc_J[None] / DT).transpose(0, 2, 1, 3).reshape(-1, ports.nenv, model.nv)
    responses = solve_m.solve(model, ports.qLD.astype(float), ports.qLDiagInv.astype(float), forces.swapaxes(0, 1))
    terms = np.concatenate((ports.qacc_smooth[None], responses.swapaxes(0, 1)))
    values = {name: getattr(result, name) for name in BINDING.writes}
    rules = {name: dict(kind='float' if name in ('pgs_impulse', 'pgs_contact_impulse') else 'exact')
             for name in values}
    # efc_force is the row impulse times 1/dt (exact: dt = 1/16; ``score`` checks it bit for bit against the
    # impulses), so it carries the impulse bound times 1/dt: the floor of one impulse unit is 1/dt force units
    # (measured on the chip: an impulse at 0.41 of its bound came out as a force at 6.4 of the unit floor).
    rules['efc_force'] = dict(kind='float', unit=float(1 / DT))
    rules['qfrc_constraint'] = dict(kind='sum', rounds=rounds, terms=forces)
    rules['qacc'] = dict(kind='sum', rounds=rounds, terms=terms)
    return values, rules


def reference(entry, *, xml):
    model, ports = initial_ports(xml, entry)
    for step in plan.build_plan(model, through='acceleration').steps:
        ports = launcher.run_segment(model, ports, step.name, device='reference')
    values, rules = solve_reference(model, ports)
    for name in ASSEMBLY:
        values[name] = getattr(ports, name)
        rules[name] = dict(kind='float' if values[name].dtype.kind == 'f' else 'exact')
    mass = _support.full_m(model, ports).astype(float)
    rules['qacc_smooth'] = dict(kind='solve', matrix=mass, rhs=ports.qfrc_smooth, rounds=1)
    rules['qacc'] = dict(kind='solve', matrix=mass, rounds=model.opt.iterations,
                         rhs=ports.qfrc_smooth.astype(float) + values['qfrc_constraint'])
    acceleration = values['qacc']
    velocity = entry['qvel'] + DT * acceleration
    values.update(qvel=velocity, qpos=entry['qpos'] + DT * velocity, time=entry['time'] + DT,
                  qacc_warmstart=acceleration)
    rounds = model.opt.iterations
    rules['time'] = dict(kind='exact')
    rules['qacc_warmstart'] = rules['qacc']
    rules['qvel'] = dict(kind='sum', rounds=rounds, terms=np.stack((entry['qvel'], DT * acceleration)))
    rules['qpos'] = dict(kind='sum', rounds=rounds, terms=np.stack((entry['qpos'], DT * velocity)))
    return values, rules


def row_forces(model, actual):
    """efc_force rebuilt from the step's own row impulses: impulse / dt on the kept rows, zero on every other."""
    inverse = np.float32(1) / DT
    force = np.zeros_like(actual['efc_force'])
    rows = actual['pgs_impulse'].shape[1]
    force[:, :rows] = np.where(actual['pgs_valid'], actual['pgs_impulse'] * inverse, 0)
    address = make_constraint_layout(model).contact_efc_address
    live = address >= 0
    assert force.shape[1] == rows + live.sum(), 'each contact slot is expected to have just its normal row'
    force[:, address[live]] = np.where(actual['pgs_contact_valid'][:, live],
                                       actual['pgs_contact_impulse'][:, live, 0] * inverse, 0)
    return force


def score(*, xml, level, frame, entry, actual):
    match = match_contacts(xml, entry, actual)
    model, ports = initial_ports(xml, entry)
    ports = ports.replace(**{name: actual[name] for name in BINDING.reads if name in actual and name not in entry})
    values, rules = solve_reference(model, ports)
    gate.compare({name: actual[name] for name in values}, values, rules, ports.nenv)
    np.testing.assert_array_equal(actual['efc_force'], row_forces(model, actual))
    velocity = entry['qvel'] + DT * actual['qacc']
    np.testing.assert_array_equal(actual['qacc_warmstart'], actual['qacc'])
    np.testing.assert_array_equal(actual['qvel'], velocity)
    np.testing.assert_array_equal(actual['qpos'], entry['qpos'] + DT * velocity)
    np.testing.assert_array_equal(actual['time'], entry['time'] + DT)
    return [SpecialtyResult(level, frame, MATCH, match)]


def cases(capability, seed=0):
    gate.require(capability == 'pgs', 'expected pgs')
    for item in sequence.cases('pgs_solve', seed):
        count = item['nenv']
        xml = item['source'] if count == 128 else item['source'].replace('frictionloss="64"', '')
        scripted = item['rebuild']()
        pose = scripted['qpos'][:, 0].copy()
        pose[:, 1:] = [0, .26, .21, .35]
        pose[1::2, 0] *= -1
        velocity = np.zeros_like(pose)
        velocity[:, 2:] = -1
        loads = scripted['qfrc_applied'] * np.float32(.03125)
        loads[:, 1, 0] -= np.sign(pose[:, 0]) * 80
        loads[:, 1, 3] += 30
        loads[:, 2, 2] += 20
        loads[:, 4, 4] += 40
        yield dict(name=item['name'], capability=capability, source=xml, nenv=count,
                   inputs=dict(qpos=pose, qvel=velocity), extensions=(EXTENSION,), segments=(BINDING.segment,),
                   frames=[dict(qfrc_applied=force.copy()) for force in loads.swapaxes(0, 1)],
                   read_inputs=('qacc_warmstart',), outputs=OUTPUTS, reference=partial(reference, xml=xml),
                   specialty={MATCH: CONTACT}, score=partial(score, xml=xml))


@pytest.fixture(scope='module')
def measured():
    frames = {}
    warmed = {}
    warm_up = gate.warm_up
    measure = gate.measure

    def warm(case, **kwargs):
        sim, allocations = warm_up(case, **kwargs)
        warmed.setdefault(case['nenv'], []).append(sim.read(*STATE, *HISTORY))
        return sim, allocations

    def observe(sim, nenv, required):
        entry = sim.read(*STATE, *HISTORY, 'qfrc_applied')
        sample = measure(sim, nenv, required)
        frames.setdefault(nenv, []).append((entry, sim.read(*OUTPUTS)))
        return sample

    try:
        with patch.object(gate, 'warm_up', warm), patch.object(gate, 'measure', observe):
            report = gate.run('pgs', __name__)
    finally:
        launcher.set_recorder(None)
    return report, warmed, frames


def check_report(report, case, level, index):
    record = report['project_specific'][case['name']]
    assert record['nenv'] == case['nenv'] and record['device'] == 'trn'
    result = record['levels'][level]
    assert min(result['warmup_allocations'].values()) > 0
    assert len(result['frames']) == len(case['frames']) == 8
    sample = result['frames'][index]
    gate.check_step(sample, case['nenv'], case['segments'])
    steps = sample['plan']['steps']
    route = [step['segment'] for step in steps]
    assert route.count('pgs_solve') == route.count('integrate_euler') == 1
    assert route[-4:] == ['acceleration', 'pgs_solve', 'check_state', 'integrate_euler']
    assert route.index('factor_m') < route.index('contact_assemble') < route.index('constraint_assemble')
    assert route.index('constraint_assemble') < len(route) - 4
    assert len(steps[-3]['launches']) == (case['nenv'] + 127) // 128
    assert set(sample['actual_sha256']) == set(OUTPUTS)
    if index:
        previous = result['frames'][index - 1]['actual_sha256']
        for name in (*STATE, *HISTORY):
            assert sample['entry_sha256'][name] == previous[name]
    assert record['scores']['ok'] and not record['scores']['failures']
    checks = [check for check in record['scores']['checks'] if (check['level'], check['frame']) == (level, index)]
    assert {name for check in checks for name in check['fields']} == set(OUTPUTS)
    assert all(row['ok'] for check in checks for row in check['results'])
    contact, = [check for check in checks if check['source'] == MATCH]
    assert any(row['field'] == 'contact_set' for row in contact['results'])
    return sample


@pytest.mark.parametrize('level', ['3', '4'])
@pytest.mark.parametrize('index', range(8))
def test_continuous_step(measured, level, index):
    report, warmed, frames = measured
    candidates = [(1, -1), (0, 1), (0, 2), (2, 0), (2, 0), (-1, -1), (-1, -1), (-1, -1)]
    for case in cases('pgs'):
        count = case['nenv']
        sample = check_report(report, case, level, index)
        offset = int(level) - 3
        entry, actual = frames[count][8 * offset + index]
        assert sample['actual_sha256'] == {name: gate.digest(value) for name, value in actual.items()}
        if not index:
            for name in (*HISTORY, 'time', 'qacc_warmstart'):
                np.testing.assert_array_equal(entry[name], 0)
            for name, value in warmed[count][offset].items():
                np.testing.assert_array_equal(value, actual[name])
        np.testing.assert_array_equal(actual['contact_cand'], np.broadcast_to(candidates[index], (count, 2)))
        live = actual['contact_cand'] >= 0
        np.testing.assert_array_equal(actual['pgs_contact_valid'], live)
        np.testing.assert_array_equal(actual['pgs_contact_id'], np.where(live, actual['contact_cand'], 0))
        np.testing.assert_array_equal(actual['pgs_valid'], actual['efc_active'][:, :-2])
        if index == 5 and count == 129:
            empty = ~actual['efc_active'].any(axis=1)
            assert empty.any()
            np.testing.assert_array_equal(actual['qacc'][empty], actual['qacc_smooth'][empty])
            np.testing.assert_array_equal(actual['qfrc_constraint'][empty], 0)
        if index == 6 and count == 128:
            cold = entry | {name: np.zeros_like(entry[name]) for name in HISTORY}
            assert np.max(abs(case['reference'](cold)[0]['qacc'] - actual['qacc'])) > 1


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_capacity_tie(dtype):
    sim = Sim(sequence.XML, dtype=dtype)
    step_pgs.enable(sim)
    entry = dict(qpos=np.array([[0, 0, .125, .125, .125]], dtype), qvel=np.zeros((1, 5), dtype),
                 qfrc_applied=np.zeros((1, 5), dtype))
    sim.write(**entry)
    sim.step()
    actual = sim.read(*CONTACT)
    assert all(row.ok for row in match_contacts(sequence.XML, entry, actual).results)
    actual['contact_geom'][0, 1, 1] = 5
    actual['contact_pos'][0, 1, 0] = 2
    assert all(row.ok for row in match_contacts(sequence.XML, entry, actual).results) == (dtype == np.float32)
    actual['contact_pos'][0, 1, 0] = 1
    assert not all(row.ok for row in match_contacts(sequence.XML, entry, actual).results)


@pytest.mark.parametrize('fault', ['identity', 'rounds', 'integration'])
def test_reject_fault(measured, fault):
    case = next(cases('pgs'))
    entry, actual = measured[2][case['nenv']][0]
    altered = {name: value.copy() for name, value in actual.items()}
    if fault == 'rounds':
        shorter = case['source'].replace('iterations="4"', 'iterations="3"')
        result, _ = reference(entry, xml=shorter)
        altered.update({name: result[name] for name in (*BINDING.writes, *STATE)})
    elif fault == 'identity':
        altered['pgs_contact_id'][0, 0] += 1
    else:
        altered['qvel'] += DT * altered['qacc']
    with pytest.raises((ValueError, AssertionError)):
        case['score'](level='3', frame=0, entry=entry, actual=altered)
