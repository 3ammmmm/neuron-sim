"""Exercise the public chip case runner and retain records from the actual compiled leaf."""

import json
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import launcher, loader
from neuron_sim.solver.core.step_friction_cone import EXTENSION
from neuron_sim.contact.core.cone_geometry.static import dispatch
from neuron_sim.contact.core.contact_assemble.static import BINDING
from neuron_sim.contact.core.contact_assemble import reference as contact_assemble
from neuron_sim.solver.core.cone_step.reference import _groups, _order
from tests.support.cases import cone_sequence as sequence
from tests.support.cases import cone_capability as cone
from tests.support import extension_case_runner as gate
from tests.support.frame_scoring import CONTACT
from tests.support.score_merge import MATCH, SOLVER, SpecialtyResult
from tests.support.segment_chip_measure import metrics, mjref

pytestmark = pytest.mark.chip


def test_resident_scratch_budget():
    from neuron_sim.runtime import conv as _conv, resident_plan as _resident_plan
    from neuron_sim.contact.core.contact_assemble import kernel as assembly

    source, _ = cone.scene()
    model = loader.put_model(source).cast(np.float32)
    program = _resident_plan.build(model, assembly.build_resident(model))
    kernel, = (step.kernel for step in program.steps if step.kernel.segment == cone.SEGMENT)
    assert 0 < kernel.live_peak <= kernel.sbuf_estimate <= _conv.CAPACITY


def reference(entry):
    expected, rules = sequence.reference(entry)
    for name in sequence.SOLVE:
        expected.pop(name, None)
        rules.pop(name, None)
    return expected, rules


def score(*, level, frame, entry, actual):
    model = sequence.model_for(np.float32)
    sources = [sequence.collision(model, entry, env) for env in range(len(entry['time']))]
    records = [mjref.contacts(model, source) for source in sources]
    replay = [metrics.replay32_source(model, source.geom_xpos, source.geom_xmat, contacts)
              for source, contacts in zip(sources, records, strict=True)]
    match = metrics.match_contacts(model, records, actual, 'contact_assemble', sequence.TABLE, 'float32',
                                   np.float32, params=True, replay=replay)
    yield SpecialtyResult(level, frame, MATCH, match)
    assert not match.dropped and not actual['efc_force'][~actual['efc_active']].any()
    for env, source in enumerate(sources):
        sequence._assemble(model, source, np.float32)
        order = sequence._rows(source, match.slot_to_mj[env])
        np.testing.assert_array_equal(np.sort(order), np.flatnonzero(actual['efc_active'][env]))
        rows = metrics.check_solve(model, source, 'solve_newton@validation', sequence.TABLE, 'float32',
                                   qacc=actual['qacc'][env], efc_force=actual['efc_force'][env, order],
                                   qfrc_constraint=actual['qfrc_constraint'][env])
        yield SpecialtyResult(level, frame, SOLVER, rows, env)


def cases(capability, seed):
    gate.require(capability == 'cone', 'wrong capability')
    yield from cone.cases(capability, seed)
    nenv = 3
    position = sequence.initial(nenv, np.float32)
    position[:, 0] = np.random.default_rng(seed).permutation(np.arange(nenv)) / 32
    inputs = dict(qpos=position, qvel=np.zeros_like(position), time=np.zeros(nenv, np.float32))
    yield dict(name='friction_cone', capability=capability, source=sequence.model_for(np.float32), nenv=nenv,
               inputs=inputs, extensions=(EXTENSION,), read_inputs=('qacc_warmstart',),
               frames=[dict(qfrc_applied=sequence.drive(index, nenv, np.float32)) for index in range(-1, 15)],
               outputs=(*sequence.OUTPUTS, 'qacc', *CONTACT), segments=('row_owners', 'cone_step'), models={},
               reference=reference, specialty={MATCH: CONTACT, SOLVER: sequence.SOLVE}, score=score)


def _artifact(kernel, result, folder):
    from neuron_sim.runtime import conv as _conv

    neff = Path(result.neff_path).read_bytes()
    counts = {}
    for line in (Path(folder) / 'sg00/instruction_stats.txt').read_text().splitlines():
        cells = [cell.strip() for cell in line.split('│')]
        if len(cells) >= 3 and cells[2].isdigit():
            counts[cells[1]] = int(cells[2])
    assert neff and sum(counts.values()) > 0 and 0 < kernel.sbuf_allocated <= _conv.CAPACITY
    return dict(neff_bytes=len(neff), neff_sha256=sha256(neff).hexdigest(), opcodes=counts,
                live_peak=kernel.live_peak, sbuf_estimate=kernel.sbuf_estimate,
                sbuf_allocated=kernel.sbuf_allocated)


def _owners(sim):
    program, storage = next((program, storage) for program, storage in sim._data.workspaces.values()
                            if any(step.kernel.segment == 'cone_step' for step in program.steps))
    solve, = (step for step in program.steps if step.kernel.segment == 'cone_step')
    return {name: np.concatenate([block.numpy() for block in storage[program.slots[solve.inputs[name]]]])[
        :sim._data.nenv] for name in sequence.KEYS}


def _snapshot(sim, entry, sample):
    steps = sample['plan']['steps']
    names = [step['segment'] for step in steps]
    assert names.count('cone_step') == 1 and not {'solve_newton', 'solve_cg'}.intersection(names)
    assert (names.index('contact_assemble') < names.index('constraint_assemble') < names.index('acceleration')
            < names.index('cone_step') < names.index('integrate_euler'))
    fields = (*BINDING.writes, *sequence.STATE, *sequence.SOLVE, 'efc_J', 'efc_active', 'solver_niter')
    actual = sim.read(*fields) | _owners(sim)
    data = loader.make_data(sim._model, sim._data.nenv, np.float32).replace(**actual)
    groups = _groups(sim._model, data, _order(sim._model, data, None))
    model = sequence.model_for(np.float32)
    replay = [sequence.collision(model, entry, env) for env in range(data.nenv)]
    frame = sequence.Frame(entry, data, groups, replay)
    sample['max_solve_ratio'] = float(sequence.check_frame(model, frame))
    sample['entry'] = {name: value.tolist() for name, value in entry.items()}
    sample['outputs'] = {name: value.tolist() for name, value in actual.items() if not name.startswith('cand_')}
    sample['groups'] = {name: value.tolist() for name, value in vars(groups).items()}
    return frame


def collect():
    from neuron_sim.runtime import device as _device

    compile_neff, measure = _device._compile_neff, gate.measure
    artifacts, runs = [], {}
    assemblies, records = [], []

    def compiled(kernel, folder):
        result, tensors = compile_neff(kernel, folder)
        if kernel.segment in ('row_owners', 'cone_step'):
            artifacts.append(dict(kernel=kernel.segment, **_artifact(kernel, result, folder)))
        elif kernel.segment == cone.SEGMENT:
            assemblies.append(dict(**_artifact(kernel, result, folder), regions=kernel.regions))
        return result, tensors

    def observed(sim, nenv, required):
        geometry = cone.SEGMENT in required
        entry = sim.read('qpos', 'time') if geometry else sim.read(*sequence.STATE, 'qfrc_applied')
        with mjref.blocked() as blocked:
            sample = measure(sim, nenv, required)
        assert not blocked
        if geometry:
            actual = sim.read(*cone.OUTPUTS)
            cone.witnesses(sim._model, entry['qpos'], actual)
            sample['qpos'] = entry['qpos'].tolist()
            sample['ncon'] = actual['ncon'].tolist()
            sample['mesh_max_error'] = cone.convergence(entry['qpos']).tolist()
            records.append((entry, actual))
        else:
            runs.setdefault(sim, []).append(_snapshot(sim, entry, sample))
        return sample

    try:
        with patch.object(_device, '_compile_neff', compiled), patch.object(gate, 'measure', observed):
            report = gate.run('cone', __name__)
        assert len(records) == 8 and len(assemblies) == 2
        geometry = report['project_specific']['six_families']
        geometry['families'] = cone.KINDS
        for level, artifact in zip(report['levels'], assemblies, strict=True):
            geometry['levels'][level]['assembly_compile'] = artifact
        record = report['project_specific']['friction_cone']
        assert len(artifacts) == 4 and record['scores']['ok']
        for index, (level, sim) in enumerate(zip(report['levels'], runs, strict=True)):
            result = record['levels'][level]
            result['compile'] = artifacts[2 * index:2 * index + 2]
            ids = [2, 0]
            keep = sim.read(*sim._fields, env_ids=[1])
            position = sequence.initial(len(ids), np.float32)
            position[:, 4] = -1.001, 1.001
            sim.reset(ids, qpos=position)
            for name, value in sim.read(*keep, env_ids=[1]).items():
                np.testing.assert_array_equal(value, keep[name], err_msg=name)
            fresh = sim.read(*sequence.STATE, *sequence.SOLVE, 'efc_active', 'qfrc_applied', env_ids=ids)
            np.testing.assert_array_equal(fresh.pop('qpos'), position)
            assert all(not value.any() for value in fresh.values())
            result['partial_reset'] = observed(sim, sim._data.nenv, record['required_segments'])
            result['partial_reset']['ids'] = ids
        return report, records, list(runs.values())
    finally:
        launcher.set_recorder(None)


@pytest.fixture(scope='module')
def measured():
    return collect()


@pytest.fixture(scope='module')
def run(measured):
    report, records, _ = measured
    return report, records


@pytest.fixture(scope='module')
def friction(measured):
    report, _, histories = measured
    return report, histories


def test_record(run, tmp_path):
    report, _ = run
    path = tmp_path / 'cone_capability.json'
    path.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + '\n')
    record = json.loads(path.read_text())['project_specific']['six_families']
    for level in ('3', '4'):
        result = record['levels'][level]
        assert len(result['frames']) == 4
        for sample in result['frames']:
            gate.check_step(sample, record['nenv'], record['required_segments'])


@pytest.mark.parametrize('kind', cone.KINDS)
def test_sequence(run, kind):
    report, records = run
    _, model = cone.scene()
    pair, = (pair for pair in dispatch(model)[1] if pair.kind.name.lower() == kind)
    slot = pair.slots.start
    record = report['project_specific']['six_families']
    for index, level in enumerate(('3', '4')):
        result = record['levels'][level]
        assert result['warmup_allocations']['bytes'] > 0
        assert 'narrowphase_cone' in result['assembly_compile']['regions']
        positions = []
        for frame, sample in enumerate(result['frames']):
            entry, actual = records[4 * index + frame]
            assert sample['entry_sha256']['qpos'] == gate.digest(entry['qpos'])
            for name, value in actual.items():
                assert sample['checks'][name]['actual_sha256'] == gate.digest(value)
            assert sample['accounting']['totals']['bytes_out'] == 0
            step, = (step for step in sample['plan']['steps'] if step['segment'] == 'contact_assemble')
            launch, = step['launches']
            assert launch['kernel'] == cone.SEGMENT and launch['build_id']
            active = frame in (1, 2)
            np.testing.assert_array_equal((actual['contact_cand'] == slot).sum(axis=1), int(active))
            np.testing.assert_array_equal(actual['cand_dist'][:, slot] < 0, active)
            if active:
                positions.append(actual['contact_pos'][actual['contact_cand'] == slot])
            else:
                np.testing.assert_array_equal(actual['contact_cand'], -1)
                np.testing.assert_array_equal(actual['contact_dist'], cone.CONTACT_INACTIVE_DIST)
                np.testing.assert_array_equal(actual['contact_pos'], 0)
                np.testing.assert_array_equal(actual['contact_frame'], 0)
        assert np.all(np.linalg.norm(positions[0] - positions[1], axis=1) > 0)


def test_missing_dispatch(run):
    report, records = run
    sample = deepcopy(report['project_specific']['six_families']['levels']['3']['frames'][1])
    step, = (step for step in sample['plan']['steps'] if step['segment'] == 'contact_assemble')
    step['launches'][0]['kernel'] = 'broadphase+_contact_compact'
    with pytest.raises(ValueError, match='missing chip launches'):
        gate.check_step(sample, len(records[1][0]['qpos']), [cone.SEGMENT])
    entry, actual = records[1]
    damaged = deepcopy(actual)
    slot = dispatch(cone.scene()[1])[1][0].slots.start
    damaged['cand_dist'][:, slot] = cone.CONTACT_INACTIVE_DIST
    with pytest.raises(AssertionError):
        cone.witnesses(cone.scene()[1], entry['qpos'], damaged)


def test_stale_contact(run):
    _, records = run
    entry, actual = records[3]
    damaged = deepcopy(actual)
    damaged['contact_cand'][:] = records[2][1]['contact_cand']
    with pytest.raises(AssertionError):
        cone.witnesses(cone.scene()[1], entry['qpos'], damaged)


@pytest.mark.parametrize('count', [8, 12, 16, 20])
def test_same_mesh_selection(run, count):
    source, _ = cone._source(count)
    source.geom_contype[:] &= 1
    source.geom_conaffinity[:] &= 1
    model = loader.put_model(source)
    state = mujoco.MjData(source)
    positions = np.concatenate([entry['qpos'] for entry, _ in run[1]])
    data = loader.make_data(model, len(positions))
    expected, replay = [], []
    for env, position in enumerate(positions):
        state.qpos[:] = position
        mujoco.mj_kinematics(source, state)
        mujoco.mj_collision(source, state)
        data.geom_xpos[env] = state.geom_xpos
        data.geom_xmat[env] = state.geom_xmat.reshape(-1, 3, 3)
        expected.append(mjref.contacts(source, state))
        replay.append(metrics.replay32_source(source, data.geom_xpos[env], data.geom_xmat[env], expected[-1]))
    result = contact_assemble.run(model, data)
    check = metrics.match_contacts(source, expected, loader.get_data(model, result), 'contact_assemble',
                                   metrics.Tolerances.load().for_model('cone'), 'float64', 'float64',
                                   pointwise=True, params=True, replay=replay)
    assert all(row.ok for row in check.results), [row.line() for row in check.results if not row.ok]
    for env, contacts in enumerate(expected):
        selected = result.contact_pos[env, result.contact_cand[env] >= 0]
        np.testing.assert_allclose(selected, contacts['pos'][contacts['active']], rtol=0, atol=16 * np.finfo(float).eps)


def test_friction_record(friction, tmp_path):
    report, histories = friction
    assert len(histories) == 2
    for level in report['project_specific']['friction_cone']['levels'].values():
        assert [item['kernel'] for item in level['compile']] == ['row_owners', 'cone_step']
        assert len(level['frames']) == 16 and level['warmup_allocations']['bytes'] > 0
        for sample in [*level['frames'], level['partial_reset']]:
            gate.check_step(sample, 3, ('row_owners', 'cone_step'))
    (tmp_path / 'friction_cone.json').write_text(json.dumps(report, allow_nan=False) + '\n')


@pytest.mark.parametrize('index, sign', [(2, 1), (4, -1), (6, 1)])
def test_sliding_reversal(friction, index, sign):
    for history in friction[1]:
        frame = history[index]
        velocity = frame.entry['qvel'][:, [0, 1, 3, 4]]
        assert np.all(np.sign(velocity) == [sign, -sign, -1, 1])
        assert np.all(frame.data.efc_force[:, [2, 5]] > 0)
        assert np.all(velocity * frame.data.qfrc_constraint[:, [0, 1, 3, 4]] < 0)


def test_release_reset(friction):
    for history in friction[1]:
        counts = [int(frame.data.efc_active[0].sum()) for frame in history[:-1]]
        assert counts[0] == counts[-1] == 7 and 6 < counts.index(4) < counts.index(0)
        assert not history[counts.index(0)].data.qfrc_constraint.any()
        reset = history[-1].data
        np.testing.assert_array_equal(reset.efc_active[:, :2], [[False, True], [False, False], [True, False]])
        assert reset.efc_force[2, 0] > 0 and reset.efc_force[0, 1] > 0


@pytest.mark.parametrize('name', [*sequence.KEYS, 'efc_force'])
def test_corrupt_cone(friction, name):
    frame = deepcopy(friction[1][0][2])
    values = getattr(frame.data, name)
    values[:, 2] += 100
    with pytest.raises(AssertionError):
        sequence.check_frame(sequence.model_for(np.float32), frame)


def test_double_replay():
    for model, frame in sequence.sequence(np.float64, 3):
        sequence.check_frame(model, frame)
