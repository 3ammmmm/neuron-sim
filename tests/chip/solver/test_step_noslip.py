"""Resident Newton, one NoSlip sweep and public Euler on a moving support.

Public Trainium step: same-frame C replay and resident NoSlip handoff.

Resident Newton, NoSlip, Euler and maximal-coordinate sleep on Trainium.
"""

import json
from copy import copy, deepcopy
from dataclasses import replace
from functools import partial
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import mujoco
import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from neuron_sim import ops
from neuron_sim.ops import registry
from neuron_sim.runtime import launcher, layout, loader, plan
from neuron_sim.solver.noslip import step_noslip
from neuron_sim.solver.sleep import step_sleep
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.sim import Sim
from neuron_sim.solver.noslip.noslip_step import reference as noslip_step
from neuron_sim.types import Binding
from tests.support.cases import noslip_step_reference as ref
from tests.support.cases.noslip_compare_frames import _reference
from tests.support import extension_case_runner as gate
from tests.support.frame_scoring import CONTACT, SOLVE, STATE
from tests.support.score_merge import MATCH, SOLVER, SpecialtyResult
from tests.support.extension_case_runner import measure
from tests.support.cases import noslip_sleep as history
from tests.solver.sleep import test_sleep_after_noslip_behaviour
from tests.support.cases import noslip_step_reference as contact
from tests.solver.noslip import test_noslip_sleep_step as noslip_sleep_step
from tests.support.segment_chip_measure import metrics, mjref

pytestmark = pytest.mark.chip

XML = '''<mujoco>
  <option solver="Newton" cone="elliptic" jacobian="dense" iterations="3" ls_iterations="4"
          timestep=".00390625" gravity="0 0 -8"><flag island="disable"/></option>
  <default><geom friction=".5 .005 .0001" solref=".03125 1" solimp=".5 .5 .001"/></default>
  <worldbody>
    <body name="support"><joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/>
      <geom type="box" mass="2" size="1 1 .0078125"/></body>
    <body name="load" pos="0 0 .0234375">
      <joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/>
      <joint type="slide" axis="0 0 1"/><geom type="sphere" mass="1" size=".015625"/>
    </body>
  </worldbody>
</mujoco>'''
NEWTON = {name: 'newton_' + name for name in SOLVE}
TRACE = replace(step_noslip.EXTENSION,
                binding=replace(step_noslip.BINDING, segment='step_noslip_trace',
                                writes=step_noslip.BINDING.writes + tuple(NEWTON.values())),
                state=tuple(replace(layout.table(None)[name], name=alias) for name, alias in NEWTON.items()))
KERNEL = ops.label(TRACE.binding.segment, 'kernel')
ASSEMBLY = ('ncon', 'efc_active', 'efc_J', 'efc_aref', 'efc_D', 'qacc_smooth', 'qfrc_smooth', 'M', 'qLD', 'qLDiagInv')
OUTPUTS = (*CONTACT, *SOLVE, *STATE, *NEWTON.values(), *ASSEMBLY)
SEGMENTS = [TRACE.binding.segment, 'noslip_step']


def _build_trace(model, G=1):
    """Export Newton's existing HBM versions without inserting another launch or advance."""
    assert plan.declarations(model) == (TRACE,)
    base = replace(model, stat={**model.stat, plan.EXTENSION_KEY: ()})
    program = step_noslip.build_resident(step_noslip.with_noslip(base, 1), G)
    newton, correction = program.steps
    assert all(correction.inputs[name] == newton.outputs[name] for name in SOLVE)
    exits = {alias: newton.outputs[name] for name, alias in NEWTON.items()}
    return replace(program, outputs=program.outputs | exits)


def _scene(seed, dtype=np.float32):
    model = mujoco.MjModel.from_xml_string(XML)
    if dtype == np.float32:
        model = ref.mjref.round_model_f32(model)
    signs = np.random.default_rng(seed).permutation(np.array([1, -1, 1], dtype=dtype))
    qpos = np.zeros((len(signs), model.nq), dtype)
    qpos[:, -1] = -1 / 256
    qvel = signs[:, None] * np.array([.25, -.125, .24609375, -.12109375, 0], dtype)
    frames = []
    for index, drive in enumerate((1, -1, 1, -1)):
        force = np.zeros_like(qvel)
        force[:, 2] = signs * drive
        force[:, 3] = -signs * drive / 2
        if index == 1:
            force[-1, -1] = 512
        frames.append(dict(qfrc_applied=force))
    return model, dict(qpos=qpos, qvel=qvel), frames


def _frames(model, entry):
    for lane in range(len(entry['time'])):
        state = mujoco.MjData(model)
        for name in (*STATE, 'qfrc_applied'):
            setattr(state, name, entry[name][lane])
        yield _reference(model, state, entry['qvel'].dtype, 1)[1]


def _expected(model, engine, entry):
    frames = list(_frames(model, entry))
    data = loader.put_data(model, [item.newton for item in frames], engine, np.float32)
    values = {name: getattr(data, name) for name in ASSEMBLY}
    values['efc_D'] = np.where(data.efc_active, data.efc_D, 1 / mujoco.mjMINVAL)
    values.update({alias: getattr(data, name) for name, alias in NEWTON.items()})
    for name in STATE:
        values[name] = np.asarray([getattr(item.advanced, name) for item in frames], np.float32)
    rules = {name: dict(kind='float' if value.dtype.kind == 'f' else 'exact') for name, value in values.items()}
    return values, rules


def _match(model, sources, actual, dtype):
    contacts, replay = [], []
    for source in sources:
        collision = copy(source)
        mujoco.mj_collision(model, collision)
        contacts.append(ref.mjref.contacts(model, collision))
        if dtype == np.float32:
            replay.append(ref.metrics.replay32_source(model, collision.geom_xpos, collision.geom_xmat, contacts[-1]))
    return ref.metrics.match_contacts(model, contacts, actual, 'contact_assemble', ref.TABLE.for_model('custom'),
                                      dtype.name, dtype, params=True, replay=replay or None)


def _independent(model, inputs, drives, index):
    states = inputs | dict(time=np.zeros(len(inputs['qpos']), np.float32), qacc_warmstart=np.zeros_like(inputs['qvel']))
    for drive in drives[:index + 1]:
        frames = list(_frames(model, states | drive))
        states = {name: np.asarray([getattr(item.advanced, name) for item in frames], np.float32) for name in STATE}
    return frames


def _trajectory(data, independent, lane, rows):
    ratios = {}
    for name in (*STATE, *SOLVE, 'qacc_smooth', 'qfrc_smooth'):
        key = ('step', name, 'float32', 1) if name in STATE[:3] else (
            'forward', 'qacc' if name == 'qacc_warmstart' else name, 'float32')
        floor, tol = ref.TABLE.for_model('custom').lookup(*key)
        got = getattr(data, name)[lane]
        want = getattr(independent.advanced, name)
        if name == 'efc_force':
            got = got[rows]
        assert np.shape(got) == np.shape(want)
        ratios[name] = float(np.max(ref.metrics.scaled(got, want, floor), initial=0)) / tol
    return ratios


def _score(model, engine, inputs, drives, *, level, frame, entry, actual, diagnostics=None):
    frames = list(_frames(model, entry))
    sources = [item.source for item in frames]
    dtype = entry['qvel'].dtype
    matched = _match(model, sources, actual, dtype)
    yield SpecialtyResult(level, frame, MATCH, matched)
    fields = {key: actual[key] for key in OUTPUTS if key not in NEWTON.values()}
    data = loader.make_data(engine, len(frames), dtype).replace(**fields)
    newton = data.replace(**{name: actual[alias] for name, alias in NEWTON.items()})
    corrected = noslip_step.run(engine, newton)
    ratios = {name: ref._ratio(name, actual[name], getattr(corrected, name), dtype) for name in SOLVE}
    np.testing.assert_array_equal(data.qacc_warmstart, data.qacc)
    np.testing.assert_array_equal(data.efc_force[:, 0], newton.efc_force[:, 0])
    drift = []
    for lane, (item, independent) in enumerate(zip(frames, _independent(model, inputs, drives, frame), strict=True)):
        rows = np.flatnonzero(data.efc_active[lane])
        assert rows.size == item.source.nefc == 3 * data.ncon[lane]
        if rows.size:
            assert matched.slot_to_mj[lane] == {0: 0}
        else:
            assert not data.efc_force[lane].any() and not newton.efc_force[lane].any()
        reports = ref.metrics.check_solve(model, item.source, 'solve_newton@validation', ref.TABLE, dtype.name,
                                          qacc=newton.qacc[lane], efc_force=newton.efc_force[lane, rows],
                                          qfrc_constraint=newton.qfrc_constraint[lane])
        yield SpecialtyResult(level, frame, SOLVER, reports, lane)
        replay = copy(item.integration)
        for name in ('qacc', 'qfrc_constraint', 'qfrc_smooth', 'M'):
            getattr(replay, name)[:] = actual[name][lane]
        mujoco.mj_Euler(model, replay)
        for name in STATE:
            rule = ref.TABLE.for_model('custom').lookup('integrate_euler', name, dtype.name)
            report = ref.metrics.check_array(name, actual[name][lane:lane+1], np.array([getattr(replay, name)]),
                                             *rule, dtype)
            assert report.ok, report.line()
        drift.append(_trajectory(data, independent, lane, rows))
    if diagnostics is not None:
        diagnostics.append(dict(level=level, frame=frame, correction=ratios, independent=drift))


def cases(capability, seed):
    gate.require(capability == 'noslip', 'expected noslip')
    module = ModuleType(KERNEL)
    module.BINDING = TRACE.binding
    module.build_resident = _build_trace
    registered = ops.provide(TRACE.binding.segment, 'kernel', module)
    assert registered.BINDING == TRACE.binding and registered.build_resident is _build_trace
    model, inputs, frames = _scene(seed)
    engine = step_noslip.with_noslip(loader.put_model(model).cast(np.float32))
    yield dict(name='moving_support', capability=capability, source=model, nenv=len(inputs['qpos']), inputs=inputs,
               read_inputs=['qacc_warmstart'], extensions=(TRACE,), frames=frames, segments=SEGMENTS, models={},
               outputs=OUTPUTS, specialty={MATCH: CONTACT, SOLVER: SOLVE}, reference=partial(_expected, model, engine),
               score=partial(_score, model, engine, inputs, frames))


@pytest.fixture(scope='module', autouse=True)
def cleanup():
    previous = registry._PROVIDED.get(('kernel', TRACE.binding.segment))
    yield
    if previous is None:
        registry._PROVIDED.pop(('kernel', TRACE.binding.segment), None)
    launcher.set_recorder(None)


@pytest.fixture(scope='module')
def live():
    samples = []
    measure = gate.measure

    def observe(sim, nenv, required):
        entry = sim.read(*STATE, 'qfrc_applied')
        sample = measure(sim, nenv, required)
        samples.append((entry, sim.read(*OUTPUTS)))
        return sample

    with patch.object(gate, 'measure', observe):
        report = gate.run('noslip', __name__)
    return report, samples


def _check_record(report):
    assert report['capability'] == 'noslip' and report['case_module'] == __name__
    case = next(cases('noslip', report['seed']))
    result = report['project_specific'][case['name']]
    assert result['required_segments'] == SEGMENTS and result['device'] == 'trn'
    assert result['input_sha256'] == {key: gate.digest(value) for key, value in case['inputs'].items()}
    assert report['levels'] == ['3', '4'] and result['scores']['ok']
    for level in report['levels']:
        run = result['levels'][level]
        assert min(run['warmup_allocations'].values()) > 0
        previous = result['input_sha256']
        for index, (sample, drive) in enumerate(zip(run['frames'], case['frames'], strict=True)):
            gate.check_step(sample, case['nenv'], SEGMENTS)
            totals = sample['accounting']['totals']
            assert totals['bytes_in'] == totals['bytes_out'] == 0
            steps = sample['plan']['steps']
            assert [step['segment'] for step in steps[-3:]] == [TRACE.binding.segment, 'check_state', 'integrate_euler']
            kernels = [event['kernel'] for event in sample['accounting']['launches']]
            chain = ['solve_newton', 'noslip_step', 'integrate_euler']
            assert [name for name in kernels if name in chain] == chain
            for name, digest in previous.items():
                assert sample['entry_sha256'][name] == digest
            assert sample['entry_sha256']['qfrc_applied'] == gate.digest(drive['qfrc_applied'])
            assert set(sample['actual_sha256']) == set(OUTPUTS)
            previous = {name: sample['actual_sha256'][name] for name in (*STATE, *NEWTON.values())}
            checks = [check for check in result['scores']['checks']
                      if (check['level'], check['frame']) == (level, index)]
            assert sum(check['source'] == MATCH for check in checks) == 1
            assert {check['env'] for check in checks if check['source'] == SOLVER} == set(range(case['nenv']))
            assert all(row['ok'] for check in checks for row in check['results'])
    for left, right in zip(*(run['frames'] for run in result['levels'].values()), strict=True):
        assert left['entry_sha256'] == right['entry_sha256']
        assert left['actual_sha256'] == right['actual_sha256']


def test_live_record(live):
    _check_record(live[0])


@pytest.mark.parametrize('level', ['3', '4'])
def test_motion(live, level, record_property):
    case = next(cases('noslip', 0))
    count = len(case['frames'])
    start = (int(level) - 3) * count
    diagnostics, forces = [], []
    for index, (entry, actual) in enumerate(live[1][start:start + count]):
        assert np.all(entry['qvel'][:, 0] != 0)
        np.testing.assert_array_equal(actual['ncon'], [1, 1, int(index < 2)])
        assert np.any(actual['efc_force'][:, 1:] != actual['newton_efc_force'][:, 1:])
        forces.append(actual['efc_force'][:2, 2])
        list(case['score'](level=level, frame=index, entry=entry, actual=actual, diagnostics=diagnostics))
    assert np.all(np.asarray(forces)[1:] * np.asarray(forces)[:-1] < 0)
    record_property('diagnostics', json.dumps(diagnostics))


def test_float64_contact_and_euler():
    model, inputs, drives = _scene(0, np.float64)
    sim = Sim(model, len(inputs['qpos']), 'reference', np.float64)
    step_noslip.enable(sim)
    sim.write(**inputs)
    for drive in drives:
        sim.write(**drive)
        entry = sim.read(*STATE, 'qfrc_applied')
        frames = list(_frames(model, entry))
        sim.step()
        actual = sim.read(*CONTACT, *STATE)
        match = _match(model, [item.source for item in frames], actual, entry['qvel'].dtype)
        for row in match.results:
            assert row.ok, row.line()
        for name in STATE:
            rule = ref.TABLE.for_model('custom').lookup('integrate_euler', name, 'float64')
            expected = np.asarray([getattr(item.advanced, name) for item in frames])
            result = ref.metrics.check_array(name, actual[name], expected, *rule, np.float64)
            assert result.ok, result.line()


@pytest.mark.parametrize('field', ['contact_dist', *NEWTON.values(), *SOLVE, *STATE])
def test_reject_corrupt_exit(live, field):
    entry, actual = deepcopy(live[1][0])
    actual[field].flat[0] += 1024
    case = next(cases('noslip', 0))
    with pytest.raises(AssertionError):
        for score in case['score'](level='3', frame=0, entry=entry, actual=actual):
            results = score.result.results if score.source == MATCH else score.result
            for row in results:
                assert row.ok, row.line()


STATE_RESIDENT_INTEGRATION = ('qpos', 'qvel', 'time', 'qacc_warmstart')
CONTACT_RESIDENT_INTEGRATION = ('ncon', 'contact_geom', 'contact_dist', 'contact_pos', 'contact_frame', 'contact_dim',
                                'contact_includemargin', 'contact_friction', 'contact_solref',
                                'contact_solreffriction', 'contact_solimp')
OUTPUTS_RESIDENT_INTEGRATION = (*STATE_RESIDENT_INTEGRATION, *CONTACT_RESIDENT_INTEGRATION,
                                *step_noslip.SOLVE.writes, 'efc_active', 'qacc_smooth', 'efc_J', 'efc_aref')
CASES = ('moving', 'start', 'stop', 'sliding', 'reverse', 'release', 'free')


def _start(count, iterations):
    model, state = ref._scene('moving', np.float32)
    model.opt.iterations, model.opt.ls_iterations = 3, 4
    model.opt.noslip_iterations = 0
    sim = Sim(model, count, 'trn')
    step_noslip.enable(sim, iterations)
    assert model.opt.noslip_iterations == 0
    active = copy(model)
    active.opt.noslip_iterations = iterations
    inputs = {key: np.repeat(getattr(state, key)[None], count, axis=0).astype(np.float32)
              for key in ('qpos', 'qvel', 'qfrc_applied')}
    return active, sim, inputs


def _run(iterations):
    count = len(CASES)
    model, sim, inputs = _start(count, iterations)
    constraint_layout = make_constraint_layout(sim._model)
    inputs['qvel'][1] = 0
    inputs['qvel'][3, 2:4] = .95, -.5
    inputs['qvel'][4] *= -1
    inputs['qpos'][6, -1] = .25
    sim.write(**inputs)
    required = ['solve_newton', 'integrate_euler']
    if iterations:
        required.extend(('step_noslip', 'noslip_step'))
    frames = []
    for index in range(3):
        if index == 1:
            velocity = inputs['qvel'][[0, 1]].copy()
            sim.write(env_ids=[1, 2], qvel=velocity)
            sim.write(env_ids=[5], qpos=inputs['qpos'][[6]])
        before = sim.read(*STATE_RESIDENT_INTEGRATION, 'qfrc_applied')
        if index:
            measure(sim, count, required)
        else:
            sim.step()
        trace = launcher.last_run()
        assert trace['execution'] == 'chip' and not sim.accounting()['host_segments']
        frames.append((before, sim.read(*OUTPUTS_RESIDENT_INTEGRATION), trace['steps']))
    return model, constraint_layout, frames


@pytest.fixture(scope='module')
def paired():
    return _run(0), _run(1)


@pytest.fixture(scope='module', params=[0, 1], ids=['newton', 'noslip'])
def trajectory(paired, request):
    return paired[request.param]


def test_schedule(trajectory):
    model, _, frames = trajectory
    enabled = model.opt.noslip_iterations
    for _, _, steps in frames:
        segments = [step['segment'] for step in steps]
        assert segments[-3:] == ['step_noslip' if enabled else 'solve_newton', 'check_state', 'integrate_euler']
        launches = [event for step in steps for event in step['launches']]
        assert all(event['executed'] == 'chip' for event in launches)
        names = [event['kernel'] for event in launches if event['kernel'] in
                 ('solve_newton', 'noslip_step', 'integrate_euler')]
        assert names == ['solve_newton'] + ['noslip_step'] * enabled + ['integrate_euler']


def _replay(model, constraint_layout, before, after, lane):
    state = mujoco.MjData(model)
    for name, value in before.items():
        setattr(state, name, value[lane])
    ref.mjref.round_data_f32(state)
    source, solved = ref.c_reference(model, state, np.float32)
    data = SimpleNamespace(dtype=np.dtype(np.float32), efc_type=constraint_layout.efc_type[None],
                           efc_id=constraint_layout.efc_id[None],
                           **{key: value[lane:lane+1] for key, value in after.items()})
    rows = ref._rows(model, source, data)
    reports = ref.metrics.check_solve(model, source, 'solve_newton@validation', ref.TABLE, 'float32',
                                      qacc=data.qacc[0], qfrc_constraint=data.qfrc_constraint[0],
                                      efc_force=data.efc_force[0, rows])
    assert len(reports) == 3
    for report in reports:
        assert report.ok, report.line()
    whole = copy(solved)
    mujoco.mj_Euler(model, whole)
    ref._fields(data, whole, 'step', STATE_RESIDENT_INTEGRATION[:3])
    solved.qacc[:] = data.qacc[0]
    solved.qfrc_constraint[:] = data.qfrc_constraint[0]
    mujoco.mj_Euler(model, solved)
    ref._fields(data, solved, 'integrate_euler', STATE_RESIDENT_INTEGRATION)
    np.testing.assert_array_equal(data.qacc_warmstart, data.qacc)
    assert not data.flags.any() and not data.overflow_count.any()
    if not rows.size:
        assert not data.efc_force.any() and not data.qfrc_constraint.any()
        np.testing.assert_array_equal(data.qacc, data.qacc_smooth)
    return max(report.err / report.tol for report in reports)


def test_correction_commit(paired):
    (base, _, plain), (model, constraint_layout, corrected) = paired
    before, result, _ = corrected[0]
    entry, newton, _ = plain[0]
    for name in before:
        np.testing.assert_array_equal(before[name], entry[name])
    np.testing.assert_array_equal(result['solver_niter'], newton['solver_niter'] + (result['ncon'] > 0))
    np.testing.assert_array_equal(result['efc_force'][:, 0], newton['efc_force'][:, 0])
    engine = loader.put_model(base).cast(np.float32)
    seed = loader.make_data(engine, 1, np.float32)
    ratios = []
    for lane, active in enumerate(newton['efc_active']):
        data = seed.replace(efc_id=constraint_layout.efc_id[None],
                            **{name: value[lane:lane+1] for name, value in newton.items()})
        expected = ref._correct(engine, data, np.flatnonzero(active), True)
        for name in ('efc_force', 'qfrc_constraint', 'qacc'):
            want = getattr(expected, name)[0]
            ratios.append(ref._ratio(name, result[name][lane], want, np.float32))
            if lane == 0:
                with pytest.raises(AssertionError, match=name):
                    ref._ratio(name, newton[name][lane], want, np.float32)
    with pytest.raises(AssertionError, match='qvel'):
        _replay(model, constraint_layout, before, {**result, 'qvel': newton['qvel']}, 0)


@pytest.mark.parametrize('case', CASES)
def test_same_frame(trajectory, case):
    model, constraint_layout, frames = trajectory
    lane = CASES.index(case)
    ratios = []
    for index, (before, after, _) in enumerate(frames):
        if index:
            for name in ('time', 'qacc_warmstart'):
                np.testing.assert_array_equal(before[name][lane], frames[index-1][1][name][lane])
        assert after['ncon'][lane] == int(case != 'free' and not (case == 'release' and index))
        ratios.append(_replay(model, constraint_layout, before, after, lane))


@pytest.mark.parametrize('count', [1, 129])
def test_forward_then_step(count):
    model, sim, inputs = _start(count, 1)
    inputs['qvel'][-1] *= -1
    sim.write(**inputs)
    before = sim.read(*STATE_RESIDENT_INTEGRATION, 'qfrc_applied')
    sim.forward()
    snapshot = sim.read(*STATE_RESIDENT_INTEGRATION, 'qacc', 'efc_force', 'qfrc_constraint')
    for name in STATE_RESIDENT_INTEGRATION:
        np.testing.assert_array_equal(snapshot[name], before[name])
    sim.step()
    after = sim.read(*OUTPUTS_RESIDENT_INTEGRATION)
    for name in ('qacc', 'efc_force', 'qfrc_constraint'):
        np.testing.assert_array_equal(after[name], snapshot[name])
    constraint_layout = make_constraint_layout(sim._model)
    for lane in {0, count - 1}:
        _replay(model, constraint_layout, before, after, lane)


PLAIN = tuple('plain_' + name for name in SOLVE)
SLEEP = tuple('sleep_' + name for name in history.COMMIT)
OUTPUTS_NOSLIP_SLEEP = (*STATE, *CONTACT, *SOLVE, *PLAIN, *SLEEP, 'mapped_velocity', 'ncon', 'efc_active', 'flags',
                        'overflow_count')
LEAVES = ('solve_newton', 'noslip_step', 'integrate_euler', 'map_velocity', 'step_sleep')


def _solve(model, G=1):
    base = replace(model, stat={**model.stat, plan.EXTENSION_KEY: ()})
    chain = step_noslip.build_resident(step_noslip.with_noslip(base), G)
    exits = {key: chain.steps[0].outputs[name] for key, name in zip(PLAIN, SOLVE, strict=True)}
    return replace(chain, outputs=chain.outputs | exits)


def _bridge(width, bodies):
    import nki
    import nki.isa as nisa
    import nki.language as nl
    from neuron_sim.runtime import conv as _conv

    shape = (128, bodies * 6)

    @nki.jit
    def transfer(motion, previous, sleeping):
        tile = nl.ndarray(shape, nl.float32, buffer=nl.sbuf)
        velocity = nl.ndarray((128, 3), nl.float32, buffer=nl.sbuf)
        frozen = nl.ndarray((128, 1), nl.int32, buffer=nl.sbuf)
        awake = nl.ndarray((128, 1), nl.int32, buffer=nl.sbuf)
        result = nl.ndarray(shape, nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=tile, src=previous)
        nisa.dma_copy(dst=velocity, src=motion[:, width-3:width])
        nisa.dma_copy(dst=frozen, src=sleeping[:, :1])
        nisa.tensor_scalar(dst=awake, data=frozen, op0=nl.equal, operand0=0, engine=nisa.vector_engine)
        nisa.tensor_copy_predicated(dst=tile[:, :3], src=velocity, predicate=awake.view(nl.uint32).broadcast(1, 3))
        nisa.dma_copy(dst=result, src=tile)
        return result

    return _conv.Kernel('map_velocity', ('qvel', 'sleep_qvel', 'sleep_sleeping'), ('mapped_velocity',), 1,
                        {'DMA': 4, 'Vector': 2}, 4 * (shape[1] + 5), transfer, ((128, width), shape, (128, bodies)),
                        (np.float32, np.float32, np.int32))


def _advance(model, G=1):
    from neuron_sim.runtime import resident_plan as resident

    item = next(ext for ext in plan.declarations(model) if ext.phase == 'advance')
    original = replace(item, binding=step_sleep.BINDING)
    scope = replace(model, stat={**model.stat, plan.EXTENSION_KEY: (original,)})
    sleep = step_sleep.build(scope, G)
    bridge = _bridge(model.nv, item.sleep.nbody)
    mapped = resident.Stage(bridge.segment, bridge, {name: name for name in bridge.reads},
                            {'mapped_velocity': 'mapped'})
    reads = {name: name for name in sleep.input_names}
    reads.update(sleep_qvel='mapped', sleep_xfrc_applied='pulse')
    writes = {name: 'next_' + name for name in sleep.writes}
    commit = resident.Stage(sleep.segment, sleep, reads, writes)
    outputs = dict(writes, mapped_velocity='mapped')
    return resident.Plan({name: name for name in item.binding.reads},
                         {value: name for name, value in outputs.items()}, (mapped, commit), outputs)


def _register(binding, builder):
    path = ops.label(binding.segment, 'kernel')
    module = ModuleType(path)
    module.BINDING = binding
    module.build_resident = builder
    assert ops.provide(binding.segment, 'kernel', module).BINDING == binding


def _extensions(model, sample):
    template = Sim(model, sample.inputs.nenv)
    fields = layout.table(template._model)
    plain = tuple(replace(fields[name], name=key, put=key) for name, key in zip(SOLVE, PLAIN, strict=True))
    solver = replace(step_noslip.BINDING, segment='observe_noslip', writes=step_noslip.BINDING.writes + PLAIN)
    _register(solver, _solve)
    config = vars(sample.control).copy()
    config.pop('solve')
    assert config.pop('dt') == model.opt.timestep
    step_sleep.enable(template, **config)
    advance, = plan.declarations(template._model)
    reads = tuple('pulse' if name == 'sleep_xfrc_applied' else name for name in advance.binding.reads)
    binding = Binding('mapped_sleep', (*reads, 'qvel'), (*SLEEP, 'mapped_velocity'))
    extra = tuple(layout.FieldSpec(name, (sample.control.nbody, 6), 'real', 'advance', name)
                  for name in ('mapped_velocity', 'pulse'))
    _register(binding, _advance)
    return plan.StepExtension(solver, 'solve', plain), replace(advance, binding=binding, state=advance.state + extra)


def _scene_noslip_sleep(moving, dtype):
    model, _ = contact._scene('moving' if moving else 'rest', dtype)
    model.opt.iterations, model.opt.ls_iterations = 3, 4
    model.opt.timestep = noslip_sleep_step.activity.DT
    model.opt.gravity[2] = -.875
    model.geom_solref[:, 0] = .5
    model.geom_solimp[:, :2] = .875
    model.geom_friction[:, 0] = 2
    return model


def _replay_noslip_sleep(model, entry):
    for lane, time in enumerate(entry['time']):
        initial = mujoco.MjData(model)
        initial.time = time
        for name in ('qpos', 'qvel', 'qacc_warmstart', 'qfrc_applied'):
            getattr(initial, name)[:] = entry[name][lane]
        mjref.round_data_f32(initial)
        source, solved = contact.c_reference(model, initial, np.float32)
        mujoco.mj_Euler(model, solved)
        yield source, solved


def _reference_noslip_sleep(model, sample, entry):
    sources, solved = zip(*_replay_noslip_sleep(model, entry), strict=True)
    expected = {name: np.array([getattr(row, name) for row in solved], np.float32) for name in STATE}
    baseline = copy(model)
    baseline.opt.noslip_iterations = 0
    plain = [row for _, row in _replay_noslip_sleep(baseline, entry)]
    for name in SOLVE:
        if name == 'efc_force':
            values = [np.pad(row.efc_force, (0, entry['plain_efc_force'].shape[1] - row.nefc)) for row in plain]
        else:
            values = [getattr(row, name) for row in plain]
        expected['plain_' + name] = np.array(values, np.float32)
    expected['ncon'] = np.array([row.ncon for row in sources], np.int32)
    expected['efc_active'] = np.arange(3) < np.array([row.nefc for row in sources])[:, None]
    for name in ('flags', 'overflow_count'):
        expected[name] = np.zeros_like(entry[name])
    state = sample.inputs.replace(**{name: entry['sleep_' + name] for name in step_sleep.PORTS.reads})
    state = state.replace(xfrc_applied=entry['pulse'])
    mapped = state.qvel.copy()
    awake = ~state.sleeping[:, 0]
    mapped[awake, 0, :3] = expected['qvel'][awake, -3:]
    expected['mapped_velocity'] = mapped
    _, updated = history._advance(sample.control, state, {'qvel': mapped[:, 0, :3]})
    expected.update({'sleep_' + name: getattr(updated, name) for name in history.COMMIT})
    floats = (*PLAIN, 'qacc_warmstart', 'qpos', 'qvel', 'mapped_velocity', 'sleep_xpos', 'sleep_qvel')
    rules = {name: dict(kind='float' if name in floats else 'exact') for name in expected}
    return expected, rules


def _score_noslip_sleep(model, *, level, frame, entry, actual):
    baseline = copy(model)
    baseline.opt.noslip_iterations = 0
    contacts, replay = [], []
    equal(actual['qacc_warmstart'], actual['qacc'])
    awake = ~entry['sleep_sleeping'][:, 0]
    equal(actual['mapped_velocity'][awake, 0, :3], actual['qvel'][awake, -3:])
    equal(actual['mapped_velocity'][~awake], entry['sleep_qvel'][~awake])
    pairs = zip(_replay_noslip_sleep(model, entry), _replay_noslip_sleep(baseline, entry), strict=True)
    for lane, ((source, solved), (plain, _)) in enumerate(pairs):
        collision = copy(source)
        mujoco.mj_collision(model, collision)
        contacts.append(mjref.contacts(model, collision))
        replay.append(metrics.replay32_source(model, collision.geom_xpos, collision.geom_xmat, contacts[-1]))
        active = actual['efc_active'][lane]
        assert active.sum() == source.nefc == plain.nefc
        for options, start, prefix in ((baseline, plain, 'plain_'), (model, source, '')):
            values = {name: actual[prefix + name][lane] for name in SOLVE}
            values['efc_force'] = values['efc_force'][active]
            rows = metrics.check_solve(options, start, 'solve_newton@validation', contact.TABLE, 'float32', **values)
            if prefix:
                assert len(rows) == 3
                for row in rows:
                    assert row.ok, row.line()
            else:
                yield SpecialtyResult(level, frame, SOLVER, rows, lane)
        view = SimpleNamespace(dtype=np.dtype(np.float32), **{name: actual[name][lane:lane+1] for name in STATE})
        contact._fields(view, solved, 'step', STATE[:3])
        integrated = copy(source)
        integrated.qacc[:] = actual['qacc'][lane]
        mujoco.mj_Euler(model, integrated)
        contact._fields(view, integrated, 'integrate_euler', STATE)
    match = metrics.match_contacts(model, contacts, actual, 'contact_assemble', contact.TABLE.for_model('custom'),
                                   'float32', np.float32, params=True, pointwise=True, replay=replay)
    yield SpecialtyResult(level, frame, MATCH, match)


def _case(moving, seed, count=7):
    stream = history.frames(True, nenv=count, seed=seed)
    sample = next(stream)
    model = _scene_noslip_sleep(moving, np.float32)
    post = copy(model)
    post.opt.noslip_iterations = 1
    inputs = {name: np.pad(getattr(sample.solve, name), ((0, 0), (model.nv - 3, 0)))
              for name in ('qpos', 'qvel', 'qfrc_applied')}
    if moving:
        inputs['qvel'][:, 0] = .015625
    initial = {'sleep_' + name: getattr(sample.inputs, name) for name in step_sleep.PORTS.reads}
    frames = [dict(pulse=sample.inputs.xfrc_applied)] + [dict(pulse=item.inputs.xfrc_applied) for item in stream]
    return dict(name='moving' if moving else 'fixed', capability='noslip_sleep', source=model, nenv=count,
                inputs=inputs, initial=initial, extensions=_extensions(model, sample), frames=frames,
                segments=LEAVES, models=dict.fromkeys(('solve_newton', 'integrate_euler'), 'quadratic_frictionloss'),
                read_inputs=('qacc_warmstart', 'flags', 'overflow_count'), outputs=OUTPUTS_NOSLIP_SLEEP,
                specialty={MATCH: CONTACT, SOLVER: SOLVE}, reference=partial(_reference_noslip_sleep, post, sample),
                score=partial(_score_noslip_sleep, post))


def cases_noslip_sleep(capability, seed):
    if capability != 'noslip_sleep':
        raise ValueError(capability)
    for moving in (False, True):
        yield _case(moving, seed)


@pytest.fixture(scope='module')
def live_noslip_sleep():
    from neuron_sim.runtime import conv as _conv

    runs = {}
    added = {('kernel', name) for name in ('observe_noslip', 'mapped_sleep')} - registry._PROVIDED.keys()
    for moving, count in ((False, 129), (True, 1)):
        case = _case(moving, 19, count)
        sim, allocations = gate.warm_up(case)
        assert min(allocations.values()) > 0
        sim.step()
        sim.reset()
        sim.write(**case['inputs'])
        samples = runs[case['name']] = []
        for index, frame in enumerate(case['frames']):
            sim.write(**frame)
            entry = sim.read(*gate._entry_fields(case))
            if samples:
                for name in (*STATE, *SLEEP):
                    equal(entry[name], samples[-1][1][name], strict=True)
            sim.step()
            report = sim.accounting()
            assert not report['host_copies'] and not report['host_segments']
            launches = [event for step in launcher.last_run()['steps'] for event in step['launches']]
            assert all(event['executed'] == 'chip' and event['seconds'] > 0 and
                       0 < event['sbuf_peak'] <= _conv.CAPACITY and sum(event['instructions'].values()) > 0
                       for event in launches)
            assert [(event['kernel'], event['nenv']) for event in launches if event['kernel'] in LEAVES] == [
                (name, min(count - start, 128)) for name in LEAVES for start in range(0, count, 128)]
            actual = sim.read(*OUTPUTS_NOSLIP_SLEEP)
            expected, rules = case['reference'](entry)
            gate.compare({key: actual[key] for key in rules}, expected, rules, count)
            scores = list(case['score'](level='3', frame=index, entry=entry, actual=actual))
            assert len(scores) == count + 1
            for score in scores:
                for row in score.result.results if score.source == MATCH else score.result:
                    assert row.ok, row.line()
            samples.append((entry, actual, expected, rules))
        del sim
    yield runs
    for name in added:
        registry._PROVIDED.pop(name)
    launcher.set_recorder(None)


@pytest.mark.parametrize('scene', ['fixed', 'moving'])
def test_sleep_wake_sleep(live_noslip_sleep, scene):
    frames = live_noslip_sleep[scene]
    assert len(frames) == 14
    assert frames[6][1]['sleep_sleeping'][0].all()
    for index, (_, actual, _, _) in enumerate(frames):
        equal(actual['sleep_first_awake'][0], [index == 7, index == 7, False, False, False])
        equal(actual['sleep_wake'][0], actual['sleep_first_awake'][0])
        equal(actual['sleep_qvel'][actual['sleep_sleeping']], 0)
        equal(actual['sleep_xfrc_applied'], 0)
    assert frames[-1][1]['sleep_sleeping'][0].all()
    assert abs(frames[7][1]['sleep_qvel'][0, 0, 0]) == 1.5 * noslip_sleep_step.activity.DT
    if scene == 'moving':
        assert np.all(frames[0][1]['qpos'][:, 0] != 0)


def test_crossing_and_tail(live_noslip_sleep):
    entry, actual, _, _ = live_noslip_sleep['fixed'][0]
    before = entry['qvel'] + noslip_sleep_step.activity.DT * actual['plain_qacc']
    limit = noslip_sleep_step.activity.PARAMS['linear_threshold']
    assert actual['qvel'][0, 0] < limit < before[0, 0]
    equal(actual['sleep_sleeping'][0, :2], True)
    equal(actual['sleep_quiet_time'][[3, 4], 0], [noslip_sleep_step.activity.DT, 0])
    equal(actual['sleep_active'][-1], actual['sleep_active'][128 % 7])
    assert not live_noslip_sleep['fixed'][7][1]['sleep_wake'][2].any()
    assert live_noslip_sleep['fixed'][-1][1]['sleep_active'][6, 0]


@pytest.mark.parametrize(('index', 'name'), [(0, 'mapped_velocity'), (0, 'sleep_quiet_time'), (7, 'sleep_wake')])
def test_reject_wrong_stage(live_noslip_sleep, index, name):
    entry, actual, expected, rules = live_noslip_sleep['fixed'][index]
    damaged = actual[name].copy()
    if name == 'mapped_velocity':
        damaged[0, 0, :3] = entry['qvel'][0] + noslip_sleep_step.activity.DT * actual['plain_qacc'][0]
    elif name == 'sleep_quiet_time':
        damaged[0, 2:4] += noslip_sleep_step.activity.DT
    else:
        damaged[0, 2:4] = True
    with pytest.raises(ValueError, match=name):
        gate.compare({name: damaged}, {name: expected[name]}, {name: rules[name]}, len(damaged))


@pytest.mark.parametrize('moving', [False, True])
def test_float64_c(moving):
    model = _scene_noslip_sleep(moving, np.float64)
    enabled = copy(model)
    enabled.opt.noslip_iterations = 1
    engine = loader.put_model(model).cast(np.float64)
    state = mujoco.MjData(model)
    state.qpos[-1] = -.02734375
    state.qvel[-3] = .14
    if moving:
        state.qvel[0] = .015625
    for _ in range(14):
        _, motion = noslip_sleep_step.order._advance(model, enabled, engine, state)
        assert motion.ratio <= 1


def test_float64_joint_history():
    stream = history.frames(True, dtype=np.float64, seed=19)
    sample = next(stream)
    for index in range(14):
        result, measured = test_sleep_after_noslip_behaviour._measure(sample)
        assert sample.check(**measured) <= 1
        if index < 13:
            sample = stream.send(result)
