"""Same-entry C, material and solver checks for public resident steps.

Same-frame material, cone routing and Euler checks on resident Trainium steps.
Resident material draws and the first constrained slider response.
"""

from copy import copy
from dataclasses import replace
from functools import partial
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import flags, launcher, layout, loader, plan, step_extension
from neuron_sim.contact.material import step_contact_material
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.contact.material.material_response_step import static as contract
from neuron_sim.contact.core.contact_assemble import reference as contact_assemble
from neuron_sim.contact.material.material_response_step import reference as material_response_step
from tests.support.cases.material_sequence import RULES, Frame, reference, sequence, states
from tests.support.cases.material_step_reference import STATE
from tests.solver.core.test_iterative_step_state import scene as capped_scene
from tests.support import extension_case_runner as gate
from tests.support.frame_scoring import CONTACT, SOLVE
from tests.support.score_merge import MATCH, SOLVER, SpecialtyResult
from neuron_sim.solver.core import step_friction_cone
from neuron_sim.solver.core.cone_step import reference as routing
from neuron_sim.contact.core.contact_force import contact_force
from neuron_sim.types import make_data_class
from tests.support.cases import material_cone as ref
from neuron_sim.io.randomization import step_randomization
from neuron_sim.runtime.layout import FieldSpec
from neuron_sim.runtime.plan import Implementation
from neuron_sim.io.randomization.randomize_step_adapter import reference as reference_adapter
from neuron_sim.io.randomization.randomize_step.reference import randomize_step as initialize
from tests.support.cases.random_material import FIELDS, TABLE, check_frame, metrics, mjref
from tests.contact.material.test_material_override_step_behaviour import _trace
from tests.support.cases.material_step_reference import ROWS
from tests.io.randomization.test_randomize_step_adapter_behaviour import _config
from tests.io.randomization.test_step_randomization_behaviour import _expected
from tests.contact.material.test_randomized_contact_material_step import ORDER, SCENE, _source, randomized_contact_case, randomized_contact_trace
from tests.support.segment_chip_measure import harness_path

pytestmark = pytest.mark.chip

CAPABILITY = 'contact_material'
MIX, RESPONSE = contract.BINDING.segment, contract.RESPONSE.segment
CONTACT_MATERIAL_ORDER = ('contact_assemble', 'com_vel', MIX, 'constraint_assemble', RESPONSE, 'solve_newton', 'integrate_euler')
MATERIAL = contract.BINDING.writes
CONTACT_MATERIAL_ROWS = ('J', 'pos', 'margin', 'aref')
OUTPUTS = (*CONTACT, *SOLVE, *MATERIAL, 'ncon', 'efc_active', *('efc_' + name for name in CONTACT_MATERIAL_ROWS),
           'qpos', 'qvel', 'time')


def _frame(source, rule, entry):
    table = entry['geom_material']
    return Frame('replay', source, entry, table, np.full(len(table), rule), False)


def _solver_input(source, entry, expected, env):
    data = mujoco.MjData(source)
    for name in STATE:
        setattr(data, name, entry[name][env])
    mujoco.mj_fwdPosition(source, data)
    mujoco.mj_fwdVelocity(source, data)
    mujoco.mj_fwdActuation(source, data)
    mujoco.mj_fwdAcceleration(source, data)
    data.efc_aref[:] = expected['enabled_aref'][env, :data.nefc]
    if entry['qpos'].dtype == np.float32:
        mjref.round_data_f32(data)
    return data


def _reference(source, rule, entry):
    expected = reference(_frame(source, rule, entry))
    size, width = expected['enabled_aref'].shape
    values = {name: expected[name][:, None] for name in MATERIAL}
    values['ncon'] = np.array([len(record['geom']) for record in expected['contacts']], np.int32)
    values['efc_active'] = np.repeat(values['ncon'][:, None] > 0, width, axis=1)
    values['efc_aref'] = expected['enabled_aref']
    for name in CONTACT_MATERIAL_ROWS[:-1]:
        target = np.zeros((size, width, *expected['rows'][0][name].shape[1:]))
        for env, rows in enumerate(expected['rows']):
            target[env, :len(rows[name])] = rows[name]
        values['efc_' + name] = target
    motion = {name: np.empty_like(entry[name]) for name in ('qpos', 'qvel', 'time')}
    for env in range(size):
        data = _solver_input(source, entry, expected, env)
        mujoco.mj_fwdConstraint(source, data)
        mujoco.mj_Euler(source, data)
        for name in motion:
            motion[name][env] = getattr(data, name)
    values.update(motion)
    rules = {}
    for name, value in values.items():
        if value.dtype.kind == 'f':
            values[name] = value.astype(entry['qpos'].dtype)
        rules[name] = dict(kind='float' if value.dtype.kind == 'f' else 'exact')
    return values, rules


def _score(source, rule, *, level, frame, entry, actual):
    expected = reference(_frame(source, rule, entry))
    dtype = entry['qpos'].dtype
    match = metrics.match_contacts(source, expected['contacts'], actual, 'contact_assemble', TABLE,
                                   dtype.name, dtype, params=True, pointwise=dtype == np.float64,
                                   replay=expected['replay'])
    yield SpecialtyResult(level, frame, MATCH, match)
    layout = make_constraint_layout(loader.put_model(source))
    rows = [dict(row, aref=enabled[:len(row['aref'])]) for row, enabled in
            zip(expected['rows'], expected['enabled_aref'], strict=True)]
    got = dict(actual, **{name: np.broadcast_to(getattr(layout, name), actual['efc_active'].shape)
                          for name in ('efc_type', 'efc_id')})
    checks = metrics.match_rows(source, rows, expected['contacts'], got, match, 'constraint_assemble', TABLE,
                                dtype.name, dtype, fields=CONTACT_MATERIAL_ROWS)
    assert checks and all(check.ok for check in checks), [check.line() for check in checks if not check.ok]
    for env, active in enumerate(actual['efc_active']):
        data = _solver_input(source, entry, expected, env)
        assert active.sum() == data.nefc
        results = metrics.check_solve(source, data, 'solve_newton@validation', TABLE, dtype.name,
                                      qacc=actual['qacc'][env], efc_force=actual['efc_force'][env, active],
                                      qfrc_constraint=actual['qfrc_constraint'][env])
        yield SpecialtyResult(level, frame, SOLVER, results, env)


def _case(rule, size, seed, dtype=np.float32):
    impact = next(sequence(size, seed, dtype))
    source, inputs, table = impact.source, impact.inputs, impact.geom_material
    source.opt.iterations = 4
    source.opt.ls_iterations = 5
    inputs['qvel'][:, 0] = 0
    inputs['qpos'][1::3, 1] = .126
    inputs['qvel'][2::3, 1] = -.125
    changed = table.copy()
    changed[:, 0] = [.5, .375]
    return dict(name=f'{rule}_{size}', capability=CAPABILITY, source=source, nenv=size, inputs=inputs,
                read_inputs=['qacc_warmstart'], extensions=step_contact_material.extensions(rule),
                initial=dict(geom_material=table), frames=[{}, dict(geom_material=changed), {}, {}],
                segments=[MIX, RESPONSE], models={}, outputs=OUTPUTS, reference=partial(_reference, source, rule),
                specialty={MATCH: CONTACT, SOLVER: SOLVE}, score=partial(_score, source, rule))


def cases(capability, seed):
    if capability != CAPABILITY:
        raise ValueError(capability)
    for rule, size in [('mean', 129), ('product', 3)]:
        yield _case(rule, size, seed)


def _check_reference(source, rule, entry, actual):
    dtype = entry['qpos'].dtype
    model = loader.put_model(source)
    data = loader.put_data(source, list(states(source, entry)), model, dtype)
    compact = contact_assemble.run(model, data.replace(contact_cand=np.full_like(data.contact_cand, -1)))
    configured = step_extension.with_extensions(model, *step_contact_material.extensions(rule))
    batch = launcher.bind_batch(configured, compact, geom_material=entry['geom_material'])
    out = material_response_step.assemble(configured, batch)
    np.testing.assert_array_equal(out.efc_active, actual['efc_active'])
    np.testing.assert_array_equal(material_response_step.apply_response(configured, out).efc_aref, out.efc_aref)
    for name in (*MATERIAL, 'efc_aref'):
        want = getattr(out, name)
        bound = 16 * np.finfo(dtype).eps * (1 + abs(want.astype(float)))
        gate.ratio(actual[name].astype(float) - want, bound, name)
        np.testing.assert_array_equal(actual[name][want == 0], 0)


def _order(sample, size):
    steps = sample['plan']['steps']
    assert tuple(step['segment'] for step in steps if step['segment'] in CONTACT_MATERIAL_ORDER) == CONTACT_MATERIAL_ORDER
    for name in (MIX, RESPONSE):
        events = [event for step in steps for event in step['launches'] if event['kernel'] == name]
        assert [event['nenv'] for event in events] == [min(128, size - start) for start in range(0, size, 128)]


@pytest.mark.parametrize('rule', RULES)
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_same_entry(rule, dtype):
    case = _case(rule, 3, 922, dtype)
    source = case['source']
    entry = dict(**case['inputs'], **case['initial'], time=np.zeros(3, dtype), qacc_warmstart=np.zeros((3, 2), dtype))
    for index, drive in enumerate(case['frames']):
        entry.update(drive)
        expected, _ = case['reference'](entry)
        _check_reference(source, rule, entry, expected)
        replay = reference(_frame(source, rule, entry))
        snapshots = [_solver_input(source, entry, replay, env) for env in range(3)]
        for data in snapshots:
            mujoco.mj_fwdConstraint(source, data)
        model = loader.put_model(source)
        got = loader.get_data(model, loader.put_data(source, snapshots, model, dtype))
        for score in case['score'](level='3', frame=index, entry=entry, actual=got):
            results = score.result.results if score.source == MATCH else score.result
            assert all(row.ok for row in results), [row.line() for row in results if not row.ok]
        for data in snapshots:
            mujoco.mj_Euler(source, data)
        entry.update({name: np.asarray([getattr(data, name) for data in snapshots], dtype) for name in STATE})


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_capacity_tie(dtype):
    source, _ = capped_scene(dim=1)
    if dtype == np.float32:
        source = mjref.round_model_f32(source)
    model = loader.put_model(source)
    state = mujoco.MjData(source)
    state.qpos[:] = [.1875, .21875, .21875]
    state.qvel[:] = [-2, -3, -4]
    mujoco.mj_forward(source, state)
    contacts = mjref.contacts(source, state)
    data = loader.put_data(source, [state], model, dtype)
    compact = contact_assemble.run(model, data.replace(contact_cand=np.full_like(data.contact_cand, -1)))
    match = metrics.match_contacts(source, [contacts], loader.get_data(model, compact), 'contact_assemble',
                                   TABLE, compact.dtype.name, compact.dtype, params=True, pointwise=dtype == np.float64,
                                   replay=[metrics.replay32_source(source, state.geom_xpos, state.geom_xmat, contacts)])
    assert match.results and all(row.ok for row in match.results), [row.line() for row in match.results]
    assert len(match.slot_to_mj[0]) == 2 and match.dropped == 1
    table = np.array([[[.25, 0], [.75, 0], [.5, 0], [1, 0]]], dtype)
    configured = step_extension.with_extensions(model, *step_contact_material.extensions())
    out = material_response_step.assemble(configured, launcher.bind_batch(configured, compact, geom_material=table))
    for slot, record in match.slot_to_mj[0].items():
        pair = contacts['geom'][record]
        speed = state.qvel[pair[1] - 1]
        target = -speed * table[0, pair, 0].mean()
        row = make_constraint_layout(model).contact_efc_address[slot]
        assert out.restitution_target[0, slot] == target
        assert out.efc_aref[0, row] == (target - speed) / source.opt.timestep


def test_live_trajectory():
    case = _case('mean', 7, 19)
    sim, allocations = gate.warm_up(case)
    assert min(allocations.values()) > 0
    sim.reset()
    sim.write(**case['inputs'])
    outputs = []
    for index, drive in enumerate(case['frames']):
        sim.write(**drive)
        entry = sim.read(*STATE, 'geom_material')
        sample = gate.measure(sim, case['nenv'], case['segments'])
        _order(sample, case['nenv'])
        actual = sim.read(*OUTPUTS)
        outputs.append(actual)
        _check_reference(case['source'], 'mean', entry, actual)
        expected, rules = case['reference'](entry)
        gate.compare({name: actual[name] for name in expected}, expected, rules, case['nenv'])
        for score in case['score'](level='3', frame=index, entry=entry, actual=actual):
            results = score.result.results if score.source == MATCH else score.result
            assert all(row.ok for row in results), [row.line() for row in results if not row.ok]
        testing.assert_fields(actual, {name: expected[name] for name in ('qpos', 'qvel', 'time')},
                              'integrate_euler', dtype=np.float32)
    impact, changed, sustained, released = outputs
    assert impact['restitution_target'][0, 0] > 0 and impact['qvel'][0, 1] > 0
    assert impact['ncon'][1] == 0 and changed['restitution_target'][1, 0] > 0
    assert all(step['ncon'][2] and not step['restitution_target'][2, 0] for step in outputs[:3])
    assert sustained['normal_velocity'][2, 0] > 0 and not released['ncon'].any()
    assert not released['efc_active'].any() and not released['restitution_target'].any()
    launcher.set_recorder(None)


KEYS = {'efc_type': 'cone_type', 'efc_id': 'cone_owner'}
STAGES = ('material_response_step', 'material_response_rows', 'cone_step')
READ = tuple(KEYS.get(name, name) for name in ref.OUTPUTS if not name.startswith('group_') and name != 'contact_force')


def _ports(names):
    return tuple(KEYS.get(name, name) for name in names)


def _build(model, G):
    from neuron_sim.solver.core.cone_step import kernel as cone_step

    kernel = cone_step.build(model, G)
    return replace(kernel, reads=_ports(kernel.reads), input_names=_ports(kernel.input_names))


def _run(model, data):
    binding = routing.BINDING
    names = tuple(dict.fromkeys(binding.reads + binding.writes))
    batch = make_data_class(names)(data.nenv, data.dtype, *(getattr(data, port) for port in _ports(names)))
    solved = routing.run(model, batch)
    return data.replace(**{name: getattr(solved, name) for name in binding.writes})


def _material_cone_case(cone, capped, nenv, dtype=np.float32):
    model, _, inputs = next(ref.trajectory(dtype, cone, nenv, capped=capped))
    model.opt.iterations, model.opt.ls_iterations = 4, 5
    engine = loader.put_model(model).cast(dtype)
    rows = make_constraint_layout(engine)
    initial = {port: np.tile(getattr(rows, key), (nenv, 1)).astype(np.int32) for key, port in KEYS.items()}
    state = tuple(layout.FieldSpec(port, (rows.nefc_max,), 'int', 'advance', port) for port in initial)
    solve = step_friction_cone.EXTENSION
    binding = replace(solve.binding, reads=_ports(solve.binding.reads))
    solve = replace(solve, binding=binding, state=state, implementation=plan.Implementation(binding, _run, _build))
    inputs.pop('qacc_warmstart')
    return dict(source=model, nenv=nenv, inputs=inputs, initial=initial, segments=STAGES,
                extensions=(*step_contact_material.extensions(), solve), read_inputs=('qacc_warmstart',))


def _output(engine, actual):
    output = actual.copy()
    for name, port in KEYS.items():
        output[name] = output.pop(port)
    data = SimpleNamespace(nenv=len(output['qpos']), **output)
    groups = routing._groups(engine, data, routing._order(engine, data, None))
    output.update({'group_' + name: getattr(groups, name) for name in ref.GROUP})
    output['contact_force'] = contact_force(engine, data)
    return output


def _material_cone_reference(model, entry):
    expected = {name: entry[name] for name in KEYS.values()}
    material = np.zeros((len(entry['time']), 1, len(ref.MATERIAL)), np.float32)
    active = np.zeros_like(entry['cone_owner'], dtype=bool)
    states = []
    for env in range(len(material)):
        state, values = ref.reference(model, entry, env)
        assert state.ncon <= 1
        if values:
            material[env, 0], = values.values()
            active[env] = True
        mujoco.mj_fwdConstraint(model, state)
        mujoco.mj_Euler(model, state)
        states.append(state)
    expected.update(efc_active=active, ncon=active[:, 0].astype(np.int32))
    expected.update({name: material[:, :, index] for index, name in enumerate(ref.MATERIAL)})
    for name in ('qpos', 'qvel', 'time'):
        expected[name] = np.asarray([getattr(state, name) for state in states], np.float32)
    return expected, {name: dict(kind='float' if name in ('qpos', 'qvel') else 'exact') for name in expected}


def _material_cone_score(model, *, level, frame, entry, actual):
    states = [ref._collision(model, entry, env) for env in range(len(entry['time']))]
    records = [ref.mjref.contacts(model, state) for state in states]
    replay = [ref.metrics.replay32_source(model, state.geom_xpos, state.geom_xmat, contacts)
              for state, contacts in zip(states, records, strict=True)]
    match = ref.metrics.match_contacts(model, records, actual, 'contact_assemble', ref.TABLE, 'float32',
                                       np.float32, params=True, replay=replay)
    yield SpecialtyResult(level, frame, MATCH, match)
    for env, state in enumerate(states):
        state, _ = ref._assemble(model, state, entry, env, None)
        values = {name: actual[name][env] for name in SOLVE}
        values['efc_force'] = values['efc_force'][actual['efc_active'][env]]
        results = ref.metrics.check_solve(model, state, 'solve_newton@validation', ref.TABLE, 'float32', **values)
        yield SpecialtyResult(level, frame, SOLVER, results, env)


def material_cone_cases(capability, seed):
    if capability != 'material_cone':
        raise ValueError(capability)
    rng = np.random.default_rng(seed)
    for cone in ('elliptic', 'pyramidal'):
        case = _material_cone_case(cone, True, 7)
        inputs = case['inputs']
        inputs['qpos'][:, 5] = .13275
        inputs['qpos'][-1, 5] += case['source'].opt.timestep
        inputs['qvel'][:, 3:5] *= -1
        table = inputs.pop('geom_material')
        table = table[rng.permutation(len(table))]
        frames = [dict(geom_material=values.copy()) for values in (table, table[:, [0, 2, 1]], table)]
        yield dict(case, name=cone, capability=capability, frames=frames,
                   outputs=(*CONTACT, *SOLVE, *KEYS.values(), *ref.MATERIAL, 'efc_active', 'ncon',
                            'qpos', 'qvel', 'time'),
                   reference=partial(_material_cone_reference, case['source']), specialty={MATCH: CONTACT, SOLVER: SOLVE},
                   score=partial(_material_cone_score, case['source']))


def _check(model, engine, entry, output):
    layout = ref.make_contact_layout(engine)
    ratios = []
    for name in ref.OUTPUTS:
        values = output[name]
        assert len(values) == len(entry['time']) and np.isfinite(values).all(), name
        if values.dtype.kind == 'f':
            assert values.dtype == np.float32, name
    for env in range(len(entry['time'])):
        batch = {name: values[env:env + 1] for name, values in output.items()}
        previous = entry['flags'][env]
        assert batch['flags'][0] & previous == previous
        batch['overflow_count'] = batch['overflow_count'] - entry['overflow_count'][env]
        if not batch['overflow_count'][0, ref.flags.counter_index('contact_overflow')]:
            batch['flags'] = batch['flags'] & ~previous
        mapping, (state, material) = ref._match(model, entry, env, batch, layout.ncon_max)
        got = {name: values[0] for name, values in batch.items()}
        order = ref._rows(model, state, got, mapping, layout.pair_geom, material)
        rows = ref.mjref.efc(model, state)
        ref.testing.assert_fields({'efc_' + name: got['efc_' + name][order] for name in ref.ROWS},
                                  {'efc_' + name: rows[name] for name in ref.ROWS},
                                  'constraint_assemble', dtype=np.float32)
        forces = got['efc_force'][order]
        reports = ref.metrics.check_solve(model, state, 'solve_newton@validation', ref.TABLE, 'float32',
                                          qacc=got['qacc'], efc_force=forces, qfrc_constraint=got['qfrc_constraint'])
        slots = sorted(mapping, key=mapping.get)
        reports.append(ref.metrics.check_contact_force(model, state, got['contact_force'][slots], 'float32',
                                                        efc_force=forces))
        assert len(reports) == 4
        for report in reports:
            assert report.ok, report.line()
            ratios.append(report.err / report.tol)
        mujoco.mj_fwdConstraint(model, state)
        ref.testing.assert_fields(dict(qacc=got['qacc_warmstart'], efc_force=forces,
                                       qfrc_constraint=got['qfrc_constraint']),
                                  {name: getattr(state, name) for name in SOLVE}, 'forward', dtype=np.float32)
        mujoco.mj_Euler(model, state)
        ref.testing.assert_fields(got, {name: getattr(state, name) for name in ('qpos', 'qvel', 'time')},
                                  'step', dtype=np.float32)
        for name in ref.STATE:
            setattr(state, name, entry[name][env])
        state.qacc[:] = got['qacc']
        mujoco.mj_Euler(model, state)
        ref.testing.assert_fields(got, {name: getattr(state, name) for name in ref.STATE},
                                  'integrate_euler', dtype=np.float32)
        np.testing.assert_array_equal(got['qacc_warmstart'], got['qacc'])
    return max(ratios)


def _step(sim, model):
    entry = sim.read(*ref.STATE, 'geom_material', 'flags', 'overflow_count')
    sample = gate.measure(sim, len(entry['time']), STAGES)
    order = ('contact_assemble', 'com_vel', STAGES[0], 'constraint_assemble', *STAGES[1:], 'integrate_euler')
    names = [step['segment'] for step in sample['plan']['steps']]
    assert tuple(name for name in names if name in order) == order
    assert not {'solve_newton', 'solve_cg'}.intersection(names)
    output = _output(sim._model, sim.read(*READ))
    _check(model, sim._model, entry, output)
    return entry, output


@pytest.fixture(scope='module', params=['elliptic', 'pyramidal'])
def history(request):
    case = _material_cone_case(request.param, False, 3)
    sim, _ = gate.warm_up(case)
    samples = []
    for _, _, inputs in ref.trajectory(cone=request.param):
        sim.reset()
        inputs.pop('qacc_warmstart')
        sim.write(**inputs)
        samples.append(_step(sim, case['source']))
    return case['source'], sim._model, samples


def test_release_and_recontact(history):
    _, _, samples = history
    for (_, output), count in zip(samples, (4, 3, 1, 0, 4), strict=True):
        np.testing.assert_array_equal(output['ncon'], count)
        np.testing.assert_array_equal(output['group_active'].sum(axis=1), count)
    assert samples[2][1]['normal_velocity'].max() > 0
    assert not samples[2][1]['restitution_target'].any()
    assert not samples[3][1]['efc_force'].any()


def test_slide_reversal(history):
    model, _, samples = history
    for entry, output in samples[:2]:
        for env, geoms in enumerate(output['contact_geom']):
            slot, = np.flatnonzero(geoms[:, 1] == model.geom('ball0').id)
            world = output['contact_frame'][env, slot].T @ output['contact_force'][env, slot, :3]
            assert world[2] > 0 and world[0] * entry['qvel'][env, 0] < 0
            assert output['restitution_target'][env, slot] == entry['geom_material'][env, 1, 0]


def test_wrong_material_frame(history):
    model, engine, samples = history
    entry, output = samples[1]
    stale = dict(entry, geom_material=samples[0][0]['geom_material'])
    with pytest.raises(AssertionError, match='restitution'):
        _check(model, engine, stale, output)


def test_wrong_group(history):
    model, engine, samples = history
    entry, output = samples[0]
    wrong = dict(output, group_rows=np.roll(output['group_rows'], 1, axis=1))
    with pytest.raises(AssertionError, match='row owner'):
        _check(model, engine, entry, wrong)


@pytest.mark.parametrize('cone', ['elliptic', 'pyramidal'])
def test_capped_handover(cone):
    case = _material_cone_case(cone, True, 129)
    sim, _ = gate.warm_up(case)
    model = case['source']
    sim.reset()
    inputs = case['inputs']
    inputs['qpos'][:-1, 5] = .13275
    inputs['qpos'][1:-1, 2::3] = .25
    sim.write(**inputs)
    previous = None
    for index, ball in enumerate(('ball0', 'ball1', None)):
        table = inputs['geom_material'].copy()
        table[:, 1:, 0] -= index / 16
        sim.write(geom_material=table)
        entry, output = _step(sim, model)
        if previous is not None:
            for name in (*ref.STATE, 'flags', 'overflow_count'):
                np.testing.assert_array_equal(entry[name], previous[name])
        if ball:
            assert output['contact_geom'][0, 0, 1] == model.geom(ball).id
            assert output['restitution_target'][0, 0] > 0
        else:
            assert output['ncon'][0] == 0
        if not index:
            assert output['ncon'][-1] == 1 and output['overflow_count'][-1].sum() == 1
        previous = output


@pytest.mark.parametrize('cone', ['elliptic', 'pyramidal'])
def test_double_c_order(cone):
    case = _material_cone_case(cone, True, 1, np.float64)
    model = case['source']
    engine = step_extension.with_extensions(loader.put_model(model).cast(np.float64), *case['extensions'])
    entry = case['inputs']
    data = loader.make_data(engine, 1, np.float64)
    entry['qacc_warmstart'] = data.qacc_warmstart.copy()
    data = launcher.bind_batch(engine, data, **case['initial'], geom_material=entry['geom_material'])
    solved = launcher.run_plan(engine, data.replace(**{name: entry[name] for name in ref.STATE}), device='reference')
    output = _output(engine, {name: getattr(solved, name) for name in READ})
    ref.check_frame(model, engine, entry, output)
    with pytest.raises(AssertionError, match='C tie order'):
        ref.reference(model, entry, kept=1)


RANDOMIZED_CONTACT_CAPABILITY = 'randomized_contact'
SOLVED = ('qacc', 'qfrc_constraint')
MODEL = 'quadratic_frictionloss'


def _resident_draw(item, config, record, selected):
    """Expose the randomization draw's physical constants and validity output without changing its NKI program."""
    from neuron_sim.io.randomization.randomize_step import kernel as randomize_step
    from neuron_sim.io.randomization.randomize_step_adapter import kernel as randomize_step_adapter

    packed, _ = randomize_step._prepare(config, config.seed, config.channel, record['env_ids'],
                                        record['episodes'], record['counts'], selected, selected, record)
    extra = {'randomize_' + key: getattr(packed, key).copy() for key in randomize_step._EXTRA}
    specs = tuple(FieldSpec(key, value.shape[1:], 'bool' if value.dtype == bool else 'real', 'advance', key)
                  for key, value in extra.items())
    valid = 'randomize_baseline_ok'
    binding = replace(item.binding, reads=(*item.binding.reads, *extra), writes=(*item.binding.writes, valid))

    def build(model, G=1):
        leaf = randomize_step_adapter.build(model, G)
        assert tuple('randomize_' + key for key in leaf.input_names) == binding.reads
        assert tuple('randomize_' + key for key in leaf.output_names) == binding.writes
        return replace(leaf, reads=binding.reads, writes=binding.writes, input_names=None, output_names=None)

    implementation = Implementation(binding, reference_adapter.run, build)
    state = (*item.state, *specs, FieldSpec(valid, (), 'real', 'advance', valid))
    return replace(item, binding=binding, state=state, implementation=implementation), extra


def _replay(scene, records, entry):
    """The slider has no tangential motion; each pyramid edge carries the same normal floor."""
    index = int(entry['time'][0] / scene.opt.timestep)
    record = records[index]
    for env, sides in enumerate(entry['geom_material'].astype(float)):
        model = copy(scene)
        for name in FIELDS:
            getattr(model, name)[:] = record[name][env]
        state = mujoco.MjData(model)
        for name in ('qpos', 'qvel', 'qacc_warmstart', 'qfrc_applied'):
            getattr(state, name)[:] = entry[name][env]
        state.time = entry['time'][env]
        mujoco.mj_fwdPosition(model, state)
        mujoco.mj_fwdVelocity(model, state)
        mujoco.mj_fwdActuation(model, state)
        mujoco.mj_fwdAcceleration(model, state)
        coefficient = threshold = speed = target = 0.
        if state.ncon:
            left, right = sides[state.contact[0].geom]
            coefficient, threshold = left[0] * right[0], max(left[1], right[1])
            speed = state.qvel[0]
            if speed < -threshold:
                target = -speed * coefficient
                floor = (target - speed) / model.opt.timestep
                state.efc_aref[:] = np.maximum(state.efc_aref, floor)
        yield model, state, (coefficient, threshold, speed, target)


def _randomized_contact_reference(scene, config, records, entry):
    size = len(entry['time'])
    index = int(entry['time'][0] / scene.opt.timestep)
    expected = config.pack(records[index])
    expected.update(randomize_baseline_ok=np.ones(size, np.float32), time=entry['time'] + scene.opt.timestep,
                    flags=np.zeros(size, np.int32), overflow_count=np.zeros((size, flags.counter_count()), np.int32),
                    ncon=np.zeros(size, np.int32), efc_aref=np.zeros((size, 4), np.float32))
    response = np.empty((size, 4), np.float32)
    terms = np.zeros((2, size, 4))
    for env, (_, state, values) in enumerate(_replay(scene, records, entry)):
        expected['ncon'][env] = state.ncon
        expected['efc_aref'][env, :state.nefc] = state.efc_aref
        if state.nefc:
            stiffness, damping, impedance, _ = state.efc_KBIP.T
            spring = -stiffness * impedance * (state.efc_pos - state.efc_margin)
            drag = -damping * state.efc_vel
            if values[-1] and np.all(state.efc_aref > spring + drag + 1.e-10):
                terms[0, env] = state.efc_aref
            else:
                terms[:, env] = spring, drag
            np.testing.assert_allclose(terms[:, env].sum(axis=0), state.efc_aref, atol=1.e-10, rtol=0)
        response[env] = values
    expected['contact_cand'] = expected['ncon'][:, None] - 1
    expected['efc_active'] = np.broadcast_to(expected['ncon'][:, None] > 0, expected['efc_aref'].shape)
    for col, name in enumerate(('restitution', 'threshold', 'normal_velocity', 'restitution_target')):
        expected[name] = response[:, col:col + 1]
    rules = {key: dict(kind='float' if value.dtype.kind == 'f' else 'exact') for key, value in expected.items()}
    for name in ('time', 'randomize_baseline_ok'):
        rules[name] = dict(kind='exact')
    rules['efc_aref'] = dict(kind='sum', terms=terms, rounds=1)
    return expected, rules


def _randomized_contact_score(scene, records, *, level, frame, entry, actual):
    assert np.all(entry['time'] == frame * scene.opt.timestep)
    contacts, replay = [], []
    with harness_path():
        for env, (model, state, values) in enumerate(_replay(scene, records, entry)):
            contacts.append(mjref.contacts(model, state))
            replay.append(metrics.replay32_source(model, state.geom_xpos, state.geom_xmat, contacts[-1]))
            if not values[-1]:
                assert actual['restitution_target'][env, 0] == 0
            if state.nefc:
                floor, tol = TABLE.lookup('constraint_assemble', 'efc_aref', 'float32')
                row = metrics.check_array('efc_aref', actual['efc_aref'][env:env + 1], state.efc_aref[None],
                                          floor, tol, np.float32)
                assert row.ok, row.line()
            mjref.round_data_f32(state)
            checks = metrics.check_solve(model, state, 'solve_newton@validation', TABLE, level='float32',
                                         **{key: actual[key][env] for key in SOLVED})
            yield SpecialtyResult(level, frame, SOLVER, checks, env)
        match = metrics.match_contacts(scene, contacts, actual, 'contact_assemble', TABLE, 'float32', np.float32,
                                       params=True, replay=replay)
        yield SpecialtyResult(level, frame, MATCH, match)


def _randomized_contact_case(size, seed):
    case = randomized_contact_case(size, np.float32, seed)
    source = _source(case, size)
    config = _config(source)
    record = initialize(**source)
    selected = np.ones(size, bool)
    draw, *consumers = step_randomization.extensions(config, material=True)
    draw, extra = _resident_draw(draw, config, record, selected)
    scene = mjref.round_model_f32(mujoco.MjModel.from_xml_string(SCENE))
    trace = iter(randomized_contact_trace(case, 'product'))
    frames, records = [], []
    rows = np.arange(size)
    for index, force in enumerate((0., -2048., 0.)):
        mask = (rows + index) % 5 != 4
        records.append(_expected(source, records[-1] if records else record, mask, mask))
        frames.append(dict(randomize_selected=mask, randomize_apply=mask, geom_material=next(trace)['bounce'].copy(),
                           qfrc_applied=np.full((size, 1), force, np.float32)))
    height = np.resize(np.array([.12495, .13, .0625, .12495, .0625, .13, .0625], np.float32), size)
    inputs = dict(qpos=height[:, None], qvel=np.full((size, 1), -2., np.float32), time=np.zeros(size, np.float32))
    reference = partial(_randomized_contact_reference, scene, config, records)
    expected, _ = reference(dict(**inputs, **frames[0], qacc_warmstart=np.zeros_like(inputs['qvel'])))
    return dict(name=f'slider_{size}', capability=RANDOMIZED_CONTACT_CAPABILITY, source=SCENE, nenv=size, inputs=inputs,
                extensions=(draw, *consumers, *step_contact_material.extensions('product')),
                initial=dict(**config.pack(record), **extra, randomize_selected=selected, randomize_apply=selected),
                segments=ORDER, models={name: MODEL for name in ORDER if gate.registered(name)},
                frames=frames, read_inputs=['qacc_warmstart'], outputs=(*expected, *CONTACT, *SOLVED),
                reference=reference, specialty={MATCH: CONTACT, SOLVER: SOLVED}, score=partial(_randomized_contact_score, scene, records))


def randomized_contact_cases(capability, seed):
    if capability != RANDOMIZED_CONTACT_CAPABILITY:
        raise ValueError(capability)
    yield _randomized_contact_case(129, seed)


@pytest.fixture(scope='module')
def trajectory():
    case = _randomized_contact_case(129, 0)
    sim, _ = gate.warm_up(case)
    sim.reset()
    sim.write(**case['inputs'])
    trace = []
    for index, frame in enumerate(case['frames']):
        sim.write(**frame)
        entry = sim.read(*gate._entry_fields(case))
        sample = gate.measure(sim, case['nenv'], case['segments'])
        order = tuple(step['segment'] for step in sample['plan']['steps'] if step['segment'] in ORDER)
        assert order == ORDER
        extra = ('efc_J', 'efc_D', 'efc_pos', 'efc_margin', 'efc_frictionloss', 'efc_solref', 'efc_solimp',
                 'qvel', 'qpos', 'qacc_warmstart')
        actual = sim.read(*case['outputs'], *extra)
        trace.append(dict(level='3', frame=index, entry=entry, actual=actual))
    return case, trace


@pytest.mark.parametrize('index', range(3))
def test_response(trajectory, index):
    case, trace = trajectory
    sample = trace[index]
    actual = sample['actual']
    expected, rules = case['reference'](sample['entry'])
    gate.compare({key: actual[key] for key in expected}, expected, rules, case['nenv'])
    for score in case['score'](**sample):
        checks = score.result.results if score.source == MATCH else score.result
        assert all(row.ok for row in checks), (score.env, [row.line() for row in checks if not row.ok])


def test_assembled_rows_and_exit(trajectory):
    case, trace = trajectory
    scene, _, records = case['reference'].args
    layout = make_constraint_layout(loader.put_model(scene))
    for sample in trace:
        entry, actual = sample['entry'], sample['actual']
        active = actual['efc_active']
        for name in ('solref', 'solimp'):
            rows = actual['efc_' + name]
            mixed = np.broadcast_to(actual['contact_' + name], rows.shape)
            np.testing.assert_array_equal(rows[active], mixed[active])
        observed = dict(actual, efc_type=np.broadcast_to(layout.efc_type, active.shape),
                        efc_id=np.broadcast_to(layout.efc_id, active.shape))
        contacts, constraints, replay = [], [], []
        for model, state, _ in _replay(scene, records, entry):
            contacts.append(mjref.contacts(model, state))
            constraints.append(mjref.efc(model, state, carried=True))
            replay.append(metrics.replay32_source(model, state.geom_xpos, state.geom_xmat, contacts[-1]))
        match = metrics.match_contacts(scene, contacts, observed, 'contact_assemble', TABLE, 'float32', np.float32,
                                       params=True, replay=replay)
        checks = metrics.match_rows(scene, constraints, contacts, observed, match, 'constraint_assemble', TABLE,
                                    'float32', np.float32, fields=ROWS)
        for row in (*match.results, *checks):
            assert row.ok, row.line()
        velocity = entry['qvel'] + scene.opt.timestep * actual['qacc']
        position = entry['qpos'] + scene.opt.timestep * velocity
        testing.assert_fields(actual, dict(qpos=position, qvel=velocity), 'integrate_euler', dtype=np.float32)
        np.testing.assert_array_equal(actual['qacc_warmstart'], actual['qacc'])
        for key in FIELDS:
            name = 'randomize_' + key
            held = ~entry['randomize_apply']
            assert actual[name][held].tobytes() == entry[name][held].tobytes()


def test_events(trajectory):
    _, trace = trajectory
    active = np.stack([sample['actual']['ncon'] for sample in trace], axis=1)
    for path in ((1, 1, 1), (0, 1, 1), (1, 0, 1)):
        assert np.any(np.all(active == path, axis=1)), path
    initial = trace[0]['actual']
    assert not np.array_equal(initial['contact_friction'][0], initial['contact_friction'][3])
    assert initial['qacc'][0] != initial['qacc'][3]


@pytest.mark.parametrize('field', ['randomize_geom_solref', 'restitution_target', 'efc_aref'])
def test_reject_late_update(trajectory, field):
    case, trace = trajectory
    old, current = trace[:2]
    expected, rules = case['reference'](current['entry'])
    wrong = current['actual'][field].copy()
    wrong[2] = old['actual'][field][2]
    with pytest.raises(ValueError, match=field):
        gate.compare({field: wrong}, {field: expected[field]}, {field: rules[field]}, case['nenv'])


@pytest.mark.parametrize('field', ['contact_friction', 'contact_solimp', 'qacc'])
def test_reject_wrong_source(trajectory, field):
    case, trace = trajectory
    sample = trace[1]
    actual = dict(sample['actual'])
    actual[field] = actual[field].copy()
    if field == 'contact_friction':
        actual[field][2] = trace[0]['actual'][field][2]
    else:
        actual[field][128] = actual[field][2]
    scores = list(case['score'](**dict(sample, actual=actual)))
    results = scores[128].result if field == 'qacc' else scores[-1].result.results
    assert any(not row.ok and row.field.endswith(field) for row in results)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('size', [1, 7])
def test_compacted_ties(dtype, size):
    for scene, frame, observed in _trace(size, dtype, 517, alternate=dtype == np.float32):
        check_frame(scene, frame, **observed)
