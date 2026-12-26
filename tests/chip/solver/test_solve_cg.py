"""Exercise the production CG plan on trn2 with prior committed history at round zero.

Mixed stopping in the production CG schedule on Trainium.

Exercise public USD steps and replay their solver entrances in MuJoCo.
"""

import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
from statistics import median
from typing import NamedTuple
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from tests.chip.solver.test_cg_signed_direction import digest
from tests.support.segment_chip_measure import harness_path
from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from tests.support.cases.cg_chip_reference import PHYSICAL, TOLS
from tests.scenarios import test_cg_stop_fixture as cg_stop_fixture_test
from neuron_sim.runtime import plan
from tests.solver.cg.test_solve_cg_resident_plan import problem as solve_cg_problem
from tests.support import segment_chip_measure as chip_measure
from neuron_sim.runtime import launcher, layout_constraint
from neuron_sim.io.usd.usd_step_extension import compile_usd, load_usd
from tests.io.usd.test_usd_step_extension_behaviour import BASE, GUIDE, LIMITED, SLIDER, STATE, XML as SOLVE_CG_USD_RESIDENT_XML, _compare, _stack
from tests.runtime.test_layout_constraint_cases import CG, metrics, mjref
from tests.support.extension_case_runner import measure as solve_cg_usd_resident_measure, warm_up

pytestmark = pytest.mark.chip

HISTORY = ('gradold', 'Mgradold', 'searchold')
KEY = 'solve_cg@training'
XML = '''<mujoco><option solver="CG" iterations="2" ls_iterations="4" tolerance="0" gravity="0 0 0"/>
  <default><geom size=".1" contype="0" conaffinity="0"/></default><worldbody>
    <body><joint name="a" type="slide"/><geom mass="2"/></body>
    <body><joint name="b" type="slide"/><geom mass="1"/></body>
  </worldbody><equality><joint joint1="a" solimp=".5 .5 .01"/>
    <joint joint1="b" solimp=".8 .8 .01"/></equality></mujoco>'''


def chip(model, leaf, inputs, valid, log, label):
    from neuron_sim.runtime import device as _device
    state = _device.DeviceData(128, np.float32, {}, {}, {})
    for name, value in inputs.items():
        state.fields[name] = (value.shape[1:], value.dtype)
        state.tensors[name] = [_device._upload_batch(value, name, None)]
    for name in leaf.output_names:
        if name not in inputs:
            integer = name in ('entry_active', 'solver_niter', 'committed', 'next_active')
            width = 1 if integer or name in ('gauss', 'cost', 'alpha', 'improvement') else model.nv
            state.fields[name] = ((1, width, 1), np.dtype(np.int32 if integer else np.float32))
            state.tensors[name] = [None]
    launches = []
    _device._launch(model, state, leaf, launches)
    event, = launches
    assert event['executed'] == 'chip' and event['kernel'] == leaf.segment and event['seconds'] > 0
    assert state.written == set(leaf.output_names)
    log.append(dict(stage=label, valid=valid, **event))
    outputs = {name: _device.read_field(state, name) for name in leaf.output_names}
    assert all(np.isfinite(value).all() for value in outputs.values())
    return outputs


def cg_initial_history_execute(model, data, log, prior=None, label='prior'):
    from neuron_sim.solver.cg.solve_cg import kernel as solve_cg
    batches = []

    def launch(leaf, *args):
        inputs = dict(zip(leaf.input_names, args, strict=True))
        if leaf.segment == 'cg_start':
            batches.append([])
        batch = len(batches) - 1
        trace = batches[batch]
        step = len(trace)
        valid = min(128, data.nenv - batch * 128)
        if step:
            assert leaf.segment == 'cg_iteration'
            np.testing.assert_array_equal(inputs['rounds'], step - 1)
            for name in HISTORY:
                if step == 1:
                    np.testing.assert_array_equal(inputs[name], 0)
                    if prior is not None:
                        inputs[name] = prior[batch][-1][name]
                else:
                    np.testing.assert_array_equal(inputs[name], trace[1][name])
        result = chip(model, leaf, inputs, valid, log, f'{label}:{step}')
        trace.append(result)
        if step:
            np.testing.assert_array_equal(result['committed'], 1)
            np.testing.assert_array_equal(result['gradold'], inputs['grad'])
            np.testing.assert_array_equal(result['searchold'], result['direction'])
            if prior is not None:
                fault = dict(inputs, rounds=np.full_like(inputs['rounds'], 2 - step))
                bad = chip(model, leaf, fault, valid, log, 'inherit' if step == 1 else 'clear')
                result['wrong'] = bad['direction']
        return tuple(result[name] for name in leaf.output_names)

    output = solve_cg.build(model).run(data, launch)
    np.testing.assert_array_equal(output.solver_niter, 2)
    return batches


def unpack(batches, size):
    return [{name: np.concatenate([batch[step][name] for batch in batches])[:size].reshape(size, -1)
             for name in batches[0][step]} for step in range(3)]


def score(mjm, source, table, stages, warm):
    start, first, second = stages
    errors = {}
    rejected = [[], []]
    for env in range(len(warm)):
        point = start['qacc'][env]
        previous = (None, None, None, 0.)
        for step, current in enumerate((first, second)):
            args = (mjm, source, point, *previous, KEY, table, 'kernel')
            direction = current['direction'][env]
            grad, pre = current['gradold'][env], current['Mgradold'][env]
            checks = metrics.check_cg_direction(*args, search=direction, grad=grad, Mgrad=pre)
            assert {row.field for row in checks} == {'cg:grad', 'cg:Mgrad', 'cg:search'}
            wrong, = metrics.check_cg_direction(*args, search=current['wrong'][env])
            assert wrong.field == 'cg:search' and np.isfinite(wrong.err)
            if not wrong.ok:
                rejected[step].append(env)
            base = stages[step]['qacc'][env]
            alpha = current['alpha'][env, 0]
            assert alpha > 0
            checks += metrics.check_line_search(mjm, source, base, direction, alpha,
                                                current['improvement'][env, 0], KEY, table, 'kernel')
            checks += metrics.check_line_update(mjm, source, base, direction, alpha, qacc=current['qacc'][env],
                                                Ma=current['Ma'][env], Jaref=current['Jaref'][env],
                                                Ma0=stages[step]['Ma'][env], Jaref0=stages[step]['Jaref'][env])
            for row in checks:
                assert row.ok, (step, env, row.line())
                errors[row.field] = max(errors.get(row.field, 0.), float(row.err / row.tol))
            previous = (direction, grad, pre, alpha)
    np.testing.assert_array_equal(first['direction'], -first['Mgradold'])
    np.testing.assert_array_equal(second['wrong'], -second['Mgradold'])
    return dict(max_ratio=errors, inherit=len(rejected[0]), clear=len(rejected[1]),
                inherit_warm=int(warm[rejected[0]].sum()))


@harness_path()
def measure():
    from neuron_sim.runtime import device as _device
    mjm = mujoco.MjModel.from_xml_string(XML)
    source = mujoco.MjData(mjm)
    source.qfrc_applied[:] = (4, 2)
    mujoco.mj_forward(mjm, source)
    model = loader.put_model(mjm).cast(np.float32)
    table = metrics.Tolerances.load()
    size = 129
    data = loader.put_data(mjm, [source] * size, model, np.float32)
    np.testing.assert_array_equal(data.qacc_smooth, 2.)
    np.testing.assert_array_equal(data.efc_D[0], [2., 4.])
    candidate = np.resize(np.array([[1.5, .5], [4., 6.], [1.75, .25]], np.float32), (size, 2))
    data = data.replace(qacc_warmstart=candidate)

    def cost(point):
        return ((point - data.qacc_smooth)**2 * source.M + point**2 * source.efc_D).sum(axis=1)

    warm = cost(candidate) <= cost(data.qacc_smooth)
    expected = np.where(warm[:, None], candidate, data.qacc_smooth)
    single = loader.put_data(mjm, [source], model, np.float32).replace(qacc_warmstart=candidate[:1])
    clean_log = []
    clean = unpack(cg_initial_history_execute(model, single, clean_log, label='clean'), 1)
    paths = []
    for seed in ([.625, .125], [.5, 0.]):
        launches = []
        old = cg_initial_history_execute(model, data.replace(qacc_warmstart=np.full_like(candidate, seed)), launches)
        initial, _, history = unpack(old, size)
        np.testing.assert_array_equal(initial['qacc'], np.full_like(candidate, seed))
        stages = unpack(cg_initial_history_execute(model, data, launches, old, 'rerun'), size)
        np.testing.assert_array_equal(stages[0]['qacc'], expected, strict=True)
        checks = score(mjm, source, table, stages, warm)
        for step in (1, 2):
            for name in (*HISTORY, 'alpha', 'qacc'):
                np.testing.assert_array_equal(clean[step][name], stages[step][name][:1])
        paths.append(dict(seed=seed, launches=launches, prior={name: digest(history[name]) for name in HISTORY},
                          start=digest(stages[0]['qacc']), checks=checks,
                          rounds=[{name: digest(stage[name]) for name in (*HISTORY, 'alpha', 'qacc')}
                                  for stage in stages[1:]]))
    return dict(target='trn2', core=_device._CORE, size=size, warm=int(warm.sum()), clean=clean_log, paths=paths)


@pytest.fixture(scope='module')
def record():
    return measure()


def test_mixed_starts(record):
    left, right = record['paths']
    assert 0 < record['warm'] < record['size']
    assert left['start'] == right['start']


@pytest.mark.parametrize('name', HISTORY)
def test_fresh_history(record, name):
    left, right = record['paths']
    assert left['prior'][name] != right['prior'][name]
    assert left['rounds'][0][name] == right['rounds'][0][name]


def test_reject_inheritance(record):
    for path in record['paths']:
        checks = path['checks']
        assert checks['inherit_warm'] == record['warm']
        assert checks['inherit'] == record['size']


def test_reject_restart(record):
    left, right = record['paths']
    assert left['rounds'] == right['rounds']
    for path in record['paths']:
        assert path['checks']['clear'] == record['size']


CG_STOPPED_LANES_KEY = 'solve_cg@validation'
HELD = (*PHYSICAL, 'Ma', 'Jaref', 'grad', 'gradold', 'Mgradold', 'searchold', 'cost', 'gauss')


class Trace(NamedTuple):
    mjm: mujoco.MjModel
    sources: list
    slots: list
    order: np.ndarray
    start: dict
    steps: list
    final: object
    records: list


def problem(name):
    if name == 'constraints':
        batch = cg_stop_fixture_test.build()
        mjm, sources = batch.model, batch.inputs
    else:
        mjm = mujoco.MjModel.from_xml_string('''<mujoco>
          <option solver="CG" iterations="4" ls_iterations="5" tolerance="0.0001"/>
          <worldbody><body><joint name="base" type="slide" axis="1 0 0"/><geom size=".1" mass="3"/>
            <body pos="0 0 1"><joint name="tip" type="slide" axis="1 0 0"/><geom size=".1" mass="1"/></body>
          </body></worldbody><equality><joint joint1="base" solimp=".5 .5 .01"/>
          <joint joint1="tip" solimp=".5 .5 .01"/></equality></mujoco>''')
        mjm.opt.disableflags |= cg_stop_fixture_test.DISABLED
        inputs = [mujoco.MjData(mjm) for _ in range(2)]
        inputs[0].qfrc_applied[:] = (6, 3)
        inputs[1].qfrc_applied[:] = (4, 1)
        sources = testing.staged(mjm, inputs, 'mj_fwdPosition', 'mj_fwdVelocity', 'mj_fwdActuation',
                                 'mj_fwdAcceleration')
        mass = np.empty((2, 2))
        mujoco.mj_fullM(mjm, sources[0], mass)
        assert mass[0, 1] != 0
    for source in sources:
        mjref.round_data_f32(source)
    return mjref.round_model_f32(mjm), sources


def execute(model, data):
    from neuron_sim.runtime import device as _device
    from neuron_sim.solver.cg.solve_cg import kernel as solve_cg
    cg_plan = solve_cg.build(model)
    batches = []
    resident = {}

    def launch(leaf, *args):
        if leaf.segment == 'cg_start':
            resident.clear()
            batches.append([])
        state = _device.DeviceData(128, np.float32, {}, {}, {})
        for name, value in zip(leaf.input_names, args, strict=True):
            if id(value) not in resident:
                resident[id(value)] = value, _device._upload_batch(value.reshape(128, -1), name, None)
            state.tensors[name] = [resident[id(value)][1]]
        for name in leaf.output_names:
            size = 1
            if name in ('qacc', 'qfrc_constraint', 'grad', 'gradold', 'Mgradold', 'searchold', 'direction',
                        'Ma', 'history', 'qLDiagInv'):
                size = model.nv
            elif name in ('efc_force', 'Jaref'):
                size = data.efc_active.shape[1]
            elif name == 'qLD':
                size = model.nC
            elif name == 'overflow_count':
                size = data.overflow_count.shape[1]
            integer = name in ('entry_active', 'committed', 'next_active', 'rounds', 'solver_niter',
                               'flags', 'overflow_count')
            state.fields[name] = ((size,), np.dtype(np.int32 if integer else np.float32))
            state.tensors.setdefault(name, [None])
        launches = []
        _device._launch(model, state, leaf, launches)
        record, = launches
        assert record['executed'] == 'chip' and record['kernel'] == leaf.segment and record['seconds'] > 0
        result = {name: _device.read_field(state, name) for name in leaf.output_names}
        for name, value in result.items():
            resident[id(value)] = value, state.tensors[name][0]
        batches[-1].append((record, result))
        return tuple(result.values())

    final = cg_plan.run(data, launch)
    return final, batches


def collect(name):
    mjm, sources = problem(name)
    model = loader.put_model(mjm).cast(np.float32)
    order = np.arange(2) if name == 'constraints' else (np.arange(131) + 1) % 2
    data = loader.put_data(mjm, [sources[index] for index in order], model, np.float32)
    layout = layout_constraint.make_constraint_layout(model)
    slots = [layout_constraint._destinations(mjm, source, model, layout) for source in sources]
    final, batches = execute(model, data)
    frames = []
    records = []
    for group in zip(*batches, strict=True):
        records.append([record for record, _ in group])
        frame = {key: np.concatenate([state[key] for _, state in group])[:len(order)] for key in group[0][1]}
        assert all(np.isfinite(value).all() for value in frame.values())
        frames.append(frame)
    assert [row[0]['kernel'] for row in records] == ['cg_start', *['cg_iteration'] * mjm.opt.iterations,
                                                    'cg_diagnostics']
    start, *steps, diagnostics = frames
    np.testing.assert_array_equal(start['qacc'], data.qacc_smooth)
    assert np.all(start['entry_active'] == 1)
    for key in ('flags', 'overflow_count'):
        np.testing.assert_array_equal(diagnostics[key], getattr(final, key).reshape(len(order), -1))
    for key in PHYSICAL:
        np.testing.assert_array_equal(getattr(final, key), steps[-1][key], strict=True)
    assert not final.efc_force[~data.efc_active].any()
    for index, rows in enumerate(slots):
        envs = np.flatnonzero(order == index)
        np.testing.assert_array_equal(np.flatnonzero(data.efc_active[envs[0]]), np.sort(rows))
        for frame in frames:
            for key, value in frame.items():
                np.testing.assert_array_equal(value[envs], np.broadcast_to(value[envs[0]], value[envs].shape),
                                              err_msg=key)
    return Trace(mjm, sources, slots, order, start, steps, final, records)


def transition(previous, current, active):
    committed = current['committed'][:, 0]
    np.testing.assert_array_equal(committed, current['alpha'][:, 0] != 0)
    np.testing.assert_array_equal(committed, active, err_msg='nonzero steps on active lanes only')
    changed = np.any(previous['qacc'] != current['qacc'], axis=1)
    np.testing.assert_array_equal(changed, committed, err_msg='adopted displacement')
    for key in HELD:
        old = previous[key] if key in previous else previous['history']
        np.testing.assert_array_equal(current[key][~changed], old[~changed], err_msg=key)
    np.testing.assert_array_equal(current['gradold'][changed], previous['grad'][changed])
    np.testing.assert_array_equal(current['searchold'][changed], current['direction'][changed])


def check_masks(run):
    mjm, sources, _, order, previous, steps, _, _ = run
    mass = np.empty((mjm.nv, mjm.nv))
    traces = []
    for source in sources:
        mujoco.mj_fullM(mjm, source, mass)
        traces.append(np.trace(mass))
    threshold = np.asarray(traces)[order] * mjm.opt.tolerance
    active = previous['entry_active'][:, 0].astype(bool)
    mixed = []
    for number, current in enumerate(steps, 1):
        transition(previous, current, active)
        committed = current['committed'][:, 0].astype(bool)
        if (~active).any() and committed.any():
            mixed.append(number)
        gain = current['improvement'][:, 0]
        stopped = (np.linalg.norm(current['grad'], axis=1) < threshold) | ((gain > 0) & (gain < threshold))
        active = committed & ~stopped & (number < mjm.opt.iterations)
        np.testing.assert_array_equal(current['next_active'][:, 0], active)
        previous = current
    assert mixed
    return mixed


def cg_stopped_lanes_score(run, name):
    mjm, sources, slots, order, start, steps, final, _ = run
    tols = TOLS.for_model(name)
    errors = {}

    def check(rows, count):
        assert len(rows) == count
        for row in rows:
            assert row.ok, (env, number, row.line())
            errors[row.field] = max(errors.get(row.field, 0.), float(row.err / row.tol))

    for env, index in enumerate(order):
        source = sources[index]
        rows = slots[index]
        previous = start
        for number, current in enumerate(steps, 1):
            if not current['committed'][env, 0]:
                break
            qacc = previous['qacc'][env]
            search = current['direction'][env]
            alpha = current['alpha'][env, 0]
            initial = dict(Ma0=previous['Ma'][env], Jaref0=previous['Jaref'][env, rows])
            if number == 1:
                check(metrics.check_cg_direction(mjm, source, qacc, None, None, None, 0., CG_STOPPED_LANES_KEY, tols,
                                                 'kernel', search=search, grad=previous['grad'][env],
                                                 Mgrad=current['Mgradold'][env]), 3)
            check(metrics.check_line_search(mjm, source, qacc, search, alpha, current['improvement'][env, 0],
                                            CG_STOPPED_LANES_KEY, tols, 'kernel'), 2)
            check(metrics.check_line_update(mjm, source, qacc, search, alpha, qacc=current['qacc'][env],
                                            Ma=current['Ma'][env], Jaref=current['Jaref'][env, rows], **initial), 3)
            outputs = dict(grad=current['grad'][env])
            if number < len(steps):
                following = steps[number]
                outputs['search'] = following['direction'][env]
                if following['committed'][env, 0]:
                    outputs['Mgrad'] = following['Mgradold'][env]
            check(metrics.check_cg_direction(mjm, source, qacc, search, previous['grad'][env],
                                             current['Mgradold'][env], alpha, CG_STOPPED_LANES_KEY, tols, 'kernel',
                                             **initial, **outputs), len(outputs))
            previous = current
        for key in PHYSICAL:
            np.testing.assert_array_equal(getattr(final, key)[env], previous[key][env])
        check(metrics.check_solve(mjm, source, CG_STOPPED_LANES_KEY, tols, 'kernel', qacc=final.qacc[env],
                                  efc_force=final.efc_force[env, rows], qfrc_constraint=final.qfrc_constraint[env]), 3)
    return errors


def cg_stopped_lanes_record(run, name, errors):
    from neuron_sim.runtime import device as _device
    representatives = [int(np.flatnonzero(run.order == index)[0]) for index in range(len(run.sources))]
    rounds = []
    for frame in run.steps:
        record = {key: frame[key][representatives, 0].tolist()
                  for key in ('committed', 'next_active', 'alpha', 'improvement')}
        for key in ('qacc', 'direction'):
            record[key] = frame[key][representatives].tolist()
        for key in ('searchold', 'grad', 'efc_force', 'qfrc_constraint'):
            record[key] = [hashlib.sha256(frame[key][env]).hexdigest() for env in representatives]
        rounds.append(record)
    kernels = {row[0]['kernel']: dict(instructions=row[0]['instructions'], sbuf_peak=row[0]['sbuf_peak'])
               for row in run.records}
    return dict(name=name, target='trn2', core=_device._CORE, dtype='float32', order=run.order.tolist(),
                representatives=representatives, tolerance=run.mjm.opt.tolerance, kernels=kernels,
                launch_order=[row[0]['kernel'] for row in run.records],
                seconds=[[record['seconds'] for record in row] for row in run.records],
                mixed_rounds=check_masks(run), max_error_over_tolerance=errors,
                digest='searchold, grad, efc_force, qfrc_constraint: SHA-256 per float32 row in source order',
                rounds=rounds,
                final={key: getattr(run.final, key)[representatives].tolist() for key in PHYSICAL})


@pytest.fixture(scope='module', params=['small', 'constraints'])
def case(request):
    return request.param, collect(request.param)


def test_stopped_and_continuing(case):
    name, run = case
    mixed = check_masks(run)
    if name == 'small':
        assert len(run.order) > 128 and run.order[127] != run.order[128]
        assert any(frame['committed'][127, 0] == 0 and frame['committed'][128, 0] == 1
                   for frame in (run.steps[number - 1] for number in mixed))


@pytest.fixture(scope='module')
def errors(case):
    name, run = case
    return cg_stopped_lanes_score(run, name)


def test_direction_and_writeback(errors):
    assert {'cg:search', 'cg:grad', 'cg:Mgrad', *(f'solve:{key}' for key in PHYSICAL)} <= errors.keys()


@pytest.mark.parametrize('fault', ['overwrite_stopped', 'freeze_continuing'])
def test_reject_corruption(case, fault):
    _, run = case
    number = check_masks(run)[0]
    previous, current = run.steps[number - 2:number]
    active = previous['next_active'][:, 0].astype(bool)
    stopped = 127 if len(active) > 128 else np.flatnonzero(~active)[0]
    continuing = 128 if len(active) > 128 else np.flatnonzero(current['committed'][:, 0])[0]
    assert not active[stopped] and active[continuing]
    wrong = {key: value.copy() for key, value in current.items()}
    for key in PHYSICAL:
        if fault == 'overwrite_stopped':
            wrong[key][stopped] = current[key][continuing]
        else:
            wrong[key][continuing] = previous[key][continuing]
    with pytest.raises(AssertionError, match='adopted displacement'):
        transition(previous, wrong, active)


@pytest.mark.parametrize('key', ['efc_force', 'qfrc_constraint', 'searchold'])
def test_stopped_state_independent_of_qacc(case, key):
    _, run = case
    number = check_masks(run)[0]
    previous, current = run.steps[number - 2:number]
    active = previous['next_active'][:, 0].astype(bool)
    wrong = current[key].copy()
    wrong[~active] = current[key][np.flatnonzero(active)[0]]
    with pytest.raises(AssertionError, match=key):
        transition(previous, {**current, key: wrong}, active)


MODES = {'validation': (100, 1e-8), 'training': (8, 0.)}
SIZES = (128, 1024)
ENGINES = {'DVE': 'Vector', 'PE': 'Tensor', 'Activation': 'Scalar', 'Pool': 'GpSimd', 'DMA': 'DMA', 'ALL': 'Control'}


def inputs(mode):
    budget, tolerance = MODES[mode]
    _, _, model, data = solve_cg_problem(max(SIZES), budget, mode)
    return replace(model, opt=replace(model.opt, tolerance=tolerance)), data


def batch(data, count):
    return data.replace(nenv=count, **{key: value[:count] for key, value in vars(data).items()
                                       if isinstance(value, np.ndarray)})


def identical(expected, got):
    from neuron_sim.solver.cg.solve_cg import kernel as solve_cg
    for key in solve_cg.BINDING.writes:
        assert np.isfinite(got[key]).all(), key
        assert expected[key].dtype == got[key].dtype and expected[key].shape == got[key].shape
        assert expected[key].tobytes() == got[key].tobytes(), key


def run(model, data, loop, benchmark=False):
    from neuron_sim.runtime import conv as _conv, device as _device
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.solver.cg.solve_cg import kernel as solve_cg
    schedule = solve_cg.build_loop_resident(model) if loop else solve_cg.build_resident(model)
    batches = data.nenv // 128
    expected = Counter(step.target.segment for step in schedule.steps)
    samples = defaultdict(list)
    totals = []
    first = None
    with patch.object(solve_cg, 'build_resident', return_value=schedule):
        for repeat in range(2):
            view = _testing.resident_view(model, data)
            launcher.run_segment(model, view._data, 'solve_cg', device='trn')
            log = launcher.last_run()
            assert log['execution'] == 'chip'
            assert Counter(item['kernel'] for item in log['launches']) == {
                key: count * batches for key, count in expected.items()}
            for item in log['launches']:
                assert item['executed'] == 'chip' and item['seconds'] > 0
            got = view.read(*solve_cg.BINDING.writes)
            if repeat:
                identical(first, got)
            else:
                first = got
        for step in schedule.steps:
            kernel = step.target
            assert 0 < kernel.sbuf_allocated <= kernel.sbuf_peak <= _conv.CAPACITY, kernel.segment
        if benchmark:
            for _ in range(1000 // batches):
                _, info = _device.run_segment(model, view._data, 'solve_cg')
                assert info['bytes_in'] == 0
                totals.append(sum(event['seconds'] for event in info['launches']) * 1e6)
                for event in info['launches']:
                    samples[event['kernel']].append(event['seconds'] * 1e6)
    if not benchmark:
        return first
    assert all(len(samples[key]) >= 1000 for key in expected)
    return first, dict(launch_us={key: median(values[:1000]) for key, values in samples.items()},
                       launches_per_step=sum(expected.values()) * batches, step_us=median(totals),
                       env_step_us=median(totals) / data.nenv, steps=len(totals))


@pytest.fixture(scope='module', params=MODES)
def scene(request):
    return inputs(request.param)


@pytest.mark.parametrize('count', SIZES)
def test_device_loop(scene, count):
    model, full = scene
    data = batch(full, count)
    repeated = run(model, data, False)
    loop = run(model, data, True)
    identical(repeated, loop)
    counts = loop['solver_niter']
    assert counts.min() == 0 < counts.max() <= model.opt.iterations
    frozen = counts == 0
    initial = data.qacc_smooth.copy()
    initial[::6] = data.qacc_warmstart[::6]
    np.testing.assert_array_equal(loop['qacc'][frozen], initial[frozen])


def test_missing_rounds(scene):
    from neuron_sim.solver.cg.solve_cg import kernel as solve_cg
    model, full = scene
    data = batch(full, 128)
    expected = run(model, data, False)
    assert expected['solver_niter'].max() > 1
    single = solve_cg.build_resident(model).steps[1].target
    with patch.object(solve_cg, '_loop_kernel', return_value=single):
        broken = run(replace(model), data, True)
    with pytest.raises(AssertionError, match='qacc'):
        identical(expected, broken)


def loop_summary(mode, timings):
    runs = {}
    for count, strategies in timings.items():
        loop = strategies['loop']
        runs[str(count)] = dict(launches_per_step=loop['launches_per_step'],
                                launches=loop['steps'] * loop['launches_per_step'],
                                median_step_us=loop['step_us'], fixed_us=loop['fixed_us'],
                                fixed_fraction=loop['fixed_fraction'], us_per_env_step=loop['env_step_us'])
    return dict(mode=mode, strategy='loop', runs=runs)


def kernel_summary(timings):
    kernels = {'solve_cg@' + mode: loop_summary(mode, timings[mode]) for mode in MODES}
    kernels['solve_cg'] = kernels['solve_cg@validation']
    return kernels


def configuration_measurements(report):
    return {key: dict(report, chip={key: models}, cases=[case for case in report['cases'] if case['key'] == key])
            for key, models in report['chip'].items()}


def solve_cg_measure():
    from neuron_sim.runtime import device as _device
    compile_neff = _device._compile_neff
    resources, timings = {}, {}

    def observe(kernel, folder):
        result = compile_neff(kernel, folder)
        if kernel.segment.startswith('cg_'):
            path, = Path(folder, 'sg00').glob('bir_debug.*after-coloring_allocator_sb*.json')
            function, = json.loads(path.read_text())['functions']
            counts = Counter(ins['engine'] for block in function['blocks'] for ins in block['instructions'])
            assert counts.keys() <= ENGINES.keys()
            stats[kernel.segment] = dict(sbuf_allocated=kernel.sbuf_allocated, sbuf_peak=kernel.sbuf_peak,
                                         instructions={name: counts[key] for key, name in ENGINES.items()})
        return result

    for mode in MODES:
        model, full = inputs(mode)
        stats = resources[mode] = {}
        timings[mode] = {}
        with patch.object(_device, '_compile_neff', observe):
            for count in SIZES:
                data = batch(full, count)
                state = _device.upload(model, data)
                empty = plan.Step('copy', 'time <- time', 'integrate', 'benchmark')
                _device.run_segment(model, state, empty)
                baseline = [event['seconds'] * 1e6 for _ in range(1000 // (count // 128))
                            for event in _device.run_segment(model, state, empty)[1]['launches']]
                assert len(baseline) == 1000
                repeated, regular = run(model, data, False, True)
                loop, rolled = run(model, data, True, True)
                identical(repeated, loop)
                for row in (regular, rolled):
                    row['fixed_us'] = median(baseline)
                    row['fixed_fraction'] = median(baseline) * row['launches_per_step'] / row['step_us']
                timings[mode][count] = dict(repeat=regular, loop=rolled,
                                            niter=dict(Counter(map(int, loop['solver_niter']))))
    measurement = chip_measure.measure('solve_cg', ['quadratic_frictionloss'], 128, 0)
    return dict(target='trn2', kernels=kernel_summary(timings),
                samples=1000, model='USD LIMITED, six interleaved initial states', device='trn2', G=1,
                instructions='static post-allocation BIR; loop body counted once',
                fixed='median blocking time <- time per physical launch; fraction is an estimate',
                resources=resources, timings=timings, measurements=configuration_measurements(measurement))


SLIDE = SLIDER[:-1] + ' float physics:lowerLimit = 1 float physics:upperLimit = 40 }'
INPUTS = (*STATE, 'qacc_warmstart')
OUTPUTS = (*INPUTS, 'qacc', 'qfrc_constraint', 'efc_active', 'efc_force', 'flags', 'overflow_count')
REQUIRED = ('solve_cg', 'cg_start', 'cg_iteration', 'cg_diagnostics')


def scan(model, count):
    rng = np.random.default_rng(1208)
    qpos = np.empty((count, model.nq), np.float32)
    qvel = np.empty_like(qpos)
    for axis, limits in enumerate(model.jnt_range):
        order = rng.permutation(count)
        side = order % 2
        offsets = np.linspace(-.012, .012, count // 4)[order // 4]
        qpos[:, axis] = limits[side] + offsets
        qvel[:, axis] = np.where(order % 4 < 2, -1., 1.) * rng.uniform(.01, .12, count)
        for bound in limits:
            near = qpos[np.abs(qpos[:, axis] - bound) < .013, axis]
            assert np.unique(near).size >= 20 and near.min() < bound < near.max()
    return dict(qpos=qpos, qvel=qvel)


def boundary(sim):
    report = sim.accounting()
    return {**report['copies'], **{key: report['totals'][key] for key in ('bytes_in', 'bytes_out')}}


def capture(sim, count, cold=False):
    from neuron_sim.solver.cg.solve_cg import kernel as solve_cg
    run_plan = launcher.last_run() if cold else solve_cg_usd_resident_measure(sim, count, REQUIRED)['plan']
    assert run_plan['execution'] == 'chip' and not sim.accounting()['host_segments']
    step, = (step for step in run_plan['steps'] if step['segment'] == 'solve_cg')
    launches = step['launches']
    names = Counter(item['kernel'] for item in launches)
    batches = count // 128
    assert names == dict(cg_start=batches, cg_iteration=batches * sim._model.opt.iterations, cg_diagnostics=batches)
    assert all(item['executed'] == 'chip' for item in launches)
    before = boundary(sim)
    if not cold:
        assert not any(before.values())
    got = sim.read(*OUTPUTS)
    after = boundary(sim)
    assert after['bytes_out'] > before['bytes_out'] and after['bytes_in'] == before['bytes_in']
    record = dict(cold=cold, step=before, read={key: after[key] - before[key] for key in before},
                  chip_launches=sim.accounting()['device_segments'], cg_launches=names,
                  cg_seconds=sum(item['seconds'] for item in launches))
    if cold:
        record['leaves'] = {item['kernel']: {key: item[key] for key in ('instructions', 'sbuf_peak')}
                            for item in launches}
        for leaf in solve_cg.build_resident(sim._model).steps:
            allocated = leaf.target.sbuf_allocated
            assert 0 < allocated <= 212984
            record['leaves'][leaf.target.segment]['sbuf_allocated'] = allocated
    return got, record


@pytest.fixture(scope='module', params=[('guide', 128), ('slider', 1024), ('slider', 128), ('guide', 1024)])
def trajectories(request):
    name, count = request.param
    guide = name == 'guide'
    scene = BASE + (LIMITED if guide else SLIDE)
    joints = GUIDE if guide else '<joint type="slide" axis="0 0 1" range=".01 .4"/>'
    ref = mujoco.MjModel.from_xml_string(SOLVE_CG_USD_RESIDENT_XML.format(joints))
    measurement = dict(model=name, nenv=count, seed=1208, frames=[])
    if guide:
        sim = load_usd(scene, count, 'trn')
        sim.step()
    else:
        sim, measurement['warm_up'] = warm_up(dict(source=compile_usd(scene), nenv=count,
                                                   inputs={'qpos': np.zeros((count, 1), np.float32)}))
    frames = []
    layout = layout_constraint.make_constraint_layout(sim._model)
    for mixed in (False, True):
        if mixed:
            before = boundary(sim)
            sim.reset(**scan(ref, count))
            measurement['reset'] = {key: value - before[key] for key, value in boundary(sim).items()}
            assert measurement['reset']['bytes_in'] > 0
            before = boundary(sim)
            entrance = sim.read(*INPUTS)
            measurement['entrance_read'] = {key: value - before[key] for key, value in boundary(sim).items()}
        else:
            entrance = _stack([mujoco.MjData(ref)] * count, INPUTS)
        states = [mujoco.MjData(ref) for _ in range(count)]
        for lane, state in enumerate(states):
            for key in INPUTS:
                setattr(state, key, entrance[key][lane])
        for index in range(3):
            got, record = capture(sim, count, not mixed and not index)
            measurement['frames'].append(record)
            for state in states:
                mujoco.mj_step(ref, state)
            expected = _stack(states, (*INPUTS, 'qacc', 'qfrc_constraint'))
            expected['efc_force'] = np.zeros(got['efc_force'].shape)
            for lane, state in enumerate(states):
                slots = layout_constraint._destinations(ref, state, sim._model, layout)
                expected['efc_force'][lane, slots] = state.efc_force
            frames.append((entrance, got, expected))
            entrance = {key: got[key] for key in INPUTS}
    return sim._model, ref, frames


@pytest.mark.parametrize('frame', range(6))
def test_public_step(trajectories, frame):
    model, ref, frames = trajectories
    entrance, got, expected = frames[frame]
    _compare(got, {key: expected[key] for key in STATE}, 'step', 'float32')
    _compare(got, {key: expected[key] for key in ('qacc', 'qfrc_constraint', 'efc_force')}, 'forward', 'float32')
    _compare({'qacc': got['qacc_warmstart']}, {'qacc': expected['qacc_warmstart']}, 'forward', 'float32')
    np.testing.assert_array_equal(got['qacc'], got['qacc_warmstart'])
    np.testing.assert_array_equal(got['flags'], 0)
    np.testing.assert_array_equal(got['overflow_count'], 0)
    if frame == 3:
        assert got['efc_active'].any(axis=0).all() and (~got['efc_active'].astype(bool)).all(axis=1).any()
    layout = layout_constraint.make_constraint_layout(model)
    tols = metrics.Tolerances.load()
    replay = mujoco.MjData(ref)
    count = len(got['qpos'])
    if frame < 3:
        for values in (*entrance.values(), *got.values()):
            np.testing.assert_array_equal(values, np.broadcast_to(values[0], values.shape))
        count = 1
    worst = 0.
    for lane in range(count):
        mujoco.mj_resetData(ref, replay)
        for key in INPUTS:
            setattr(replay, key, entrance[key][lane])
        mujoco.mj_step1(ref, replay)
        mujoco.mj_fwdActuation(ref, replay)
        mujoco.mj_fwdAcceleration(ref, replay)
        slots = layout_constraint._destinations(ref, replay, model, layout)
        active = got['efc_active'][lane].astype(bool)
        np.testing.assert_array_equal(np.flatnonzero(active), np.sort(slots))
        force = got['efc_force'][lane]
        np.testing.assert_array_equal(force[~active], 0.)
        mjref.scrub(replay, CG.scrub)
        checks = metrics.check_solve(ref, replay, 'solve_cg@validation', tols, qacc=got['qacc'][lane],
                                     efc_force=force[slots], qfrc_constraint=got['qfrc_constraint'][lane])
        assert len(checks) == 3 and all(item.ok for item in checks), (lane, [item.line() for item in checks])
        worst = max(worst, *(item.err / item.tol for item in checks))
