"""Joint and fixed-tendon limits exchanging activity on one slide.

Revisit a piece of the same line on Trainium, then commit a budgeted search.

Mixed-width elliptic groups on one trn2 core.

Observe the actual primal probes, including the limit rows before reduction.

A better point outside the visited prefix is not a valid commit.

Check mixed friction and unilateral transitions at the committed Trainium step.

Keep the selected residual resident between search and constraint update.

Resident line-search calls on the first active humanoid Newton line.
"""

import copy as linesearch_copy
import json
import os
from collections import Counter
from copy import copy
from dataclasses import replace
from datetime import UTC, datetime
from functools import cache
from hashlib import sha256
from time import perf_counter
from types import SimpleNamespace
from typing import NamedTuple
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import layout_constraint, loader
from neuron_sim.solver.linesearch.solver_linesearch import reference as line
from neuron_sim.solver.cg.solve_cg import reference as cg_fused_round_entry_reference
from neuron_sim.solver.core.solver_common.reference import update_constraint
from neuron_sim.primitives.support.reference import mul_m
from tests.support.chip_probe import Probe
from tests.support.cases.cases import CASES as CG_FUSED_ROUND_ENTRY_CASES, rebuild
from tests.solver.core.test_solver_common_behaviour import _cost
from tests.support.segment_chip_measure import harness_path, metrics as cg_fused_round_entry_metrics, mjref, segments
from neuron_sim.solver.linesearch.solver_linesearch import reference as limit_exchange_reference
from neuron_sim.solver.core.solver_common.reference import init_context
from neuron_sim.solver.cg.solve_cg import reference as solve_cg
from tests.solver.linesearch.test_solver_linesearch import check_updates
from tests.support.mujoco_reference import metrics
from tests.support.mujoco_reference import solver32
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.solver.cg.solve_cg import reference as cg
from tests.runtime.test_launcher_behaviour import metrics as search_scaling_metrics
from tests.support import fixtures as testing
from tests.solver.linesearch.test_solver_linesearch import KEY as ZERO_JP_LINESEARCH_KEY
from neuron_sim.solver.linesearch.solver_linesearch import reference as search_budget_prefix_reference
from tests.chip.solver.test_linesearch_accept import diagnostic_kernel, launch as search_budget_prefix_launch
from neuron_sim.solver.linesearch.solver_linesearch import reference as _solver_linesearch
from tests.chip.solver import test_linesearch_accept as diagnostics
from neuron_sim.solver.linesearch.solver_linesearch import reference as linesearch_constraint_return_reference
from neuron_sim.runtime import plan
from neuron_sim.runtime.accounting import Recorder
from neuron_sim.solver.linesearch.search_mass_derivatives import search_mass_derivatives
from neuron_sim.solver.linesearch.search_row_slope import search_row_slope
from neuron_sim.solver.linesearch.solver_linesearch.reference import linesearch_result
from neuron_sim.primitives.support.reference import full_m
from tests.support.cases.humanoid_contact_trace import HUMANOID, record
from tests.solver.linesearch.test_search_mass_derivatives_behaviour_2 import first_step as first_step

pytestmark = pytest.mark.chip

STEPS = {'boxstack': (0, 1), 'humanoid': (6, 1)}
SIZES = (4, 128, 129)
CG_FUSED_ROUND_ENTRY_KEY = 'solve_cg@training'
INTS = {'entry_active', 'solver_niter', 'rounds', 'committed', 'next_active'}


def snapshots(name):
    recipe, = (case for case in CG_FUSED_ROUND_ENTRY_CASES
               if case.xml.startswith(name + '/') and case.solver == mujoco.mjtSolver.mjSOL_CG)
    original, state = rebuild(recipe)
    segment = segments.get('solve_cg')
    mjm = mjref.with_options(original, {**segment.opt, **segment.variants['training']})
    if name == 'boxstack':
        mjm.opt.ls_iterations = 3
    saved = {}
    for step in range(max(STEPS[name]) + 1):
        if step in STEPS[name]:
            source = copy(state)
            mujoco.mj_step1(mjm, source)
            mujoco.mj_fwdActuation(mjm, source)
            mujoco.mj_fwdAcceleration(mjm, source)
            assert not source.warning.number.any() and (source.contact.efc_address >= 0).any()
            mjref.round_data_f32(source)
            mjref.scrub(source, segment.scrub)
            source.solver_niter[:] = 0
            saved[step] = source
        if step < max(STEPS[name]):
            mujoco.mj_step(original, state)
    return mjref.round_model_f32(mjm), [saved[step] for step in STEPS[name]]


def build_info(probe):
    from neuron_sim.runtime import conv as _conv
    kernel = probe.kernel
    executable, sources, targets = probe.executable
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    assert 0 < kernel.sbuf_allocated <= _conv.CAPACITY
    assert probe.executable.sbuf_allocated == kernel.sbuf_allocated
    assert probe.stats['neff_bytes'] > 0 and probe.stats['instructions']['DMA'] > 0
    assert probe.executable.build_key == kernel.build_key
    reads = {key: executable.input_tensors_info[port].size for port, key in sources.items()}
    writes = {key: executable.output_tensors_info[port].size for port, key in targets.items()}
    assert reads.keys() <= set(kernel.input_names) and writes.keys() == set(kernel.output_names)
    return dict(probe.stats, sbuf_peak=kernel.sbuf_peak, sbuf_allocated=kernel.sbuf_allocated,
                read_bytes_per_batch=reads, write_bytes_per_batch=writes,
                binding_inputs=dict(zip(kernel.input_names, kernel.shapes, strict=True)),
                binding_outputs=dict(zip(kernel.output_names, probe.shapes, strict=True)))


def launch(probe, state):
    from neuron_sim.runtime import device as _device
    kernel = probe.kernel
    batches = (state.nenv + 127) // 128
    for key, shape in zip(kernel.output_names, probe.shapes, strict=True):
        dtype = np.dtype(np.int32 if key in INTS else np.float32)
        state.fields[key] = shape[1:], dtype
        state.tensors.setdefault(key, [None] * batches)
    log = _device._LaunchLog()
    started = perf_counter()
    _device._launch(probe, state, kernel, log)
    wall = perf_counter() - started
    assert [item['nenv'] for item in log] == [min(128, state.nenv - offset) for offset in range(0, state.nenv, 128)]
    assert len(log.allocations) == batches
    for event, allocation in zip(log, log.allocations, strict=True):
        assert event['executed'] == 'chip' and event['kernel'] == kernel.segment and event['seconds'] > 0
        assert allocation['sbuf_allocated'] == kernel.sbuf_allocated and event['sbuf_peak'] == kernel.sbuf_peak
    return dict(wall_s=wall, execute_s=[event['seconds'] for event in log], lanes=[event['nenv'] for event in log])


def read(state, names):
    from neuron_sim.runtime import device as _device
    values = {key: _device.read_field(state, key).reshape(state.nenv, -1) for key in names}
    assert all(np.isfinite(array).all() for array in values.values())
    return values


def digest(values):
    return sha256(b''.join(array.tobytes() for array in values.values())).hexdigest()


def cg_fused_round_entry_execute(start, iteration, data, labels, padding):
    from neuron_sim.runtime import device as _device
    size = len(labels)
    order = np.pad(labels, (0, -size % 128), constant_values=padding)
    state = _device.DeviceData(size, np.float32, {}, {}, {})
    transfers = Counter()
    kernel = start.kernel
    for key, dtype, shape in zip(kernel.input_names, kernel.dtypes, kernel.shapes, strict=True):
        array = np.asarray(getattr(data, key)[order], dtype=dtype).reshape(len(order), *shape[1:])
        state.fields[key] = shape[1:], array.dtype
        batches = np.split(array, len(order) // 128)
        state.tensors[key] = [_device._upload_batch(batch, key, transfers) for batch in batches]
    setup = launch(start, state)
    for key, source in dict(gradold='history', Mgradold='history', searchold='history', rounds='solver_niter').items():
        state.fields[key] = state.fields[source]
        state.tensors[key] = state.tensors[source].copy()
    before = read(state, iteration.kernel.input_names)
    for key in set(kernel.input_names) & before.keys():
        np.testing.assert_array_equal(before[key], getattr(data, key)[labels].reshape(size, -1))
    event = launch(iteration, state)
    after = read(state, iteration.kernel.output_names)
    record = dict(upload=transfers, cg_start=setup, cg_iteration=event, padding=int(padding),
                  input_sha256=digest(before), output_sha256=digest(after),
                  logical_readback_bytes=sum(array.nbytes for array in (*before.values(), *after.values())),
                  physical_readback_bytes=sum(array[0].nbytes * len(order) for array in
                                              (*before.values(), *after.values())))
    return before, after, record


def passed(results):
    assert results and all(row.ok for row in results), [row.line() for row in results if not row.ok]
    return {row.field: dict(error=row.err, bound=row.tol) for row in results}


@harness_path()
def score(name, mjm, sources, model, data, before, after, fault=None):
    table = cg_fused_round_entry_metrics.Tolerances.load()
    ctx = cg_fused_round_entry_reference.init(model, data)
    costs = np.array([[_cost(mjm, source, point) for point in (source.qacc_smooth, source.qacc_warmstart)]
                      for source in sources])
    assert np.isfinite(costs).all()
    warm = costs[:, 1] <= costs[:, 0]
    assert warm.tolist() == [False, True]
    expected = np.where(warm[:, None], data.qacc_warmstart, data.qacc_smooth)
    np.testing.assert_array_equal(before['qacc'], expected, err_msg='selected start')
    np.testing.assert_array_equal(ctx.qacc, expected)
    for key in ('rounds', 'solver_niter', 'gradold', 'Mgradold', 'searchold'):
        np.testing.assert_array_equal(before[key], 0)
    np.testing.assert_array_equal(before['entry_active'], 1)
    direction = after['direction']
    start = replace(ctx, search=direction, **{key: before[key].reshape(getattr(ctx, key).shape) for key in
                    ('qacc', 'Ma', 'Jaref', 'grad', 'cost', 'gauss', 'efc_force', 'qfrc_constraint')})
    replay = cg_fused_round_entry_reference.iteration(model, data, start)
    evaluate, _ = line._prepare(model, data, start, mul_m(model, data, direction),
                                np.einsum('erv,ev->er', data.efc_J, direction))
    trial = line._newton(evaluate(np.zeros_like(start.cost)))
    if fault == 'trial':
        after = dict(after, qacc=start.qacc + trial[:, None] * direction)
    records = []
    for index, source in enumerate(sources):
        slots = layout_constraint._destinations(mjm, source, model, layout_constraint.make_constraint_layout(model))
        np.testing.assert_array_equal(np.sort(slots), np.flatnonzero(data.efc_active[index]))
        point, search = start.qacc[index], direction[index]
        alpha, improvement = after['alpha'][index, 0], after['improvement'][index, 0]
        first = passed(cg_fused_round_entry_metrics.check_cg_direction(mjm, source, point, None, None, None, 0.,
                                                                       CG_FUSED_ROUND_ENTRY_KEY, table, 'kernel',
                                                                       name, search=search, grad=start.grad[index],
                                                                       Mgrad=after['Mgradold'][index]))
        initial = passed(cg_fused_round_entry_metrics.check_line_update(mjm, source, point, search, 0.,
                                                                        Ma=start.Ma[index],
                                                                        Jaref=start.Jaref[index, slots],
                                                                        level='kernel'))
        step = passed(cg_fused_round_entry_metrics.check_line_search(mjm, source, point, search, alpha, improvement,
                                                                     CG_FUSED_ROUND_ENTRY_KEY, table, 'kernel', name))
        cache = dict(Ma0=start.Ma[index], Jaref0=start.Jaref[index, slots])
        update = passed(cg_fused_round_entry_metrics.check_line_update(mjm, source, point, search, alpha,
                                                                       after['qacc'][index], after['Ma'][index],
                                                                       after['Jaref'][index, slots], level='kernel',
                                                                       **cache))
        gradient = passed(cg_fused_round_entry_metrics.check_cg_direction(mjm, source, point, search,
                                                                          start.grad[index], -search, alpha,
                                                                          CG_FUSED_ROUND_ENTRY_KEY, table, 'kernel',
                                                                          name, grad=after['grad'][index], **cache))
        records.append(dict(offset=STEPS[name][index], warm=bool(warm[index]), nefc=source.nefc,
                            smooth_cost=costs[index, 0], warm_cost=costs[index, 1], initial=initial,
                            qacc0=point.tolist(), direction=search.tolist(), alpha=float(alpha),
                            replay_alpha=float(replay.alpha[index]), first_trial=float(trial[index]),
                            improvement=float(improvement), qacc=after['qacc'][index].tolist(),
                            first=first, step=step, update=update, gradient=gradient,
                            carry={key: after[key][index].tolist() for key in
                                   ('grad', 'gradold', 'Mgradold', 'searchold', 'rounds', 'solver_niter',
                                    'committed', 'next_active')}))
    assert np.all(replay.alpha != 0) and np.all(after['alpha'] != 0) and model.opt.iterations > 1
    for key in ('rounds', 'solver_niter', 'committed', 'next_active'):
        np.testing.assert_array_equal(after[key], 1, err_msg=key)
    for key, expected in dict(gradold=start.grad, Mgradold=-direction, searchold=direction,
                              grad=after['Ma'] - data.qfrc_smooth - after['qfrc_constraint']).items():
        np.testing.assert_array_equal(after[key], expected, err_msg=key)
    endpoint = update_constraint(model, data, replace(start, **{key: after[key] for key in ('qacc', 'Ma', 'Jaref')}))
    for stage, actual, reference in (('entry', before, ctx), ('endpoint', after, endpoint)):
        for key in ('efc_force', 'qfrc_constraint', 'cost', 'gauss'):
            field = 'solver_cost' if key in ('cost', 'gauss') else key
            floor, bound = table.for_model(name).lookup(CG_FUSED_ROUND_ENTRY_KEY, field, 'kernel')
            want = getattr(reference, key).reshape(actual[key].shape)
            result = cg_fused_round_entry_metrics.check_array(key, actual[key], want, floor, bound, np.float32)
            assert result.ok, result.line()
            for env_record, error in zip(records, result.per_env, strict=True):
                env_record.setdefault(stage, {})[key] = dict(error=error, bound=bound)
    return records


def measure(name):
    from neuron_sim.solver.cg.solve_cg import kernel as solve_cg
    mjm, sources = snapshots(name)
    model = loader.put_model(mjm).cast(np.float32)
    data = loader.put_data(mjm, sources, model, np.float32)
    _, leaves = solve_cg._plan_and_leaves(model, 1)
    start, iteration = map(Probe, leaves)
    report = dict(device='trn', core=0, scope='cg_iteration round 0 only', mode=CG_FUSED_ROUND_ENTRY_KEY, G=1,
                  ls_iterations=model.opt.ls_iterations, seed=19, cg_start=build_info(start),
                  cg_iteration=build_info(iteration), runs={})
    for size in SIZES:
        labels = np.arange(size) % 2
        if size > 128:
            labels[-1] = 1
        before, after, correct = cg_fused_round_entry_execute(start, iteration, data, labels, 0)
        for values in (before, after):
            for key, array in values.items():
                np.testing.assert_array_equal(array, array[labels], err_msg=key)
        if size == 4:
            inputs, outputs = ({key: value[:2] for key, value in group.items()} for group in (before, after))
            arguments = name, mjm, sources, model, data, inputs, outputs
            report['cases'] = score(*arguments)
        else:
            for group, reference in ((before, inputs), (after, outputs)):
                for key, array in group.items():
                    np.testing.assert_array_equal(array, reference[key][labels], err_msg=key)
        runs = []
        for repeat in range(6):
            _, _, record = cg_fused_round_entry_execute(start, iteration, data, labels, (repeat + 1) % 2)
            for key in ('input_sha256', 'output_sha256'):
                assert record[key] == correct[key]
            runs.append(record)
        report['runs'][size] = dict(case_indices=labels.tolist(), l3=correct, warmup=runs[0], l4=runs[1:])
    return report, arguments, after['direction'][[0, 128]]


@pytest.fixture(scope='module', params=STEPS)
def cg_fused_round_entry_record(request):
    return measure(request.param)


@pytest.mark.parametrize('size', SIZES)
def test_round(cg_fused_round_entry_record, size):
    report, _, _ = cg_fused_round_entry_record
    run = report['runs'][size]
    assert len(run['l4']) == 5
    assert all(record['cg_iteration']['wall_s'] > 0 for record in [run['warmup'], *run['l4']])
    assert [case['warm'] for case in report['cases']] == [False, True]


def test_replaced_start(cg_fused_round_entry_record):
    _, args, _ = cg_fused_round_entry_record
    with pytest.raises(AssertionError, match='selected start'):
        score(*args[:-2], dict(args[-2], qacc=args[4].qacc_smooth), args[-1])


def test_previous_batch_direction(cg_fused_round_entry_record):
    _, args, directions = cg_fused_round_entry_record
    wrong = dict(args[-1], direction=directions[[0, 0]])
    with pytest.raises(AssertionError, match='cg:search'):
        score(*args[:-1], wrong)


def test_unaccepted_trial(cg_fused_round_entry_record):
    _, args, _ = cg_fused_round_entry_record
    with pytest.raises(AssertionError, match='ls_update:qacc'):
        score(*args, fault='trial')


LIMIT_EXCHANGE_KEY = 'solve_cg@validation'


class Case(NamedTuple):
    position: int
    residual: tuple
    weights: tuple
    shift: float
    direction: int
    adopted: tuple


LIMIT_EXCHANGE_CASES = {
    'exchange': Case(0, (.25, -1.75), (1, 15), 2.25, 1, (True, False)),
    'reverse': Case(0, (-1.75, .25), (15, 1), -2.25, -1, (False, True)),
    'both_enter': Case(3, (.5, 1), (1, 1), 3, 1, (True, True)),
    'both_leave': Case(-3, (-.5, -1), (1, 1), 4.5, 1, (False, False)),
    'enter': Case(0, (.5, 4), (1, 1), 2.5, 1, (True, False)),
    'leave': Case(0, (4, -.5), (1, 1), 2.5, 1, (False, False)),
    'idle': Case(0, (.25, -1.75), (1, 15), 2.25, 0, (False, True)),
    'stationary': Case(0, (.25, -1.75), (1, 15), -26.25, 1, (False, True)),
}


def limit_exchange_inputs(names):
    mjm = mujoco.MjModel.from_xml_string('''<mujoco>
      <option solver="CG" ls_iterations="3" tolerance="1e-8" gravity="0 0 0"/>
      <worldbody><body><joint name="slide" type="slide" range="-2 -1"/>
        <geom size=".1" mass="1"/></body></worldbody>
      <tendon><fixed range="1 2"><joint joint="slide" coef="1"/></fixed></tendon>
    </mujoco>''')
    model = loader.put_model(mjm).cast(np.float32)
    sources = []
    start = np.full((len(names), 1), .25, np.float32)
    direction = np.empty_like(start)
    for lane, name in enumerate(names):
        case = LIMIT_EXCHANGE_CASES[name]
        source = mujoco.MjData(mjm)
        source.qpos[:] = case.position
        mujoco.mj_forward(mjm, source)
        np.testing.assert_array_equal(abs(source.efc_J), [1, 1])
        source.efc_D[:] = case.weights
        source.efc_R[:] = 1 / source.efc_D
        source.efc_aref[:] = source.efc_J * start[lane] - case.residual
        source.qacc_smooth[:] = source.qfrc_smooth[:] = start[lane] + case.shift
        direction[lane] = case.direction
        sources.append(source)
    data = loader.put_data(mjm, sources, model, np.float32).replace(qacc=start)
    return mjm, sources, model, data, direction


def reconstruct(source, qacc):
    residual = source.efc_J * np.float64(qacc) - source.efc_aref
    force = -source.efc_D * np.minimum(residual, 0)
    row_cost = -.5 * force * residual
    gauss = .5 * (qacc - source.qacc_smooth[0]) ** 2
    return dict(Jaref=residual, active=residual < 0, efc_force=force, row_cost=row_cost,
                qfrc_constraint=source.efc_J @ force, gauss=gauss, cost=gauss + row_cost.sum())


def check_state(got, expected):
    np.testing.assert_array_equal(got['active'], expected['active'], err_msg='active')
    ratios = {}
    for name in ('Jaref', 'efc_force', 'qfrc_constraint', 'gauss', 'cost', 'row_cost'):
        field = 'solver_cost' if name in ('gauss', 'cost', 'row_cost') else name
        floor, tol = TOLS.lookup(LIMIT_EXCHANGE_KEY, field, 'chip')
        want = expected[name]
        value = -.5 * got['Jaref'] * got['efc_force'] if name == 'row_cost' else got[name]
        bound = np.minimum(tol * (abs(want) + floor), EPS * (abs(want) + 1))
        ratios[name] = float(np.max(abs(value - want) / bound))
        assert ratios[name] <= 1, (name, ratios[name])
    return ratios


def traces(model, data, direction):
    entry = replace(init_context(model, data, data.qacc), search=direction)
    paths = [[] for _ in range(data.nenv)]
    probe = limit_exchange_reference._probe

    def record(evaluate, alpha, active, previous):
        point = probe(evaluate, alpha, active, previous)
        for lane in np.flatnonzero(active):
            paths[lane].append(float(point.alpha[lane]))
        return point

    with patch.object(limit_exchange_reference, '_probe', record):
        limit_exchange_reference.linesearch_result(model, data, entry)
    return paths


@pytest.fixture(scope='module')
def batch():
    names = tuple(LIMIT_EXCHANGE_CASES) * 17 + ('exchange',)
    mjm, sources, model, data, direction = limit_exchange_inputs(names)
    actual, launches = execute(model, data, direction)
    for key in ('alpha', 'qacc', 'Ma', 'Jaref', 'efc_force', 'qfrc_constraint', 'gauss', 'cost'):
        assert actual[key].dtype == np.float32, key
    paths = traces(model, data, direction)
    maxima, witnesses, states = {}, {}, {}
    for lane, (name, source) in enumerate(zip(names, sources, strict=True)):
        rows = np.flatnonzero(data.efc_active[lane])
        np.testing.assert_array_equal(data.efc_J[lane, rows, 0], source.efc_J)
        start, search = data.qacc[lane], direction[lane]
        got = {key: value[lane] for key, value in actual.items()}
        for key in ('Jaref', 'active', 'efc_force'):
            np.testing.assert_array_equal(got[key][~data.efc_active[lane]], 0)
            got[key] = got[key][rows]
        got['qfrc_constraint'] = got['qfrc_constraint'][0]
        alpha = got['alpha']
        checks = metrics.check_line_search(mjm, source, start, search, alpha, got['improvement'], LIMIT_EXCHANGE_KEY,
                                           TOLS, 'chip')
        checks += metrics.check_line_update(mjm, source, start, search, alpha, got['qacc'], got['Ma'],
                                            got['Jaref'], level='chip')
        initial = reconstruct(source, start[0])
        expected = reconstruct(source, got['qacc'][0])
        np.testing.assert_array_equal(initial['Jaref'], LIMIT_EXCHANGE_CASES[name].residual)
        np.testing.assert_array_equal(got['active'], LIMIT_EXCHANGE_CASES[name].adopted)
        ratios = check_state(got, expected)
        for result in checks:
            assert result.ok, (name, result.line())
            ratios[result.field] = max(ratios.get(result.field, 0.), float(result.err / result.tol))
        for field, ratio in ratios.items():
            maxima[field] = max(maxima.get(field, 0.), ratio)
        path = paths[lane]
        last = reconstruct(source, float(start[0]) + (path[-1] if path else 0.) * search[0])
        states[name] = got, initial, expected, last
        witnesses[name] = dict(lane=lane, slots=rows.tolist(), jacobian=source.efc_J.tolist(), reference_trace=path,
                               chip={key: value.tolist() for key, value in got.items()},
                               inputs=LIMIT_EXCHANGE_CASES[name]._asdict(), initial_active=initial['active'].tolist(),
                               row_cost=expected['row_cost'].tolist(), last_force=last['efc_force'].tolist(),
                               last_active=last['active'].tolist(), last_cost=float(last['cost']))
    report = dict(target='trn2', solver=LIMIT_EXCHANGE_KEY, ls_iterations=mjm.opt.ls_iterations,
                  start=float(data.qacc[0, 0]), nenv=data.nenv, launches=launches, max_ratios=maxima,
                  witnesses=witnesses)
    return states, report


@pytest.mark.parametrize('name', LIMIT_EXCHANGE_CASES)
def test_adopted_limits(batch, name):
    states, report = batch
    got, initial, _, last = states[name]
    zero = name in ('idle', 'stationary')
    assert (got['alpha'] == 0) == zero
    if zero:
        assert got['improvement'] == 0
        check_state(got, initial)
    else:
        assert got['improvement'] > 0
    if name in ('exchange', 'reverse'):
        path = report['witnesses'][name]['reference_trace']
        assert got['neval'] == len(path) == 3 and got['source_index'] == 1
        assert got['alpha'] == path[1] != path[-1]
        assert np.all(initial['active'] != got['active'])
        assert np.any(last['active'] != got['active'])
        assert got['cost'] < last['cost']


@pytest.mark.parametrize('name', ['exchange', 'reverse'])
def test_stale_activity_rejected(batch, name):
    got, initial, expected, _ = batch[0][name]
    with pytest.raises(AssertionError, match='active'):
        check_state({**got, 'active': initial['active']}, expected)


@pytest.mark.parametrize('field', ['Jaref', 'active', 'efc_force', 'qfrc_constraint', 'cost'])
def test_last_probe_rejected(batch, field):
    got, _, expected, last = batch[0]['exchange']
    with pytest.raises(AssertionError, match=field):
        check_state({**got, field: last[field]}, expected)


def test_record(batch):
    json.dumps(batch[1], allow_nan=False)


MIXED_SLOPE_KEY = 'solve_cg@validation'
MIXED_SLOPE_TOLS = metrics.Tolerances.load()
BUDGETS = (2, 4, 5)
LOADS = (.375, -.375, .125, -.75, 1.25, 0., -.3125)
MIXED_SLOPE_FIELDS = ('delta', 'slope', 'curvature')
PARTS = ('mass', 'equality', 'friction', 'total')


def diagnostic(model):
    from neuron_sim.solver.linesearch.solver_linesearch import kernel as search
    prepare, emit = search._prepare, search.emit_linesearch
    taps = {}

    def observe(arena, model, fields, jv, mv):
        disabled = fields['efc_active'].op('fill', 0.)
        equality = fields['efc_active'].op('fill', 0.)
        arena.cx.issue('copy', equality.part(0, 1).tile, fields['efc_active'].part(0, 1).tile)
        evaluators = [prepare(arena, model, fields | {'efc_active': mask}, jv, mv)
                      for mask in (disabled, equality, fields['efc_active'])]
        indices = iter(range(model.opt.ls_iterations))

        def record(alpha):
            index = next(indices)
            points = [evaluate(alpha) for evaluate in evaluators]
            values = {'alpha': alpha}
            for group, point in zip(('mass', 'both_base', 'total'), points, strict=True):
                values.update({f'{group}_{name}': value
                               for name, value in zip(MIXED_SLOPE_FIELDS, point[1:], strict=True)})
            for name, value in values.items():
                tile = arena.cx.temp(1, 1)
                arena.cx.issue('copy', tile, value.tile)
                taps[f'{name}_{index}'] = tile
            return points[-1]

        return record

    def traced(*args, **kwargs):
        outputs = emit(*args, **kwargs)
        return outputs | taps

    with patch.object(search, '_prepare', observe), patch.object(search, 'emit_linesearch', traced):
        kernel = search._build(model, 1, diagnostics=True)
    return replace(kernel, segment=kernel.segment + '_mixed_trace')


def mixed_slope_launch(case, kernel):
    from neuron_sim.runtime import device as _device
    probe = Probe(kernel)
    inputs = {name: getattr(case.ctx, name) if hasattr(case.ctx, name) else getattr(case.data, name)
              for name in kernel.input_names}
    measurements = dict(kernel=kernel.segment, executed='chip', resources=probe.stats, batches=[])
    full = {}
    for count in (case.data.nenv, 7, 1):
        state = _device.DeviceData(count, np.float32, {}, {}, {})
        for name in set(kernel.input_names + kernel.output_names):
            state.fields[name] = (inputs[name].shape[1:] if name in inputs else (),
                                  np.dtype('i4' if name == 'efc_active' else 'f4'))
            state.tensors[name] = []
        for batch in kernel.batches(SimpleNamespace(nenv=count, **inputs)):
            for name, values in zip(kernel.input_names, batch, strict=True):
                block = values.reshape(128, *state.fields[name][0])
                state.tensors[name].append(_device._upload_batch(block, name, None))
            for name in set(kernel.output_names) - inputs.keys():
                state.tensors[name].append(None)
        launches = []
        _device._launch(probe, state, kernel, launches)
        assert [event['nenv'] for event in launches] == [min(128, count - pos) for pos in range(0, count, 128)]
        assert all(event['executed'] == 'chip' and event['seconds'] > 0 for event in launches)
        assert state.written == set(kernel.output_names)
        measurements['batches'].append(dict(nenv=count, execute_s=[event['seconds'] for event in launches]))
        outputs = {name: _device.read_field(state, name) for name in kernel.output_names}
        assert all(value.dtype == np.float32 and np.isfinite(value).all() for value in outputs.values())
        if count == case.data.nenv:
            full = outputs
        else:
            for name, value in outputs.items():
                np.testing.assert_array_equal(value, full[name][:count], strict=True)
    return full, measurements


def run(budget):
    from neuron_sim.solver.linesearch.solver_linesearch import kernel as search
    mjm = mujoco.MjModel.from_xml_string('''<mujoco>
      <option gravity="0 0 0" solver="CG" tolerance="1e-4"><flag island="disable"/></option>
      <worldbody><body><joint name="shared" type="slide" frictionloss="1" solimpfriction=".8 .8 .001"/>
        <geom size=".1" mass="1"/></body></worldbody>
      <equality><joint joint1="shared" solimp=".5 .5 .001"/></equality></mujoco>''')
    mjm.opt.ls_iterations = budget
    sources = []
    for load in np.resize(LOADS, 129):
        source = mujoco.MjData(mjm)
        source.qfrc_applied[:] = load
        mujoco.mj_forward(mjm, source)
        source.qacc_warmstart[:] = load
        sources.append(source)
    model = loader.put_model(mjm).cast(np.float32)
    data = loader.put_data(mjm, sources, model, np.float32)
    assert data.efc_active.all() and (data.efc_J == 1).all()
    assert (data.efc_type == [0, 1]).all() and (data.efc_D == [1, 4]).all()
    ctx = solve_cg.init(model, data)
    np.testing.assert_array_equal(ctx.qacc, data.qacc_smooth)
    case = SimpleNamespace(mjm=mjm, model=model, data=data, ctx=ctx, sources=sources)
    public, launches = mixed_slope_launch(case, search.build(model))
    trace, extra = mixed_slope_launch(case, diagnostic(model))
    for name, value in public.items():
        np.testing.assert_array_equal(value, trace[name], strict=True)
    return case, trace, [launches, extra]


def reference(problem, start, direction, alpha):
    position = start + alpha * direction
    residual = problem.J @ position - problem.aref
    velocity = problem.J @ direction
    offset = position - problem.qacc_smooth
    mass = (.5 * offset @ problem.M @ offset, direction @ problem.M @ offset, direction @ problem.M @ direction)
    weight, stiffness = problem.D
    equality = (.5 * weight * residual[0]**2, weight * residual[0] * velocity[0], weight * velocity[0]**2)
    limit = problem.floss[1]
    free = stiffness * residual[1]
    clipped = np.clip(free, -limit, limit)
    branch = 0 if abs(free) < limit else int(np.sign(free))
    friction = (clipped * residual[1] - .5 * clipped**2 / stiffness, clipped * velocity[1],
                0. if branch else stiffness * velocity[1]**2)
    parts = np.array([mass, equality, friction])
    return np.vstack((parts, parts.sum(axis=0))), branch


def mixed_slope_replay(problem, start, direction, opt):
    line = solver32.Line(problem, start, problem.M @ start, problem.J @ start - problem.aref, direction)
    with patch.object(line, 'eval', wraps=line.eval) as record:
        accepted, _, _ = solver32.line_search(line, opt.tolerance * opt.ls_tolerance, opt.ls_iterations, problem.scale)
    trials = [call.args[0] for call in record.call_args_list]
    return trials, trials.index(accepted) if trials else 0


def read_parts(trace, env, index):
    mass, base, total = np.array([[trace[f'{group}_{name}_{index}'][env] for name in MIXED_SLOPE_FIELDS]
                                  for group in ('mass', 'both_base', 'total')], dtype=float)
    return np.array([mass, base - mass, total - base, total])


def check_env(case, trace, env, ratios):
    mjm, source, ctx = case.mjm, case.sources[env], case.ctx
    actual = SimpleNamespace(**trace)
    problem = solver32.Problem(mjm, source)
    start, direction = ctx.qacc[env].astype(float), ctx.search[env].astype(float)
    checks = metrics.check_cg_direction(mjm, source, start, None, None, None, 0., MIXED_SLOPE_KEY, MIXED_SLOPE_TOLS,
                                        'kernel', search=direction, grad=ctx.grad[env], Mgrad=ctx.Mgrad[env])
    if direction.any():
        step = metrics.check_line_search(mjm, source, start, direction, actual.alpha[env], actual.improvement[env],
                                         MIXED_SLOPE_KEY, MIXED_SLOPE_TOLS, 'kernel')
        assert all(result.ok for result in step), [result.line() for result in step if not result.ok]
        checks += step
    else:
        assert actual.alpha[env] == actual.improvement[env] == 0
    if actual.alpha[env] == 0:
        for name in ('qacc', 'Ma', 'Jaref'):
            np.testing.assert_array_equal(trace[name][env], getattr(ctx, name)[env])
    checks += check_updates(metrics, mjm, source, case.model, case.data, ctx, actual, env)
    trials, winner = mixed_slope_replay(problem, start, direction, mjm.opt)
    assert actual.neval[env] == len(trials) and actual.source_index[env] == winner, 'source'
    assert actual.alpha[env] == trace[f'alpha_{winner}'][env], 'adopted alpha'
    assert actual.improvement[env] == -trace[f'total_delta_{winner}'][env], 'adopted delta'
    initial, _ = reference(problem, start, direction, 0.)
    points = []
    for index, expected_alpha in enumerate(trials):
        alpha = float(trace[f'alpha_{index}'][env])
        expected, branch = reference(problem, start, direction, alpha)
        expected[:, 0] -= initial[:, 0]
        observed = read_parts(trace, env, index)
        checks += metrics.check_line_derivatives(alpha, 'kernel', slope=observed[0, 1], curvature=observed[0, 2],
                                                 mass=dict(M=problem.M, Ma=ctx.Ma[env], search=direction,
                                                           qfrc_smooth=case.data.qfrc_smooth[env]))
        values = {'alpha': (alpha, expected_alpha)}
        for row, part in enumerate(PARTS):
            for col, name in enumerate(MIXED_SLOPE_FIELDS):
                values[f'{part}:{name}'] = observed[row, col], expected[row, col]
        for name, (got, want) in values.items():
            ratio = abs(got - want) / (16 * metrics.EPS32 * (1 + abs(want)))
            assert ratio <= 1, (name, env, index, got, want, ratio)
            ratios[name] = max(ratios.get(name, 0.), float(ratio))
        points.append(dict(alpha=alpha, branch=branch, **dict(zip(PARTS, observed.tolist(), strict=True))))
    for check in checks:
        assert check.ok, check.line()
        ratios[check.field] = max(ratios.get(check.field, 0.), check.err / check.tol if check.tol else 0.)
    return dict(start=start.item(), direction=direction.item(), initial_cost=initial[:, 0].tolist(),
                trials=points, source_index=int(actual.source_index[env]), alpha=float(actual.alpha[env]),
                improvement=float(actual.improvement[env]), qacc=actual.qacc[env].tolist(),
                Ma=actual.Ma[env].tolist(), Jaref=actual.Jaref[env].tolist())


def verify(case, trace, launches):
    ratios = {}
    lanes = [check_env(case, trace, env, ratios) for env in range(case.data.nenv)]
    assert lanes[-1] == lanes[(len(lanes) - 1) % len(LOADS)]
    return dict(budget=case.mjm.opt.ls_iterations, nenv=len(lanes), launches=launches, max_ratios=ratios,
                valid_probes=sum(len(lane['trials']) for lane in lanes), lanes=lanes[:len(LOADS)])


@pytest.fixture(scope='module', params=BUDGETS)
def measured(request):
    case, trace, launches = run(request.param)
    return case, trace, verify(case, trace, launches)


def test_shared_direction(measured):
    _, _, report = measured
    for lane, sign in zip(report['lanes'][:2], (1, -1), strict=True):
        branches = [point['branch'] for point in lane['trials']]
        assert branches == [sign, -sign] + [0] * (report['budget'] - 2)
        assert all(point['equality'][2] > 0 for point in lane['trials'])


def test_mixed_stops(measured):
    _, trace, report = measured
    assert trace['neval'][2] == 2 and trace['neval'][5] == 0
    assert trace['source_index'][0] == {2: 0, 4: 2, 5: 4}[report['budget']]


@pytest.mark.parametrize('field', ['curvature', 'slope'])
def test_bad_derivative(measured, field):
    case, trace, _ = measured
    name = f'total_{field}_0'
    wrong = trace | {name: trace[name].copy()}
    speed = case.ctx.search[0, 0]
    if field == 'curvature':
        wrong[name][0] += case.data.efc_D[0, 1] * speed**2
    else:
        wrong['both_base_slope_0'] = trace['mass_slope_0'].copy()
        wrong[name][0] -= case.data.efc_D[0, 0] * case.ctx.Jaref[0, 0] * speed
    with pytest.raises(AssertionError, match='friction:curvature|equality:slope'):
        check_env(case, wrong, 0, {})


def test_bad_adoption(measured):
    case, trace, _ = measured
    wrong = {name: value.copy() for name, value in trace.items()}
    index = 3 if case.mjm.opt.ls_iterations == 4 else 1
    wrong['source_index'][0] = index
    wrong['alpha'][0] = alpha = trace[f'alpha_{index}'][0]
    wrong['improvement'][0] = -trace[f'total_delta_{index}'][0]
    for name in ('qacc', 'Ma', 'Jaref'):
        wrong[name][0] = getattr(case.ctx, name)[0] + alpha * case.ctx.search[0]
    with pytest.raises(AssertionError, match='ls_step'):
        check_env(case, wrong, 0, {})


SEARCH_SCALING_CASES = [(1, .125), (7, -.375), (129, .4375), (257, 1.125)]
SCALES = [.25, 1.5]


def build(model):
    import nki.language as nl
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.primitives import matvec as _matvec
    from neuron_sim.solver.linesearch.solver_linesearch import kernel as _solver_linesearch
    from neuron_sim.solver.cg.solve_cg import kernel as solve_cg
    rows = make_constraint_layout(model).nefc_max
    cx = _conv.Context(1)
    sizes = dict(efc_J=(rows, model.nv), M=(model.nC, 1), efc_D=(rows, 1), efc_active=(rows, 1),
                 efc_frictionloss=(rows, 1), Jaref=(rows, 1), qacc=(model.nv, 1), search=(model.nv, 1),
                 Ma=(model.nv, 1), qfrc_smooth=(model.nv, 1), alpha=(1, 1))
    inputs = {key: cx.temp(*shape, nl.int32 if key == 'efc_active' else nl.float32) for key, shape in sizes.items()}
    arena = _solver_linesearch._Arena(cx)
    fields = {key: _solver_linesearch._Tile(arena, tile) for key, tile in inputs.items()}
    search, alpha = fields['search'], fields['alpha']
    rate = arena.own(_matvec.emit_jv(cx, inputs['efc_J'], search.tile))
    product = arena.own(_matvec.emit_mp(cx, model, inputs['M'], search.tile))
    evaluate = _solver_linesearch._prepare(arena, model, fields, rate, product)
    _, cost, slope, curvature = evaluate(alpha)
    linear = (search * (fields['Ma'] - fields['qfrc_smooth'])).total()
    curve = (search * product).total()
    outputs = dict(Jv=rate, Mv=product, point=fields['qacc'] + alpha * search,
                   residual=fields['Jaref'] + alpha * rate, mass_cost=alpha * (linear + alpha * curve * .5),
                   mass_slope=linear + alpha * curve, mass_curve=curve, cost=cost, slope=slope, curvature=curvature)
    return solve_cg._leaf('search_scaling', cx, inputs, {name: value.tile for name, value in outputs.items()})


def prepare():
    mjm = mujoco.MjModel.from_xml_string('''<mujoco>
      <option solver="CG" gravity="0 0 0" jacobian="dense"><flag island="disable"/></option>
      <worldbody><body>
        <joint name="x" type="slide" axis="1 0 0" range="0 1" margin=".001"
               solreflimit="-1250 -10" solimplimit=".5 .5 .001"/>
        <joint name="y" type="slide" axis="0 1 0" frictionloss="2" solimpfriction=".5 .5 .001"/>
        <joint type="slide" axis="0 0 1"/><geom size=".1" mass="2"/>
      </body></worldbody>
      <equality><joint joint1="x" joint2="y" polycoef="0 1 0 0 0" solimp=".5 .5 .001"/></equality>
    </mujoco>''')
    model = loader.put_model(mjm).cast(np.float32)
    sources = []
    for force, warm in (((6, -1, 1), None), ((6, 8, -1), (3, 3, 0)), ((-2, 5, 1), None),
                        ((8, -5, 2), None), ((1, .5, -1), None)):
        source = mujoco.MjData(mjm)
        source.qfrc_applied[:] = force
        mujoco.mj_forward(mjm, source)
        source.qacc_warmstart[:] = source.qacc_smooth if warm is None else warm
        assert (source.ne, source.nf, source.nefc) == (1, 1, 3)
        sources.append(source)
    mass = np.empty((mjm.nv, mjm.nv))
    mujoco.mj_fullM(mjm, sources[0], mass)
    return SimpleNamespace(mjm=mjm, model=model, sources=sources, mass=mass, device=Probe(build(model)))


@pytest.fixture(scope='module')
def setup():
    return prepare()


def search_scaling_launch(device, inputs):
    from neuron_sim.runtime import device as _device
    kernel = device.kernel
    state = _device.DeviceData(inputs.nenv, np.float32, {}, {}, {})
    batches = list(kernel.batches(inputs))
    for index, name in enumerate(kernel.reads):
        state.tensors[name] = [_device._upload_batch(batch[index], name, None) for batch in batches]
    for name, shape in zip(kernel.writes, device.shapes, strict=True):
        state.fields[name] = (shape[1:], np.dtype(np.float32))
        state.tensors[name] = [None] * len(batches)
    events = []
    _device._launch(device, state, kernel, events)
    assert state.written == set(kernel.writes)
    assert [event['nenv'] for event in events] == [min(128, inputs.nenv-pos) for pos in range(0, inputs.nenv, 128)]
    assert all(event['executed'] == 'chip' for event in events)
    values = {}
    for name in kernel.writes:
        array = _device.read_field(state, name)[:, 0, :, 0]
        values[name] = array[:, 0] if array.shape[1] == 1 else array
    return values, [{key: event[key] for key in ('kernel', 'executed', 'nenv', 'seconds')} for event in events]


def search_scaling_reference(mass, inputs):
    direction = inputs.search.astype(np.float64)
    alpha = inputs.alpha.astype(np.float64)
    jac = inputs.efc_J.astype(np.float64)
    rate = np.sum(jac * direction[:, None, :], axis=2, initial=-0.)
    product = direction @ mass.T
    point = inputs.qacc + alpha[:, None] * direction
    initial = inputs.Jaref.astype(np.float64)
    residual = initial + alpha[:, None] * rate
    weight = inputs.efc_D.astype(np.float64)
    loss = inputs.efc_frictionloss[:, 1].astype(np.float64)
    bound = loss / weight[:, 1]

    def pieces(value):
        clipped = value.copy()
        clipped[:, 1] = np.clip(value[:, 1], -bound, bound)
        clipped[:, 2:] = np.minimum(value[:, 2:], 0.)
        force = weight * clipped * inputs.efc_active
        return force * (value - .5 * clipped), force

    energy, gradient = pieces(residual)
    stiffness = weight * inputs.efc_active
    stiffness[:, 1] *= abs(residual[:, 1]) < bound
    stiffness[:, 2:] *= residual[:, 2:] < 0
    offset = inputs.qacc.astype(np.float64) @ mass.T - inputs.qfrc_smooth
    displacement = point - inputs.qacc
    mass_cost = (displacement * (offset + .5 * displacement @ mass.T)).sum(1)
    mass_slope = (direction * (point @ mass.T - inputs.qfrc_smooth)).sum(1)
    mass_curve = (direction * product).sum(1)
    cost = mass_cost + (energy - pieces(initial)[0]).sum(1)
    slope = mass_slope + (gradient * rate).sum(1)
    curvature = mass_curve + (stiffness * rate**2).sum(1)
    expected = dict(Jv=rate, Mv=product, point=point, residual=residual, mass_cost=mass_cost,
                    mass_slope=mass_slope, mass_curve=mass_curve, cost=cost, slope=slope, curvature=curvature)
    hessian = mass + jac.transpose(0, 2, 1) @ (stiffness[..., None] * jac)
    intercept = offset + ((gradient - stiffness * alpha[:, None] * rate)[:, None, :] @ jac)[:, 0]
    return expected, hessian, intercept


def check(actual, expected):
    errors = {}
    for name, want in expected.items():
        got = actual[name]
        assert got.shape == want.shape and got.dtype == np.float32 and np.isfinite(got).all(), name
        error = abs(got.astype(np.float64) - want)
        ratio = float((error / (16 * np.finfo(np.float32).eps * (abs(want) + 1))).max())
        assert ratio <= 1, (name, ratio)
        errors[name] = dict(max_abs=float(error.max()), max_ratio=ratio)
    return errors


def path(setup, inputs):
    got, events = search_scaling_launch(setup.device, inputs)
    expected, hessian, intercept = search_scaling_reference(setup.mass, inputs)
    errors = check(got, expected)
    unchanged = expected['Jv'] == 0
    zero_rate = expected['Jv'][unchanged].astype(np.float32)
    np.testing.assert_array_equal(got['Jv'][unchanged].view(np.uint32), zero_rate.view(np.uint32))
    np.testing.assert_array_equal(got['residual'][unchanged].view(np.uint32), inputs.Jaref[unchanged].view(np.uint32))
    for env, source in enumerate(inputs.sources):
        active = inputs.efc_active[env]
        results = search_scaling_metrics.check_line_update(setup.mjm, source, inputs.qacc[env], inputs.search[env],
                                                           inputs.alpha[env], qacc=got['point'][env],
                                                           Jaref=got['residual'][env, active], level='chip')
        for name, result in zip(('point', 'residual'), results, strict=True):
            assert result.ok, result.line()
            errors[name]['chip_ratio'] = max(errors[name].get('chip_ratio', 0.), result.err / result.tol)
    bounds = search_scaling_metrics.Tolerances.load().for_model('*').lookup('solve_cg@validation', 'solver_cost',
                                                                            'chip')
    for name in ('cost', 'mass_cost'):
        result = search_scaling_metrics.check_array(name, got[name], expected[name], *bounds, np.float32)
        assert result.ok, result.line()
        errors[name]['chip_ratio'] = result.err / result.tol
    for prefix, matrix, start, force in (('mass_', np.broadcast_to(setup.mass, hessian.shape), inputs.Ma,
                                          inputs.qfrc_smooth), ('', hessian, intercept, np.zeros_like(intercept))):
        piece = dict(M=matrix, search=inputs.search, Ma=start, qfrc_smooth=force)
        names = (prefix + 'slope', 'mass_curve' if prefix else 'curvature')
        results = search_scaling_metrics.check_line_derivatives(inputs.alpha, 'chip', slope=got[names[0]],
                                                                curvature=got[names[1]], mass=piece)
        for name, result in zip(names, results, strict=True):
            assert result.ok, result.line()
            errors[name]['chip_ratio'] = result.err / result.tol
    samples = [dict(env=env, search=inputs.search[env].tolist(), alpha=inputs.alpha[env].item(),
                    **{name: value[env].tolist() for name, value in got.items()})
               for env in sorted({0, inputs.nenv - 1})]
    return got, dict(launches=events, errors=errors, samples=samples)


def search_scaling_run(setup, count, step, scale, wrong=False):
    sources = [setup.sources[index % len(setup.sources)] for index in range(count)]
    data = loader.put_data(setup.mjm, sources, setup.model, np.float32)
    ctx = cg.init(setup.model, data)
    assert np.all((ctx.grad * ctx.search).sum(1) < 0)
    snapshot = {key: getattr(data, key) for key in ('M', 'efc_J', 'efc_D', 'efc_active', 'efc_frictionloss',
                                                   'qfrc_smooth')}
    snapshot.update(nenv=count, sources=sources, Jaref=ctx.Jaref, Ma=ctx.Ma, qacc=ctx.qacc)
    alpha = np.full(count, step, np.float32)
    base, first = path(setup, SimpleNamespace(**snapshot, search=ctx.search, alpha=alpha))
    scaled, second = path(setup, SimpleNamespace(**snapshot, search=scale * ctx.search,
                                                 alpha=alpha if wrong else alpha / scale))
    null = np.all(base['Jv'] == 0, axis=1)
    sliding = abs(base['residual'][:, 1]) * data.efc_D[:, 1] >= data.efc_frictionloss[:, 1]
    limited = base['residual'][:, 2] < 0
    if count > 1:
        assert null.any() and (~null).any() and np.all(base['mass_curve'][null] > 0)
        assert sliding.any() and (~sliding).any() and limited.any() and (~limited).any()
        assert np.any(base['Jv'][:, 0])
    powers = dict(Jv=1, Mv=1, mass_slope=1, slope=1, mass_curve=2, curvature=2)
    relation = check(scaled, {name: value.astype(np.float64) * scale**powers.get(name, 0)
                              for name, value in base.items()})
    return dict(nenv=count, alpha=step, scale=scale, zero_response=int(null.sum()), sliding=int(sliding.sum()),
                limited=int(limited.sum()), base=first, scaled=second, relation=relation)


@pytest.mark.parametrize('scale', SCALES)
@pytest.mark.parametrize(('count', 'step'), SEARCH_SCALING_CASES)
def test_same_point(setup, count, step, scale):
    search_scaling_run(setup, count, step, scale)


@pytest.mark.parametrize('scale', SCALES)
def test_reject_unscaled_step(setup, scale):
    with pytest.raises(AssertionError, match='point'):
        search_scaling_run(setup, 129, .4375, scale, wrong=True)


NONMONOTONE_TRIALS_STEPS = (3., 1.6875, 1., 1.8125, 3.)
BASE = ('qacc', 'Ma', 'Jaref', 'cost', 'gauss')
PROBE = ('delta', 'slope', 'curvature')


def emit_trial(cx, model, inputs, *, diagnostics):
    """Use the wrapper's unused cost scalar as the externally supplied trial_alpha port."""
    from neuron_sim.primitives import matvec as _matvec
    from neuron_sim.solver.linesearch.solver_linesearch import kernel as line
    arena = line._Arena(cx)
    fields = {name: line._Tile(arena, tile) for name, tile in inputs.items()}
    direction = fields['search']
    rate = arena.own(_matvec.emit_jv(cx, inputs['efc_J'], direction.tile))
    momentum = arena.own(_matvec.emit_mp(cx, model, inputs['M'], direction.tile))
    evaluate = line._prepare(arena, model, fields, rate, momentum)
    step, *values = evaluate(fields['cost'])
    result = {name: value.tile for name, value in zip(PROBE, values, strict=True)}
    for name, velocity in zip(BASE[:3], (direction, momentum, rate), strict=True):
        result[name] = (fields[name] + velocity * step).tile
    return result


def frozen(kernel, trial=False):
    names = {name: 'start_' + name for name in BASE}
    if trial:
        names['cost'] = 'trial_alpha'
    return replace(kernel, input_names=tuple(names.get(key, key) for key in kernel.input_names))


@cache
def programs():
    from neuron_sim.solver.core.solver_common import kernel as _solver
    from neuron_sim.solver.linesearch.solver_linesearch import kernel as line
    _, _, model, _, _ = inputs(3, ['earlier'])
    with patch.object(line, 'emit_linesearch', emit_trial):
        trial = replace(line._build(model, 1), segment='fixed_trial')
    return dict(init=Probe(_solver.build(model)), trial=Probe(frozen(trial, True)),
                commit=Probe(frozen(diagnostic_kernel(model))),
                update=Probe(replace(_solver.build(model, update_only=True), segment='refresh_trial')))


def problem(count):
    mjm, sources, model, data, direction = inputs(3, ['earlier'] * count)
    lanes = np.arange(count) % 3
    empty, enter = lanes == 1, lanes == 2
    enabled, diagonal, aref = data.efc_active.copy(), data.efc_D.copy(), data.efc_aref.copy()
    enabled[empty] = False
    aref[:, 3] = -data.qacc[:, 0] - np.where(enter, 1.25, 2.25)
    diagonal[enter, 3] = 2
    direction[enter] = 2
    data = data.replace(efc_active=enabled, efc_D=diagonal, efc_aref=aref)
    np.testing.assert_array_equal(data.M, 1.)
    for env, source in enumerate(sources):
        source.efc_aref[:] = aref[env, ROWS]
        source.efc_D[:] = diagonal[env, ROWS]
        source.efc_R[:] = 1 / source.efc_D
    return SimpleNamespace(model=model, data=data, direction=direction, mjm=mjm, sources=sources, events=[])


def upload(state, key, values):
    from neuron_sim.runtime import device as _device
    state.fields[key] = values.shape[1:], values.dtype
    state.tensors[key] = []
    for start in range(0, state.nenv, 128):
        block = np.resize(values[start:start + 128], (128, *values.shape[1:]))
        state.tensors[key].append(_device._upload_batch(block, key, None))


def nonmonotone_trials_launch(case, state, probe):
    from neuron_sim.runtime import device as _device
    events = []
    kernel = probe.kernel
    _device._launch(probe, state, kernel, events)
    assert [(item['kernel'], item['executed'], item['nenv']) for item in events] == [
        (kernel.segment, 'chip', min(128, state.nenv - offset)) for offset in range(0, state.nenv, 128)]
    case.events.extend(events)


def start(case):
    from neuron_sim.runtime import device as _device
    state = _device.upload(case.model, case.data)
    upload(state, 'search', case.direction)
    batches = len(state.tensors['search'])
    shapes = dict(Ma=(1,), Jaref=(4,), active=(4,))
    for probe in programs().values():
        for key in probe.kernel.output_names:
            if key not in state.fields:
                state.fields[key] = shapes.get(key, ()), np.dtype('i4' if key == 'active' else 'f4')
                state.tensors[key] = [None] * batches
    nonmonotone_trials_launch(case, state, programs()['init'])
    for name in BASE:
        state.fields['start_' + name] = state.fields[name]
        state.tensors['start_' + name] = state.tensors[name]
        state.tensors[name] = [None] * batches
    return state


def nonmonotone_trials_run(case, state, step=None):
    from neuron_sim.runtime import device as _device
    probe = programs()['commit' if step is None else 'trial']
    if step is not None:
        upload(state, 'trial_alpha', step)
    nonmonotone_trials_launch(case, state, probe)
    nonmonotone_trials_launch(case, state, programs()['update'])
    result = {name: _device.read_field(state, name) for name in probe.kernel.output_names + FIELDS}
    assert np.isin(result['active'], (0, 1)).all()
    result['active'] = result['active'].astype(bool)
    return result


def point(case, alpha):
    data = case.data
    speed = case.direction[:, 0].astype(float)
    accel = data.qacc.astype(float) + (alpha * speed)[:, None]
    jac = data.efc_J[..., 0].astype(float)
    jar = jac * accel - data.efc_aref
    weight = data.efc_D.astype(float)
    cap = data.efc_frictionloss[:, 1]
    force = -weight * jar
    force[:, 1] = np.clip(force[:, 1], -cap, cap)
    force[:, 2:] = np.maximum(0, force[:, 2:])
    force[~data.efc_active] = 0
    active = data.efc_active.copy()
    active[:, 1] &= abs(jar[:, 1]) * weight[:, 1] < cap
    active[:, 2:] &= jar[:, 2:] < 0
    penalty = -(force * jar + .5 * force**2 / np.where(weight, weight, 1)).sum(axis=1)
    offset = (accel - data.qacc_smooth)[:, 0]
    gauss = .5 * offset**2
    reaction = (force * jac).sum(axis=1)
    return dict(qacc=accel, Ma=accel, Jaref=jar, gauss=gauss, cost=gauss + penalty, active=active,
                efc_force=force, qfrc_constraint=reaction[:, None], slope=speed * (offset - reaction),
                curvature=speed**2 * (1 + (active * weight * jac**2).sum(axis=1)))


def nonmonotone_trials_check(actual, expected):
    for name, value in expected.items():
        assert actual[name].dtype == (np.bool_ if name == 'active' else np.float32), name
        np.testing.assert_array_equal(actual[name], value, err_msg=name)
    fields = {key: expected[key].astype(actual[key].dtype) for key in FIELDS}
    return check_refresh(actual, SimpleNamespace(**fields))


def reference_search(case):
    """Constrained lanes take a Newton step then an interior step; mass alone stops after one."""
    alpha = np.zeros(case.data.nenv)
    history = []
    for _ in range(3):
        current = point(case, alpha)
        history.append((alpha, current['cost']))
        alpha = alpha - current['slope'] / current['curvature']
    steps, costs = map(np.stack, zip(*history, strict=True))
    index = costs.argmin(axis=0)
    chosen = steps[index, np.arange(case.data.nenv)]
    expected = point(case, chosen)
    for key in PROBE[1:]:
        del expected[key]
    expected.update(alpha=chosen, improvement=costs[0] - expected['cost'], source_index=index,
                    neval=np.where(case.data.efc_active.any(axis=1), 3, 2))
    return expected, history


def nonmonotone_trials_replay(count):
    case = problem(count)
    state = start(case)
    selected, history = reference_search(case)
    origin = history[0][1]
    steps = [displacement / case.direction[:, 0] for displacement in NONMONOTONE_TRIALS_STEPS]
    steps.extend(alpha.astype(np.float32) for alpha, _ in history)
    trials = []
    for step in steps:
        actual = nonmonotone_trials_run(case, state, step)
        expected = point(case, step)
        expected['delta'] = expected['cost'] - origin
        nonmonotone_trials_check(actual, expected)
        trials.append((actual, expected))
    accepted = nonmonotone_trials_run(case, state)
    nonmonotone_trials_check(accepted, selected)
    enabled = case.data.efc_active.any(axis=1)
    entry = SimpleNamespace(qacc=case.data.qacc[enabled], search=case.direction[enabled],
                            Ma=case.data.qacc[enabled], Jaref=point(case, 0.)['Jaref'][enabled].astype(np.float32))
    case.ratios = check_line(case.mjm, [case.sources[env] for env in np.flatnonzero(enabled)], entry,
                             {key: value[enabled] for key, value in accepted.items()})
    for index, (alpha, cost) in enumerate(history):
        valid = selected['neval'] > index
        np.testing.assert_array_equal(accepted[f'alpha_{index}'][valid], alpha[valid])
        np.testing.assert_array_equal(accepted[f'delta_{index}'][valid], (cost - origin)[valid])
        replayed = trials[len(NONMONOTONE_TRIALS_STEPS) + index][0]
        np.testing.assert_array_equal(accepted[f'delta_{index}'][valid], replayed['delta'][valid])
    for step, (actual, want) in zip(steps, trials, strict=True):
        cold = nonmonotone_trials_run(case, start(case), step)
        nonmonotone_trials_check(cold, want)
        for name in actual:
            assert actual[name].tobytes() == cold[name].tobytes(), name
    cold = nonmonotone_trials_run(case, start(case))
    for name in accepted:
        assert accepted[name].tobytes() == cold[name].tobytes(), name
    case.steps = steps
    return case, trials, accepted, selected


@pytest.fixture(scope='module', params=[1, 7, 129])
def nonmonotone_trials_batch(request):
    return nonmonotone_trials_replay(request.param)


def test_revisit(nonmonotone_trials_batch):
    _, trials, _, _ = nonmonotone_trials_batch
    for name, original in trials[0][0].items():
        assert original.tobytes() == trials[4][0][name].tobytes(), name
    np.testing.assert_array_equal([actual['active'][0, [1, 3]] for actual, _ in trials[:5]],
                                  [[0, 1], [1, 0], [0, 0], [1, 0], [0, 1]])
    np.testing.assert_array_equal([actual['efc_force'][0, 1] for actual, _ in trials[:5]], [-1, .5, 1, -.5, -1])


def test_commit(nonmonotone_trials_batch):
    _, _, actual, _ = nonmonotone_trials_batch
    assert actual['source_index'][0] == 1 and actual['neval'][0] == 3
    assert actual['alpha'][0] != actual['alpha_2'][0]
    assert actual['improvement'][0] > -actual['delta_2'][0]
    if len(actual['alpha']) > 1:
        np.testing.assert_array_equal(actual['source_index'][:3], [1, 1, 2])
        np.testing.assert_array_equal(actual['efc_force'][1::3], 0.)


@pytest.mark.parametrize('field', ['curvature', 'efc_force', 'active', 'delta', 'cost'])
def test_reject_stale(nonmonotone_trials_batch, field):
    _, trials, _, _ = nonmonotone_trials_batch
    actual, expected = trials[4]
    previous = trials[3][0][field]
    wrong = actual[field] + previous if field in ('delta', 'cost') else previous
    with pytest.raises(AssertionError, match=field):
        nonmonotone_trials_check(actual | {field: wrong}, expected)


@pytest.mark.parametrize('field', ['alpha', 'improvement', 'qacc', 'Jaref', 'efc_force', 'cost'])
def test_reject_last(nonmonotone_trials_batch, field):
    case, trials, accepted, expected = nonmonotone_trials_batch
    last = trials[-1][0]
    wrong = dict(last, alpha=case.steps[-1], improvement=-last['delta'])
    with pytest.raises(AssertionError, match=field):
        nonmonotone_trials_check(accepted | {field: wrong[field]}, expected)


def report(count):
    case, trials, accepted, selected = nonmonotone_trials_replay(count)
    pairs = [*trials, (accepted, selected)]
    errors = {key: max(float(abs(actual[key].astype(float) - want[key]).max())
                       for actual, want in pairs if key in want) for key in set().union(*(want for _, want in pairs))}
    result = dict(nenv=count, chip_launches=Counter(event['kernel'] for event in case.events),
                  max_abs_error=errors, accepted_chip_ratios=case.ratios)
    if count == 7:
        result['witnesses'] = {}
        for env, lane in enumerate(('earlier', 'empty', 'enter')):
            trace = {key: [actual[key][env].tolist() for actual, _ in trials] for key in (*PROBE, 'cost')}
            trace['alpha'] = [float(step[env]) for step in case.steps]
            for row, name in ((1, 'friction'), (3, 'limit')):
                trace[name] = [float(actual['efc_force'][env, row]) for actual, _ in trials]
            trace['accepted'] = {key: accepted[key][env].tolist() for key in selected}
            result['witnesses'][lane] = trace
    return result


MIXED_CONE_ZONES_KEY = 'solve_newton@training'
MIXED_CONE_ZONES_TOLS = metrics.Tolerances.load()
MIXED_CONE_ZONES_CASES = ('BMM', 'MBM', 'MMB', 'TMT', 'MTT', 'TTM', 'empty', 'equality')
ZONES = {1: 'T', 2: 'B', 3: 'M'}
FAULTS = ('adjacent_width', 'stale_zone', 'no_twist', 'no_roll')


def scene():
    return mujoco.MjModel.from_xml_string('''<mujoco>
      <option gravity="0 0 0" solver="Newton" cone="elliptic" ls_iterations="2" jacobian="dense">
        <flag island="disable"/></option>
      <default><geom contype="0" conaffinity="0"/><pair solimp=".2 .2 .01"/></default>
      <worldbody><geom name="floor" type="plane" size="2 2 .1"/>
        <body pos="0 0 .125"><inertial pos="0 0 0" mass="2" diaginertia="1 1 1"/>
          <joint name="slide" type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/>
          <joint type="slide"/><joint type="ball"/>
          <geom name="a" size=".15" pos="-.5 0 0"/><geom name="b" size=".15"/>
          <geom name="c" size=".15" pos=".5 0 0"/>
        </body></worldbody>
      <contact><pair geom1="floor" geom2="a" condim="3" friction="1 .5"/>
        <pair geom1="floor" geom2="b" condim="4" friction="1.25 .75 .5"/>
        <pair geom1="floor" geom2="c" condim="6" friction="1.5 1 .625 .75 .875"/></contact>
      <equality><joint joint1="slide" solimp=".2 .2 .01"/></equality></mujoco>''')


def groups(source, jar, rate):
    for contact in source.contact:
        start, width = contact.efc_address, contact.dim
        rows = slice(start, start + width)
        yield rows, dict(jaref=jar[rows], jv=rate[rows], D=source.efc_D[rows], mu=contact.mu,
                         friction=contact.friction[:width - 1])


def zone(cone, alpha):
    return ZONES[metrics.cone_zone(cone['jaref'], cone['jv'], cone['mu'], cone['friction'], alpha)]


def direction_matrix(source, jac, jar, mass):
    quadratic = source.efc_state == mujoco.mjtConstraintState.mjCNSTRSTATE_QUADRATIC
    matrix = mass + jac[quadratic].T @ (source.efc_D[quadratic, None] * jac[quadratic])
    for rows, cone in groups(source, jar, jar):
        if zone(cone, 0) != 'M':
            continue
        scaled = cone['friction'] * cone['jaref'][1:]
        radius = np.linalg.norm(scaled)
        unit = scaled / radius
        axes = cone['friction'][:, None] * jac[rows][1:]
        radial = unit @ axes - jac[rows.start]
        transverse = axes - np.outer(unit, unit @ axes)
        weight = cone['D'][0] / (1 + cone['mu']**2)
        matrix += weight * (np.outer(radial, radial) + (1 - jar[rows.start] / radius) * transverse.T @ transverse)
    return matrix


def sample(mjm, case):
    source = mujoco.MjData(mjm)
    if case in ('empty', 'equality'):
        source.qpos[2] = 1
        source.eq_active[0] = case == 'equality'
    mujoco.mj_forward(mjm, source)
    assert source.nefc == {'empty': 0, 'equality': 1}.get(case, 14)
    if source.ncon:
        assert [(item.efc_address, item.dim) for item in source.contact] == [(1, 3), (4, 4), (8, 6)]
    mass = np.empty((mjm.nv, mjm.nv))
    mujoco.mj_fullM(mjm, source, mass)
    jac = source.efc_J.reshape(-1, mjm.nv)
    search = np.array([.375, -.25, 6, .5, -.75, .625], np.float32)
    if 'T' in case:
        search *= -1
    rate = jac @ search
    jar = np.full(source.nefc, .75)
    for index, (rows, cone) in enumerate(groups(source, jar, rate)):
        residual = cone['jaref']
        residual[0] = 0 if case[index] == 'M' else -rate[rows.start]
        residual[1:] = np.array([1, -.75, 1.25, -.875, 1.5])[:len(residual) - 1] * (1 + index / 8)
    source.efc_aref[:] = -jar
    if source.nefc:
        mujoco.mj_constraintUpdate(mjm, source, jar, None)
    hessian = direction_matrix(source, jac, jar, mass)
    source.qfrc_smooth[:] = hessian @ search - jac.T @ source.efc_force
    source.qacc_smooth[:] = np.linalg.solve(mass, source.qfrc_smooth)
    return SimpleNamespace(source=source, mass=mass, jac=jac, search=search, jar=jar, rate=rate, case=case)


def traced_search(model):
    from neuron_sim.solver.linesearch.solver_linesearch import kernel as _solver_linesearch
    prepare, emit = _solver_linesearch._prepare, _solver_linesearch.emit_linesearch
    trace = {}

    def observe(arena, *args):
        evaluate = prepare(arena, *args)

        def record(alpha):
            point = evaluate(alpha)
            index = len(trace) // 4
            for field, value in zip(('trial', 'delta', 'slope', 'curve'), point, strict=True):
                trace[f'{field}{index}'] = arena.cx.binary('copy', value.tile)
            return point

        return record

    def traced(*args, **kwargs):
        return emit(*args, **kwargs) | trace

    with (patch.object(_solver_linesearch, '_prepare', observe),
          patch.object(_solver_linesearch, 'emit_linesearch', traced)):
        return _solver_linesearch._build(model, 1, diagnostics=True)


def mixed_cone_zones_prepare():
    from neuron_sim.solver.core.solver_common import kernel as _solver
    mjm = scene()
    model = loader.put_model(mjm).cast(np.float32)
    init = Probe(_solver.build(model))
    line = Probe(traced_search(model))
    refresh = Probe(replace(_solver.build(model, update_only=True), segment='constraint_refresh'))
    return mjm, model, init, line, refresh


def mixed_cone_zones_execute(device, count):
    from neuron_sim.runtime import device as _device
    mjm, model, init, line, refresh = device
    samples = [sample(mjm, MIXED_CONE_ZONES_CASES[env % len(MIXED_CONE_ZONES_CASES)]) for env in range(count)]
    if count > 128:
        samples[-1] = sample(mjm, 'MTT')
    data = loader.put_data(mjm, [item.source for item in samples], model, np.float32)
    data = data.replace(qacc=np.zeros_like(data.qacc))
    for env, item in enumerate(samples):
        size = item.source.nefc
        np.testing.assert_array_equal(data.efc_active[env], np.arange(14) < size)
        np.testing.assert_array_equal(data.efc_J[env, :size], item.jac.astype(np.float32))
    state = _device.upload(model, data)
    batches = (count + 127) // 128
    shapes = dict(search=(6,), Ma=(6,), Jaref=(14,), active=(14,), fri=(3, 6), u=(3, 6), dm=(3,), h=(3, 36))
    for name in ('search', *init.kernel.output_names, *line.kernel.output_names):
        if name not in state.fields:
            state.fields[name] = shapes.get(name, ()), np.dtype(np.int32 if name == 'active' else np.float32)
            state.tensors[name] = [None] * batches
    calls = []

    def upload(name, values):
        padded = values[np.arange(128 * batches) % count]
        return [_device._upload_batch(block, name, None) for block in np.split(padded, batches)]

    def launch(probe, label):
        before = len(calls)
        _device._launch(probe, state, probe.kernel, calls)
        expected = [min(128, count - offset) for offset in range(0, count, 128)]
        assert [item['nenv'] for item in calls[before:]] == expected
        for item in calls[before:]:
            assert item['executed'] == 'chip' and item['seconds'] > 0
            item['stage'] = label

    def snapshot(label):
        result = {name: _device.read_field(state, name) for name in
                  ('efc_force', 'qfrc_constraint', 'cost', 'gauss', 'active', 'Ma', 'Jaref', 'qacc', 'h')}
        saved = state.tensors['efc_active'], state.tensors['qacc_smooth']
        state.tensors['qacc_smooth'] = state.tensors['qacc']
        costs = []
        for rows in (slice(0, 1), *(rows for rows, _ in groups(samples[0].source, samples[0].jar, samples[0].rate))):
            mask = np.zeros_like(data.efc_active)
            mask[:, rows] = data.efc_active[:, rows]
            state.tensors['efc_active'] = upload('efc_active', mask)
            launch(refresh, f'{label}:row{rows.start}')
            costs.append(_device.read_field(state, 'cost'))
        state.tensors['efc_active'], state.tensors['qacc_smooth'] = saved
        return result | dict(parts=np.stack(costs, axis=1))

    state.tensors['search'] = upload('search', np.stack([item.search for item in samples]))
    launch(init, 'initial')
    start = snapshot('initial')
    launch(refresh, 'restore')
    launch(line, 'search')
    step = {name: _device.read_field(state, name) for name in line.kernel.output_names}
    launch(refresh, 'accepted')
    end = snapshot('accepted')
    faults = {}
    if count == len(MIXED_CONE_ZONES_CASES):
        for fault in FAULTS:
            jar = end['Jaref'].copy()
            if fault == 'adjacent_width':
                jar[:, 8:14] = end['Jaref'][:, 7:13]
            elif fault == 'stale_zone':
                jar[:, 8] = start['Jaref'][:, 8]
            elif fault == 'no_twist':
                jar[:, 7] = 0
            else:
                jar[:, 12:14] = 0
            state.tensors['Jaref'] = upload('Jaref', jar)
            launch(refresh, fault)
            faults[fault] = _device.read_field(state, 'efc_force')
    stats = {probe.kernel.segment: probe.stats for probe in (init, line, refresh)}
    return SimpleNamespace(mjm=mjm, samples=samples, start=start, step=step, end=end, calls=calls, stats=stats,
                           faults=faults)


def field(name, actual, expected):
    floor, tol = MIXED_CONE_ZONES_TOLS.lookup(MIXED_CONE_ZONES_KEY, name, 'chip')
    result = metrics.check_array(name, np.atleast_1d(actual), np.atleast_1d(expected).astype(float),
                                 floor, tol, np.float32)
    assert result.ok, result.line()
    np.testing.assert_array_less(abs(np.asarray(actual, float) - expected),
                                 16 * np.finfo(np.float32).eps * (1 + np.abs(expected)), err_msg=name)
    return result


def mixed_cone_zones_point(batch, env, index, checks):
    item = batch.samples[env]
    source, rate = item.source, item.rate
    values = batch.end if index else batch.start
    alpha = float(batch.step[f'trial{index}'][env])
    jar = item.jar + alpha * rate
    force = np.zeros(14)
    active = np.zeros(14, np.int32)
    parts = np.zeros(4)
    cost = np.zeros(1)
    if source.nefc:
        mujoco.mj_constraintUpdate(batch.mjm, source, jar, cost)
        force[:source.nefc] = source.efc_force
        active[:source.nefc] = source.efc_state == mujoco.mjtConstraintState.mjCNSTRSTATE_QUADRATIC
        parts[0] = .5 * source.efc_D[0] * jar[0]**2
    actual = values['efc_force'][env]
    checks.append(field('efc_force', actual, force))
    np.testing.assert_array_equal(actual[force == 0], 0)
    np.testing.assert_array_equal(values['active'][env], active)
    checks.append(field('qfrc_constraint', values['qfrc_constraint'][env], item.jac.T @ force[:source.nefc]))
    offset = alpha * item.search.astype(float) - source.qacc_smooth
    gauss = .5 * offset @ item.mass @ offset
    checks.append(field('solver_cost', values['gauss'][env], gauss))
    checks.append(field('solver_cost', values['cost'][env], cost[0] + gauss))
    slopes = [item.search @ item.mass @ offset]
    curves = [item.search @ item.mass @ item.search]
    if source.ne:
        slopes.append(-force[0] * rate[0])
        curves.append(source.efc_D[0] * rate[0]**2)
    cones = []
    for number, (rows, cone) in enumerate(groups(source, item.jar, rate), 1):
        region = zone(cone, alpha)
        residual = jar[rows]
        radius = np.linalg.norm(residual[1:] * cone['friction'])
        if region == 'B':
            parts[number] = .5 * cone['D'] @ residual**2
        elif region == 'M':
            parts[number] = .5 * cone['D'][0] * (residual[0] - radius)**2 / (1 + cone['mu']**2)
        device_zone = 'B' if values['active'][env, rows.start] else 'M' if actual[rows.start] > 0 else 'T'
        assert device_zone == region
        width = len(residual)
        velocity = rate[rows]
        slope = -actual[rows] @ velocity
        block = values['h'][env, number - 1].reshape(6, 6)[:width, :width]
        curvature = velocity @ block @ velocity + (values['active'][env, rows] * cone['D']) @ velocity**2
        checks.extend(metrics.check_line_derivatives(alpha, 'chip', slope=slope, curvature=curvature, cone=cone))
        deriv, curve, *_ = metrics.cone_derivatives(**cone, alpha=alpha)
        slopes.append(deriv)
        curves.append(curve)
        cones.append(dict(address=rows.start, dim=width, mu=cone['mu'], friction=cone['friction'].tolist(),
                          zone=region, Jaref=values['Jaref'][env, rows].tolist(), Jv=rate[rows].tolist(),
                          force=actual[rows].tolist(), cost=float(values['parts'][env, number]), slope=float(slope),
                          curvature=float(curvature)))
    checks.append(field('solver_cost', values['parts'][env], parts))
    for name, terms in (('slope', slopes), ('curve', curves)):
        measured = batch.step[f'{name}{index}'][env]
        assert abs(float(measured) - sum(terms)) <= 16 * np.finfo(np.float32).eps * (1 + sum(map(abs, terms))), name
    return dict(cones=cones, cost=float(values['cost'][env]), gauss=float(values['gauss'][env]),
                equality_cost=float(values['parts'][env, 0]), slope=float(batch.step[f'slope{index}'][env]),
                curvature=float(batch.step[f'curve{index}'][env]))


def mixed_cone_zones_verify(batch, env):
    item, step = batch.samples[env], batch.step
    source, search = item.source, item.search
    start = batch.start['qacc'][env]
    alpha, improvement = step['alpha'][env], step['improvement'][env]
    assert step['neval'][env] == 2 and step['source_index'][env] == 1
    assert step['trial0'][env] == step['delta0'][env] == 0
    assert step['trial1'][env] == alpha > 0 and step['delta1'][env] == -improvement < 0
    np.testing.assert_array_equal(start, 0)
    np.testing.assert_array_equal(batch.start['Ma'][env], 0)
    np.testing.assert_array_equal(batch.start['Jaref'][env, :source.nefc], item.jar)
    np.testing.assert_array_equal(step['Jaref'][env, source.nefc:], 0)
    checks = metrics.check_newton_direction(batch.mjm, source, start, MIXED_CONE_ZONES_KEY, MIXED_CONE_ZONES_TOLS,
                                            'chip', search=search)
    checks += metrics.check_line_search(batch.mjm, source, start, search, alpha, improvement, MIXED_CONE_ZONES_KEY,
                                        MIXED_CONE_ZONES_TOLS, 'chip')
    checks += metrics.check_line_update(batch.mjm, source, start, search, alpha, step['qacc'][env], step['Ma'][env],
                                        step['Jaref'][env, :source.nefc], level='chip')
    initial, final = (mixed_cone_zones_point(batch, env, index, checks) for index in (0, 1))
    if source.ncon:
        assert ''.join(group['zone'] for group in initial['cones']) == item.case
        changes = {(before['zone'], after['zone'])
                   for before, after in zip(initial['cones'], final['cones'], strict=True)}
        assert changes == ({('T', 'M'), ('M', 'B')} if 'T' in item.case else {('B', 'M'), ('M', 'T')})
    assert abs(initial['cost'] - final['cost'] - float(improvement)) <= 16 * np.finfo(np.float32).eps * (
        1 + initial['cost'] + final['cost'])
    errors = {}
    for result in checks:
        assert result.ok, (env, result.line())
        errors[result.field] = max(errors.get(result.field, 0.), float(result.err / result.tol))
    return dict(case=item.case, search=search.tolist(), alpha=float(alpha), improvement=float(improvement),
                initial=initial, accepted=final, error_over_tolerance=errors)


@pytest.fixture(scope='module')
def device():
    return mixed_cone_zones_prepare()


@pytest.fixture(scope='module')
def mixed(device):
    return mixed_cone_zones_execute(device, len(MIXED_CONE_ZONES_CASES))


@pytest.mark.parametrize('case', MIXED_CONE_ZONES_CASES)
def test_mixed_zones(mixed, case):
    mixed_cone_zones_verify(mixed, MIXED_CONE_ZONES_CASES.index(case))


@pytest.mark.parametrize('count', [1, 129])
def test_batches(device, count):
    batch = mixed_cone_zones_execute(device, count)
    for env in range(count):
        mixed_cone_zones_verify(batch, env)


@pytest.mark.parametrize('fault', FAULTS)
def test_reject_fault(mixed, fault):
    env = MIXED_CONE_ZONES_CASES.index('MBM' if fault == 'no_twist' else 'MMB')
    mixed_cone_zones_verify(mixed, env)
    bad = copy(mixed)
    bad.end = mixed.end | dict(efc_force=mixed.faults[fault])
    with pytest.raises(AssertionError, match='efc_force'):
        mixed_cone_zones_verify(bad, env)


def mixed_cone_zones_record():
    device = mixed_cone_zones_prepare()
    runs = []
    for count in (1, len(MIXED_CONE_ZONES_CASES), 129):
        batch = mixed_cone_zones_execute(device, count)
        rows = [mixed_cone_zones_verify(batch, env) for env in range(count)]
        ratios = {}
        for row in rows:
            for name, ratio in row.pop('error_over_tolerance').items():
                ratios[name] = max(ratios.get(name, 0.), ratio)
        for fault in batch.faults:
            test_reject_fault(batch, fault)
        calls = [{key: call[key] for key in ('stage', 'kernel', 'executed', 'nenv', 'seconds')} for call in batch.calls]
        runs.append(dict(nenv=count, launches=calls, max_error_over_tolerance=ratios, rejected=list(batch.faults),
                         samples=rows if count == len(MIXED_CONE_ZONES_CASES) else [rows[-1]]))
    return dict(target='trn2', logical_core=0, G=1, dtype='float32', utc=datetime.now(UTC).isoformat(),
                kernels=batch.stats, runs=runs)


ZERO_JP_LINESEARCH_TOLS = metrics.Tolerances.load()
ZERO_JP_LINESEARCH_CASES = ('mixed', 'changed', 'reordered', 'exit', 'static', 'static_changed', 'reverse')
POINT = ('step', 'delta', 'slope', 'curvature')


def zero_jp_linesearch_diagnostic(model):
    from neuron_sim.solver.linesearch.solver_linesearch import kernel as search
    prepare, emit = search._prepare, search.emit_linesearch
    operation, total = search._Tile.op, search._Tile.total
    outputs = {}

    def observe(arena, model, fields, jv, mv):
        evaluate = prepare(arena, model, fields, jv, mv)
        index = 0

        def save(name, value):
            tile = arena.cx.temp(*value.tile.shape)
            arena.cx.issue('copy', tile, value.tile)
            outputs[name] = tile

        save('jp', jv)

        def compare(value, name, other=None):
            result = operation(value, name, other)
            if name == 'lt' and value.tile.shape == jv.tile.shape and f'end_{index}' not in outputs:
                save(f'end_{index}', value)
                save(f'active_{index}', result)
                negative = result.where(value, 0.)
                save(f'cost_{index}', fields['efc_D'] * .5 * negative * negative)
            return result

        def reduce(value):
            if value.tile.shape == jv.tile.shape and f'change_{index}' not in outputs:
                save(f'change_{index}', value)
            return total(value)

        def record(alpha):
            nonlocal index
            with patch.object(search._Tile, 'op', compare), patch.object(search._Tile, 'total', reduce):
                point = evaluate(alpha)
            for name, value in zip(POINT, point, strict=True):
                save(f'{name}_{index}', value)
            index += 1
            return point

        return record

    def traced(*args, **kwargs):
        return emit(*args, **kwargs) | outputs

    with patch.object(search, '_prepare', observe), patch.object(search, 'emit_linesearch', traced):
        kernel = search._build(model, 1, diagnostics=True)
    return replace(kernel, segment='zero_jp_linesearch_trace')


def zero_jp_linesearch_problem():
    slide = '<body><joint type="slide" {}/><geom size=".1" mass="1" contype="0" conaffinity="0"/></body>'
    bodies = slide.format('range="0 1" solimplimit=".5 .5 .01"') * 4 + slide.format('') * 2
    mjm = mujoco.MjModel.from_xml_string(
        f'<mujoco><option gravity="0 0 0" ls_iterations="3" tolerance="1e-6"/><worldbody>{bodies}</worldbody></mujoco>')
    return mjm, loader.put_model(mjm).cast(np.float32)


def zero_jp_linesearch_batch(mjm, model, count):
    sources, directions, orders = [], [], []
    lanes = np.resize(ZERO_JP_LINESEARCH_CASES, count)
    for lane in lanes:
        source = mujoco.MjData(mjm)
        source.qpos[:4] = -.1
        direction = [0, 1, 0, -1, 1, 0]
        source.qfrc_applied[4] = 7
        residual = [-2, -1, 2, 1.5]
        if lane in ('changed', 'static_changed'):
            residual[0], residual[2] = -8, -3
        if lane == 'exit':
            direction = [0, 1, 0, 1, 1, 1]
            residual[3] = -.5
            source.qfrc_applied[4] = 10.5
        if lane.startswith('static'):
            direction = [0, 0, 0, 0, 1, 0]
        if lane == 'reverse':
            direction = [-value for value in direction]
        source, = testing.staged(mjm, [source], 'mj_fwdPosition', 'mj_fwdVelocity', 'mj_fwdActuation',
                                 'mj_fwdAcceleration')
        source.efc_aref[:] = -np.array(residual)
        sources.append(source)
        directions.append(direction)
        orders.append([3, 0, 1, 2] if lane == 'reordered' else [0, 1, 2, 3])
    data = loader.put_data(mjm, sources, model, np.float32)
    slots = np.arange(0, 8, 2)
    np.testing.assert_array_equal(data.efc_active, data.efc_D)
    np.testing.assert_array_equal(data.efc_active[:, slots], True)
    for name in ('efc_J', 'efc_D', 'efc_aref', 'efc_active', 'efc_frictionloss'):
        field = getattr(data, name)
        field[:, slots] = field[np.arange(count)[:, None], slots[orders]]
    ctx = replace(init_context(model, data, np.zeros_like(data.qacc_smooth)), search=np.array(directions, np.float32))
    return SimpleNamespace(mjm=mjm, sources=sources, lanes=lanes, slots=slots[np.argsort(orders, axis=1)],
                           ctx=ctx, data=data)


def zero_jp_linesearch_launch(probe, case):
    from neuron_sim.runtime import device as _device
    kernel, count = probe.kernel, case.data.nenv
    fields = {name: getattr(case.ctx if hasattr(case.ctx, name) else case.data, name) for name in kernel.input_names}
    state = _device.DeviceData(count, np.float32, {}, {}, {})
    batches = list(kernel.batches(SimpleNamespace(nenv=count, **fields)))
    for index, name in enumerate(kernel.input_names):
        state.fields[name] = (fields[name].shape[1:], fields[name].dtype)
        shape = (128, *fields[name].shape[1:])
        state.tensors[name] = [_device._upload_batch(args[index].reshape(shape), name, None) for args in batches]
    for name, shape in zip(kernel.output_names, probe.shapes, strict=True):
        if name not in fields:
            state.fields[name] = ((shape[2],) if shape[2] > 1 else (), np.dtype('f4'))
            state.tensors[name] = [None] * len(batches)
    events = []
    _device._launch(probe, state, kernel, events)
    assert [event['nenv'] for event in events] == [min(128, count - start) for start in range(0, count, 128)]
    assert all(event['executed'] == 'chip' and event['seconds'] > 0 for event in events)
    assert state.written == set(kernel.output_names)
    values = {name: _device.read_field(state, name) for name in kernel.output_names}
    assert all(value.dtype == np.float32 and np.isfinite(value).all() for value in values.values())
    return values, events


class Reference(solver32.Line):
    def eval(self, alpha):
        result = super().eval(alpha)
        self.history.append((alpha, *result))
        return result


def zero_jp_linesearch_verify(case, actual, env):
    mjm, source, ctx = case.mjm, case.sources[env], case.ctx
    slots = case.slots[env]
    start, direction = ctx.qacc[env], ctx.search[env]
    prob = solver32.Problem(mjm, source, np.float64)
    line = Reference(prob, start, prob.M @ start, prob.J @ start - prob.aref, direction.astype(float))
    line.history = []
    opt = mjm.opt
    tolerance = opt.tolerance * opt.ls_tolerance
    accepted, improvement, _ = solver32.line_search(line, tolerance, opt.ls_iterations, prob.scale)
    assert actual['neval'][env] == len(line.history) == line.neval
    jp = actual['jp'][env, slots]
    np.testing.assert_array_equal(jp, line.Jv)
    fixed = jp == 0
    assert fixed.any() and np.all(line.Jaref[fixed] != 0)
    initial = .5 * prob.D * np.minimum(line.Jaref, 0)**2
    assert initial[fixed].sum() > 0
    points = []
    for index, expected in enumerate(line.history):
        step, delta, slope, curvature = (actual[f'{name}_{index}'][env] for name in POINT)
        end, active, cost, change = (actual[f'{name}_{index}'][env, slots]
                                     for name in ('end', 'active', 'cost', 'change'))
        residual = line.Jaref + step * line.Jv
        np.testing.assert_array_equal(end, residual, err_msg='residual')
        np.testing.assert_array_equal(active, residual < 0, err_msg='partition')
        np.testing.assert_array_equal(cost, .5 * prob.D * np.minimum(residual, 0)**2, err_msg='absolute')
        np.testing.assert_array_equal(change, cost - initial, err_msg='row delta')
        np.testing.assert_array_equal(change[fixed], 0.)
        mass_delta = step * (step * .5 * (direction @ line.Mv) - direction @ prob.qfrc_smooth)
        assert delta == mass_delta + change[~fixed].sum(), 'relative cost'
        np.testing.assert_array_equal([step, delta, slope, curvature], expected, err_msg='trial')
        points.append(dict(alpha=float(step), delta=float(delta), slope=float(slope), curvature=float(curvature),
                           residual=end.tolist(), active=active.tolist(), row_cost=cost.tolist(),
                           row_delta=change.tolist(), static_cost=float(cost[fixed].sum()),
                           moving_delta=float(change[~fixed].sum()), mass_delta=float(mass_delta)))
    chosen = int(actual['source_index'][env])
    assert 0 <= chosen < len(points) and actual['source_index'][env] == chosen
    alpha, gain = actual['alpha'][env], actual['improvement'][env]
    assert alpha == points[chosen]['alpha'] == accepted and gain == -points[chosen]['delta'] == improvement
    results = metrics.check_line_search(mjm, source, start, direction, alpha, gain, ZERO_JP_LINESEARCH_KEY,
                                        ZERO_JP_LINESEARCH_TOLS, 'kernel')
    results += metrics.check_line_update(mjm, source, start, direction, alpha, qacc=actual['qacc'][env],
                                         Ma=actual['Ma'][env], Jaref=actual['Jaref'][env, slots], level='kernel')
    assert all(item.ok for item in results), [item.line() for item in results if not item.ok]
    np.testing.assert_array_equal(actual['Jaref'][env, slots], points[chosen]['residual'])
    return line.history, dict(slots=slots.tolist(), direction=direction.tolist(), jp=jp.tolist(), trials=points,
                              neval=int(actual['neval'][env]),
                              source_index=chosen, alpha=float(alpha), improvement=float(gain),
                              ratios={item.field: float(item.err / item.tol) for item in results})


def zero_jp_linesearch_measure(mjm, model, probes, count):
    from tests.support import kernel_contract_checks as _testing
    case = zero_jp_linesearch_batch(mjm, model, count)
    public, events = zero_jp_linesearch_launch(probes[0], case)
    actual, trace_events = zero_jp_linesearch_launch(probes[1], case)
    for name, value in public.items():
        np.testing.assert_array_equal(value, actual[name], strict=True)
    padding = ~case.data.efc_active
    for name in ('jp', 'Jaref'):
        np.testing.assert_array_equal(actual[name][padding], 0.)
    reports, histories = {}, []
    for env, lane in enumerate(case.lanes):
        history, report = zero_jp_linesearch_verify(case, actual, env)
        histories.append(history)
        assert reports.setdefault(str(lane), report) == report
    for index in range(mjm.opt.ls_iterations):
        valid = actual['neval'] > index
        for name in ('end', 'active', 'cost', 'change'):
            np.testing.assert_array_equal(actual[f'{name}_{index}'][padding], 0.)
        expected = np.array([history[index][:2] for history in histories if index < len(history)], np.float32).T
        _testing.assert_kernel_fields(ZERO_JP_LINESEARCH_KEY, '*', dict(ls_step=actual[f'step_{index}'][valid],
                                                                        ls_improvement=-actual[f'delta_{index}'][valid]),
                                      dict(ls_step=expected[0], ls_improvement=-expected[1]))
    return case, actual, dict(nenv=count, launches=events + trace_events, cases=reports)


@pytest.fixture(scope='module')
def runs():
    from neuron_sim.solver.linesearch.solver_linesearch import kernel as search
    mjm, model = zero_jp_linesearch_problem()
    probes = [Probe(search.build(model)), Probe(zero_jp_linesearch_diagnostic(model))]
    batches = {count: zero_jp_linesearch_measure(mjm, model, probes, count) for count in (1, 7, 129)}
    cases = batches[129][2]['cases']
    records = []
    for case, _, report in batches.values():
        assert all(cases[name] == value for name, value in report['cases'].items())
        records.append(dict(nenv=case.data.nenv, launches=report['launches'],
                            counts={name: int(np.sum(case.lanes == name)) for name in report['cases']}))
    return batches


@pytest.mark.parametrize('count', [1, 7, 129])
def test_mixed(runs, count):
    points = runs[count][2]['cases']['mixed']['trials']
    assert len(points) == 3
    assert points[0]['active'] == [1, 1, 0, 0] and points[1]['active'] == [1, 0, 0, 1]
    assert points[1]['slope'] != 0 and points[-1]['slope'] == 0


@pytest.mark.parametrize('base,changed', [('mixed', 'changed'), ('static', 'static_changed')])
def test_constant_shift(runs, base, changed):
    cases = runs[129][2]['cases']
    left, right = cases[base], cases[changed]
    assert left['jp'] == right['jp'] and left['direction'] == right['direction']
    for before, after in zip(left['trials'], right['trials'], strict=True):
        assert before['static_cost'] != after['static_cost']
        for key in ('alpha', 'delta', 'slope', 'curvature', 'row_delta'):
            assert before[key] == after[key]
    assert left['alpha'] == right['alpha'] and left['improvement'] == right['improvement']


def test_permutation(runs):
    cases = runs[7][2]['cases']
    assert cases['mixed']['slots'] != cases['reordered']['slots']
    assert cases['mixed']['trials'] == cases['reordered']['trials']


def test_static_mass_only(runs):
    case = runs[7][2]['cases']['static']
    assert not any(case['jp']) and case['alpha'] != 0
    assert all(point['delta'] == point['mass_delta'] for point in case['trials'])


def test_curvature_drop(runs):
    points = runs[7][2]['cases']['exit']['trials']
    assert points[0]['curvature'] > points[1]['curvature'] > 0


def test_reverse(runs):
    cases = runs[7][2]['cases']
    assert cases['reverse']['alpha'] == -cases['mixed']['alpha'] < 0
    assert cases['reverse']['improvement'] == cases['mixed']['improvement']


@pytest.mark.parametrize('field,value,error', [('end_1', 0, 'residual'), ('cost_1', 0, 'absolute'),
                                                ('active_1', 0, 'partition'), ('delta_1', 2, 'relative cost'),
                                                ('slope_1', 0, 'trial'), ('curvature_1', 0, 'trial')])
def test_reject_mutation(runs, field, value, error):
    case, actual, _ = runs[7]
    bad = actual[field].copy()
    if bad.ndim == 2:
        bad[0, case.slots[0, 0]] = value
    else:
        bad[0] = bad[0] + value if field == 'delta_1' else value
    with pytest.raises(AssertionError, match=error):
        zero_jp_linesearch_verify(case, actual | {field: bad}, 0)


LANES = ('earlier', 'leave', 'enter', 'idle')
SEARCH_BUDGET_PREFIX_CASES = LANES * 32 + ('earlier',)
ORDER = (4, 2, 3, 4, 3, 2)


def search_budget_prefix_prepare(budget):
    from neuron_sim.solver.linesearch.solver_linesearch import kernel as _solver_linesearch
    mjm, sources, model, data, direction = inputs(budget, SEARCH_BUDGET_PREFIX_CASES)
    assert mjm.opt.ls_iterations == model.opt.ls_iterations == budget
    ctx = replace(init_context(model, data, data.qacc), search=direction)
    history = [[] for _ in SEARCH_BUDGET_PREFIX_CASES]
    probe = search_budget_prefix_reference._probe

    def record(evaluate, alpha, active, previous):
        point = probe(evaluate, alpha, active, previous)
        for env in np.flatnonzero(active):
            history[env].append((float(point.alpha[env]), float(-point.cost[env])))
        return point

    with patch.object(search_budget_prefix_reference, '_probe', record):
        _, alpha, delta = search_budget_prefix_reference.linesearch_result(model, data, ctx)
    for env, visited in enumerate(history):
        assert len(visited) <= budget
        if visited:
            assert (alpha[env], -delta[env]) == max(visited, key=lambda point: point[1])
        else:
            assert not direction[env].any() and alpha[env] == delta[env] == 0
    return SimpleNamespace(mjm=mjm, sources=sources, model=model, data=data, ctx=ctx, history=history,
                           public=_solver_linesearch.build(model), trace=diagnostic_kernel(model))


def resident_search(case):
    from neuron_sim.runtime import device as _device
    from neuron_sim.solver.core.solver_common import kernel as _solver
    from tests.support import kernel_contract_checks as _testing
    model, data = case.model, case.data
    init = _solver.build(model)
    refresh = replace(_solver.build(model, update_only=True), segment='constraint_refresh')
    state = _device.upload(model, data)
    shapes = dict(search=(1,), Ma=(1,), Jaref=(4,), active=(4,), h=(1,))
    for name in ('search', *init.output_names, *case.public.output_names):
        if name not in state.fields:
            state.fields[name] = shapes.get(name, ()), np.dtype(np.int32 if name == 'active' else np.float32)
            state.tensors[name] = [None, None]
    padded = np.concatenate((case.ctx.search, np.repeat(case.ctx.search[:1], 256 - data.nenv, axis=0)))
    state.tensors['search'] = [_device._upload_batch(block, 'search', None) for block in np.split(padded, 2)]
    launches = []
    kernels = (init, case.public, refresh)
    for kernel in kernels:
        _device._launch(model, state, kernel, launches)
    assert [(item['kernel'], item['executed'], item['nenv']) for item in launches] == [
        (kernel.segment, 'chip', count) for kernel in kernels for count in (128, 1)]
    actual = _testing.resident_view(model, state).read(*case.public.output_names, *FIELDS)
    assert np.isin(actual['active'], [0, 1]).all()
    actual['active'] = actual['active'].astype(bool)
    trace, diagnostics = search_budget_prefix_launch(case, case.trace)
    for name in case.public.output_names:
        np.testing.assert_array_equal(actual[name], trace[name], strict=True)
    return trace | actual, launches + diagnostics


def check_commit(case, actual, env):
    visited = case.history[env]
    index = actual['source_index'][env]
    if not visited:
        assert index == actual['alpha'][env] == actual['improvement'][env] == 0
        return
    assert index in range(len(visited)), 'outside visited prefix'
    assert index == max(range(len(visited)), key=lambda pos: visited[pos][1]), 'wrong visited point'
    assert actual['alpha'][env] == actual[f'alpha_{int(index)}'][env], 'foreign alpha'
    assert actual['improvement'][env] == -actual[f'delta_{int(index)}'][env], 'foreign improvement'
    for pos, (alpha, improvement) in enumerate(visited):
        for field, got, want in (('ls_step', actual[f'alpha_{pos}'][env], alpha),
                                 ('ls_improvement', -actual[f'delta_{pos}'][env], improvement)):
            floor, limit = TOLS.lookup(KEY, field, 'chip')
            assert abs(float(got) - want) <= limit * (abs(want) + floor), (env, pos, field)


def search_budget_prefix_verify(case, actual):
    for env in range(len(SEARCH_BUDGET_PREFIX_CASES)):
        check_commit(case, actual, env)
    ratios = check_line(case.mjm, case.sources, case.ctx, actual)
    expected = replay(case.model, case.data, case.ctx, actual['alpha'])
    ratios.update(check_refresh(actual, expected))
    ratios['constraint'] = check_mujoco(case.mjm, case.sources, actual)
    return ratios


def witness(case, actual, env):
    fields = ('source_index', 'alpha', 'improvement', 'cost', 'Jaref', 'efc_force', 'active', 'qfrc_constraint')
    probes = [[float(actual[f'alpha_{pos}'][env]), -float(actual[f'delta_{pos}'][env])]
              for pos in range(len(case.history[env]))]
    return dict(search=case.ctx.search[env].tolist(), initial_Jaref=case.ctx.Jaref[env].tolist(),
                reference_alpha_improvement=case.history[env], chip_alpha_improvement=probes,
                **{name: actual[name][env].tolist() for name in fields})


@pytest.fixture(scope='module')
def search_budget_prefix_runs():
    from neuron_sim.runtime import device as _device
    cases = {budget: search_budget_prefix_prepare(budget) for budget in (2, 3, 4)}

    def field(sample, name):
        return getattr(sample.ctx if hasattr(sample.ctx, name) else sample.data, name)

    for case in cases.values():
        for name in (*case.public.input_names, 'efc_aref', 'qacc_smooth'):
            np.testing.assert_array_equal(field(case, name), field(cases[2], name), strict=True)
    results = {}
    opt = cases[2].mjm.opt
    report = dict(target='trn2', core=_device._CORE, dtype='float32', nenv=len(SEARCH_BUDGET_PREFIX_CASES), G=1,
                  solver='Newton', tolerance=opt.tolerance, ls_tolerance=opt.ls_tolerance,
                  key=KEY, level='chip', slots=ROWS, start=cases[2].ctx.qacc[0].tolist(),
                  configurations={}, runs=[])
    for budget in ORDER:
        case = cases[budget]
        actual, launches = resident_search(case)
        ratios = search_budget_prefix_verify(case, actual)
        report['runs'].append(dict(ls_iterations=case.model.opt.ls_iterations, launches=launches, max_ratios=ratios))
        if budget in results:
            for name in (*case.public.output_names, *FIELDS, 'source_index'):
                np.testing.assert_array_equal(actual[name], results[budget][1][name], strict=True)
        else:
            results[budget] = case, actual
            report['configurations'][budget] = {lane: witness(case, actual, env) for env, lane in enumerate(LANES)}
    json.dumps(report, allow_nan=False)
    return results


@pytest.mark.parametrize('lane', LANES)
def test_prefix(search_budget_prefix_runs, lane):
    env = LANES.index(lane)
    histories = [search_budget_prefix_runs[budget][0].history[env] for budget in sorted(search_budget_prefix_runs)]
    for short, long in zip(histories[:-1], histories[1:], strict=True):
        assert short == long[:len(short)]
    if lane == 'leave':
        assert len(histories[0]) < len(histories[1]) < 4 and histories[1] == histories[2]
    if lane in ('earlier', 'enter'):
        assert len(histories[2]) == 4
        assert search_budget_prefix_runs[2][1]['alpha'][env] != search_budget_prefix_runs[4][1]['alpha'][env]


@pytest.mark.parametrize(('target', 'donor', 'reason'),
                         [(2, 4, 'outside visited prefix'), (4, 2, 'wrong visited point')])
def test_foreign_commit(search_budget_prefix_runs, target, donor, reason):
    case, output = search_budget_prefix_runs[target]
    wrong = output.copy()
    for name in (*case.public.output_names, *FIELDS, 'source_index'):
        wrong[name] = output[name].copy()
        wrong[name][-1] = search_budget_prefix_runs[donor][1][name][-1]
    with pytest.raises(AssertionError, match=reason):
        check_commit(case, wrong, -1)


@pytest.mark.parametrize('field', ['alpha', 'improvement'])
def test_foreign_value_with_local_index(search_budget_prefix_runs, field):
    case, output = search_budget_prefix_runs[2]
    with pytest.raises(AssertionError, match=f'foreign {field}'):
        check_commit(case, output | {field: search_budget_prefix_runs[4][1][field]}, -1)


@pytest.mark.parametrize('field', ['efc_force', 'cost', 'qfrc_constraint'])
def test_foreign_response(search_budget_prefix_runs, field):
    case, output = search_budget_prefix_runs[4]
    expected = replay(case.model, case.data, case.ctx, output['alpha'])
    with pytest.raises(AssertionError, match=field):
        check_refresh(output | {field: search_budget_prefix_runs[2][1][field]}, expected)


MIXED_CROSSING_CASES = {
    'release': (.9375, -255/256, -1.25, -1, (False, True), (True, False)),
    'engage': (0, 74/128, 8.5, 1, (True, False), (False, True)),
    'both_inside': (-.1875, 63/512, 1.75, 1, (False, False), (True, True)),
    'friction_only': (-1, 4, 1.75, 1, (False, False), (True, False)),
    'limit_only': (-3, 63/128, 1.75, 1, (False, False), (False, True)),
    'idle': (.0625, -2, -1, 0, (True, True), (True, True)),
}


def mixed_crossing_problem(lanes):
    mjm = mujoco.MjModel.from_xml_string('''<mujoco>
      <option solver="Newton" ls_iterations="3" gravity="0 0 0"/>
      <worldbody><body><joint name="slide" type="slide" frictionloss=".75" range="-1 1"/>
        <geom size=".1" mass="1"/></body></worldbody>
      <equality><joint joint1="slide"/></equality></mujoco>''')
    model = loader.put_model(mjm).cast(np.float32)
    start = np.full((len(lanes), 1), .25, np.float32)
    direction = np.empty_like(start)
    sources = []
    for env, name in enumerate(lanes):
        friction, limit, shift, direction[env, 0], _, _ = MIXED_CROSSING_CASES[name]
        source = mujoco.MjData(mjm)
        source.qpos[:] = 1.25
        mujoco.mj_forward(mjm, source)
        np.testing.assert_array_equal(source.efc_J, [1, 1, -1])
        source.efc_D[:] = [1, 6, 128]
        source.efc_R[:] = 1 / source.efc_D
        source.efc_aref[:] = source.efc_J * start[env] - [.5, friction, limit]
        source.qacc_smooth[:] = source.qfrc_smooth[:] = start[env] + shift
        sources.append(source)
    data = loader.put_data(mjm, sources, model, np.float32).replace(qacc=start)
    np.testing.assert_array_equal(data.efc_active, np.tile([True, True, False, True], (len(lanes), 1)))
    return mjm, sources, model, data, direction


@pytest.fixture(scope='module')
def mixed_crossing_batch():
    lanes = np.resize(tuple(MIXED_CROSSING_CASES), 129)
    mjm, sources, model, data, direction = mixed_crossing_problem(lanes)
    actual, launches = execute(model, data, direction)
    entry = replace(init_context(model, data, data.qacc), search=direction)
    case = SimpleNamespace(model=model, data=data, ctx=entry)
    trace, calls = diagnostics.launch(case, diagnostics.diagnostic_kernel(model))
    for key, values in trace.items():
        if key in actual:
            np.testing.assert_array_equal(actual[key], values, err_msg=key)
    selected, alpha, delta = _solver_linesearch.linesearch_result(model, data, entry)
    np.testing.assert_array_equal(actual['alpha'], alpha)
    np.testing.assert_array_equal(actual['improvement'], -delta)
    expected = replay(model, data, entry, actual['alpha'])
    ratios = check_line(mjm, sources, entry, actual)
    ratios['constraint'] = check_mujoco(mjm, sources, actual)
    ratios.update(check_refresh(actual, expected))
    selected_ratios = check_refresh(actual, selected)
    for item in launches + calls:
        assert item['seconds'] > 0 and item['instructions']['DMA'] > 0
    report = dict(nenv=data.nenv, budget=mjm.opt.ls_iterations, target='trn2', visible_core=0,
                  rows=['equality', 'frictionloss', 'masked', 'upper_limit'], probe_columns=['alpha', 'delta'],
                  efc_D=data.efc_D[0].tolist(), frictionloss=data.efc_frictionloss[0, 1].item(),
                  launches=launches + calls, max_ratios=ratios, selected_ratios=selected_ratios)
    return SimpleNamespace(lanes=lanes, data=data, entry=entry, actual=actual, expected=expected, trace=trace,
                           last=replay(model, data, entry, trace['alpha_2']), report=report)


def crossing(batch, name):
    actual, entry, trace = batch.actual, batch.entry, batch.trace
    envs = np.flatnonzero(batch.lanes == name)
    before, after = MIXED_CROSSING_CASES[name][-2:]
    bound = batch.data.efc_frictionloss[envs, 1] / batch.data.efc_D[envs, 1]
    for residual, active, pattern in [(entry.Jaref, entry.active, before), (actual['Jaref'], actual['active'], after)]:
        distance = np.column_stack((abs(residual[envs, 1]) - bound, residual[envs, 3]))
        assert np.all(abs(distance) > EPS * (1 + bound[:, None]))
        np.testing.assert_array_equal(distance < 0, np.tile(pattern, (len(envs), 1)))
        np.testing.assert_array_equal(active[envs][:, [1, 3]], distance < 0)
    index = 0 if name == 'idle' else 1 if name == 'release' else 2
    np.testing.assert_array_equal(actual['neval'][envs], 0 if name == 'idle' else 3)
    np.testing.assert_array_equal(actual['source_index'][envs], index)
    np.testing.assert_array_equal(actual['alpha'][envs], trace[f'alpha_{index}'][envs])
    np.testing.assert_array_equal(actual['improvement'][envs], -trace[f'delta_{index}'][envs])
    if index:
        assert np.all(actual['alpha'][envs] > 0)
        assert np.all(trace[f'delta_{index}'][envs] < np.minimum(0, trace[f'delta_{3-index}'][envs]))
    env = envs[0]
    return dict(start=entry.Jaref[env].tolist(), initial_active=entry.active[env].tolist(),
                qacc0=entry.qacc[env].item(), qacc_smooth=batch.data.qacc_smooth[env].item(),
                constraint_cost=float(actual['cost'][env] - actual['gauss'][env]),
                direction=entry.search[env].item(), bound=bound[0].item(),
                probes=[[trace[f'alpha_{step}'][env].item(), trace[f'delta_{step}'][env].item()]
                        for step in range(int(actual['neval'][env]))],
                **{key: values[env].tolist() for key, values in actual.items()})


@pytest.mark.parametrize('name', MIXED_CROSSING_CASES)
def test_crossing(mixed_crossing_batch, name):
    crossing(mixed_crossing_batch, name)


@pytest.mark.parametrize('field', ['active', 'efc_force', 'qfrc_constraint', 'cost'])
def test_reject_last_probe(mixed_crossing_batch, field):
    wrong = mixed_crossing_batch.actual[field].copy()
    wrong[0] = getattr(mixed_crossing_batch.last, field)[0]
    with pytest.raises(AssertionError, match=field):
        check_refresh(mixed_crossing_batch.actual | {field: wrong}, mixed_crossing_batch.expected)


@pytest.mark.parametrize('row', [1, 3])
def test_reject_stale_active(mixed_crossing_batch, row):
    wrong = mixed_crossing_batch.actual['active'].copy()
    wrong[0, row] = mixed_crossing_batch.entry.active[0, row]
    with pytest.raises(AssertionError, match='active'):
        check_refresh(mixed_crossing_batch.actual | {'active': wrong}, mixed_crossing_batch.expected)


KEY = 'solve_newton@training'
TOLS = metrics.Tolerances.load().for_model('*')
EPS = 16 * np.finfo(np.float32).eps
LINESEARCH_CONSTRAINT_RETURN_CASES = {2: ('reject', 'enter', 'leave', 'idle') * 33 + ('reject',), 3: ('earlier',)}
FIELDS = ('efc_force', 'active', 'qfrc_constraint', 'gauss', 'cost')
ROWS = [0, 1, 3]


def inputs(budget, cases):
    mjm = mujoco.MjModel.from_xml_string(f'''<mujoco>
      <option solver="Newton" ls_iterations="{budget}" gravity="0 0 0"/>
      <worldbody><body><joint name="slide" type="slide" frictionloss="1" range="-1 1"/>
        <geom size=".1" mass="1"/></body></worldbody>
      <equality><joint joint1="slide"/></equality></mujoco>''')
    model = loader.put_model(mjm).cast(np.float32)
    sources = []
    start = np.full((len(cases), 1), .25, np.float32)
    direction = np.ones_like(start)
    for lane, case in enumerate(cases):
        source = mujoco.MjData(mjm)
        source.qpos[:] = 1.25
        mujoco.mj_forward(mjm, source)
        np.testing.assert_array_equal(source.efc_J, [1, 1, -1])
        loss, limit, shift = {
            'reject': (-.375, 4, 1.5), 'earlier': (-1.75, 4, 3.5), 'idle': (.25, 4, 0),
            'enter': (-1.0625, .5, 1.5), 'leave': (-.0625, -.5, -10.5),
        }[case]
        if case in ('leave', 'idle'):
            direction[lane] = -1 if case == 'leave' else 0
        source.efc_D[:] = [1, 8, 1]
        source.efc_R[:] = 1 / source.efc_D
        source.efc_aref[:] = source.efc_J * start[lane] - [.5, loss, limit]
        source.qacc_smooth[:] = source.qfrc_smooth[:] = start[lane] + shift
        sources.append(source)
    data = loader.put_data(mjm, sources, model, np.float32).replace(qacc=start)
    np.testing.assert_array_equal(data.efc_active, np.tile([True, True, False, True], (len(cases), 1)))
    return mjm, sources, model, data, direction


def execute(model, data, direction):
    from neuron_sim.runtime import device as _device
    from neuron_sim.solver.core.solver_common import kernel as _solver
    from neuron_sim.solver.linesearch.solver_linesearch import kernel as _solver_linesearch
    from tests.support import kernel_contract_checks as _testing
    init = _solver.build(model)
    search = _solver_linesearch._build(model, 1, diagnostics=True)
    refresh = replace(_solver.build(model, update_only=True), segment='constraint_refresh')
    state = _device.upload(model, data)
    batches = (data.nenv + 127) // 128
    shapes = dict(search=(1,), Ma=(1,), Jaref=(4,), active=(4,), h=(1,))
    for name in ('search', *init.output_names, *search.output_names):
        if name not in state.fields:
            state.fields[name] = shapes.get(name, ()), np.dtype(np.int32 if name == 'active' else np.float32)
            state.tensors[name] = [None] * batches
    padded = np.pad(direction, ((0, batches * 128 - data.nenv), (0, 0)))
    state.tensors['search'] = [_device._upload_batch(block, 'search', None) for block in padded.reshape(-1, 128, 1)]
    view = _testing.resident_view(model, state)
    launches = []
    for kernel in (init, search, refresh):
        _device._launch(model, state, kernel, launches)
    assert [(item['kernel'], item['executed'], item['nenv']) for item in launches] == [
        (kernel.segment, 'chip', min(128, data.nenv - offset))
        for kernel in (init, search, refresh) for offset in range(0, data.nenv, 128)]
    actual = view.read(*search.output_names, *FIELDS)
    assert np.isin(actual['active'], [0, 1]).all()
    actual['active'] = actual['active'].astype(bool)
    return actual, launches


def replay(model, data, entry, alpha):
    step = alpha[:, None] * entry.search
    return update_constraint(model, data, replace(entry, qacc=entry.qacc + step, Ma=entry.Ma + step,
                                                   Jaref=entry.Jaref + data.efc_J[..., 0] * step))


def check_refresh(actual, expected):
    ratios = {}
    for name in FIELDS:
        got, want = actual[name], getattr(expected, name)
        assert got.shape == want.shape and got.dtype == want.dtype, name
        if name == 'active':
            np.testing.assert_array_equal(got, want, err_msg=name)
            continue
        field = 'solver_cost' if name in ('gauss', 'cost') else name
        floor, tol = TOLS.lookup(KEY, field, 'chip')
        scale = abs(want.astype(float))
        bound = np.minimum(tol * (scale + floor), EPS * (scale + 1))
        ratios[name] = float(np.max(abs(got.astype(float) - want) / bound))
        assert ratios[name] <= 1, (name, ratios[name])
    return ratios


def check_line(mjm, sources, entry, actual):
    ratios = {}
    for lane, source in enumerate(sources):
        start, direction, alpha = entry.qacc[lane], entry.search[lane], actual['alpha'][lane]
        checks = metrics.check_line_search(mjm, source, start, direction, alpha, actual['improvement'][lane],
                                           KEY, TOLS, 'chip')
        checks += metrics.check_line_update(mjm, source, start, direction, alpha, actual['qacc'][lane],
                                            actual['Ma'][lane], actual['Jaref'][lane, ROWS], level='chip',
                                            Ma0=entry.Ma[lane], Jaref0=entry.Jaref[lane, ROWS])
        for result in checks:
            assert result.ok, (lane, result.line())
            ratios[result.field] = max(ratios.get(result.field, 0.), float(result.err / result.tol))
    np.testing.assert_array_equal(actual['Jaref'][:, 2], entry.Jaref[:, 2])
    return ratios


def check_mujoco(mjm, sources, actual):
    costs = np.empty(len(sources))
    for lane, source in enumerate(sources):
        residual = actual['Jaref'][lane, ROWS].astype(float)
        mujoco.mj_constraintUpdate(mjm, source, residual, costs[lane:lane + 1])
        quadratic = source.efc_state == mujoco.mjtConstraintState.mjCNSTRSTATE_QUADRATIC
        np.testing.assert_array_equal(actual['active'][lane, ROWS], quadratic)
        np.testing.assert_array_equal(actual['efc_force'][lane, ROWS], source.efc_force)
    constraint = actual['cost'].astype(float) - actual['gauss']
    ratio = float(np.max(abs(constraint - costs) / (EPS * (abs(costs) + 1))))
    assert ratio <= 1, ('constraint', ratio)
    return ratio


@pytest.fixture(scope='module', params=[2, 3])
def linesearch_constraint_return_batch(request):
    budget = request.param
    cases = LINESEARCH_CONSTRAINT_RETURN_CASES[budget]
    mjm, sources, model, data, direction = inputs(budget, cases)
    actual, launches = execute(model, data, direction)
    entry = replace(init_context(model, data, data.qacc), search=direction)
    probes = []
    probe = linesearch_constraint_return_reference._probe

    def record(evaluate, alpha, active, previous):
        point = probe(evaluate, alpha, active, previous)
        probes.append((active.copy(), point.alpha.copy()))
        return point

    with patch.object(linesearch_constraint_return_reference, '_probe', record):
        selected, alpha, delta = linesearch_constraint_return_reference.linesearch_result(model, data, entry)
    ratios = check_line(mjm, sources, entry, actual)
    ratios['constraint'] = check_mujoco(mjm, sources, actual)
    expected = replay(model, data, entry, actual['alpha'])
    ratios.update(check_refresh(actual, expected))
    check_refresh(actual, selected)
    np.testing.assert_array_equal(actual['alpha'], alpha)
    np.testing.assert_array_equal(actual['improvement'], -delta)
    last = np.zeros_like(alpha)
    witnesses = {}
    for lane, case in enumerate(cases):
        trace = [float(step[lane]) for mask, step in probes if mask[lane]]
        if trace:
            last[lane] = trace[-1]
        if case in ('reject', 'earlier'):
            assert actual['neval'][lane] == budget and actual['source_index'][lane] == budget - 2
            assert alpha[lane] != last[lane] and alpha[lane] == trace[budget - 2]
        if case in ('enter', 'leave'):
            assert np.all(entry.active[lane, [1, 3]] != actual['active'][lane, [1, 3]])
        assert (alpha[lane] == 0) == (case in ('idle', 'reject'))
        witnesses[case] = dict(lane=lane, reference_trace=trace, **{name: value[lane].tolist()
                                                             for name, value in actual.items()},
                               initial_active=entry.active[lane].tolist())
    trial = replay(model, data, entry, last)
    for witness in witnesses.values():
        lane = witness['lane']
        witness.update(initial_force=entry.efc_force[lane].tolist(), last_force=trial.efc_force[lane].tolist(),
                       last_cost=float(trial.cost[lane]), constraint=witness['cost'] - witness['gauss'])
    report = dict(budget=budget, nenv=data.nenv, launches=launches, max_ratios=ratios, witnesses=witnesses)
    return actual, entry, expected, trial, report


def test_chip_return(linesearch_constraint_return_batch):
    json.dumps(linesearch_constraint_return_batch[-1], allow_nan=False)


@pytest.mark.parametrize('field', ['efc_force', 'qfrc_constraint', 'cost'])
def test_last_probe_rejected_linesearch_constraint_return(linesearch_constraint_return_batch, field):
    actual, _, expected, last, _ = linesearch_constraint_return_batch
    with pytest.raises(AssertionError, match=field):
        check_refresh({**actual, field: getattr(last, field)}, expected)


def test_stale_force_rejected(linesearch_constraint_return_batch):
    actual, entry, expected, _, _ = linesearch_constraint_return_batch
    with pytest.raises(AssertionError, match='efc_force'):
        check_refresh({**actual, 'efc_force': entry.efc_force}, expected)


LINESEARCH_TOLS = metrics.Tolerances.load().for_model('humanoid')
LINESEARCH_KEY = 'solve_newton@training'
LINESEARCH_CASES = ('newton', 'zero', 'half', 'double', 'shift', 'lift', 'reverse', 'lift_shift')
LINESEARCH_LANES = np.arange(129) % len(LINESEARCH_CASES)
LINESEARCH_LANES[-2:] = [4, 0]


def linesearch_reference(mjm, source, start, direction, mass_start, residual):
    problem = solver32.Problem(mjm, source, np.float32)
    line = solver32.Line(problem, start, mass_start, residual, direction)
    evaluate = line.eval
    points = []

    def observe(alpha):
        values = evaluate(alpha)
        points.append([float(alpha), *map(float, values)])
        return values

    line.eval = observe
    step, gain, _ = solver32.line_search(line, mjm.opt.tolerance * mjm.opt.ls_tolerance,
                                         mjm.opt.ls_iterations, problem.scale)
    assert len(points) == line.neval <= mjm.opt.ls_iterations
    return dict(trials=points, alpha=float(step), improvement=float(gain))


def linesearch_check(mjm, source, sample, output, level='chip'):
    start, direction, slots = sample['qacc'], sample['search'], sample['slots']
    alpha, gain = output['alpha'], output['improvement']
    checks = metrics.check_line_search(mjm, source, start, direction, alpha, gain, LINESEARCH_KEY, LINESEARCH_TOLS,
                                       level)
    checks += metrics.check_line_update(mjm, source, start, direction, alpha, output['qacc'], output['Ma'],
                                        output['Jaref'][slots], level=level, Ma0=sample['Ma'],
                                        Jaref0=sample['Jaref'][slots])
    for result in checks:
        assert result.ok, (sample['name'], result.line())
    inactive = ~sample['efc_active']
    np.testing.assert_array_equal(output['Jaref'][inactive], sample['Jaref'][inactive])
    if not direction.any():
        assert alpha == gain == 0
    return {item.field: float(item.err / item.tol) for item in checks}


def linesearch_prepare(first_step, budget):
    from neuron_sim.solver.linesearch.solver_linesearch import kernel as _solver_linesearch
    _, _, initial_ctx, _, newton, _, _ = first_step
    recipe, = (case for case in HUMANOID if case.solver == mujoco.mjtSolver.mjSOL_NEWTON)
    initial, trace = record(recipe, np.float32)
    mjm, base = initial.restore()
    assert trace.active_geom_pairs and base.nefc == trace.nefc
    mjm.opt.ls_iterations = budget
    model = loader.put_model(mjm).cast(np.float32)
    assert 'newton_islands' in [step.name for step in plan.build_plan(model).steps]
    lifted = linesearch_copy.copy(base)
    lifted.qpos[2] += .008
    mujoco.mj_fwdPosition(mjm, lifted)
    sources = testing.staged(mjm, [lifted if name.startswith('lift') else base for name in LINESEARCH_CASES],
                             'mj_fwdVelocity', 'mj_fwdActuation', 'mj_fwdAcceleration')
    data = loader.put_data(mjm, sources, model, np.float32)
    scales = np.array([1, 0, .5, 2, 1, 1, -1, .5], np.float32)
    starts = np.repeat(initial_ctx.qacc, len(LINESEARCH_CASES), axis=0)
    starts[[4, 7]] += .125 * newton[0]
    entry = replace(init_context(model, data, starts), search=scales[:, None] * newton)
    refreshed, alpha, delta = linesearch_result(model, data, entry)
    rates = search_row_slope(data.efc_J, data.efc_active, entry.search)
    mass = full_m(model, data)
    offset = starts - data.qacc_smooth
    origin = np.zeros_like(alpha)
    slope, curvature = search_mass_derivatives(mass, offset, entry.search, origin)
    for result in metrics.check_line_derivatives(origin, slope=slope, curvature=curvature,
                                                 mass=dict(M=mass, search=entry.search, offset=offset)):
        assert result.ok, result.line()
    kernel = _solver_linesearch.build(model)
    inputs = {name: getattr(entry if hasattr(entry, name) else data, name) for name in kernel.input_names}
    assert all(np.isfinite(value).all() for value in inputs.values())
    layout = layout_constraint.make_constraint_layout(model)
    samples = []
    for index, source in enumerate(sources):
        slots = layout_constraint._destinations(mjm, source, model, layout)
        np.testing.assert_array_equal(np.sort(slots), np.flatnonzero(data.efc_active[index]))
        sample = {key: inputs[key][index] for key in ('qacc', 'Ma', 'Jaref', 'search', 'efc_active')}
        sample.update(name=LINESEARCH_CASES[index], slots=slots, budget=budget, row_rate=rates[index, slots],
                      mass=[float(slope[index]), float(curvature[index])])
        sample['reference'] = linesearch_reference(mjm, source, starts[index], entry.search[index], entry.Ma[index],
                                                   entry.Jaref[index, slots])
        numpy_ref = dict(alpha=alpha[index], improvement=-delta[index], qacc=refreshed.qacc[index],
                         Ma=refreshed.Ma[index], Jaref=refreshed.Jaref[index])
        sample['numpy_ref'] = dict(alpha=alpha[index], improvement=-delta[index],
                                   ratios=linesearch_check(mjm, source, sample, numpy_ref, 'float32'))
        samples.append(sample)
    return mjm, sources, model, kernel, inputs, samples


def resident(kernel, inputs):
    from neuron_sim.runtime import device as _device
    state = _device.DeviceData(len(LINESEARCH_LANES), np.dtype(np.float32), {}, {}, {})
    transfers = dict(bytes_in=0, uploads=0)
    padded = np.pad(LINESEARCH_LANES, (0, -len(LINESEARCH_LANES) % 128), constant_values=LINESEARCH_LANES[0])
    for name, values in inputs.items():
        state.fields[name] = values.shape[1:], values.dtype
        state.tensors[name] = [_device._upload_batch(values[indices], name, transfers)
                               for indices in padded.reshape(-1, 128)]
    for name in kernel.output_names:
        if name not in state.fields:
            state.fields[name] = (), np.dtype(np.float32)
            state.tensors[name] = [None] * (len(padded) // 128)
    return state, transfers


def linesearch_execute(model, kernel, state, label, recorder):
    from neuron_sim.runtime import conv as _conv, device as _device
    started = perf_counter()
    result, info = _device.run_segment(model, state, kernel.segment)
    elapsed = perf_counter() - started
    allocations = _device.last_allocations()
    assert result is state and info['executed'] == 'chip' and info['uploads'] == info['bytes_in'] == 0
    assert [item['nenv'] for item in info['launches']] == [128, 1]
    for launch, allocation in zip(info['launches'], allocations, strict=True):
        assert set(launch) == {'kernel', 'executed', 'nenv', 'seconds', 'instructions', 'sbuf_peak'}
        assert launch['kernel'] == kernel.segment and launch['executed'] == 'chip'
        assert launch['instructions'] == kernel.instructions and launch['sbuf_peak'] == kernel.sbuf_peak
        assert allocation == dict(kernel=kernel.segment, nenv=launch['nenv'], sbuf_allocated=kernel.sbuf_allocated)
        assert 0 < allocation['sbuf_allocated'] <= _conv.CAPACITY
        assert 0 < launch['sbuf_peak'] <= _conv.CAPACITY and sum(launch['instructions'].values()) > 0
    output = {name: _device.read(state, name, np.arange(state.nenv), recorder) for name in kernel.output_names}
    assert all(value.dtype == np.float32 and np.isfinite(value).all() for value in output.values())
    return output, dict(label=label, wall_seconds=elapsed, launches=info['launches'], allocations=allocations)


@pytest.fixture(scope='module')
def linesearch_runs(first_step):
    from neuron_sim.runtime import device as _device
    results = {}
    for budget in (2, 3):
        mjm, sources, model, kernel, inputs, samples = linesearch_prepare(first_step, budget)
        state, transfers = resident(kernel, inputs)
        calls = []
        previous = LINESEARCH_LANES
        for label in ('A', 'B', 'A_again', *[f'warm_{index}' for index in range(5)]):
            lanes = LINESEARCH_LANES.copy()
            if label == 'B':
                lanes[-1] = LINESEARCH_CASES.index('lift_shift')
            recorder = Recorder()
            if calls:
                for name, values in inputs.items():
                    ids = np.arange(len(lanes)) if name in kernel.output_names else np.flatnonzero(lanes != previous)
                    _device.write(state, name, ids, values[lanes[ids]], recorder)
            output, log = linesearch_execute(model, kernel, state, label, recorder)
            if not calls:
                bank = {key: value[:len(samples)].copy() for key, value in output.items()}
                for index, sample in enumerate(samples):
                    actual = {key: value[index] for key, value in bank.items()}
                    sample['ratios'] = linesearch_check(mjm, sources[index], sample, actual)
                    sample['chip'] = actual
            for name, value in output.items():
                np.testing.assert_array_equal(value.view(np.uint32), bank[name][lanes].view(np.uint32), err_msg=label)
            counts = recorder.report()
            log.update(lanes=lanes, copies=counts['copies'], bytes_in=counts['totals']['bytes_in'],
                       bytes_out=counts['totals']['bytes_out'])
            calls.append(log)
            previous = lanes
        results[budget] = dict(samples=samples, calls=calls, initial_upload=transfers, mjm=mjm, sources=sources)
    if os.getenv('LINESEARCH_REPORT'):
        report = {key: {name: run[name] for name in ('samples', 'calls', 'initial_upload')}
                  for key, run in results.items()}
        json.dumps(report, default=lambda value: value.tolist(), allow_nan=False)
    return results


@pytest.mark.parametrize('first_step', [np.float32], indirect=True, scope='module', ids=['humanoid'])
@pytest.mark.parametrize('name', LINESEARCH_CASES)
def test_line(linesearch_runs, name):
    short, long = (run['samples'][LINESEARCH_CASES.index(name)] for run in linesearch_runs.values())
    prefix = short['reference']['trials']
    assert prefix == long['reference']['trials'][:len(prefix)]
    if name == 'zero':
        assert not prefix and not long['reference']['trials']
        for field in ('qacc', 'Ma', 'Jaref'):
            np.testing.assert_array_equal(long['chip'][field], long[field])
    else:
        assert len(prefix) == 2 and long['mass'][1] > 0 and long['row_rate'].any()
        assert long['chip']['improvement'] > 0


@pytest.mark.parametrize('first_step', [np.float32], indirect=True, scope='module', ids=['humanoid'])
def test_budget_exit(linesearch_runs):
    short, long = (run['samples'][0] for run in linesearch_runs.values())
    points = long['reference']['trials']
    assert len(points) == 3 and points[0][2] < 0 < points[1][2]
    assert short['chip']['alpha'] == short['reference']['alpha'] == 0 != points[1][0]
    assert long['reference']['alpha'] == points[2][0] and long['chip']['alpha'] > 0


@pytest.mark.parametrize('first_step', [np.float32], indirect=True, scope='module', ids=['humanoid'])
def test_scales(linesearch_runs):
    samples = linesearch_runs[3]['samples']
    assert samples[2]['chip']['alpha'] > samples[0]['chip']['alpha'] > samples[3]['chip']['alpha'] > 0
    assert samples[6]['chip']['alpha'] < 0


@pytest.mark.parametrize('first_step', [np.float32], indirect=True, scope='module', ids=['humanoid'])
@pytest.mark.parametrize('budget', [2, 3])
def test_tail_and_restore(linesearch_runs, budget):
    run = linesearch_runs[budget]
    before, changed, restored, *warm = run['calls']
    np.testing.assert_array_equal(np.flatnonzero(before['lanes'] != changed['lanes']), [128])
    np.testing.assert_array_equal(before['lanes'], restored['lanes'])
    original, lifted = (run['samples'][call['lanes'][-1]] for call in (before, changed))
    assert len(original['slots']) > len(lifted['slots'])
    assert original['chip']['alpha'] != lifted['chip']['alpha']
    assert len(warm) == 5 and all(call['wall_seconds'] > 0 for call in warm)


@pytest.mark.parametrize('first_step', [np.float32], indirect=True, scope='module', ids=['humanoid'])
@pytest.mark.parametrize('fault', ['direction', 'base', 'stale_step'])
def test_reject_corruption(linesearch_runs, fault):
    run = linesearch_runs[3]
    sample = run['samples'][0]
    output = sample['chip'].copy()
    if fault == 'direction':
        sample = dict(sample, search=run['samples'][6]['search'])
    elif fault == 'base':
        sample = dict(sample, qacc=run['samples'][4]['qacc'])
    else:
        output['alpha'] = run['samples'][run['calls'][1]['lanes'][-1]]['chip']['alpha']
    with pytest.raises(AssertionError, match='ls_'):
        linesearch_check(run['mjm'], run['sources'][0], sample, output)
