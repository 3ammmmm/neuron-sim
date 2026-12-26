"""One finite-budget search, resident constraint refresh and Newton factor/solve.

Real trn2 Newton rounds, not a solve or a step.

One resident assembly, two independent two-round trn2 traces.
"""

import copy
import hashlib
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import layout_constraint, loader
from neuron_sim.primitives.chol import reference as reference_chol
from neuron_sim.solver.linesearch.solver_linesearch import reference as numpy_ref
from neuron_sim.solver.core.solver_common.reference import init_context, update_constraint
from neuron_sim.solver.newton.solve_newton import reference as solve_newton
from tests.support.solver.newton_iter_inputs import pack
from tests.solver.linesearch.test_solver_linesearch import KEY as NEWTON_RECURRENCE_KEY, check_updates
from tests.support.chip_probe import ENGINES
from tests.support.cases.humanoid_contact_trace import HUMANOID, INTEGRATION, record
from tests.solver.newton.test_newton_round_compile_bindings import _forward
from tests.solver.newton.test_solve_newton_iter import hessian
from tests.solver.linesearch.test_solver_linesearch import KEY as NEWTON_FUSED_ROUND_ENTRY_KEY
from tests.primitives.test_chol import _residual_tolerance
from tests.solver.core.test_newton_initial_choice import _candidate_cost
from tests.support.segment_chip_measure import runner, segments
from neuron_sim.primitives.support.static import mass_indices
from neuron_sim.constraint.core.constraint_assemble import reference as assembly
from tests.chip.solver import test_solver_linesearch as cg
from tests.chip.solver.test_solver_common import ROWS, read
from tests.support.chip_probe import Probe
from tests.solver.core.test_solver_common_behaviour import _cost
from tests.constraint.core.test_constraint_assemble import _compare
from tests.support.segment_chip_measure import harness_path, metrics, mjref

pytestmark = pytest.mark.chip

KEY = 'solve_newton@training'
TOLS = metrics.Tolerances.load().for_model('*')
EPS = float(16 * np.finfo(np.float32).eps)
XML = '''<mujoco>
  <option solver="Newton" jacobian="dense" ls_iterations="3" gravity="0 0 0"><flag island="disable"/></option>
  <default><joint type="slide" range="-1 0"/></default>
  <worldbody><body>
    <joint name="first" axis="1 0 0" frictionloss="1"/><joint name="second" axis=".5 .8660254037844386 0"/>
    <geom size=".1" mass="2" contype="0" conaffinity="0"/>
  </body></worldbody>
  <tendon><fixed range="-1 0"><joint joint="first" coef="1"/><joint joint="second" coef="1"/></fixed></tendon>
</mujoco>'''
CASES = ((1, .5, 1.75), (-1, .5, 1.8125), (2, .5, 1.84375),
         (1, -.5, 1.84375), (-1, -.5, 1.75), (.5, -.5, 1.8125), (0, .5, 1.75))


def inputs(count):
    mjm = mujoco.MjModel.from_xml_string(XML)
    model = loader.put_model(mjm).cast(np.float32)
    sources = []
    start = np.zeros((count, 2), np.float32)
    direction = np.zeros_like(start)
    mass = np.empty((2, 2))
    for lane in range(count):
        speed, limit, loss = CASES[lane % len(CASES)]
        start[lane] = (lane % 5 - 2) * .25, -.25
        direction[lane, 0] = speed
        source = mujoco.MjData(mjm)
        source.qpos[:] = .125
        mujoco.mj_forward(mjm, source)
        mujoco.mj_fullM(mjm, source, mass)
        jac = source.efc_J.reshape(-1, 2)
        np.testing.assert_array_equal(jac, [[1, 0], [-1, 0], [0, -1], [-1, -1]])
        source.efc_D[:] = [8, .375, 2 * abs(speed) if speed else 1, .125]
        source.efc_R[:] = 1 / source.efc_D
        source.efc_aref[:] = jac @ start[lane] - [-loss, 1.875, limit, .875]
        source.qacc_smooth[:] = start[lane] + [2, -1]
        source.qfrc_smooth[:] = mass @ source.qacc_smooth
        sources.append(source)
    layout = layout_constraint.make_constraint_layout(model)
    slots = layout_constraint._destinations(mjm, sources[0], model, layout)
    data = loader.put_data(mjm, sources, model, np.float32).replace(qacc=start)
    return mjm, model, sources, data, direction, slots, mass


def factor_kernel(model):
    import nki
    import nki.isa as nisa
    import nki.language as nl
    from neuron_sim.primitives.chol import kernel as _chol
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.newton import solve_newton_iter as _solve_newton_iter
    rows = layout_constraint.make_constraint_layout(model).nefc_max
    context = _conv.Context(1)
    sizes = dict(M=(model.nC, 1), efc_J=(rows, 2), efc_D=(rows, 1), active=(rows, 1),
                 Ma=(2, 1), qfrc_smooth=(2, 1), qfrc_constraint=(2, 1))
    fields = {name: context.temp(*size, nl.int32 if name == 'active' else nl.float32)
              for name, size in sizes.items()}
    hessian = _solve_newton_iter.emit_hessian(context, model, fields)
    lower = context.binary('copy', hessian)
    inverse, failed = _chol.emit_factor(context, lower)
    grad = context.binary('sub', fields['Ma'], fields['qfrc_smooth'])
    context.issue('sub', grad, grad, fields['qfrc_constraint'])
    step = context.binary('neg', grad)
    _chol.emit_solve(context, lower, inverse, step)
    outputs = dict(H=hessian, L=lower, failed=failed, grad=grad, step=step)
    targets = tuple(tile.slot for tile in outputs.values())
    shapes, types, ops = tuple(context.shapes), tuple(context.dtypes), tuple(context.ops)
    context.instructions['DMA'] += len(fields) + len(outputs)

    @nki.jit
    def factor(mass, jac, weight, active, product, smooth, force):
        tiles = [nl.ndarray(shape, dtype=types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, arg in enumerate((mass, jac, weight, active, product, smooth, force)):
            nisa.dma_copy(dst=tiles[index], src=arg)
        _solve_newton_iter.execute_ops(tiles, ops)
        results = []
        for index in targets:
            out = nl.ndarray(shapes[index], dtype=types[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=tiles[index])
            results.append(out)
        return tuple(results)

    return _conv.Kernel('accepted_factor', tuple(fields), tuple(outputs), 1, context.instructions, context.peak,
                        factor, shapes[:len(fields)],
                        tuple(np.int32 if key == 'active' else np.float32 for key in fields))


def execute(model, data, direction):
    from neuron_sim.runtime import device as _device
    from neuron_sim.solver.core.solver_common import kernel as _solver
    from neuron_sim.solver.linesearch.solver_linesearch import kernel as _solver_linesearch
    state = _device.upload(model, data)
    batches = (data.nenv + 127) // 128
    started = perf_counter()
    init = _solver.build(model)
    line = _solver_linesearch._build(model, 1, diagnostics=True)
    update = replace(_solver.build(model, update_only=True), segment='accepted_refresh')
    factor = factor_kernel(model)
    build_seconds = perf_counter() - started
    rows = data.efc_D.shape[1]
    shapes = dict(search=(2,), Ma=(2,), Jaref=(rows,), active=(rows,), h=(1,),
                  H=(2, 2), L=(2, 2), grad=(2,), step=(2,))
    for name in ('search', *init.output_names, *line.output_names, *factor.writes):
        if name not in state.fields:
            state.fields[name] = shapes.get(name, ()), np.dtype(np.int32 if name == 'active' else np.float32)
            state.tensors[name] = [None] * batches
    indices = np.arange(128 * batches)
    indices[data.nenv:] = 0
    padded = direction[indices]
    state.tensors['search'] = [_device._upload_batch(block, 'search', None) for block in padded.reshape(-1, 128, 2)]
    launches, timings = [], {}
    for kernel in (init, line, update, factor):
        started = perf_counter()
        _device._launch(model, state, kernel, launches)
        timings[kernel.segment] = perf_counter() - started
        assert [(event['kernel'], event['nenv']) for event in launches[-batches:]] == [
            (kernel.segment, min(128, data.nenv - offset)) for offset in range(0, data.nenv, 128)]
    assert len(launches) == 4 * batches and all(item['executed'] == 'chip' and item['seconds'] > 0 for item in launches)
    names = (*line.output_names, 'active', 'efc_force', 'qfrc_constraint', 'cost', 'gauss', *factor.writes)
    actual = {name: _device.read_field(state, name) for name in names}
    return actual, dict(build_seconds=build_seconds, compile_load_launch_seconds=timings, launches=launches)


def traces(model, data, direction):
    entry = replace(init_context(model, data, data.qacc), search=direction)
    probes = []
    probe = numpy_ref._probe

    def record(evaluate, alpha, active, previous):
        point = probe(evaluate, alpha, active, previous)
        probes.append((active.copy(), point.alpha.copy()))
        return point

    with patch.object(numpy_ref, '_probe', record):
        _, alpha, delta = numpy_ref.linesearch_result(model, data, entry)
    return entry, alpha, -delta, [[float(step[lane]) for mask, step in probes if mask[lane]]
                                  for lane in range(data.nenv)]


def reference(mjm, source, mass, point, slots, rows):
    jac = source.efc_J.reshape(-1, 2)
    residual = jac @ point - source.efc_aref
    assert abs(abs(residual[0]) - source.efc_R[0]) > EPS * (1 + source.efc_R[0])
    assert np.all(abs(residual[1:]) > EPS)
    penalty = np.empty(1)
    mujoco.mj_constraintUpdate(mjm, source, residual, penalty)
    active = np.zeros(rows, np.int32)
    active[slots] = source.efc_state == mujoco.mjtConstraintState.mjCNSTRSTATE_QUADRATIC
    force = np.zeros(rows)
    force[slots] = source.efc_force
    hessian = mass + jac.T @ np.diag(source.efc_D * active[slots]) @ jac
    diff = point - source.qacc_smooth
    gauss = .5 * diff @ mass @ diff
    return dict(active=active, efc_force=force, qfrc_constraint=source.qfrc_constraint.copy(),
                gauss=gauss, cost=gauss + penalty[0], H=hessian)


def compare(name, actual, expected):
    bound = EPS * (abs(expected) + 1)
    if name == 'L':
        floor, tol = TOLS.lookup('solve_m', 'solve_m_residual', 'chip')
        bound = np.minimum(bound, tol * (abs(expected) + floor))
    elif name in ('efc_force', 'qfrc_constraint', 'gauss', 'cost'):
        field = 'solver_cost' if name in ('gauss', 'cost') else name
        floor, tol = TOLS.lookup(KEY, field, 'chip')
        bound = np.minimum(bound, tol * (abs(expected) + floor))
    ratio = float(np.max(abs(actual.astype(float) - expected) / bound))
    assert ratio <= 1, (name, ratio)
    return ratio


def check_lane(mjm, source, mass, slots, entry, lane, got, trace):
    start, direction = entry.qacc[lane], entry.search[lane]
    point, alpha = got['qacc'], got['alpha']
    checks = metrics.check_line_search(mjm, source, start, direction, alpha, got['improvement'], KEY, TOLS, 'chip')
    checks += metrics.check_line_update(mjm, source, start, direction, alpha, point, got['Ma'], got['Jaref'][slots],
                                        level='chip', Ma0=entry.Ma[lane], Jaref0=entry.Jaref[lane, slots])
    rows = len(got['active'])
    masked = np.setdiff1d(np.arange(rows), slots)
    np.testing.assert_array_equal(got['Jaref'][masked], 0)
    old = reference(mjm, source, mass, start, slots, rows)
    last = reference(mjm, source, mass, start + trace[-1] * direction, slots, rows) if trace else old
    expected = reference(mjm, source, mass, point, slots, rows)
    np.testing.assert_array_equal(got['active'], expected['active'])
    assert got['failed'] == 0
    ratios = {name: compare(name, got[name], expected[name])
              for name in ('efc_force', 'qfrc_constraint', 'gauss', 'cost')}
    hessian = expected['H']
    ratios['H'] = compare('H', got['H'], np.tril(hessian))
    ratios['L'] = compare('L', got['L'], np.linalg.cholesky(hessian))
    np.testing.assert_array_equal(np.triu(got['L'], 1), 0)
    checks += metrics.check_newton_direction(mjm, source, point, KEY, TOLS, 'chip', search=got['step'],
                                             grad=got['grad'], Ma=got['Ma'], Jaref=got['Jaref'][slots])
    for result in checks:
        assert result.ok, (lane, result.line())
        ratios[result.field] = float(result.err / result.tol)
    system = got['H'].astype(float) + np.tril(got['H'], -1).T
    step, grad = got['step'].astype(float), got['grad'].astype(float)
    bound = EPS * (abs(system) @ abs(step) + abs(grad) + 1)
    ratios['residual'] = float(np.max(abs(system @ step + grad) / bound))
    condition = float(np.linalg.cond(hessian, np.inf))
    rhs = source.qfrc_smooth + expected['qfrc_constraint'] - mass @ point
    solution = np.linalg.solve(hessian, rhs)
    ratios['forward'] = float(np.max(abs(step - solution) / (EPS * condition * (abs(solution) + 1))))
    assert ratios['residual'] <= 1 and ratios['forward'] <= 1
    rejected = {}
    if direction.any():
        assert got['neval'] == len(trace) == 3 and got['source_index'] == 1
        assert alpha == trace[1] != trace[-1] and alpha != 0
        assert len({tuple(ref['active']) for ref in (old, last, expected)}) == 3
        with pytest.raises(AssertionError, match='efc_force'):
            compare('efc_force', last['efc_force'], expected['efc_force'])
        for label, wrong in (('initial', old), ('last', last)):
            with pytest.raises(AssertionError, match='H'):
                compare('H', np.tril(wrong['H']), np.tril(hessian))
            stale = np.linalg.solve(wrong['H'], -grad).astype(np.float32)
            result, = metrics.check_newton_direction(mjm, source, point, KEY, TOLS, 'chip', search=stale)
            assert result.field == 'newton:search' and not result.ok and result.err > result.tol
            rejected[label] = float(result.err / result.tol)
    else:
        assert not trace and alpha == got['neval'] == got['source_index'] == 0
    return dict(lane=lane, start=start.tolist(), direction=direction.tolist(), reference_trace=trace,
                efc_D=source.efc_D.tolist(), efc_aref=source.efc_aref.tolist(), qfrc_smooth=source.qfrc_smooth.tolist(),
                initial_active=old['active'].tolist(), last_active=last['active'].tolist(),
                last_force=last['efc_force'].tolist(), rejected_direction_ratios=rejected,
                condition_inf=condition, ratios=ratios, chip={name: value.tolist() for name, value in got.items()})


@harness_path()
def measure(count):
    mjm, model, sources, data, direction, slots, mass = inputs(count)
    actual, report = execute(model, data, direction)
    entry, alpha, improvement, paths = traces(model, data, direction)
    np.testing.assert_array_equal(actual['alpha'], alpha)
    np.testing.assert_array_equal(actual['improvement'], improvement)
    refreshed = update_constraint(model, data, replace(entry, qacc=actual['qacc'], Ma=actual['Ma'],
                                                      Jaref=actual['Jaref']))
    np.testing.assert_array_equal(actual['active'], refreshed.active)
    for name in ('efc_force', 'qfrc_constraint', 'gauss', 'cost'):
        compare(name, actual[name], getattr(refreshed, name).astype(float))
    lower, failed = reference_chol.factor(actual['H'])
    np.testing.assert_array_equal(actual['failed'], failed)
    compare('L', actual['L'], lower.astype(float))
    reference_step = reference_chol.solve(lower, -actual['grad'])
    records = []
    for lane, source in enumerate(sources):
        got = {name: value[lane] for name, value in actual.items()}
        record = check_lane(mjm, source, mass, slots, entry, lane, got, paths[lane])
        reference_result, = metrics.check_newton_direction(mjm, source, got['qacc'], KEY, TOLS, 'chip',
                                                       search=reference_step[lane])
        assert reference_result.ok, reference_result.line()
        record['ratios']['reference_chol:search'] = float(reference_result.err / reference_result.tol)
        records.append(record)
    report.update(nenv=count, slots=slots.tolist(), mass=mass.tolist(), jac=sources[0].efc_J.reshape(-1, 2).tolist(),
                  max_condition_inf=max(item['condition_inf'] for item in records),
                  max_ratios={key: max(item['ratios'][key] for item in records) for key in records[0]['ratios']},
                  threshold_count=0, recorded=records[:len(CASES)] + (records[-1:] if count > len(CASES) else []))
    return report


@pytest.fixture(scope='module')
def run():
    return measure(129)


@pytest.mark.parametrize('lane', range(len(CASES)))
def test_accepted_point(run, lane):
    recorded = run['recorded'][lane]
    speed, limit, loss = CASES[lane]
    chip = recorded['chip']
    assert recorded['lane'] == lane
    assert bool(recorded['rejected_direction_ratios']) == bool(speed)
    assert chip['alpha'] * speed == (2 if speed else 0)
    assert chip['Jaref'][run['slots'][0]] == chip['alpha'] * speed - loss
    assert chip['active'][run['slots'][2]] == (limit < 0)
    assert max(recorded['ratios'].values()) <= 1


COUNT = 24


def _upload(kernel, inputs):
    from neuron_sim.runtime import device as _device
    device = _device.DeviceData(inputs.nenv, inputs.dtype, {}, {}, {})
    batch, = kernel.batches(inputs)
    for name, array in zip(kernel.input_names, batch, strict=True):
        device.fields[name] = (array.shape[1:], array.dtype)
        device.tensors[name] = [_device._upload_batch(array, name, None)]
    return device


def _round(model, kernel, device, start, launches):
    from neuron_sim.runtime import device as _device
    _device._launch(model, device, kernel, launches)
    assert launches[-1]['executed'] == 'chip' and launches[-1]['nenv'] == start.nenv
    updates = {}
    for name in kernel.output_names:
        original = getattr(start, name)
        value = _device.read_field(device, name).reshape(original.shape)
        assert np.isfinite(value).all(), name
        if original.dtype == np.bool_:
            assert np.all((value == 0) | (value == 1)), name
        updates[name] = value.astype(original.dtype, copy=False)
    return start.replace(**updates)


def _experiment():
    from neuron_sim.runtime import device as _device
    from neuron_sim.solver.newton import solve_newton_iter as _solve_newton_iter
    with pytest.MonkeyPatch.context():
        from tests.support.mujoco_reference import metrics
        from tests.support.mujoco_reference import mjref
        from tests.support.mujoco_reference import runner
        from tests.support.mujoco_reference import segments

        case = runner.build_case(segments.get('solve_newton'), 'humanoid', mjref.model_files('humanoid')[0],
                                 variant='training', seed=0, nenv=COUNT, opt={'ls_iterations': 4})
        model = loader.put_model(case.mjm_e).cast(np.float32)
        data = loader.put_data(case.mjm_e, case.inputs, model, np.float32)
        initial = pack(data, solve_newton.init(model, data))
        kernel = _solve_newton_iter.build(model, G=1)
        launches = _device._LaunchLog()
        device = _upload(kernel, initial)
        first = _round(model, kernel, device, initial, launches)
        second = _round(model, kernel, device, first, launches)
        replay = _round(model, kernel, _upload(kernel, first), first, launches)
        problem = SimpleNamespace(case=case, model=model, data=data, metrics=metrics, tols=metrics.Tolerances.load(),
                                  kernel=kernel, launches=launches, states=(initial, first, second), replay=replay)
        yield problem


@pytest.fixture(scope='module')
def problem():
    yield from _experiment()


def _slots(problem, env):
    layout = layout_constraint.make_constraint_layout(problem.model)
    source = problem.case.inputs[env]
    slots = layout_constraint._destinations(problem.case.mjm_e, source, problem.model, layout)
    np.testing.assert_array_equal(np.sort(slots), np.flatnonzero(problem.data.efc_active[env]))
    assert source.ne == source.nf == 0 and source.nefc > 0
    return slots


def _direction(problem, state, env, search, grad):
    slots = _slots(problem, env)
    checks = problem.metrics.check_newton_direction(
        problem.case.mjm_e, problem.case.inputs[env], state.qacc[env], NEWTON_RECURRENCE_KEY, problem.tols, 'kernel',
        model='humanoid', search=search, grad=grad, Ma=state.Ma[env], Jaref=state.Jaref[env, slots])
    assert {item.field for item in checks} == {'newton:search', 'newton:grad'}
    return checks


def _matrix(problem, env, active):
    source = problem.case.inputs[env]
    mass = np.empty((problem.model.nv, problem.model.nv))
    mujoco.mj_fullM(problem.case.mjm_e, source, mass)
    jac = source.efc_J.reshape(source.nefc, -1)[active]
    return mass + (jac.T * source.efc_D[active]) @ jac


def _check(problem, step, env):
    start, end = problem.states[step - 1:step + 1]
    source = problem.case.inputs[env]
    slots = _slots(problem, env)
    before, after = (state.Jaref[env, slots] < 0 for state in (start, end))
    np.testing.assert_array_equal(start.active[env, slots], before)
    np.testing.assert_array_equal(end.active[env, slots], after)
    assert not end.active[env, ~problem.data.efc_active[env]].any()
    checks = problem.metrics.check_line_search(problem.case.mjm_e, source, start.qacc[env], start.search[env],
                                               end.alpha[env], end.improvement[env], NEWTON_RECURRENCE_KEY,
                                               problem.tols, 'kernel', model='humanoid')
    checks += check_updates(problem.metrics, problem.case.mjm_e, source, problem.model, problem.data, start, end, env)
    checks += _direction(problem, end, env, end.search[env], end.grad[env])
    for item in checks:
        assert item.ok, (step, env, item.line())
    matrix = _matrix(problem, env, after)
    delta = float(np.linalg.norm(matrix - _matrix(problem, env, before), np.inf))
    assert (delta > 0) == np.any(before != after)
    terms = matrix * end.search[env]
    residual = abs(terms.sum(axis=1) + end.grad[env])
    bound = 16 * float(np.finfo(np.float32).eps) * (abs(terms).sum(axis=1) + abs(end.grad[env]) + 1)
    ratio = float(np.max(residual / bound))
    assert ratio <= 1, (step, env, ratio)
    return dict(env=env, alpha=float(end.alpha[env]), improvement=float(end.improvement[env]), delta_H_inf=delta,
                grad_norm=float(np.linalg.norm(end.grad[env])), search_norm=float(np.linalg.norm(end.search[env])),
                Jaref_in=start.Jaref[env, slots].tolist(), Jaref_out=end.Jaref[env, slots].tolist(),
                before=np.flatnonzero(before).tolist(), after=np.flatnonzero(after).tolist(),
                residual_ratio=ratio, ratios={item.field: float(item.err / item.tol) for item in checks})


@pytest.mark.parametrize('step', [1, 2])
@pytest.mark.parametrize('env', range(COUNT))
def test_accepted_point_and_direction(problem, step, env):
    _check(problem, step, env)


@pytest.mark.parametrize('step', [1, 2])
def test_progress(problem, step):
    start, end = problem.states[step - 1:step + 1]
    assert end.grad.dtype == end.search.dtype == end.qacc.dtype == np.float32
    assert not end.not_spd.any() and not end.done.any()
    assert np.all(end.alpha > 0) and np.all(end.improvement > 0)
    assert np.all(np.any(start.qacc != end.qacc, axis=1))
    np.testing.assert_array_equal(end.flags, start.flags)
    np.testing.assert_array_equal(end.prev_cost, start.cost)
    np.testing.assert_array_equal(end.solver_niter, start.solver_niter + 1)
    np.testing.assert_array_equal(end.search, -end.Mgrad)


def test_second_entry_replay(problem):
    for name in problem.kernel.output_names:
        assert getattr(problem.states[2], name).tobytes() == getattr(problem.replay, name).tobytes(), name


def _groups(problem):
    initial, first, _ = problem.states
    changed = np.any(initial.active != first.active, axis=1)
    assert changed.any() and (~changed).any()
    assert np.all(first.active[~changed].any(axis=1))
    return dict(kept=np.flatnonzero(~changed).tolist(), changed=np.flatnonzero(changed).tolist())


def _faults(problem):
    initial, first, _ = problem.states
    groups = _groups(problem)
    env = groups['changed'][0]
    stale = _matrix(problem, env, initial.active[env, _slots(problem, env)])
    wrong_search = np.linalg.solve(stale, -first.grad[env])
    other = groups['kept'][0]
    results = {}
    for fault, search, grad, field in [('previous_active', wrong_search, first.grad[env], 'newton:search'),
                                       ('other_gradient', first.search[env], first.grad[other], 'newton:grad')]:
        checks = _direction(problem, first, env, search, grad)
        assert [item.field for item in checks if not item.ok] == [field]
        results[fault] = {item.field: float(item.err / item.tol) for item in checks}
    return dict(env=env, other=other, ratios=results)


def test_reject_stale_curvature_and_cross_lane_gradient(problem):
    _faults(problem)


def test_chip_resources(problem):
    from neuron_sim.runtime import conv as _conv
    assert len(problem.launches) == len(problem.launches.allocations) == 3
    for event, allocation in zip(problem.launches, problem.launches.allocations, strict=True):
        assert event['kernel'] == '_solve_newton_iter'
        assert 0 < event['sbuf_peak'] <= _conv.CAPACITY
        assert 0 < allocation['sbuf_allocated'] <= _conv.CAPACITY
        assert sum(event['instructions'].values()) > 0
        assert event['instructions'] == problem.launches[0]['instructions']
        assert event['sbuf_peak'] == problem.launches[0]['sbuf_peak']
        assert allocation == problem.launches.allocations[0]


def _summary(problem, envs):
    rounds = []
    for step in (1, 2):
        records = [_check(problem, step, env) for env in envs]
        maxima = {key: max(row['ratios'][key] for row in records) for key in records[0]['ratios']}
        rounds.append(dict(step=step, recorded=records[0], max_error_over_tolerance=maxima,
                           max_residual_ratio=max(row['residual_ratio'] for row in records),
                           min_improvement=min(row['improvement'] for row in records)))
    return dict(envs=envs, rounds=rounds)


TABLE = metrics.Tolerances.load().for_model('humanoid')
NAMES = ('contact', 'reflected', *(f'reference-{index}' for index in range(7)))


def _problem():
    from neuron_sim.solver.newton import solve_newton_iter as iteration
    case = runner.build_case(segments.get('solve_newton'), 'humanoid', mjref.model_files('humanoid')[0],
                             variant='training', nenv=7, seed=0, opt={'ls_iterations': 4})
    scene = case.mjm_e
    recipe, = (item for item in HUMANOID if item.solver == mujoco.mjtSolver.mjSOL_NEWTON)
    frame, trace = record(recipe, np.float32)
    source = mujoco.MjData(scene)
    mujoco.mj_setState(scene, source, frame.state.astype(float), INTEGRATION)
    _forward(scene, source)
    assert trace.active_geom_pairs and source.ncon and source.nefc and scene.opt.tolerance == 0
    reflected = copy.copy(source)
    reflected.qacc_warmstart[:] = 2 * source.qacc_smooth - source.qacc_warmstart
    sources = [source, reflected, *case.inputs]
    model = loader.put_model(scene).cast(np.float32)
    data = loader.put_data(scene, sources, model, np.float32)
    start = solve_newton.init(model, data)
    layout = layout_constraint.make_constraint_layout(model)
    slots = [layout_constraint._destinations(scene, src, model, layout) for src in sources]
    for lane, dest in enumerate(slots):
        np.testing.assert_array_equal(np.sort(dest), np.flatnonzero(data.efc_active[lane]))
    return SimpleNamespace(scene=scene, sources=sources, model=model, data=data, slots=slots,
                           start=pack(data, start), kernel=iteration.build(model))


class Program:
    def __init__(self, kernel):
        from neuron_sim.runtime import conv as _conv, device as _device
        self.kernel = kernel
        compile_neff = _device._compile_neff

        def observe(current, folder):
            assert current is kernel
            compiled, tensors = compile_neff(current, folder)
            assert compiled.target == 'trn2'
            binary = Path(compiled.neff_path).read_bytes()
            artifact, = (Path(folder) / 'sg00').glob('bir_debug.*after-coloring_allocator_sb*.json')
            function, = json.loads(artifact.read_text())['functions']
            counts = Counter(op['engine'] for block in function['blocks'] for op in block['instructions'])
            assert not counts.keys() - ENGINES.keys() and counts['DMA'] and counts['DVE']
            self.build = dict(sha256=hashlib.sha256(binary).hexdigest(), neff_bytes=len(binary),
                              instructions={value: counts[key] for key, value in ENGINES.items()},
                              sbuf_peak=kernel.sbuf_peak, sbuf_allocated=kernel.sbuf_allocated,
                              inputs=kernel.input_names, outputs=kernel.output_names)
            return compiled, tensors

        with patch.object(_device, '_compile_neff', observe):
            self.executable = _device._compile(kernel)
        assert self.executable.build_key == kernel.build_key
        assert 0 < self.executable.sbuf_allocated == kernel.sbuf_allocated <= _conv.CAPACITY
        assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
        assert set(self.executable[1].values()) == set(kernel.input_names)
        assert set(self.executable[2].values()) == set(kernel.output_names)

    def cache(self, key, factory):
        assert key[1] == self.kernel.segment and key[-1] == self.kernel.G == 1
        assert self.executable.build_key == self.kernel.build_key
        return self.executable

    def run(self, start, order, rounds):
        from neuron_sim.runtime import device as _device
        kernel = self.kernel
        values = {name: getattr(start, name)[order] for name in kernel.reads}
        inputs = SimpleNamespace(nenv=len(order), **values)
        state = _device.DeviceData(len(order), np.float32, {}, {}, {})
        transfers = Counter()
        for batch in kernel.batches(inputs):
            for name, array in zip(kernel.input_names, batch, strict=True):
                value = values[name]
                state.fields[name] = value.shape[1:], value.dtype
                tensor = _device._upload_batch(array.reshape(128, *value.shape[1:]), name, transfers)
                state.tensors.setdefault(name, []).append(tensor)
        events = _device._LaunchLog()
        snapshots = []
        for _ in range(rounds):
            _device._launch(self, state, kernel, events, transfers)
            assert state.written == set(kernel.output_names)
            for name in kernel.output_names:
                batches = [tensor.numpy() for tensor in state.tensors[name]]
                transfers['downloads'] += len(batches)
                transfers['bytes_out'] += sum(array.nbytes for array in batches)
                raw = np.concatenate(batches)[:state.nenv]
                assert np.isfinite(raw).all(), name
                if values[name].dtype == bool:
                    assert np.isin(raw, [0, 1]).all()
                values[name] = raw.astype(values[name].dtype)
            snapshots.append(SimpleNamespace(**values))
        sizes = [min(128, len(order) - offset) for offset in range(0, len(order), 128)]
        assert transfers['uploads'] == len(sizes) * len(kernel.input_names)
        assert transfers['downloads'] == rounds * len(sizes) * len(kernel.output_names)
        assert [event['nenv'] for event in events] == sizes * rounds
        launches = []
        for event, allocation in zip(events, events.allocations, strict=True):
            assert event['executed'] == 'chip' and event['seconds'] > 0
            assert event['kernel'] == allocation['kernel'] == kernel.segment
            assert event['nenv'] == allocation['nenv']
            assert allocation['sbuf_allocated'] == self.build['sbuf_allocated']
            assert event['instructions'] == kernel.instructions and event['sbuf_peak'] == kernel.sbuf_peak
            launches.append(dict(**allocation, executed=event['executed'], seconds=event['seconds']))
        return snapshots, dict(build=self.build['sha256'], nenv=len(order), rounds=rounds,
                               transfers=dict(transfers), launches=launches)


def _newton_fused_round_entry_direction(problem, lane, point, search):
    slots = problem.slots[lane]
    return metrics.check_newton_direction(
        problem.scene, problem.sources[lane], point.qacc[lane], NEWTON_FUSED_ROUND_ENTRY_KEY, TABLE, 'chip',
        search=search, grad=point.grad[lane], Mgrad=point.Mgrad[lane], Ma=point.Ma[lane],
        Jaref=point.Jaref[lane, slots], state=point.active[lane, slots])


def _ratios(checks):
    for check in checks:
        assert check.ok, check.line()
    return {check.field: float(check.err / check.tol) for check in checks}


def _point(problem, lane, point, matrix):
    scene, source, slots = problem.scene, problem.sources[lane], problem.slots[lane]
    checks = _newton_fused_round_entry_direction(problem, lane, point, point.search[lane])
    np.testing.assert_array_equal(point.search[lane], -point.Mgrad[lane])
    mass = np.empty((scene.nv, scene.nv))
    mujoco.mj_fullM(scene, source, mass)
    jac = mjref.efc_J_dense(scene, source)
    replay = copy.copy(source)
    cost = np.empty(1)
    mujoco.mj_constraintUpdate(scene, replay, point.Jaref[lane, slots].astype(float), cost)
    active = replay.efc_state == mujoco.mjtConstraintState.mjCNSTRSTATE_QUADRATIC
    np.testing.assert_array_equal(point.active[lane, slots], active)
    inactive = ~problem.data.efc_active[lane]
    for name in ('active', 'efc_force', 'Jaref'):
        np.testing.assert_array_equal(getattr(point, name)[lane, inactive], 0)
    expected = mass + jac[active].T @ (source.efc_D[active, None] * jac[active])
    scale = abs(mass) + abs(jac[active]).T @ (source.efc_D[active, None] * abs(jac[active]))
    curvature = np.max(abs(matrix - expected) / (16 * np.finfo(np.float32).eps * (scale + 1)))
    assert curvature <= 1, curvature
    floor, bound = TABLE.lookup('solve_m', 'solve_m_residual', 'chip')
    residual = metrics.backward_error(matrix[None], point.search[lane:lane + 1], -point.grad[lane:lane + 1])
    ratio = residual.max() / (floor * _residual_tolerance(scene.nv, bound))
    assert ratio <= 1, ratio
    gauss = .5 * ((point.Ma[lane] - source.qfrc_smooth) @ (point.qacc[lane] - source.qacc_smooth))
    for name, want in [('efc_force', replay.efc_force), ('qfrc_constraint', jac.T @ replay.efc_force),
                       ('gauss', gauss), ('cost', gauss + cost[0])]:
        field = 'solver_cost' if name in ('gauss', 'cost') else name
        got = getattr(point, name)[lane]
        if name == 'efc_force':
            got = got[slots]
        checks.append(metrics.check_array(name, np.atleast_2d(got), np.atleast_2d(want),
                                          *TABLE.lookup(NEWTON_FUSED_ROUND_ENTRY_KEY, field, 'chip'), np.float32))
    assert not point.not_spd[lane] and not point.done[lane] and point.flags[lane] == problem.data.flags[lane]
    assert point.h[lane] == 0 and not point.fri.size and not point.u.size and not point.dm.size
    return dict(active=np.flatnonzero(point.active[lane]).tolist(), cost=float(point.cost[lane]),
                ratios=dict(_ratios(checks), curvature=float(curvature), backward=float(ratio)))


def _lane(problem, points, matrices, lane):
    source, slots = problem.sources[lane], problem.slots[lane]
    candidates = problem.data.qacc_warmstart[lane], problem.data.qacc_smooth[lane]
    costs = [_candidate_cost(problem.scene, copy.copy(source), value.astype(float)) for value in candidates]
    choice = int(costs[0] >= costs[1])
    start = points[0]
    np.testing.assert_array_equal(start.qacc[lane], candidates[choice])
    initial = metrics.check_line_update(problem.scene, source, start.qacc[lane], start.search[lane], 0.,
                                        Ma=start.Ma[lane], Jaref=start.Jaref[lane, slots], level='chip')
    records = []
    for index, (point, matrix) in enumerate(zip(points, matrices, strict=True)):
        assert point.solver_niter[lane] == index
        row = _point(problem, lane, point, matrix[lane])
        if index:
            previous = points[index - 1]
            alpha = point.alpha[lane]
            assert alpha > 0 and point.improvement[lane] > 0
            assert point.prev_cost[lane] == previous.cost[lane] and point.cost[lane] < previous.cost[lane]
            args = problem.scene, source, previous.qacc[lane], previous.search[lane], alpha
            checks = metrics.check_line_search(*args, point.improvement[lane], NEWTON_FUSED_ROUND_ENTRY_KEY, TABLE,
                                               'chip')
            checks += metrics.check_line_update(*args, qacc=point.qacc[lane], Ma=point.Ma[lane],
                                                Ma0=previous.Ma[lane], Jaref=point.Jaref[lane, slots],
                                                Jaref0=previous.Jaref[lane, slots], level='chip')
            row.update(alpha=float(alpha), improvement=float(point.improvement[lane]))
        else:
            checks = initial
        row['ratios'].update(_ratios(checks))
        records.append(row)
    return dict(name=NAMES[lane], start=('warm', 'smooth')[choice], candidate_costs=costs, points=records)


def _repeat(program, start, order, reference):
    outputs, log = program.run(start, order, len(reference))
    for actual, expected in zip(outputs, reference, strict=True):
        for name in program.kernel.output_names:
            np.testing.assert_array_equal(getattr(actual, name), getattr(expected, name)[order], err_msg=name)
    return log


@harness_path()
def collect():
    from neuron_sim.solver.newton import solve_newton_iter as iteration
    problem = _problem()
    program = Program(problem.kernel)
    order = np.arange(len(NAMES))
    reference, first = program.run(problem.start, order, 2)
    points = [problem.start, *reference]
    matrices = [hessian(problem.model, problem.data, point)[0] for point in points]
    validation = [first]
    for indices in (order[:1], order[::-1][:7], np.resize(order, 129)):
        validation.append(_repeat(program, problem.start, indices, reference))
    reentry = _repeat(program, points[1], np.resize(order[::-1], 129), reference[1:])
    timing = []
    for entry in (0, 1):
        for count in (128, 129, 1024):
            indices = np.resize(order[::-1], count)
            warmup, *runs = [program.run(points[entry], indices, 1)[1] for _ in range(6)]
            seconds = [sum(event['seconds'] for event in log['launches']) for log in runs]
            timing.append(dict(entry=entry, warmup=warmup, runs=runs, median_execute_s=float(np.median(seconds))))
    report = dict(target='trn2', scope=iteration.BINDING.segment, build=program.build, level3=validation,
                  reentry=reentry, level4=timing)
    return problem, points, matrices, report


@pytest.fixture(scope='module')
def newton_fused_round_entry_run():
    return collect()


@pytest.mark.parametrize('lane', range(len(NAMES)), ids=NAMES)
def test_two_rounds(newton_fused_round_entry_run, lane):
    problem, points, matrices, _ = newton_fused_round_entry_run
    with harness_path():
        case = _lane(problem, points, matrices, lane)
    if lane < 2:
        assert case['start'] == ('warm', 'smooth')[lane]
        assert case['points'][0]['active'] != case['points'][1]['active']


@pytest.mark.parametrize('fault', ['previous-curvature', 'unselected-start', 'other-environment'])
def test_reject_mixed_direction(newton_fused_round_entry_run, fault):
    problem, points, matrices, _ = newton_fused_round_entry_run
    point = points[1]
    if fault == 'previous-curvature':
        assert not np.array_equal(point.active[0], points[0].active[0])
        wrong = np.linalg.solve(matrices[0][0], -point.grad[0].astype(float))
    elif fault == 'unselected-start':
        point = points[0]
        np.testing.assert_array_equal(point.qacc[1], problem.data.qacc_smooth[0])
        assert not np.array_equal(point.qacc[0], point.qacc[1])
        wrong = point.search[1]
    else:
        wrong = point.search[2]
    with harness_path():
        results = _newton_fused_round_entry_direction(problem, 0, point, wrong)
    failed, = [field for field in results if not field.ok]
    assert failed.field == 'newton:search' and failed.err > failed.tol


LIMITS = {'boxstack': (5., 12.), 'humanoid': (50., 30.)}
ORDER = np.array([0, 1] * 64 + [1])
SOLVER_ROUND_HANDOFF_TABLE = metrics.Tolerances.load()
HISTORY = ('gradold', 'Mgradold', 'searchold')
FRAME = (*ROWS, 'M', 'qacc_smooth', 'qfrc_smooth', 'qLD', 'qLDiagInv')


def assemble(name, scene, sources, model, probe):
    from neuron_sim.runtime import device as _device
    data = loader.put_data(scene, [sources[index] for index in ORDER], model, np.float32)
    data = data.replace(**{key: np.zeros_like(getattr(data, key)) for key in assembly.BINDING.writes})
    resident = _device.upload(model, data)
    events = _device._LaunchLog()
    _device._launch(probe, resident, probe.kernel, events)
    assert [event['nenv'] for event in events] == [128, 1]
    assert all(event['executed'] == 'chip' and event['seconds'] > 0 for event in events)
    for event, allocation in zip(events, events.allocations, strict=True):
        assert allocation['nenv'] == event['nenv']
        assert allocation['sbuf_allocated'] == probe.kernel.sbuf_allocated
    rows = read(resident, assembly.BINDING.writes)
    reference = assembly.run(model, data)
    _compare('constraint_assemble', name, rows, {key: getattr(reference, key) for key in rows})
    layout = layout_constraint.make_constraint_layout(model)
    slots = [layout_constraint._destinations(scene, source, model, layout) for source in sources]
    for lane, dest in enumerate(slots):
        np.testing.assert_array_equal(np.sort(dest), np.flatnonzero(rows['efc_active'][lane]))
    for key, value in rows.items():
        np.testing.assert_array_equal(value, value[ORDER], err_msg=key)
    measurement = dict(launches=list(events), allocations=events.allocations, rows_sha256=cg.digest(rows),
                       frame_sha256={key: cg.digest({key: getattr(data, key)}) for key in
                                     ('M', 'qLD', 'qLDiagInv', 'qacc_smooth', 'qacc_warmstart', 'qfrc_smooth')})
    return resident, data.replace(**rows), slots, measurement


def assembled_sources(scene, sources, data, slots):
    assert not mujoco.mj_isSparse(scene)
    replay = [copy.copy(source) for source in sources]
    for lane, source in enumerate(replay):
        assert not source.nf
        for key in ('efc_J', 'efc_D', 'efc_aref', 'efc_frictionloss'):
            getattr(source, key)[:] = getattr(data, key)[lane, slots[lane]].ravel()
    return replay


def alias(state, target, source):
    state.fields[target] = state.fields[source]
    state.tensors[target] = state.tensors[source].copy()


def solver_round_handoff_run(problem, start, step):
    from neuron_sim.runtime import device as _device
    state = _device.DeviceData(len(ORDER), np.float32, {}, {}, {})
    events = []
    for key in (start or step).kernel.input_names:
        if key in ROWS or key in ('M', 'qacc_smooth', 'qfrc_smooth', 'qacc_warmstart', 'contact_friction'):
            state.fields[key] = problem.resident.fields[key]
            state.tensors[key] = problem.resident.tensors[key].copy()
        else:
            value = getattr(problem.initial, key)
            state.fields[key] = value.shape[1:], value.dtype
            padded = np.concatenate((value, np.repeat(value[:1], 127, axis=0)))
            state.tensors[key] = [_device._upload_batch(batch, key, None) for batch in np.split(padded, 2)]
    if start:
        for key, value in read(state, start.kernel.input_names).items():
            np.testing.assert_array_equal(value, getattr(problem.data, key), err_msg=key)
        events.append(cg.launch(start, state))
        for key in HISTORY:
            alias(state, key, 'history')
        alias(state, 'rounds', 'solver_niter')
    trace = []
    hashes = []
    for index in range(2):
        if start and index:
            alias(state, 'entry_active', 'next_active')
            for slot in tuple(state.spare):
                if slot[0] in (*HISTORY, 'rounds'):
                    del state.spare[slot]
        if problem.newton and not index:
            before = read(state, step.kernel.input_names)
            for key, value in before.items():
                np.testing.assert_array_equal(value, getattr(problem.initial, key), err_msg=key)
                assert np.isposinf(value).all() if key == 'prev_cost' else np.isfinite(value).all()
                before[key] = value.reshape(len(ORDER), -1)
        else:
            before = cg.read(state, step.kernel.input_names)
        for key in set(ROWS + ('M', 'qacc_smooth', 'qfrc_smooth')) & before.keys():
            np.testing.assert_array_equal(before[key], getattr(problem.data, key).reshape(len(ORDER), -1), err_msg=key)
        if index:
            verify_carry(trace[0][1], before)
            if start:
                for key in ('qLD', 'qLDiagInv'):
                    np.testing.assert_array_equal(before[key], trace[0][0][key], err_msg=key)
        if start:
            events.append(cg.launch(step, state))
        else:
            log = _device._LaunchLog()
            _device._launch(step, state, step.kernel, log)
            assert [event['nenv'] for event in log] == [128, 1]
            assert all(event['executed'] == 'chip' and event['seconds'] > 0 for event in log)
            for event, allocation in zip(log, log.allocations, strict=True):
                assert allocation['nenv'] == event['nenv']
                assert allocation['sbuf_allocated'] == step.kernel.sbuf_allocated
            events.append(dict(lanes=[event['nenv'] for event in log], execute_s=[event['seconds'] for event in log]))
        after = cg.read(state, step.kernel.output_names)
        for values in (before, after):
            for key, array in values.items():
                np.testing.assert_array_equal(array, array[ORDER], err_msg=key)
            hashes.append(cg.digest(values))
        trace.append((before, after))
    return trace, dict(launches=events, port_sha256=hashes)


def carry_ports(inputs):
    return {key: 'next_active' if key == 'entry_active' else key for key in inputs if key not in FRAME}


def verify_carry(output, inputs):
    for key, source in carry_ports(inputs).items():
        np.testing.assert_array_equal(inputs[key], output[source], err_msg='carry:' + key)


def selected(source, scene, point, newton):
    candidates = source.qacc_smooth, source.qacc_warmstart
    smooth, warm = [_cost(scene, source, value) for value in candidates]
    take = warm < smooth if newton else warm <= smooth
    np.testing.assert_array_equal(point, candidates[int(take)], err_msg='selected start')
    return dict(warm=bool(take), smooth_cost=smooth, warm_cost=warm)


def point_checks(problem, lane, values):
    scene, slots = problem.scene, problem.slots[lane]
    source = copy.copy(problem.sources[lane])
    cost = np.empty(1)
    residual = values['Jaref'][lane, slots]
    mujoco.mj_constraintUpdate(scene, source, residual.astype(float), cost)
    active = source.efc_state == mujoco.mjtConstraintState.mjCNSTRSTATE_QUADRATIC
    if problem.newton:
        np.testing.assert_array_equal(values['active'][lane, slots], active, err_msg='active rows')
        assert not values['not_spd'][lane, 0]
        assert values['flags'][lane, 0] == problem.data.flags[lane]
        np.testing.assert_array_equal(values['search'][lane], -values['Mgrad'][lane])
    for key in ('efc_force', 'Jaref', 'active'):
        if key in values:
            np.testing.assert_array_equal(values[key][lane, ~problem.data.efc_active[lane]], 0)
    gauss = .5 * ((values['Ma'][lane] - source.qfrc_smooth) @ (values['qacc'][lane] - source.qacc_smooth))
    checks = []
    generalized = mjref.efc_J_dense(scene, source).T @ source.efc_force
    for key, expected in [('efc_force', source.efc_force), ('qfrc_constraint', generalized),
                          ('gauss', gauss), ('cost', cost[0] + gauss)]:
        field = 'solver_cost' if key in ('cost', 'gauss') else key
        got = values[key][lane, slots] if key == 'efc_force' else values[key][lane]
        checks.append(metrics.check_array(key, np.atleast_2d(got), np.atleast_2d(expected),
                                          *problem.rules.lookup(problem.key, field, 'chip'), np.float32))
    if problem.newton:
        checks += metrics.check_newton_direction(scene, problem.sources[lane], values['qacc'][lane], problem.key,
                                                 problem.rules, 'chip', search=values['search'][lane],
                                                 grad=values['grad'][lane], Mgrad=values['Mgrad'][lane],
                                                 Ma=values['Ma'][lane], Jaref=residual, state=active)
    return dict(active=slots[active].tolist(), qacc=values['qacc'][lane].tolist(), checks=cg.passed(checks))


@harness_path()
def score(problem, trace, lane):
    scene, source, slots = problem.scene, problem.sources[lane], problem.slots[lane]
    first = trace[0][0]
    record = selected(source, scene, first['qacc'][lane], problem.newton)
    rules = problem.key, problem.rules, 'chip'
    points = [point_checks(problem, lane, first)]
    if not problem.newton:
        for key in ('qLD', 'qLDiagInv'):
            result = metrics.check_array(key, first[key], getattr(problem.data, key),
                                         *problem.rules.lookup('factor_m', key, 'chip'), np.float32)
            points[0]['checks'].update(cg.passed([result]))
        for key in (*HISTORY, 'rounds'):
            np.testing.assert_array_equal(first[key][lane], 0)
    stopped = False
    mass_trace = problem.data.M[lane, mass_indices(problem.model)[2]].sum()
    for index, (before, after) in enumerate(trace):
        if not problem.newton:
            assert after['rounds'][lane, 0] == index + 1
        running = not before['done'][lane, 0] if problem.newton else bool(before['entry_active'][lane, 0])
        assert running != stopped
        if not running:
            for key in (before.keys() & after.keys()) - {'rounds'}:
                np.testing.assert_array_equal(after[key][lane], before[key][lane], err_msg='frozen:' + key)
            if not problem.newton:
                assert not after['committed'][lane, 0] and not after['next_active'][lane, 0]
            points.append(dict(frozen=True, solver_niter=int(after['solver_niter'][lane, 0]),
                               qacc=after['qacc'][lane].tolist()))
            continue
        point = before['qacc'][lane]
        search = before['search'][lane] if problem.newton else after['direction'][lane]
        alpha, gain = after['alpha'][lane, 0], after['improvement'][lane, 0]
        assert alpha > 0 and gain > 0
        args = scene, source, point, search
        cache = dict(Ma0=before['Ma'][lane], Jaref0=before['Jaref'][lane, slots])
        if not index:
            points[0]['checks'].update(cg.passed(metrics.check_line_update(
                *args, 0., Ma=cache['Ma0'], Jaref=cache['Jaref0'], level='chip')))
        checks = metrics.check_line_search(*args, alpha, gain, *rules)
        checks += metrics.check_line_update(*args, alpha, after['qacc'][lane], after['Ma'][lane],
                                            after['Jaref'][lane, slots], level='chip', **cache)
        grad = after['grad'][lane]
        limit = scene.opt.tolerance
        stopped = bool(min(gain, np.linalg.norm(grad)) / mass_trace < limit)
        if problem.newton:
            stopped |= bool(.5 * (grad @ after['Mgrad'][lane]) / mass_trace < limit)
            assert after['done'][lane, 0] == stopped
            assert after['prev_cost'][lane, 0] == before['cost'][lane, 0]
        else:
            pre = after['Mgradold'][lane]
            assert after['committed'][lane, 0] == 1 and after['next_active'][lane, 0] == int(not stopped)
            np.testing.assert_array_equal(after['gradold'][lane], before['grad'][lane])
            np.testing.assert_array_equal(after['searchold'][lane], search)
            if not index:
                points[0]['checks'].update(cg.passed(metrics.check_cg_direction(
                    scene, source, point, None, None, None, 0., *rules, search=search, grad=before['grad'][lane],
                    Mgrad=pre)))
            following = trace[1][1] if not index and not stopped else None
            checks += metrics.check_cg_direction(*args, before['grad'][lane], pre, alpha, *rules, grad=grad,
                                                  search=None if following is None else following['direction'][lane],
                                                  Mgrad=None if following is None else following['Mgradold'][lane],
                                                  **cache)
        scored = cg.passed(checks)
        endpoint = point_checks(problem, lane, after)
        endpoint['checks'].update(scored)
        endpoint.update(alpha=alpha, improvement=gain, direction=search.tolist(), stopped=stopped,
                        solver_niter=int(after['solver_niter'][lane, 0]))
        points.append(endpoint)
    return dict(record, points=points, slots=slots.tolist())


@harness_path()
def solver_round_handoff_collect(name):
    from neuron_sim.constraint.core.constraint_assemble import kernel as constraint_assemble
    from neuron_sim.solver.cg.solve_cg import kernel as solve_cg
    from neuron_sim.solver.newton import solve_newton_iter as iteration
    scene, sources = cg.snapshots(name)
    report = dict(device='trn2', G=1, offsets=cg.STEPS[name], order=ORDER.tolist(), builds={}, paths={},
                  scope='resident assembly + two rounds; not whole solve',
                  prior_only=['CG first round', 'humanoid Newton rounds'],
                  timing='execute_s: blocking session.execute seconds per physical batch',
                  hashes='round 1 inputs, outputs, round 2 inputs, outputs')
    results = {}

    def compile_leaf(kernel):
        probe = Probe(kernel)
        report['builds'][kernel.segment] = cg.build_info(probe)
        return probe

    for newton, limit in enumerate(LIMITS[name]):
        scene = copy.copy(scene)
        scene.opt.solver = mujoco.mjtSolver.mjSOL_NEWTON if newton else mujoco.mjtSolver.mjSOL_CG
        scene.opt.tolerance = limit
        model = loader.put_model(scene).cast(np.float32)
        path = 'solve_newton' if newton else 'solve_cg'
        if not newton:
            assembler = compile_leaf(constraint_assemble.build(model))
            resident, data, slots, report['assembly'] = assemble(name, scene, sources, model, assembler)
            replay = assembled_sources(scene, sources, data, slots)
            start, step = map(compile_leaf, solve_cg._plan_and_leaves(model, 1)[1][:2])
            initial = None
        else:
            start = None
            initial = pack(data, solve_newton.init(model, data))
            step = compile_leaf(iteration.build(model))
        build = report['builds'][step.kernel.segment]
        carry = carry_ports(step.kernel.input_names)
        assert carry.keys() <= build['read_bytes_per_batch'].keys()
        assert set(carry.values()) <= build['write_bytes_per_batch'].keys()
        problem = SimpleNamespace(newton=newton, model=model, data=data, initial=initial, resident=resident,
                                  scene=scene, sources=replay, slots=slots, key=path + '@validation',
                                  rules=SOLVER_ROUND_HANDOFF_TABLE.for_model(name))
        trace, correct = solver_round_handoff_run(problem, start, step)
        cases = [score(problem, trace, lane) for lane in range(len(sources))]
        original = copy.copy(problem)
        original.sources = sources
        for lane, case in enumerate(cases):
            independent = score(original, trace, lane)
            case['original_row_checks'] = [point.get('checks', {}) for point in independent['points']]
        repeats = []
        for _ in range(6):
            _, sample = solver_round_handoff_run(problem, start, step)
            assert sample['port_sha256'] == correct['port_sha256']
            repeats.append(sample)
        report['paths'][path] = dict(tolerance=limit, ls_iterations=scene.opt.ls_iterations, cases=cases,
                                     entry='host solve_newton.init' if newton else 'device cg_start',
                                     kernels=[probe.kernel.segment for probe in (start, step, step) if probe],
                                     round2_input_from_round1_output=carry,
                                     l3=correct, warmup=repeats[0], l4=repeats[1:])
        results[path] = problem, trace
    return report, results


@pytest.fixture(scope='module', params=LIMITS)
def measurement(request):
    return solver_round_handoff_collect(request.param)


@pytest.mark.parametrize('path', ['solve_cg', 'solve_newton'])
def test_two_rounds_solver_round_handoff(measurement, path):
    report, _ = measurement
    result = report['paths'][path]
    cases = result['cases']
    assert [case['warm'] for case in cases] == [False, True]
    assert {case['points'][1]['stopped'] for case in cases} == {False, True}
    assert any(case['points'][0]['active'] != case['points'][1]['active'] for case in cases)
    assert len(result['l4']) == 5
    for sample in [result['l3'], result['warmup'], *result['l4']]:
        assert len(sample['launches']) == len(result['kernels'])
        assert all(event['lanes'] == [128, 1] for event in sample['launches'])


@pytest.mark.parametrize('path', ['solve_cg', 'solve_newton'])
def test_wrong_warmstart(measurement, path):
    problem, trace = measurement[1][path]
    wrong = dict(trace[0][0], qacc=problem.data.qacc_warmstart)
    with pytest.raises(AssertionError, match='selected start'):
        score(problem, [(wrong, trace[0][1]), trace[1]], 0)


@pytest.mark.parametrize('path', ['solve_cg', 'solve_newton'])
def test_previous_point(measurement, path):
    problem, trace = measurement[1][path]
    with pytest.raises(AssertionError, match='carry:qacc'):
        verify_carry(trace[0][1], dict(trace[1][0], qacc=trace[0][0]['qacc']))
    cases = measurement[0]['paths'][path]['cases']
    lane, = (index for index, case in enumerate(cases) if not case['points'][1]['stopped'])
    wrong = dict(trace[1][1], qacc=trace[0][1]['qacc'])
    with pytest.raises(AssertionError, match='ls_update:qacc'):
        score(problem, [trace[0], (trace[1][0], wrong)], lane)


@pytest.mark.parametrize(('path', 'flag'), [('solve_cg', 'entry_active'), ('solve_newton', 'done')])
def test_tail_exit_flag(measurement, path, flag):
    _, trace = measurement[1][path]
    inputs = trace[1][0].copy()
    inputs[flag] = inputs[flag].copy()
    assert inputs[flag][-1, 0] != inputs[flag][0, 0]
    inputs[flag][-1] = inputs[flag][0]
    with pytest.raises(AssertionError, match='carry:' + flag):
        verify_carry(trace[0][1], inputs)


def test_stale_active(measurement):
    problem, trace = measurement[1]['solve_newton']
    with pytest.raises(AssertionError, match='carry:active'):
        verify_carry(trace[0][1], dict(trace[1][0], active=trace[0][0]['active']))
    before, after = trace[0]
    lane = np.flatnonzero(np.any(before['active'] != after['active'], axis=1))[0]
    with pytest.raises(AssertionError, match='active rows'):
        point_checks(problem, lane, dict(after, active=before['active']))
