from copy import copy
from dataclasses import replace
from statistics import median

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.rigid.core.factor_m import reference as reference_factor
from neuron_sim.rigid.core.solve_m import reference as reference_solve
from tests.support.chip_probe import SIZES, Probe, empty_launch
from tests.support import segment_chip_measure as chip_measure
from tests.support import fixtures as testing
from tests.support.cases.humanoid_contact_trace import HUMANOID, record
from tests.support.segment_chip_measure import harness_path, metrics

pytestmark = pytest.mark.chip

MODELS = ('pendula', 'humanoid', 'arm')
SEGMENTS = ('factor_m', 'solve_m')


def run(probe, size, baseline):
    batches = size // 128
    assert len(probe.launch()) == batches
    first = probe.view.read(*probe.kernel.writes)
    probe.launch()
    second = probe.view.read(*probe.kernel.writes)
    for field, value in first.items():
        assert len(value) == size and np.isfinite(value).all(), field
        np.testing.assert_array_equal(value.view('uint32'), second[field].view('uint32'), err_msg=field)
    if baseline is not None:
        steps = [probe.launch() for _ in range(1000 // batches)]
        times = [duration for step in steps for duration in step]
        launch = median(times)
        probe.stats['runs'][str(size)] = dict(launches=len(times), launches_per_step=batches,
                                             median_launch_us=launch, fixed_us=baseline,
                                             fixed_fraction=baseline / launch,
                                             us_per_env_step=median(map(sum, steps)) / size)
    return first


@chip_measure.harness_path()
def benchmark(name, baseline=None):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.rigid.core.factor_m import kernel as factor_m
    from neuron_sim.rigid.core.solve_m import kernel as solve_m

    segment = chip_measure.segments.get('solve_m')
    xml = chip_measure.mjref.model_files(name)[0]
    tolerances = chip_measure.metrics.Tolerances.load()
    probes = {}
    residuals = {}
    for size in SIZES:
        case = chip_measure.runner.build_case(segment, name, xml, nenv=size, seed=0, group=1)
        model = loader.put_model(case.mjm_e)
        data = loader.put_data(case.mjm_e, case.inputs, model, np.float32)
        view = _testing.resident_view(model, data)
        if not probes:
            for module in (factor_m, solve_m):
                probe = Probe(module.build(model))
                probe.stats['runs'] = {}
                probes[probe.kernel.segment] = probe
        for probe in probes.values():
            probe.view = view
        factors = run(probes['factor_m'], size, baseline)
        solution = run(probes['solve_m'], size, baseline)
        reference = reference_factor.run(model, data)
        _testing.assert_kernel_fields('factor_m', name, factors, {key: getattr(reference, key) for key in factors})
        expected = {'qacc_smooth': reference_solve.run(model, reference).qacc_smooth}
        checks = chip_measure.kernel_compare.kernel_vs_reference(case, solution, expected, tolerances, 'chip')
        assert checks and all(check.ok for check in checks), [check.line() for check in checks]
        results = chip_measure.runner.compare(case, solution, tolerances, 'float32', 'float32')
        residual = next(result for result in results if result.field == 'solve_m_residual')
        assert residual.ok, residual.line()
        residuals[str(size)] = dict(max_error=residual.err, worst=list(map(int, residual.worst)))
    return dict(nv=model.nv, residuals=residuals, kernels={key: probe.stats for key, probe in probes.items()})


@pytest.fixture(scope='module', params=MODELS)
def resident(request):
    return request.param, benchmark(request.param)


def measure():
    baseline = empty_launch()
    models = {}
    for name in MODELS:
        models[name] = benchmark(name, baseline)
    measurements = {}
    for segment in SEGMENTS:
        result = chip_measure.measure(segment, MODELS, 128, 0)
        assert all(case['status'] == 'measured' for case in result['cases']), result['cases']
        measurements[segment] = result
    return dict(target='trn2', G=1, seed=0, benchmark_group=1,
                baseline='time <- time, 128 float32, median of 1000 launches',
                models=models, measurements=measurements)


TABLE = metrics.Tolerances.load()
LIMITS = TABLE.for_model('humanoid')
STATE = ('qpos', 'qvel', 'time')
WARM = 'qacc_warmstart'
ACCELERATION_SOURCE_SIZES = (1, 7, 129)


def _kernels(model):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.rigid.integrators.integrate_euler import kernel as integrate_euler
    from neuron_sim.solver.cg.solve_cg import kernel as solve_cg
    from neuron_sim.rigid.core.solve_m import kernel as solve_m

    mass = replace(solve_m.build(model), reads=('qLD', 'qLDiagInv', 'qfrc_constraint'), writes=('increment',))
    context = _conv.Context(1)
    fields = {name: context.temp(model.nv, 1) for name in ('qacc_smooth', 'increment')}
    total = context.binary('add', *fields.values())
    add = solve_cg._leaf('reconstruct_qacc', context, fields, {'reconstructed': total})
    euler = integrate_euler.build(model)
    assert set(euler.input_names) == {*STATE, 'qacc'}
    return mass, add, euler


def _launch(model, state, kernel):
    from neuron_sim.runtime import conv as _conv, device as _device

    log = _device._LaunchLog()
    _device._launch(model, state, kernel, log)
    batches = [min(128, state.nenv - start) for start in range(0, state.nenv, 128)]
    assert [item['nenv'] for item in log] == batches
    assert all(item['executed'] == 'chip' and item['seconds'] > 0 for item in log)
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY and sum(kernel.instructions.values()) > 0
    assert all(item['sbuf_peak'] == kernel.sbuf_peak and item['instructions'] == kernel.instructions for item in log)
    assert 0 < kernel.sbuf_allocated <= _conv.CAPACITY
    assert all(item['sbuf_allocated'] == kernel.sbuf_allocated for item in log.allocations)
    return [dict(kernel=item['kernel'], nenv=item['nenv'], seconds=item['seconds']) for item in log]


def _bind(snapshots, lanes, previous):
    from neuron_sim.runtime import device as _device

    state = _device.DeviceData(len(lanes), np.float32, {}, {}, {})
    batches = np.pad(lanes, (0, -len(lanes) % 128)).reshape(-1, 128)
    for name in (*STATE, WARM, 'qacc', 'qacc_smooth', 'qfrc_constraint', 'qLD', 'qLDiagInv'):
        values = np.asarray([getattr(source, name) for source in snapshots], np.float32)
        state.fields[name] = values.shape[1:], values.dtype
        if previous is not None and name in (*STATE, WARM):
            state.tensors[name] = previous.tensors[name]
            np.testing.assert_array_equal(_device.read_field(state, name), values[lanes])
        else:
            state.tensors[name] = [_device._upload_batch(values[batch], name, None) for batch in batches]
    for name in ('increment', 'reconstructed'):
        state.fields[name] = state.fields['qacc']
        state.tensors[name] = [None] * len(batches)
    return state


def _branch(state, source):
    tensors = {name: list(batch) for name, batch in state.tensors.items()}
    tensors['qacc'] = list(state.tensors[source])
    tensors[WARM] = [None] * len(tensors['qacc'])
    return replace(state, tensors=tensors, spare={}, written=set())


def _metric(segment, field, got, want):
    limits = LIMITS.lookup(segment, field, 'float32')
    return metrics.check_array(field, got, want, *limits, np.float32)


def _passed(result):
    assert result.ok, result.line()
    return float(result.err / result.tol)


@harness_path()
def _snapshot(recipe, mjm, live):
    pre, = testing.staged(mjm, [live], 'mj_fwdPosition', 'mj_fwdVelocity', 'mj_fwdActuation', 'mj_fwdAcceleration')
    solved = copy(pre)
    mujoco.mj_fwdConstraint(mjm, solved)
    assert (solved.contact.efc_address >= 0).any() and not solved.warning.number.any()
    key = 'solve_cg' if recipe.solver == mujoco.mjtSolver.mjSOL_CG else 'solve_newton'
    outputs = {name: getattr(solved, name).astype(np.float32) for name in ('qacc', 'qfrc_constraint', 'efc_force')}
    checks = metrics.check_solve(mjm, pre, key + '@training', TABLE, model='humanoid', **outputs)
    assert len(checks) == len(outputs)
    return solved, {result.field: _passed(result) for result in checks}


def _mass_check(mjm, solved, increment, actual, rebuilt):
    dense = np.empty((mjm.nv, mjm.nv))
    mujoco.mj_fullM(mjm, solved, dense)
    smooth = solved.qacc_smooth.astype(np.float32)
    np.testing.assert_array_equal(rebuilt, increment + smooth)
    np.testing.assert_array_equal(actual, np.broadcast_to(solved.qacc.astype(np.float32), actual.shape))

    def residual(delta):
        errors = metrics.backward_error(np.broadcast_to(dense, (*delta.shape, mjm.nv)), delta,
                                        np.broadcast_to(solved.qfrc_constraint, delta.shape))
        limits = LIMITS.lookup('solve_m', 'solve_m_residual', 'float32')
        return metrics.check_array('solve_m_residual', errors, np.zeros_like(errors), *limits, np.float64)

    correct = _passed(residual(increment))
    wrong = residual(actual - smooth)
    assert not wrong.ok and wrong.err > wrong.tol, wrong.line()
    return dict(solve_m_residual=correct, actual_increment_residual=float(wrong.err / wrong.tol))


def _replay(mjm, solved, acceleration, output):
    replay = copy(solved)
    for name in ('qpos', 'qvel'):
        getattr(replay, name)[:] = getattr(solved, name).astype(np.float32)
    replay.time = float(np.float32(solved.time))
    replay.qacc[:] = acceleration[0]
    mujoco.mj_Euler(mjm, replay)
    np.testing.assert_array_equal(output[WARM], acceleration)
    errors = {}
    for name in STATE:
        expected = np.broadcast_to(getattr(replay, name), output[name].shape)
        errors[name] = _passed(_metric('integrate_euler', name, output[name], expected))
    return errors


def _check_step(mjm, solved, reference, step, rows, sources, outputs):
    actual, rebuilt, increment = (sources[name][rows] for name in ('qacc', 'reconstructed', 'increment'))
    result = _mass_check(mjm, solved, increment, actual, rebuilt)
    correct, swapped = ({name: value[rows] for name, value in branch.items()} for branch in outputs)
    result['actual_replay'] = _replay(mjm, solved, actual, correct)
    result['swapped_replay'] = _replay(mjm, solved, rebuilt, swapped)
    mujoco.mj_step(mjm, reference)
    assert not reference.warning.number.any()
    result['step'] = {}
    for name in STATE:
        np.testing.assert_array_equal(getattr(reference, name), step.fields[name])
        expected = np.broadcast_to(step.fields[name], correct[name].shape)
        result['step'][name] = _passed(_metric('step', name, correct[name], expected))
    warm = np.broadcast_to(reference.qacc, actual.shape)
    result['forward_qacc'] = _passed(_metric('forward', 'qacc', correct[WARM], warm))
    velocity = np.broadcast_to(step.fields['qvel'], correct['qvel'].shape)
    for segment, field, got, want in [('step', 'qvel', swapped['qvel'], velocity),
                                      ('forward', 'qacc', swapped[WARM], warm)]:
        rejected = _metric(segment, field, got, want)
        assert not rejected.ok and rejected.err > rejected.tol, rejected.line()
        result['swapped_' + field] = float(rejected.err / rejected.tol)
    dof = int(np.argmax(np.abs(actual[0] - rebuilt[0])))
    witness = dict(dof=dof, qacc=float(actual[0, dof]), reconstructed=float(rebuilt[0, dof]),
                   smooth=float(solved.qacc_smooth.astype(np.float32)[dof]), increment=float(increment[0, dof]),
                   warmstart=float(correct[WARM][0, dof]), swapped_warmstart=float(swapped[WARM][0, dof]),
                   velocity=float(correct['qvel'][0, dof]), swapped_velocity=float(swapped['qvel'][0, dof]),
                   time=float(correct['time'][0]))
    return dict(witness=witness, error_over_limit=result)


def acceleration_source_measure(size):
    from neuron_sim.runtime import device as _device

    recipes = HUMANOID if size > 128 else (HUMANOID[int(size != 1)],)
    lanes = np.zeros(size, dtype=int)
    lanes[-1] = len(recipes) - 1
    cases = []
    for recipe in recipes:
        start, trace = record(recipe)
        mjm, live = start.restore()
        cases.append((recipe, mjm, live, copy(live), trace))
    model = loader.put_model(cases[0][1]).cast(np.float32)
    mass, add, euler = _kernels(model)
    previous = None
    records = []
    launches = []
    for index in range(2):
        snapshots, checks = zip(*(_snapshot(recipe, mjm, live) for recipe, mjm, live, _, _ in cases), strict=True)
        state = _bind(snapshots, lanes, previous)
        launches.extend(_launch(model, state, mass))
        launches.extend(_launch(model, state, add))
        assert all(first.tensor_ref is not second.tensor_ref for first, second in
                   zip(state.tensors['qacc'], state.tensors['reconstructed'], strict=True))
        branches = [_branch(state, source) for source in ('qacc', 'reconstructed')]
        for branch in branches:
            launches.extend(_launch(model, branch, euler))
        sources = {name: _device.read_field(state, name) for name in ('qacc', 'reconstructed', 'increment')}
        outputs = [{name: _device.read_field(branch, name) for name in (*STATE, WARM)} for branch in branches]
        previous = branches[0]
        for lane, (recipe, mjm, live, reference, trace) in enumerate(cases):
            rows = np.flatnonzero(lanes == lane)
            step = trace.steps[index]
            report = _check_step(mjm, snapshots[lane], reference, step, rows, sources, outputs)
            report['error_over_limit']['solve'] = checks[lane]
            records.append(dict(solver=recipe.solver.name, number=step.number, rows=len(rows),
                                last_row=int(rows[-1]), nefc=snapshots[lane].nefc, **report))
            for name in ('qpos', 'qvel', WARM):
                getattr(live, name)[:] = outputs[0][name][rows[0]]
            live.time = float(outputs[0]['time'][rows[0]])
    resources = {kernel.segment: dict(sbuf_allocated=kernel.sbuf_allocated, sbuf_estimate=kernel.sbuf_estimate,
                                      sbuf_peak=kernel.sbuf_peak, instructions=kernel.instructions)
                 for kernel in (mass, add, euler)}
    return dict(nenv=size, steps=records, resources=resources, launches=launches)


@pytest.fixture(scope='module', params=ACCELERATION_SOURCE_SIZES)
def acceleration_source_run(request):
    return acceleration_source_measure(request.param)


def test_contact_solve_exits(acceleration_source_run):
    for step in acceleration_source_run['steps']:
        solve = step['error_over_limit']['solve']
        assert step['nefc'] > 0 and set(solve) == {'solve:qacc', 'solve:qfrc_constraint', 'solve:efc_force'}
        assert max(solve.values()) <= 1


def test_mass_increment(acceleration_source_run):
    for step in acceleration_source_run['steps']:
        errors = step['error_over_limit']
        assert errors['solve_m_residual'] <= 1 < errors['actual_increment_residual']


def test_continuous_state(acceleration_source_run):
    for number in (16, 17):
        steps = [step for step in acceleration_source_run['steps'] if step['number'] == number]
        assert sum(step['rows'] for step in steps) == acceleration_source_run['nenv']
        assert steps[-1]['last_row'] == acceleration_source_run['nenv'] - 1
        if acceleration_source_run['nenv'] > 128:
            assert steps[-1]['rows'] == 1 and steps[-1]['solver'] != steps[0]['solver']
        for step in steps:
            assert max(step['error_over_limit']['step'].values()) <= 1


def test_swapped_velocity(acceleration_source_run):
    for step in acceleration_source_run['steps']:
        sample = step['witness']
        assert (sample['qacc'] - sample['reconstructed']) * (sample['velocity'] - sample['swapped_velocity']) > 0
        errors = step['error_over_limit']
        assert max(errors['actual_replay'].values()) <= 1
        assert max(errors['swapped_replay'].values()) <= 1 < errors['swapped_qvel']


def test_swapped_warmstart(acceleration_source_run):
    for step in acceleration_source_run['steps']:
        sample = step['witness']
        assert sample['warmstart'] == sample['qacc'] != sample['reconstructed'] == sample['swapped_warmstart']
        errors = step['error_over_limit']
        assert errors['forward_qacc'] <= 1 < errors['swapped_qacc']
