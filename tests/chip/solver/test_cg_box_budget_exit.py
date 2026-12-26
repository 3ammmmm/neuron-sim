"""Observe the resident first update, direction and actual PrimalSearch probes on trn2."""

from types import SimpleNamespace
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.solver.core.solver_common.reference import init_context
from tests.support.chip_probe import Probe
from tests.support.cases.cases import CASES, rebuild
from tests.solver.core.test_solver_common import constraint_bounds
from tests.support.segment_chip_measure import harness_path, metrics, mjref, segments

with harness_path():
    from tests.support.mujoco_reference import solver32

pytestmark = pytest.mark.chip

BUDGET = 3
RECIPES = {recipe.xml.split('/')[0]: recipe for recipe in CASES
           if (recipe.xml, recipe.solver) in {('boxstack/boxstack.xml', mujoco.mjtSolver.mjSOL_CG),
                                              ('humanoid/humanoid.xml', mujoco.mjtSolver.mjSOL_NEWTON)}}
BASE = ('qacc', 'Ma', 'Jaref', 'active', 'efc_force', 'qfrc_constraint', 'cost', 'gauss', 'grad', 'search')
POINT = ('step', 'delta', 'slope', 'curve')


def snapshots(recipe):
    mjm, source = rebuild(recipe)
    offsets = (0, 1) if recipe.solver == mujoco.mjtSolver.mjSOL_CG else (0, 1, 22, 38)
    frames = []
    for step in range(offsets[-1] + 1):
        if step:
            mujoco.mj_step(mjm, source)
        if step not in offsets:
            continue
        frame, = testing.staged(mjm, [source], 'mj_fwdPosition', 'mj_fwdVelocity', 'mj_fwdActuation',
                                'mj_fwdAcceleration')
        assert frame.nefc and not frame.ne and not frame.nf and not frame.warning.number.any()
        frames.append(frame)
    mjm = mjref.with_options(mjm, dict(segments.SOLVER_POINTS['training'], ls_iterations=BUDGET))
    model = loader.put_model(mjm).cast(np.float32)
    lanes = np.r_[np.arange(128) % len(frames), 1, 0, len(frames) - 1]
    data = loader.put_data(mjm, [frames[index] for index in lanes], model, np.float32)
    problems = [solver32.Problem(mjm, frame, np.float32) for frame in frames]
    for index, problem in enumerate(problems):
        valid = data.efc_active[index]
        for field, expected in (('efc_J', problem.J), ('efc_D', problem.D), ('efc_aref', problem.aref)):
            np.testing.assert_array_equal(getattr(data, field)[index, valid], expected)
    return mjm, frames, model, data, lanes, problems


def cg_start(cx, model, fields):
    import nki.language as nl

    from neuron_sim.solver.cg import cg_precondition_gradient as _cg_precondition_gradient, cg_box_budget_exit
    from neuron_sim.solver.core.solver_common import kernel as _solver
    from neuron_sim.rigid.core.factor_m import kernel as factor_m

    initialize = _solver.emit_init_context
    active = cx.temp(*fields['efc_active'].shape, nl.int32)

    def observe(*args):
        state = initialize(*args)
        cx.issue('copy', active, state['active'])
        return state

    with patch.object(_solver, 'emit_init_context', observe):
        fields.update(cg_box_budget_exit._initial(cx, model, fields))
    factors, inverse = cx.temp(model.nC, 1), cx.temp(model.nv, 1)
    factor_m.emit_factor(cx, model, fields['M'], factors, inverse)
    pre = _cg_precondition_gradient.emit(cx, factors, inverse, fields['grad'])
    fields.update(active=active, search=cx.binary('neg', pre))


def trace_search(cx, model, fields):
    from neuron_sim.solver.linesearch.solver_linesearch import kernel as line

    prepare = line._prepare
    trace = {}

    def observe(arena, model, inputs, jv, mv):
        reductions = []
        total = line._Tile.total

        def record_total(value):
            result = total(value)
            reductions.append(result)
            return result

        with patch.object(line._Tile, 'total', record_total):
            evaluate = prepare(arena, model, inputs, jv, mv)
        linear, curvature = reductions
        for name, value in [('rate', jv), ('momentum', mv), ('origin', inputs['Jaref']), ('mass', inputs['Ma']),
                            ('direction', inputs['search'])]:
            trace[name] = cx.binary('copy', value.tile)
        index = 0

        def probe(alpha):
            nonlocal index
            origin = inputs['Jaref'].tile
            rows = trace[f'rows{index}'] = cx.temp(*origin.shape)
            add = line._Tile.__add__
            captured = set()

            def observe_sum(left, right):
                result = add(left, right)
                part = left.tile
                if part.slot == origin.slot and part.first not in captured:
                    cx.issue('copy', rows.rows(part.first, part.shape[0]), result.tile)
                    captured.update(range(part.first, part.end))
                return result

            with patch.object(line._Tile, '__add__', observe_sum):
                point = evaluate(alpha)
            assert captured == set(range(origin.shape[0]))
            trace[f'mass_slope{index}'] = cx.binary('copy', (linear + alpha * curvature).tile)
            trace[f'mass_curve{index}'] = cx.binary('copy', curvature.tile)
            for key, value in zip(POINT, point, strict=True):
                trace[f'{key}{index}'] = cx.binary('copy', value.tile)
            index += 1
            return point

        return probe

    with patch.object(line, '_prepare', observe):
        result = line.emit_linesearch(cx, model, fields, diagnostics=True)
    return {**{key: fields[key] for key in BASE}, **trace, **{'out_' + key: tile for key, tile in result.items()}}


def build(model, data, cg):
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.cg.solve_cg import kernel as solve_cg
    from neuron_sim.solver.newton.solve_newton import kernel as solve_newton

    cx = _conv.Context(1)
    cx.model = model
    inputs = {}
    for key in solve_cg.BINDING.reads:
        if key == 'overflow_count' or (cg and key == 'flags'):
            continue
        shape = getattr(data, key).shape[1:]
        inputs[key] = cx.temp(*(shape + (1, 1))[:2], nl.int32 if key in ('flags', 'efc_active') else nl.float32)
    fields = dict(inputs)
    if cg:
        cg_start(cx, model, fields)
    else:
        fields['qacc'] = cx.temp(model.nv, 1)
        fields['solver_niter'] = cx.temp(1, 1, nl.int32)
        solve_newton._initialize(cx, model, fields)
    outputs = trace_search(cx, model, fields)
    if cg:
        return solve_cg._leaf('cg_update_search', cx, inputs, outputs)
    sources = tuple(tile.slot for tile in inputs.values())
    targets = tuple(tile.slot for tile in outputs.values())
    cx.instructions['DMA'] = len(sources) + len(targets)
    kernel = solve_newton._leaf(tuple(cx.shapes), tuple(cx.dtypes), cx.peak, sources, targets, tuple(cx.ops))
    return _conv.Kernel('newton_update_search', tuple(inputs), tuple(outputs), 1, cx.instructions, cx.peak, kernel,
                        tuple(cx.shapes[slot] for slot in sources),
                        tuple(np.int32 if cx.dtypes[slot] == nl.int32 else np.float32 for slot in sources),
                        tuple(inputs), tuple(outputs))


def launch(probe, data, events):
    from neuron_sim.runtime import device as _device

    kernel = probe.kernel
    state = _device.DeviceData(data.nenv, np.float32, {}, {}, {})
    for batch in kernel.batches(data):
        for key, array in zip(kernel.input_names, batch, strict=True):
            state.tensors.setdefault(key, []).append(_device._upload_batch(array, key, None))
    for key, shape in zip(kernel.output_names, probe.shapes, strict=True):
        assert key not in state.tensors
        state.fields[key] = (shape[1:], np.dtype(np.int32 if key == 'active' else np.float32))
        state.tensors[key] = [None] * ((data.nenv + 127) // 128)
    _device._launch(probe, state, kernel, events)
    assert state.written == set(kernel.output_names)
    return {key: _device.read_field(state, key).reshape(data.nenv, -1) for key in kernel.output_names}


def execute(recipe):
    from neuron_sim.runtime import device as _device

    mjm, frames, model, data, lanes, problems = snapshots(recipe)
    cg = recipe.solver == mujoco.mjtSolver.mjSOL_CG
    kernel = build(model, data, cg)
    assert not set(kernel.input_names).intersection(BASE)
    probe = Probe(kernel)
    events = _device._LaunchLog()
    got = launch(probe, data, events)
    for count in (1, 7):
        short = SimpleNamespace(nenv=count, **{key: getattr(data, key)[:count] for key in kernel.input_names})
        for key, values in launch(probe, short, events).items():
            np.testing.assert_array_equal(values, got[key][:count], err_msg=key)
    name = recipe.xml.split('/')[0]
    return SimpleNamespace(name=name, mjm=mjm, frames=frames, data=data, lanes=lanes, problems=problems, got=got, cg=cg,
                           model=model, inputs=kernel.input_names, recipe=recipe,
                           resources=probe.stats, events=events, allocations=events.allocations, ratios={},
                           table=metrics.Tolerances.load().for_model(name),
                           segment='solve_cg@training' if cg else 'solve_newton@training')


@pytest.fixture(scope='module', params=['boxstack', 'humanoid'])
def run(request):
    case = execute(RECIPES[request.param])
    yield case


def test_launch(run):
    from neuron_sim.runtime import conv as _conv

    assert [event['nenv'] for event in run.events] == [128, 3, 1, 7]
    for event, allocation in zip(run.events, run.allocations, strict=True):
        assert event['executed'] == 'chip' and event['seconds'] > 0
        assert 0 < event['sbuf_peak'] <= _conv.CAPACITY
        assert 0 < allocation['sbuf_allocated'] == run.resources['sbuf_bytes_per_partition'] <= _conv.CAPACITY
        assert event['instructions'] == run.resources['emitted']
    assert sum(run.resources['instructions'].values()) > 0
    for values in run.got.values():
        assert np.isfinite(values).all()
        np.testing.assert_array_equal(values, values[run.lanes])


def score(run, results):
    for result in results:
        assert result.ok, result.line()
        run.ratios[result.field] = max(run.ratios.get(result.field, 0.), float(result.err / result.tol))


def compare(run, field, got, expected):
    bounds = run.table.lookup(run.segment, field, 'chip')
    score(run, [metrics.check_array(field, np.atleast_1d(got), np.atleast_1d(expected), *bounds, np.float32)])


def samples(run):
    for index, problem in enumerate(run.problems):
        yield problem, run.frames[index], run.data.efc_active[index], {k: v[index] for k, v in run.got.items()}


def check_active(valid, residual, active):
    np.testing.assert_array_equal(active, valid & (residual < 0), err_msg='active')


def test_row_bounds(run):
    data = run.data.replace(qacc=run.got['qacc'])
    reference = init_context(run.model, data, data.qacc)
    floor, tol = run.table.lookup(run.segment, 'efc_force', 'kernel')
    for name, bound in constraint_bounds(data, reference, dict(floor=floor, kernel=tol)).items():
        error = abs(run.got[name].astype(float) - getattr(reference, name))
        assert np.all(error <= bound), name
        run.ratios['update:' + name] = float(np.divide(error, bound, out=np.zeros_like(error), where=bound > 0).max())
    np.testing.assert_array_equal(run.got['active'], reference.active)


def test_update(run):
    for problem, frame, valid, got in samples(run):
        start = min((problem.qacc_smooth, problem.qacc_warmstart), key=problem.cost)
        np.testing.assert_array_equal(got['qacc'], start)
        jar = got['Jaref'][valid]
        compare(run, 'Jaref', jar, problem.J @ start - problem.aref)
        score(run, metrics.check_line_update(run.mjm, frame, start, got['search'], 0., Ma=got['Ma'], Jaref=jar))
        check_active(valid, got['Jaref'], got['active'])
        penalty = np.empty(1)
        mujoco.mj_constraintUpdate(run.mjm, frame, jar.astype(float), penalty)
        np.testing.assert_array_equal(got['active'][valid], frame.efc_state == solver32.QUAD)
        compare(run, 'efc_force', got['efc_force'][valid], frame.efc_force)
        compare(run, 'qfrc_constraint', got['qfrc_constraint'], frame.qfrc_constraint)
        gauss = problem.gauss(got['Ma'], start)
        compare(run, 'solver_cost', got['gauss'], gauss)
        compare(run, 'solver_cost', got['cost'], gauss + penalty)
        for key in ('Jaref', 'efc_force', 'rate', 'out_Jaref'):
            np.testing.assert_array_equal(got[key][~valid], 0, err_msg=key)


def test_direction(run):
    for problem, frame, valid, got in samples(run):
        grad = got['Ma'] - problem.qfrc_smooth - got['qfrc_constraint']
        compare(run, 'qfrc_constraint', got['grad'], grad)
        if run.cg:
            compare(run, 'qacc', got['search'], np.linalg.solve(problem.M.astype(float), -grad))
        else:
            score(run, metrics.check_newton_direction(run.mjm, frame, got['qacc'], run.segment, run.table, 'kernel',
                                                       search=got['search'], grad=got['grad'], Ma=got['Ma'],
                                                       Jaref=got['Jaref'][valid]))
        assert got['search'] @ grad < 0


def check_products(run, problem, frame, valid, got, direction):
    compare(run, 'Jaref', got['rate'][valid], problem.J.astype(float) @ direction)
    score(run, metrics.check_line_update(run.mjm, frame, np.zeros_like(direction), direction, 1.,
                                         Ma=got['momentum'], Jaref=got['rate'][valid], Jaref0=np.zeros(problem.nefc)))


def test_search_inputs(run):
    for problem, frame, valid, got in samples(run):
        for sent, received in [('Jaref', 'origin'), ('Ma', 'mass'), ('search', 'direction')]:
            np.testing.assert_array_equal(got[sent], got[received])
        check_products(run, problem, frame, valid, got, got['direction'])


@pytest.mark.parametrize('index', range(BUDGET))
def test_probe(run, index):
    for problem, frame, valid, got in samples(run):
        alpha = got[f'step{index}'][0]
        rows = got[f'rows{index}']
        np.testing.assert_array_equal(rows[~valid], 0.)
        base = got['origin'][valid]
        direction = got['direction']
        score(run, metrics.check_line_update(run.mjm, frame, got['qacc'], direction, alpha,
                                             Jaref=rows[valid], Jaref0=base))
        mass = dict(M=problem.M, search=direction, Ma=got['mass'], qfrc_smooth=problem.qfrc_smooth)
        score(run, metrics.check_line_derivatives(alpha, 'kernel', slope=got[f'mass_slope{index}'][0],
                                                  curvature=got[f'mass_curve{index}'][0], mass=mass))
        reference = solver32.Problem(run.mjm, frame, np.float64)
        line_point = solver32.Line(reference, got['qacc'].astype(float), got['mass'].astype(float), base.astype(float),
                                   direction.astype(float)).eval(alpha)
        for key, expected in zip(POINT[1:], line_point, strict=True):
            compare(run, 'solver_cost', got[f'{key}{index}'], expected)


def check_schedule(run, problem, got, valid):
    replay = solver32.Line(problem, got['qacc'], got['Ma'], got['Jaref'][valid], got['search'])

    def observed_point(alpha):
        index = replay.neval
        compare(run, 'ls_step', got[f'step{index}'], alpha)
        replay.neval += 1
        return tuple(got[f'{key}{index}'][0] for key in POINT[1:])

    opt = run.mjm.opt
    with patch.object(replay, 'eval', observed_point):
        chosen, gain, _ = solver32.line_search(replay, opt.tolerance * opt.ls_tolerance, BUDGET, problem.scale)
    assert replay.neval == got['out_neval'][0] == BUDGET
    compare(run, 'ls_step', got['out_alpha'], chosen)
    assert got['out_improvement'][0] == gain


def test_accepted_step(run):
    for problem, frame, valid, got in samples(run):
        direction, start = got['search'], got['qacc']
        check_schedule(run, problem, got, valid)
        source = int(got['out_source_index'][0])
        assert got['out_source_index'][0] == source and 0 <= source < BUDGET
        alpha, gain = got['out_alpha'][0], got['out_improvement'][0]
        assert alpha == got[f'step{source}'][0] and gain == -got[f'delta{source}'][0]
        assert gain == max(-got[f'delta{index}'][0] for index in range(BUDGET))
        score(run, metrics.check_line_search(run.mjm, frame, start, direction, alpha, gain, run.segment,
                                             run.table, 'kernel'))
        score(run, metrics.check_line_update(run.mjm, frame, start, direction, alpha, qacc=got['out_qacc'],
                                             Ma=got['out_Ma'], Jaref=got['out_Jaref'][valid],
                                             Ma0=got['Ma'], Jaref0=got['Jaref'][valid]))
        np.testing.assert_array_equal(got['out_Jaref'], got[f'rows{source}'])


def test_transitions(run):
    got = run.got
    valid = run.data.efc_active
    assert np.all(got['step0'] == 0) and np.all(got['delta0'] == 0)
    assert got['step1'][128] != got['step1'][129]
    assert got['out_alpha'][128] != got['out_alpha'][129]
    assert np.any((got['rows1'] < 0) != got['active'])
    assert np.any((got['out_Jaref'] < 0) != got['active'])
    if not run.cg:
        assert got['out_source_index'][130] == 0 < got['out_source_index'][129]
        assert valid[128].sum() > valid[129].sum()
        dropped = valid[128] & ~valid[129]
        assert got['efc_force'][128, dropped].any()
        for key in ('active', 'efc_force', 'Jaref', 'rate', 'out_Jaref'):
            assert not got[key][129, dropped].any()


def test_stale_active_rejected(run):
    with pytest.raises(AssertionError, match='active'):
        check_active(run.data.efc_active[129], run.got['Jaref'][129], run.got['active'][128])


def test_mismatched_direction_rejected(run):
    problem, frame, valid, got = next(samples(run))
    with pytest.raises(AssertionError, match='Jaref'):
        check_products(run, problem, frame, valid, got, run.got['direction'][1])


def report(run):
    frames = []
    for index, (_, frame, valid, got) in enumerate(samples(run)):
        trials = []
        for trial in range(BUDGET):
            point = {key: got[f'{key}{trial}'].item() for key in (*POINT, 'mass_slope', 'mass_curve')}
            rows = got[f'rows{trial}']
            trials.append(dict(**point, residual=rows[valid].tolist(), active=np.flatnonzero(rows < 0).tolist()))
        frames.append(dict(time=frame.time, count=int((run.lanes == index).sum()), slots=np.flatnonzero(valid).tolist(),
                           active=np.flatnonzero(got['active']).tolist(), force=got['efc_force'][valid].tolist(),
                           Jaref=got['origin'][valid].tolist(), Jv=got['rate'][valid].tolist(), trials=trials,
                           source_index=int(got['out_source_index'].item()), alpha=got['out_alpha'].item(),
                           improvement=got['out_improvement'].item()))
    return dict(model=run.name, recipe=run.recipe.label(), segment=run.segment, target='trn2', G=1,
                inputs=run.inputs, handoff='SBUF', resources=run.resources, launches=run.events,
                allocations=run.allocations, tail_frames=run.lanes[128:].tolist(), frames=frames,
                max_error_over_bound=run.ratios)
