"""Replay unmasked search endpoints through resident solver exit kernels."""

from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.runtime import loader
from neuron_sim.solver.cg.solve_cg import reference as solve_cg
from neuron_sim.solver.newton.solve_newton import reference as solve_newton
from neuron_sim.primitives.support.reference import full_m
from tests.constraint.core.test_efc_jac import compile_program
from tests.support.mujoco_reference import metrics
from tests.support.mujoco_reference import mjref
from tests.support.mujoco_reference import segments

TABLE = metrics.Tolerances.load()
BODY = '<body><joint/><geom size=".1" mass="1"/>'
XML = f'''<mujoco>
  <option gravity="0 0 0" jacobian="dense"><flag warmstart="disable"/></option>
  <default><joint type="slide" limited="true" range="-.1 .1"/>
    <geom contype="0" conaffinity="0"/></default>
  <worldbody>{BODY * 3}{'</body>' * 3}</worldbody>
</mujoco>'''
CASES = (
    ((.11, 0, 0), (1, 2, 3)),
    ((-.105, .13, .11), (-72, 31, -67)),
    ((0, 0, 0), (2, -3, 1)),
    ((.11, .11, 0), (68, -20, -37)),
)


def _inputs(name, cases):
    segment = segments.get(name)
    base = mjref.round_model_f32(mujoco.MjModel.from_xml_string(XML))
    options = {**segment.opt, **segment.variants['validation'], 'iterations': 2, 'tolerance': 1e-4}
    mjm = mjref.with_options(base, options)
    sources = []
    for position, force in cases:
        source = mujoco.MjData(mjm)
        source.qpos[:] = position
        source.qfrc_applied[:] = force
        mujoco.mj_fwdPosition(mjm, source)
        mujoco.mj_fwdVelocity(mjm, source)
        mujoco.mj_fwdActuation(mjm, source)
        mujoco.mj_fwdAcceleration(mjm, source)
        mjref.round_data_f32(source)
        sources.append(source)
    model = loader.put_model(mjm).cast(np.float32)
    return mjm, sources, model, loader.put_data(mjm, sources, model, np.float32)


def _trace(solver):
    name = ops.unit_of(solver)
    mjm, sources, model, data = _inputs(name, CASES)
    diag = np.diagonal(full_m(model, data), axis1=1, axis2=2)
    scale = 1 / diag.sum(axis=1)
    rows = data.efc_active
    for lane, source in enumerate(sources):
        np.testing.assert_array_equal(data.efc_J[lane, rows[lane]], source.efc_J.reshape(-1, model.nv))
    ctx = solver.init(model, data)
    active = rows.any(axis=1)
    history = [active]
    records = []
    qacc = ctx.qacc.copy()
    force = np.zeros_like(data.efc_force)
    for step in range(1, model.opt.iterations + 2):
        ctx = solver.iteration(model, data, ctx)
        gradient = scale * np.linalg.norm(ctx.grad, axis=1)
        gain = scale * ctx.improvement
        decrement = .5 * scale * np.sum(ctx.grad * ctx.Mgrad, axis=1)
        assert np.all(ctx.alpha[active] != 0) and np.all(gain[active] > 0)
        qacc[active] = ctx.qacc[active]
        force[active] = ctx.efc_force[active]
        stats = ctx.grad if solver is solve_cg else np.column_stack((scale, gradient, decrement))
        record = np.column_stack((ctx.qacc, ctx.efc_force, ctx.alpha, -ctx.improvement, stats))
        record[~active] = 1000 + step
        record[~active, model.nv + rows.shape[1] + 1] = -1000
        record[:, model.nv:model.nv + rows.shape[1]][~rows] = -700 - step
        records.append(record)
        eligible = active & (gradient >= model.opt.tolerance) & (gain >= model.opt.tolerance)
        if solver is solve_newton:
            eligible &= decrement >= model.opt.tolerance
        if step == model.opt.iterations:
            assert eligible[1]
        active = eligible & (step < model.opt.iterations)
        history.append(active)
    assert not history[1][0] and history[1][1] and not history[0][2]
    assert not history[2].any() and np.any(qacc[0] != data.qacc_smooth[0])
    assert np.any(qacc[1] != records[0][1, :model.nv])
    np.testing.assert_array_equal(qacc, solver.run(model, data).qacc)
    jac = np.where(rows[..., None], data.efc_J, 17.)
    stale = np.where(rows.any(axis=1)[:, None], 0., np.full_like(qacc, 91.))
    inputs = (data.qacc_smooth, rows.astype(np.int32), jac, stale, diag, np.column_stack(records),
              history[0].astype(np.int32))
    expected = (qacc, force, np.einsum('erv,er->ev', data.efc_J, force), np.column_stack(history[1:]))
    return SimpleNamespace(name=name, mjm=mjm, sources=sources, model=model, inputs=inputs, expected=expected,
                           rows=rows, records=records)


def _program(trace):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.solver.cg import cg_accept_stop as _cg_accept_stop, cg_commit_acc as _cg_commit_acc
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.newton import newton_continue as _newton_continue, newton_stop_commit as _newton_stop_commit
    from neuron_sim.solver.core import solver_empty_exit as _solver_empty_exit, solver_final_constraint_force as _solver_final_constraint_force

    cx = _conv.Context(1)
    model = trace.model
    dofs = model.nv
    rows = trace.rows.shape[1]
    width = trace.records[0].shape[1]
    steps = len(trace.records)
    qacc = cx.temp(dofs, 1)
    mask = cx.temp(rows, 1, nl.int32)
    jac = cx.temp(rows, dofs)
    stale = cx.temp(dofs, 1)
    diag = cx.temp(dofs, 1)
    records = cx.temp(steps * width, 1)
    active = cx.temp(1, 1, nl.int32)
    force = cx.temp(rows, 1)
    cx.issue('fill', force, force, 83.)
    history = cx.temp(steps, 1, nl.int32)
    count = cx.temp(1, 1, nl.int32)
    cx.issue('fill', count, count, 0)
    for index in range(steps):
        record = records.rows(index * width, width)
        candidate = record.rows(0, dofs)
        candidate_force = record.rows(dofs, rows)
        alpha = record.rows(dofs + rows, 1)
        delta = record.rows(dofs + rows + 1, 1)
        stats = record.rows(dofs + rows + 2, width - dofs - rows - 2)
        completed = cx.temp(1, 1, nl.int32)
        cx.issue('fill', completed, completed, index + 1)
        if trace.name == 'solve_cg':
            force = _cg_commit_acc.emit(cx, active, force, candidate_force)
            qacc, active = _cg_accept_stop.emit(cx, active, alpha, delta, qacc, candidate, diag, stats, completed,
                                                iterations=model.opt.iterations, tolerance=model.opt.tolerance)
        else:
            _newton_stop_commit.emit(cx, active, (qacc, force, count), (candidate, candidate_force, completed))
            remaining = cx.temp(1, 1, nl.int32)
            cx.issue('lt', remaining, completed, model.opt.iterations)
            cx.issue('mul', remaining, remaining, active)
            active = _newton_continue.emit(cx, alpha, delta, stats.rows(0, 1), stats.rows(1, 1), stats.rows(2, 1),
                                           remaining, model.opt.tolerance)
        cx.issue('copy', history.rows(index, 1), active)
    generalized = _solver_final_constraint_force.emit(cx, force, mask, jac)
    combined = cx.binary('add', generalized, stale)
    clean = cx.select(mask, force, 0.)
    split = len(cx.ops)
    result = _solver_empty_exit.emit(cx, mask, combined)
    outputs = (qacc.slot, clean.slot, result.slot, history.slot)
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(trace.inputs) + len(outputs)
    assert cx.peak <= _conv.CAPACITY

    @nki.jit
    def kernel(initial, row_mask, jacobian, old_force, mass, trials, entry):
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, value in enumerate((initial, row_mask, jacobian, old_force, mass, trials, entry)):
            nisa.dma_copy(dst=slots[index], src=value)
        _newton_stop_commit.execute_ops(slots, ops[:split], lower=_cg_accept_stop.execute_ops)
        _solver_empty_exit.execute_ops(slots, ops[split:])
        results = []
        for slot in outputs:
            dest = nl.ndarray(shapes[slot], types[slot], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=dest, src=slots[slot])
            results.append(dest)
        return tuple(results)

    return SimpleNamespace(function=kernel, shapes=shapes, instructions=cx.instructions, peak=cx.peak)


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def level(request):
    return request.param


@pytest.fixture(scope='module', params=[solve_cg, solve_newton], ids=['cg', 'newton'])
def replay(request, level, tmp_path_factory):
    import nki

    from tests.support import kernel_contract_checks as _testing

    trace = _trace(request.param)
    program = _program(trace)

    def run(lanes, *, shift_decision=False):
        batches = []
        for start in range(0, len(lanes), 128):
            batch = lanes[start:start + 128]
            padded = np.full(128, lanes[0])
            padded[:len(batch)] = batch
            args = [value[padded].reshape(program.shapes[index]) for index, value in enumerate(trace.inputs)]
            if shift_decision:
                start_stats = trace.model.nv + trace.rows.shape[1] + 2
                metrics_tile = args[5][:len(batch), :, start_stats:trace.records[0].shape[1], :]
                metrics_tile[:] = np.roll(metrics_tile, -1, axis=0)
            if level == 'nki':
                with _testing.simulator_only():
                    output = nki.simulate(program.function)(*args)
            else:
                output, _, _ = compile_program(program, args, tmp_path_factory.mktemp(trace.name))
            batches.append([value.reshape(128, -1)[:len(batch)] for value in output])
        return tuple(np.concatenate(parts) for parts in zip(*batches, strict=True))

    return trace, run


def _check(trace, lanes, output):
    qacc, force, generalized, history = output
    np.testing.assert_array_equal(history, trace.expected[3][lanes], err_msg='next_active')
    np.testing.assert_array_equal(force[~trace.rows[lanes]], 0, err_msg='inactive row')
    for field, actual, expected in zip(('qacc', 'efc_force', 'qfrc_constraint'), output[:3], trace.expected[:3],
                                       strict=True):
        assert actual.dtype == np.float32
        np.testing.assert_array_equal(actual, expected[lanes], err_msg=field)
    for index, lane in enumerate(lanes):
        reports = metrics.check_solve(trace.mjm, trace.sources[lane], trace.name + '@validation', TABLE, 'kernel',
                                      qacc=qacc[index], efc_force=force[index, trace.rows[lane]],
                                      qfrc_constraint=generalized[index])
        assert {report.field for report in reports} == {f'solve:{field}' for field in metrics.SOLVE_FIELDS}
        assert all(report.ok for report in reports), (index, [report.line() for report in reports])


@pytest.mark.parametrize('lanes', [np.array([0]), np.array([2, 0, 2, 0, 0, 2, 0]), np.full(7, 2),
                                   np.resize([1, 2, 3, 0], 129)], ids=['single', 'all_stopped', 'empty', 'tail'])
def test_exit(replay, lanes):
    trace, run = replay
    _check(trace, lanes, run(lanes))


@pytest.fixture(scope='module')
def mixed(replay):
    trace, run = replay
    lanes = np.array([0, 1, 2, 3, 2, 1, 0])
    output = run(lanes)
    _check(trace, lanes, output)
    return trace, lanes, output


def test_interleaving(mixed):
    trace, lanes, output = mixed
    np.testing.assert_array_equal(output[3][:, 0], [0, 1, 0, 1, 0, 1, 0])
    np.testing.assert_array_equal(output[3][:, 1:], 0)
    for index, step in ((0, 0), (1, 1)):
        record = trace.records[step][lanes[index]]
        np.testing.assert_array_equal(output[0][index], record[:trace.model.nv])
        assert np.any(output[1][index])


def test_neighbor_decision(replay, mixed):
    trace, run = replay
    _, lanes, good = mixed
    bad = run(lanes, shift_decision=True)
    assert good[3][0, 0] == 0 and bad[3][0, 0] == 1
    np.testing.assert_array_equal(bad[0][0], trace.records[1][lanes[0], :trace.model.nv])
    with pytest.raises(AssertionError, match='next_active'):
        _check(trace, lanes, bad)
    with pytest.raises(AssertionError, match='qacc'):
        _check(trace, lanes, (*bad[:3], good[3]))


@pytest.mark.parametrize(('fault', 'field'), [('overwrite', 'qacc'), ('residue', 'inactive row'),
                                              ('row_overwrite', 'efc_force'), ('stale', 'qfrc_constraint')])
def test_reject_corruption(mixed, fault, field):
    trace, lanes, output = mixed
    bad = tuple(value.copy() for value in output)
    if fault == 'overwrite':
        bad[0][0] = trace.records[1][lanes[0], :trace.model.nv]
    elif fault == 'residue':
        bad[1][~trace.rows[lanes]] = -701
    elif fault == 'row_overwrite':
        rows = trace.rows[lanes[0]]
        bad[1][0, rows] = trace.records[1][lanes[0], trace.model.nv:trace.model.nv + len(rows)][rows]
    else:
        bad[2][2] = trace.inputs[3][lanes[2]]
    with pytest.raises(AssertionError, match=field):
        _check(trace, lanes, bad)
