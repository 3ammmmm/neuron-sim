"""Certify consecutive cg_iteration calls at the points actually accepted on trn2."""

from dataclasses import dataclass, replace
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

import neuron_sim
from neuron_sim.runtime import layout_constraint, loader
from tests.support.chip_probe import Probe
from tests.solver.newton.test_solver_switch_history_reference import POSITIONS, SOLVERS, XML, _first, _source
from neuron_sim.solver.cg.solve_cg import reference as numpy_ref
from neuron_sim.solver.core.solver_common.reference import update_constraint
from tests.chip.solver.test_cg_signed_direction import digest
from tests.chip.solver.test_solve_cg import HISTORY, chip
from tests.chip.solver.test_solve_cg import HELD, execute
from tests.support.cases.cg_chip_reference import CG, TOLS, metrics, mjref, runner

pytestmark = pytest.mark.chip

SIZES = (1, 7, 129)
ORDERS = (('CG', 'Newton', 'CG'), ('Newton', 'CG', 'Newton'))


def problem(size, warm):
    from neuron_sim.solver.newton import solve_newton_iter as _solve_newton_iter

    cases = {}
    for name, solver in SOLVERS.items():
        xml = XML.format(solver=name, warmstart='enable' if warm else 'disable')
        mjm = mujoco.MjModel.from_xml_string(xml)
        mjm.opt.ls_iterations = 4
        model = loader.put_model(mjm).cast(np.float32)
        sources = [_source(mjm, POSITIONS[lane % len(POSITIONS)], lane / 32, None, np.float32)
                   for lane in range(size)]
        data = loader.put_data(mjm, sources, model, np.float32)
        ctx = solver.init(model, data)
        np.testing.assert_array_equal(ctx.qacc, [_first(mjm, source) for source in sources])
        assert bool(np.any(ctx.qacc != data.qacc_smooth)) == warm
        values = {**vars(data), **vars(ctx), 'done': np.zeros(size, np.int32)}
        if name == 'CG':
            values.update(entry_active=data.efc_active.any(axis=1), rounds=np.zeros(size, np.int32),
                          **{key: np.zeros_like(ctx.grad) for key in ('gradold', 'Mgradold', 'searchold')})
        cases[name] = SimpleNamespace(mjm=mjm, model=model, sources=sources, data=data, ctx=ctx, values=values)
    for field in (*_solve_newton_iter._FIXED, 'efc_aref', 'qacc_warmstart'):
        np.testing.assert_array_equal(getattr(cases['CG'].data, field), getattr(cases['Newton'].data, field))
    assert not np.array_equal(cases['CG'].ctx.search[0], cases['Newton'].ctx.search[0])
    return cases


def compile_rounds(cases):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.newton import solve_newton_iter as _solve_newton_iter
    from neuron_sim.solver.cg import cg_iteration

    probes = {'CG': Probe(cg_iteration.build(cases['CG'].model, mode='training')),
              'Newton': Probe(_solve_newton_iter.build(cases['Newton'].model))}
    for probe in probes.values():
        kernel = probe.kernel
        assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
        assert 0 < kernel.sbuf_allocated <= _conv.CAPACITY
        assert probe.stats['sbuf_bytes_per_partition'] == kernel.sbuf_allocated
        assert probe.stats['neff_bytes'] > 0 and sum(probe.stats['instructions'].values()) > 0
        probe.stats['sbuf_allocated'] = kernel.sbuf_allocated
    return probes


def workspace(size):
    from neuron_sim.runtime import device as _device

    return _device.DeviceData(size, np.float32, {}, {}, {})


def launch(state, probe, values, events, stage):
    from neuron_sim.runtime import device as _device

    kernel = probe.kernel
    size = state.nenv
    starts = range(0, size, 128)
    private = state.fields.keys() - set(kernel.input_names) - set(kernel.output_names)
    saved = {key: _device.read_field(state, key).tobytes() for key in private}
    _, session = _device._runtime()
    for name, shape, dtype in zip(kernel.input_names, kernel.shapes, kernel.dtypes, strict=True):
        spec = (shape[1:], np.dtype(dtype))
        assert state.fields.setdefault(name, spec) == spec
        buffers = state.tensors.setdefault(name, [None] * len(starts))
        for batch, start in enumerate(starts):
            lanes = np.arange(start, start + 128)
            tile = np.ascontiguousarray(values[name][np.where(lanes < size, lanes, 0)], dtype).reshape(shape)
            if buffers[batch] is None:
                buffers[batch] = _device._upload_batch(tile, name, None)
            else:
                session.tensor_write_from_pybuffer(buffers[batch].tensor_ref, tile, 0)
    for name, shape in zip(kernel.output_names, probe.shapes, strict=True):
        if name not in state.fields:
            dtype = np.int32 if name in ('committed', 'next_active') else np.float32
            state.fields[name] = (shape[1:], np.dtype(dtype))
            state.tensors[name] = [None] * len(starts)
        assert state.fields[name][0] == shape[1:]
    log = _device._LaunchLog()
    _device._launch(probe, state, kernel, log)
    for key, original in saved.items():
        assert _device.read_field(state, key).tobytes() == original, (stage, kernel.segment, key)
    assert [event['nenv'] for event in log] == [min(128, size - start) for start in starts]
    for event, allocation in zip(log, log.allocations, strict=True):
        assert event['executed'] == 'chip' and event['kernel'] == kernel.segment and event['seconds'] > 0
        assert allocation['sbuf_allocated'] == kernel.sbuf_allocated
    events.append(dict(stage=stage, kernel=kernel.segment, batches=[event['nenv'] for event in log],
                       seconds=[event['seconds'] for event in log]))
    result = {name: _device.read_field(state, name).reshape(size, -1)
              for name in kernel.output_names if name != 'solver_niter'}
    assert all(np.isfinite(value).all() for value in result.values())
    return result


def checks(name, case, got, lane, table):
    mjm, source, ctx = case.mjm, case.sources[lane], case.ctx
    layout = layout_constraint.make_constraint_layout(case.model)
    slots = layout_constraint._destinations(mjm, source, case.model, layout)
    np.testing.assert_array_equal(np.sort(slots), np.flatnonzero(case.data.efc_active[lane]))
    key = f'solve_{name.lower()}@training'
    start = ctx.qacc[lane]
    search = got['direction'][lane] if name == 'CG' else ctx.search[lane]
    alpha = got['alpha'][lane, 0]
    results = []
    if source.nefc:
        results = metrics.check_line_search(mjm, source, start, search, alpha, got['improvement'][lane, 0],
                                            key, table, 'kernel')
    else:
        np.testing.assert_array_equal(search, 0.)
        np.testing.assert_array_equal([alpha, got['improvement'][lane, 0]], 0.)
    results += metrics.check_line_update(mjm, source, start, search, alpha, got['qacc'][lane], got['Ma'][lane],
                                         got['Jaref'][lane, slots], Ma0=ctx.Ma[lane], Jaref0=ctx.Jaref[lane, slots])
    if name == 'CG':
        results += metrics.check_cg_direction(mjm, source, start, None, None, None, 0., key, table, 'kernel',
                                              search=search, grad=ctx.grad[lane], Mgrad=ctx.Mgrad[lane])
        if alpha != 0:
            results += metrics.check_cg_direction(
                mjm, source, start, search, ctx.grad[lane], ctx.Mgrad[lane], alpha, key, table, 'kernel',
                grad=got['grad'][lane], Ma0=ctx.Ma[lane], Jaref0=ctx.Jaref[lane, slots])
    else:
        results += metrics.check_newton_direction(
            mjm, source, got['qacc'][lane], key, table, 'kernel', search=got['search'][lane],
            grad=got['grad'][lane], Mgrad=got['Mgrad'][lane], Ma=got['Ma'][lane],
            Jaref=got['Jaref'][lane, slots], state=got['active'][lane, slots])
    return results


def certify(name, case, got, table):
    ratios = {}
    for lane in range(case.data.nenv):
        for item in checks(name, case, got, lane, table):
            assert item.ok, (name, lane, item.line())
            ratios[item.field] = max(ratios.get(item.field, 0.), float(item.err / item.tol))
    mask = case.data.efc_active
    np.testing.assert_array_equal(got['Jaref'][~mask], case.ctx.Jaref[~mask])
    force = np.where(mask, case.data.efc_D * np.maximum(-got['Jaref'], 0.), 0.)
    np.testing.assert_array_equal(got['efc_force'], force)
    np.testing.assert_array_equal(got['qfrc_constraint'], np.einsum('erv,er->ev', case.data.efc_J, force))
    np.testing.assert_array_equal(got['grad'], got['Ma'] - case.data.qfrc_smooth - got['qfrc_constraint'])
    assert got['alpha'][0, 0] != 0
    if name == 'CG':
        commit = got['alpha'][:, 0] != 0
        np.testing.assert_array_equal(got['committed'][:, 0], commit)
        np.testing.assert_array_equal(got['searchold'][commit], got['direction'][commit])
        np.testing.assert_array_equal(got['gradold'][commit], case.ctx.grad[commit])
        np.testing.assert_array_equal(got['grad'][~commit], case.ctx.grad[~commit])
    else:
        np.testing.assert_array_equal(got['active'], mask & (got['Jaref'] < 0))
        np.testing.assert_array_equal(got['search'], -got['Mgrad'])
        assert not got['not_spd'].any()
    return ratios


def experiment(probes, size, warm, cases):
    table = metrics.Tolerances.load()
    events, independent, ratios = [], {}, {}
    for name, case in cases.items():
        got = launch(workspace(size), probes[name], case.values, events, 'independent')
        ratios[name] = certify(name, case, got, table)
        independent[name] = got
    for field in ('grad', 'qacc', 'Jaref', 'efc_force'):
        assert not np.array_equal(independent['CG'][field][0], independent['Newton'][field][0]), field
    for order in ORDERS:
        state = workspace(size)
        for stage, name in zip(('first', 'switch', 'return'), order, strict=True):
            got = launch(state, probes[name], cases[name].values, events, stage)
            for field, expected in independent[name].items():
                assert got[field].tobytes() == expected.tobytes(), (order, stage, field)
    failures = {}
    stale = problem(size, not warm)
    for name, other, _ in ORDERS:
        case = cases[name]
        swapped = dict(case.values)
        if name == 'CG':
            swapped['grad'] = independent[other]['grad']
        else:
            swapped['search'] = independent[other]['direction']
        residual = case.ctx.Jaref.copy()
        slots = np.flatnonzero(case.data.efc_active[0])
        residual[0, slots] = residual[0, slots[::-1]]
        faults = [('swap', swapped, 0), ('stale', stale[name].values, 0),
                  ('row', dict(case.values, Jaref=residual), 0)]
        if size > 1:
            lane = int(np.flatnonzero(case.data.efc_active.any(axis=1))[-1])
            if size > 128:
                assert lane >= 128
            foreign = {key: case.values[key].copy() for key in probes[name].kernel.input_names}
            for value in foreign.values():
                value[lane] = value[0]
            faults.append(('foreign', foreign, lane))
        for label, values, lane in faults:
            wrong = launch(state, probes[name], values, events, label)
            failed = [item.field for item in checks(name, case, wrong, lane, table) if not item.ok]
            assert failed, (name, label, lane)
            failures[f'{name}:{label}'] = dict(lane=lane, rejected=failed)
    return dict(nenv=size, warm=warm, launches=events, max_error_over_tol=ratios, faults=failures,
                rows=sorted(set(source.nefc for source in cases['CG'].sources)),
                witness={name: dict(start=cases[name].ctx.qacc[0].tolist(),
                                    entry_search=cases[name].ctx.search[0].tolist(),
                                    valid_slots=np.flatnonzero(cases[name].data.efc_active[0]).tolist(),
                                    endpoint={key: value[0].tolist() for key, value in got.items()
                                              if key in ('direction', 'search', 'grad', 'qacc', 'alpha',
                                                         'Jaref', 'efc_force', 'active')})
                         for name, got in independent.items()})


@pytest.fixture(scope='module')
def rounds():
    return {warm: compile_rounds(problem(1, warm)) for warm in (False, True)}


@pytest.fixture(scope='module', params=[(size, warm) for warm in (False, True) for size in SIZES],
                ids=lambda pair: f'{pair[0]}-{"warm" if pair[1] else "cold"}')
def report(rounds, request):
    size, warm = request.param
    return experiment(rounds[warm], size, warm, problem(size, warm))


@pytest.mark.parametrize('name', SOLVERS)
def test_alternation(report, name):
    ratios = report['max_error_over_tol'][name]
    assert {f'{name.lower()}:search', f'{name.lower()}:grad', 'ls_update:qacc', 'ls_update:Jaref'} <= ratios.keys()
    assert max(ratios.values()) <= 1


@pytest.mark.parametrize('name', SOLVERS)
def test_reject_wrong_workspace(report, name):
    assert 'ls_update:Jaref' in report['faults'][f'{name}:row']['rejected']
    for fault in ('swap', 'stale', 'foreign') if report['nenv'] > 1 else ('swap', 'stale'):
        assert report['faults'][f'{name}:{fault}']['rejected']


MODELS = ('boxstack', 'humanoid')
KEY = 'solve_cg@training'


@dataclass
class Run:
    name: str
    mjm: mujoco.MjModel
    sources: list
    slots: list
    model: object
    data: object
    frames: list
    launches: list


def light_contact(mjm):
    source = mujoco.MjData(mjm)
    source.qpos[2::7] = (mjm.geom_size[1, 2] - 1e-14, 1, 2, 3)
    mujoco.mj_fwdPosition(mjm, source)
    mujoco.mj_fwdVelocity(mjm, source)
    source.qfrc_applied[:] = source.qfrc_bias
    source.qfrc_applied[0] = 1e-11
    mujoco.mj_fwdActuation(mjm, source)
    mujoco.mj_fwdAcceleration(mjm, source)
    mjref.round_data_f32(source)
    mjref.scrub(source, CG.scrub)
    return source


def collect(name):
    case = runner.build_case(CG, name, neuron_sim.asset(f'{name}/{name}.xml'), variant='training',
                             seed=6, group=0, nenv=7, opt={'ls_iterations': 3, 'iterations': 3})
    mjm, sources = case.mjm_e, list(case.inputs)
    if name == 'boxstack':
        sources.append(light_contact(mjm))
    model = loader.put_model(mjm).cast(np.float32)
    data = loader.put_data(mjm, sources, model, np.float32)
    layout = layout_constraint.make_constraint_layout(model)
    slots = [layout_constraint._destinations(mjm, source, model, layout) for source in sources]
    for env, indices in enumerate(slots):
        np.testing.assert_array_equal(np.sort(indices), np.flatnonzero(data.efc_active[env]))
    _, (batch,) = execute(model, data)
    launches, outputs = zip(*batch, strict=True)
    assert [event['kernel'] for event in launches] == ['cg_start', *['cg_iteration'] * mjm.opt.iterations]
    frames = [{key: value[:data.nenv] for key, value in output.items()} for output in outputs]
    assert all(np.isfinite(value).all() for frame in frames for value in frame.values())
    start = frames[0]
    start.update(dict.fromkeys(HISTORY, start['history']))
    start['next_active'] = start['entry_active']
    return Run(name, mjm, sources, slots, model, data, frames, list(launches))


def ids(mask):
    return np.flatnonzero(mask).tolist()


def ratio(run, field, actual, reference):
    floor, bound = TOLS.for_model(run.name).lookup(KEY, field, 'kernel')
    expected = reference.astype(np.float64).reshape(actual.shape)
    return float(np.max(np.abs(actual - expected) / (np.abs(expected) + floor)) / bound)


def transitions(run):
    from tests.support import kernel_contract_checks as _testing

    initial = numpy_ref.init(run.model, run.data)
    start = run.frames[0]
    np.testing.assert_array_equal(start['qacc'], initial.qacc)
    np.testing.assert_array_equal(start['entry_active'][:, 0], run.data.efc_active.any(axis=1))
    summary = []
    for number, (before, after) in enumerate(zip(run.frames[:-1], run.frames[1:], strict=True), 1):
        active = before['next_active'][:, 0].astype(bool)
        commit = after['alpha'][:, 0] != 0
        assert np.all(active[commit]) and np.all(after['alpha'] >= 0)
        np.testing.assert_array_equal(after['committed'][:, 0], commit)
        np.testing.assert_array_equal(after['next_active'][:, 0], commit & (number < run.mjm.opt.iterations))
        np.testing.assert_array_equal(after['improvement'][~commit], 0)
        for key in HELD:
            np.testing.assert_array_equal(after[key][~commit], before[key][~commit], err_msg=key)
        np.testing.assert_array_equal(after['gradold'][commit], before['grad'][commit])
        np.testing.assert_array_equal(after['searchold'][commit], after['direction'][commit])
        grad = after['Ma'] - run.data.qfrc_smooth - after['qfrc_constraint']
        np.testing.assert_array_equal(after['grad'], grad)
        endpoint = update_constraint(run.model, run.data, replace(initial, **{
            key: after[key] for key in ('qacc', 'Ma', 'Jaref')}))
        errors = {}
        for key in ('efc_force', 'qfrc_constraint', 'gauss', 'cost'):
            field = 'solver_cost' if key in ('gauss', 'cost') else key
            errors[key] = ratio(run, field, after[key], getattr(endpoint, key))
            _testing.assert_kernel_fields(KEY, run.name, {field: after[key]},
                                          {field: getattr(endpoint, key).reshape(after[key].shape)})
        summary.append(dict(active=ids(active), zero_step=ids(active & ~commit),
                            continuing=ids(after['next_active']), frozen=ids(~active),
                            budget_stop=ids(commit & ~after['next_active'][:, 0].astype(bool)),
                            alpha=after['alpha'][:, 0].tolist(), max_ratio=errors,
                            sha256={key: digest(after[key]) for key in ('qacc', 'grad', *HISTORY, 'direction')}))
    return summary


def direction(run, step, env, **values):
    frame = run.frames[step]
    base = run.frames[max(0, step - 1)]
    history = (None, None, None, 0.)
    cache = {}
    if step:
        assert frame['committed'][env, 0]
        history = (frame['direction'][env], base['grad'][env], frame['Mgradold'][env], frame['alpha'][env, 0])
        cache = dict(Ma0=base['Ma'][env], Jaref0=base['Jaref'][env, run.slots[env]])
    return metrics.check_cg_direction(run.mjm, run.sources[env], base['qacc'][env], *history, KEY, TOLS,
                                      'kernel', run.name, **cache, **values)


def cg_recurrence_certify(run, step):
    before, after = run.frames[step:step + 2]
    ratios = {}
    for env in ids(before['next_active']):
        source, slots = run.sources[env], run.slots[env]
        search, alpha = after['direction'][env], after['alpha'][env, 0]
        values = dict(search=search, grad=before['grad'][env])
        if alpha:
            values['Mgrad'] = after['Mgradold'][env]
        checks = direction(run, step, env, **values)
        assert {row.field for row in checks} == {f'cg:{key}' for key in values}
        if alpha:
            checks += direction(run, step + 1, env, grad=after['grad'][env])
        base = before['qacc'][env]
        checks += metrics.check_line_search(run.mjm, source, base, search, alpha, after['improvement'][env, 0],
                                            KEY, TOLS, 'kernel', run.name)
        checks += metrics.check_line_update(run.mjm, source, base, search, alpha, after['qacc'][env],
                                            after['Ma'][env], after['Jaref'][env, slots],
                                            Ma0=before['Ma'][env], Jaref0=before['Jaref'][env, slots])
        for row in checks:
            assert row.ok, (run.name, step + 1, env, row.line())
            ratios[row.field] = max(ratios.get(row.field, 0.), float(row.err / row.tol))
    return ratios


def paths(run):
    _, first, second = run.frames[:3]
    curvature = np.sum(first['searchold'] * (first['grad'] - first['gradold']), axis=1)
    accepted = second['committed'][:, 0].astype(bool)
    restart = accepted & (curvature < mujoco.mjMINVAL)
    keep = accepted & ~restart
    assert keep.any()
    if run.name == 'boxstack':
        assert restart.any() and np.all(np.linalg.norm(second['Mgradold'][restart], axis=1) > 0)
    np.testing.assert_array_equal(second['direction'][restart], -second['Mgradold'][restart])
    assert np.any(second['direction'][keep] != -second['Mgradold'][keep])
    return dict(restart=ids(restart), keep=ids(keep), curvature=curvature.tolist())


def replay_second(run, fault=None):
    from neuron_sim.solver.cg import cg_iteration

    start, first = run.frames[:2]
    leaf = cg_iteration.build(run.model)
    state = {**vars(run.data), **start, **first, 'entry_active': first['next_active']}
    active = ids(first['next_active'])
    assert len(active) >= 2
    changed = ('grad',) if fault == 'old_gradient' else HISTORY
    for key in changed if fault else ():
        state[key] = first[key].copy()
        state[key][active] = first[key][active[::-1]] if fault == 'swap' else start[key][active]
    lanes = np.arange(128) % run.data.nenv
    inputs = {key: np.ascontiguousarray(state[key][lanes], dtype=dtype).reshape(shape)
              for key, dtype, shape in zip(leaf.input_names, leaf.dtypes, leaf.shapes, strict=True)}
    log = []
    outputs = chip(run.model, leaf, inputs, run.data.nenv, log, fault or 'control')
    assert log[0]['sbuf_peak'] == leaf.sbuf_peak and log[0]['instructions'] == leaf.instructions
    return {key: value.reshape(128, -1)[:run.data.nenv] for key, value in outputs.items()}


def corrupt(run, fault):
    wrong = replay_second(run, fault)['direction']
    rejected = []
    for env in ids(run.frames[1]['next_active']):
        row, = direction(run, 1, env, search=wrong[env])
        assert row.field == 'cg:search' and np.isfinite(row.err)
        if not row.ok:
            rejected.append(env)
    assert rejected, fault
    return rejected


FAULTS = ('stale', 'swap', 'old_gradient')


def resources(run):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.cg.solve_cg import kernel as solve_cg

    _, leaves = solve_cg._plan_and_leaves(run.model, 1)
    result = {}
    for leaf in leaves:
        assert 0 < leaf.sbuf_peak <= _conv.CAPACITY and 0 < leaf.sbuf_allocated <= _conv.CAPACITY
        assert sum(leaf.instructions.values()) > 0
        events = [event for event in run.launches if event['kernel'] == leaf.segment]
        for event in events:
            assert event['sbuf_peak'] == leaf.sbuf_peak and event['instructions'] == leaf.instructions
        result[leaf.segment] = dict(sbuf_peak=leaf.sbuf_peak, sbuf_allocated=leaf.sbuf_allocated,
                                    instructions=dict(leaf.instructions),
                                    seconds=[event['seconds'] for event in events])
    return result


def recurrence_record(run):
    rounds = transitions(run)
    independent = numpy_ref.init(run.model, run.data)
    done = ~run.data.efc_active.any(axis=1)
    for step, record in enumerate(rounds):
        record['max_ratio'].update(cg_recurrence_certify(run, step))
        independent = numpy_ref._select(done, independent, numpy_ref.iteration(run.model, run.data, independent))
        done |= independent.alpha == 0
        record['independent_ratio_only'] = {
            key: ratio(run, key, run.frames[step + 1][key], getattr(independent, key))
            for key in ('qacc', 'qfrc_constraint', 'efc_force')}
    return dict(device='trn2', solver=KEY, seed=6, group=0, nenv=run.data.nenv, ls_iterations=run.mjm.opt.ls_iterations,
                second_direction=paths(run), rounds=rounds, launches=resources(run),
                rejected={fault: corrupt(run, fault) for fault in FAULTS})


@pytest.fixture(scope='module', params=MODELS)
def run(request):
    return collect(request.param)


def test_commit_and_freeze(run):
    rounds = transitions(run)
    assert rounds[0]['continuing'] and rounds[1]['continuing']
    assert rounds[1]['zero_step'] and rounds[2]['frozen']


@pytest.mark.parametrize('step', range(3))
def test_actual_step(run, step):
    assert {'cg:search', 'cg:grad', 'cg:Mgrad', 'ls_step', 'ls_improvement',
            'ls_update:qacc', 'ls_update:Ma', 'ls_update:Jaref'} == cg_recurrence_certify(run, step).keys()


def test_curvature(run):
    paths(run)


def test_second_input_control(run):
    replay = replay_second(run)
    for key in (*HELD, 'direction', 'alpha', 'improvement', 'committed', 'next_active'):
        np.testing.assert_array_equal(replay[key], run.frames[2][key], err_msg=key)


@pytest.mark.parametrize('fault', FAULTS)
def test_reject_wrong_history(run, fault):
    corrupt(run, fault)
