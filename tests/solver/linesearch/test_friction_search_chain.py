"""Friction-loss handoff: resident constraint update, real search probes and commit."""

from types import SimpleNamespace
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.solver.core.solver_common import reference as numpy_ref
from tests.constraint.core.test_efc_jac import compile_program

CASES = {
    'out': (.125, 3., 1., 1.),
    'reverse': (1., -3., -2., .5),
    'forward': (-1., 3., .5, 2.),
    'inside': (.125, .75, .5, 1.5),
    'saturated': (2., 2.5, -1., .75),
    'zero': (-.5, 3., 0., 2.),
    'bracket': (.5, .5, -1., 1.),
    'negative': (-.125, -3., -.5, .5),
}
TRACE = ('step', 'delta', 'slope', 'curve')
STATE = ('Jaref', 'Ma', 'efc_force', 'active', 'qfrc_constraint', 'gauss', 'cost')
EPS = 16 * np.finfo(np.float32).eps
KEY = 'solve_newton@validation'


def problem(budget, count):
    mjm = mujoco.MjModel.from_xml_string(f'''<mujoco>
      <option gravity="0 0 0" solver="Newton" tolerance="1e-5" ls_tolerance="1" ls_iterations="{budget}">
        <flag island="disable"/></option><worldbody><body>
        <joint type="slide" frictionloss="1" solimpfriction=".8 .8 .01" solreffriction="0 -1"/>
        <geom size=".1" mass="1"/></body></worldbody></mujoco>''')
    model = loader.put_model(mjm).cast(np.float32)
    cases = np.resize(list(CASES), count)
    sources, starts, directions = [], [], []
    for name in cases:
        residual, drive, direction, loss = CASES[name]
        mjm.dof_frictionloss[0] = loss
        source = mujoco.MjData(mjm)
        source.qvel[0] = -.2
        source.qfrc_applied[0] = .25 + drive * loss
        mujoco.mj_forward(mjm, source)
        assert source.nefc == 1 and source.efc_type[0] == mujoco.mjtConstraint.mjCNSTR_FRICTION_DOF
        assert source.M.item() == source.efc_J.item() == 1 and source.efc_frictionloss.item() == loss
        sources.append(source)
        starts.append(source.efc_aref.item() + residual * loss)
        directions.append(direction * loss)
    data = loader.put_data(mjm, sources, model, np.float32)
    np.testing.assert_array_equal(data.efc_frictionloss[:, 0], [CASES[name][3] for name in cases])
    return SimpleNamespace(mjm=mjm, model=model, data=data, sources=sources, cases=cases, budget=budget,
                           start=np.array(starts, np.float32), direction=np.array(directions, np.float32))


def build(model, group, fault):
    import nki
    import nki.isa as nisa
    import nki.language as nl
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.core.solver_common import kernel as _solver
    from neuron_sim.solver.linesearch.solver_linesearch import kernel as line
    cx = _conv.Context(group)
    names = ('efc_J', 'M', 'efc_D', 'efc_active', 'efc_frictionloss', 'efc_aref', 'qacc', 'search',
             'qacc_smooth', 'qfrc_smooth')
    fields = {key: cx.temp(1, 1, nl.int32 if key == 'efc_active' else nl.float32) for key in names}
    entry = _solver.emit_init_context(cx, model, fields)
    outputs = {'start_' + key: entry[key] for key in STATE}
    prepare = line._prepare
    probes = []

    def observe(*args):
        evaluate = prepare(*args)

        def record(alpha):
            point = evaluate(alpha)
            if fault == 'stale' and len(probes) == 1:
                cx.issue('copy', point[3].tile, probes[0]['curve'])
            probes.append({key: cx.binary('copy', value.tile) for key, value in zip(TRACE, point, strict=True)})
            return point

        return record

    with patch.object(line, '_prepare', observe):
        selected = line.emit_linesearch(cx, model, fields | entry, diagnostics=True)
    assert len(probes) == model.opt.ls_iterations
    for index, probe in enumerate(probes):
        trial = cx.binary('add', fields['qacc'], cx.binary('mul', probe['step'], fields['search']))
        state = _solver.emit_init_context(cx, model, dict(fields, qacc=trial))
        probe.update(force=state['efc_force'], active=state['active'])
        outputs.update({f'{key}{index}': tile for key, tile in probe.items()})
    final = _solver.emit_update_constraint(cx, model, fields | selected, selected['Jaref'], selected['Ma'],
                                           entry['fri'])
    outputs.update(selected)
    outputs.update({key: final[key] for key in STATE if key in final})
    targets = tuple(tile.slot for tile in outputs.values())
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(names) + len(targets)
    assert cx.peak <= _conv.CAPACITY

    @nki.jit
    def chain(jac, mass, weight, enabled, loss, aref, start, direction, smooth, applied):
        slots = [nl.ndarray(shape, types[pos], buffer=nl.sbuf) if all(shape) else None
                 for pos, shape in enumerate(shapes)]
        for pos, value in enumerate((jac, mass, weight, enabled, loss, aref, start, direction, smooth, applied)):
            nisa.dma_copy(dst=slots[pos], src=value)
        line.execute_ops(slots, ops)
        results = []
        for slot in targets:
            dest = nl.ndarray(shapes[slot], types[slot], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=dest, src=slots[slot])
            results.append(dest)
        return tuple(results)

    return _conv.Kernel('friction_chain', names, tuple(outputs), group, cx.instructions, cx.peak, chain,
                        shapes[:len(names)], tuple(np.int32 if key == 'efc_active' else np.float32 for key in names))


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def run(request, tmp_path_factory):
    from tests.support import kernel_contract_checks as _testing
    cache = {}

    def launch(budget, count, fault=None):
        if (budget, count, fault) in cache:
            return cache[budget, count, fault]
        batch = problem(budget, count)
        kernel = build(batch.model, (count + 127) // 128, fault)
        inputs = {key: getattr(batch.data, key) for key in kernel.reads if key not in ('search', 'qacc')}
        if fault == 'shared':
            inputs['efc_frictionloss'] = np.full_like(inputs['efc_frictionloss'], inputs['efc_frictionloss'][0, 0])
        args, = kernel.batches(SimpleNamespace(nenv=count, qacc=batch.start, search=batch.direction, **inputs))
        if request.param == 'nki':
            with _testing.simulator_only():
                values = kernel.simulate_batch(*args)
        else:
            values, seconds, counts = compile_program(kernel, args, tmp_path_factory.mktemp('chain'))
        batch.result = {key: value.reshape(-1)[:count] for key, value in zip(kernel.writes, values, strict=True)}
        assert all(np.isfinite(value).all() for value in batch.result.values())
        batch.metrics, batch.tols = metrics, metrics.Tolerances.load()
        batch.level = 'kernel' if request.param == 'trn2' else 'float32'
        cache[budget, count, fault] = batch
        return batch

    with pytest.MonkeyPatch.context():
        from tests.support.mujoco_reference import metrics

        yield launch


def point(source, position, direction):
    residual = position - source.efc_aref.item()
    weight, loss = source.efc_D.item(), source.efc_frictionloss.item()
    bound = loss / weight
    inside = abs(residual) < bound
    force = -weight * residual if inside else -np.copysign(loss, residual)
    penalty = .5 * weight * residual**2 if inside else loss * (abs(residual) - .5 * bound)
    offset = position - source.qacc_smooth.item()
    gauss = .5 * offset**2
    return SimpleNamespace(Jaref=residual, Ma=position, active=inside, efc_force=force, qfrc_constraint=force,
                           gauss=gauss, cost=gauss + penalty, slope=direction * (offset - force),
                           curve=direction**2 * (1 + weight * inside), bound=bound)


def check(batch, env, result):
    source = batch.sources[env]
    start, direction = float(batch.start[env]), float(batch.direction[env])
    origin = point(source, start, direction)
    ratios = []

    def close(key, expected, scale=None):
        assert result[key].dtype == np.float32
        bound = EPS * (1 + (abs(expected) if scale is None else scale))
        ratio = abs(float(result[key]) - expected) / bound
        assert ratio <= 1, (key, env, result[key], expected, ratio)
        ratios.append(ratio)

    def state(prefix, reference):
        assert abs(abs(reference.Jaref) - reference.bound) > EPS * (1 + reference.bound)
        for key in STATE:
            expected = getattr(reference, key)
            if key == 'active':
                assert result[prefix + key] == expected
            else:
                close(prefix + key, expected)

    state('start_', origin)
    name = batch.cases[env]
    steps = [0.]
    if direction:
        steps.append(-origin.slope / origin.curve)
        first = point(source, start + steps[1] * direction, direction)
        if name == 'bracket':
            steps.append(steps[1] * -origin.slope / (first.slope - origin.slope))
            steps.append(.5 * (steps[1] + steps[2]))
        elif abs(first.slope) > 1e-5 * abs(direction):
            steps.append(steps[1] - first.slope / first.curve)
    steps = steps[:batch.budget]
    assert result['neval'] == (len(steps) if direction else 0), ('stop', env, result['neval'], steps)
    probes = []
    for index in range(batch.budget):
        key = f'step{index}'
        if index >= len(steps) or index == 0:
            assert result[key] == 0
        else:
            close(key, steps[index])
        trial = point(source, start + float(result[key]) * direction, direction)
        assert abs(abs(trial.Jaref) - trial.bound) > EPS * (1 + trial.bound)
        close(f'force{index}', trial.efc_force)
        assert result[f'active{index}'] == trial.active
        close(f'delta{index}', trial.cost - origin.cost, trial.cost + origin.cost)
        close(f'slope{index}', trial.slope, abs(direction) * (abs(trial.Ma - source.qacc_smooth.item())
                                                            + abs(trial.efc_force)))
        if direction:
            close(f'curve{index}', trial.curve)
        else:
            assert result[f'curve{index}'] == np.float32(mujoco.mjMINVAL)
        if index < len(steps):
            probes.append(trial)
    best = min(range(len(probes)), key=lambda index: (probes[index].cost, abs(probes[index].slope)))
    assert result['source_index'] == best, ('adoption', env, best)
    assert result['alpha'] == result[f'step{best}']
    assert result['improvement'] == -result[f'delta{best}']
    adopted = point(source, start + float(result['alpha']) * direction, direction)
    state('', adopted)
    close('improvement', origin.cost - adopted.cost, origin.cost + adopted.cost)
    if not direction:
        assert result['qacc'] == start and result['alpha'] == result['improvement'] == 0
        for key in STATE:
            assert result[key] == result['start_' + key]
    checks = batch.metrics.check_line_update(batch.mjm, source, batch.start[env:env+1], batch.direction[env:env+1],
                                             result['alpha'], *([result[key]] for key in ('qacc', 'Ma', 'Jaref')),
                                             level=batch.level, Ma0=[result['start_Ma']],
                                             Jaref0=[result['start_Jaref']])
    if direction:
        checks += batch.metrics.check_line_search(batch.mjm, source, batch.start[env:env+1], batch.direction[env:env+1],
                                                  result['alpha'], result['improvement'], KEY, batch.tols, batch.level)
    assert checks and all(item.ok for item in checks), [item.line() for item in checks]
    return max(ratios)


def row(batch, env):
    return {key: value[env] for key, value in batch.result.items()}


@pytest.mark.parametrize('budget', [2, 3, 4])
@pytest.mark.parametrize('name', CASES)
def test_chain(run, budget, name):
    batch = run(budget, 129 if budget == 4 else len(CASES))
    for env in np.flatnonzero(batch.cases == name):
        check(batch, env, row(batch, env))


def test_single(run):
    batch = run(4, 1)
    check(batch, 0, row(batch, 0))


@pytest.mark.parametrize('budget', [2, 3, 4])
def test_constraint_replay(run, budget):
    batch = run(budget, 129 if budget == 4 else len(CASES))
    for prefix, position in (('start_', batch.start), ('', batch.result['qacc'])):
        ctx = numpy_ref.init_context(batch.model, batch.data, position[:, None])
        for key in STATE:
            actual = batch.result[prefix + key]
            expected = getattr(ctx, key).reshape(-1)
            if key == 'active':
                np.testing.assert_array_equal(actual, expected)
            elif key in ('cost', 'gauss', 'efc_force', 'qfrc_constraint'):
                field = 'solver_cost' if key in ('cost', 'gauss') else key
                floor, tolerance = batch.tols.lookup(KEY, field, batch.level)
                assert np.all(abs(actual - expected) <= tolerance * (abs(expected) + floor)), key
            else:
                assert np.all(abs(actual - expected) <= EPS * (abs(expected) + 1)), key


def test_frozen(run):
    short, long = run(2, len(CASES)), run(4, 129)
    for name in ('inside', 'saturated', 'zero'):
        env = list(CASES).index(name)
        for key in short.result:
            assert short.result[key][env] == long.result[key][env], (name, key)
    env = list(CASES).index('bracket')
    assert long.result['neval'][env] == 4 and long.result['source_index'][env] == 2
    assert long.result['alpha'][env] != long.result['step3'][env]


def test_reject_stale_branch(run):
    batch = run(2, len(CASES))
    result = row(batch, 0)
    check(batch, 0, result)
    assert result['active0'] and not result['active1']
    broken = run(2, len(CASES), fault='stale')
    with pytest.raises(AssertionError, match='curve1'):
        check(batch, 0, row(broken, 0))


def test_reject_shared_loss(run):
    batch = run(3, len(CASES))
    check(batch, 1, row(batch, 1))
    broken = run(3, len(CASES), fault='shared')
    with pytest.raises(AssertionError, match='start_efc_force'):
        check(batch, 1, row(broken, 1))


def test_reject_overwrite(run):
    batch = run(4, 129)
    env = list(CASES).index('inside')
    result = row(batch, env)
    check(batch, env, result)
    result['source_index'] = batch.result['source_index'][list(CASES).index('bracket')]
    with pytest.raises(AssertionError, match='adoption'):
        check(batch, env, result)
