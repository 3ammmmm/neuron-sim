"""Production line-search port order, snapshot ownership and accepted state."""

from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.runtime.resident_solver import resident_linesearch_args
from neuron_sim.solver.core.solver_common.reference import init_context
from tests.solver.linesearch.test_search_constraint_refresh import _point, refresh_inputs

pytestmark = pytest.mark.simulator

BASE = ('qacc', 'Ma', 'cost', 'gauss')
FULL = (*BASE, 'Jaref', 'fri', 'u', 'dm')


def _free(solver, budget):
    source = mujoco.MjModel.from_xml_string(f'''<mujoco>
      <option solver="{solver}" ls_iterations="{budget}"/>
      <worldbody><body><joint type="slide"/><geom size=".1" mass="2"/></body></worldbody>
    </mujoco>''')
    return loader.put_model(source).cast(np.float32)


def _start(ports, prefix='current'):
    return {port: f'{prefix}_{port}' for port in ports}


@pytest.mark.simulator
@pytest.mark.parametrize('solver', ['CG', 'Newton'])
@pytest.mark.parametrize('budget', [1, 2, 3, 6])
@pytest.mark.parametrize('rows', [0, 7])
def test_production_signature(solver, budget, rows):
    from neuron_sim.runtime import resident_plan as resident
    from neuron_sim.solver.linesearch.solver_linesearch import kernel as _solver_linesearch

    model = (refresh_inputs(np.float32, ['idle'], budget, solver)[0] if rows else _free(solver, budget))
    leaf = _solver_linesearch.build(model, 1)
    start = _start(FULL if rows else BASE)
    direction = f'{solver}_direction'
    stage = resident_linesearch_args.build(model, start=start, search=direction, result='accepted')
    assert stage.target is leaf and stage.model is model
    assert stage.model.opt.ls_iterations == budget
    assert tuple(stage.inputs) == leaf.input_names
    assert tuple(stage.outputs) == leaf.output_names
    assert stage.inputs == {**{name: name for name in leaf.input_names}, **start, 'search': direction}
    assert tuple(stage.outputs.values()) == tuple(f'accepted_{name}' for name in leaf.output_names)
    assert set(stage.inputs.values()).isdisjoint(stage.outputs.values())
    scalar = resident.Tensor(())
    vector = resident.Tensor((1,))
    specs = dict(alpha=scalar, improvement=scalar, cost=scalar, gauss=scalar, Ma=vector, search=vector)
    if rows:
        specs.update(Jaref=resident.Tensor((7,)), fri=resident.Tensor((1, 6)), u=resident.Tensor((1, 6)), dm=vector)
    assert stage.auxiliary == specs


def _simulate(stage, values):
    leaf = stage.target
    count = len(values[stage.inputs['search']])
    snapshot = {name: array.copy() for name, array in values.items()}
    batch = SimpleNamespace(nenv=count, **{port: values[name] for port, name in stage.inputs.items()})
    chunks = {name: [] for name in stage.outputs.values()}
    for args in leaf.batches(batch):
        returned = leaf.simulate_batch(*args)
        for port, array in zip(leaf.output_names, returned, strict=True):
            shape = values[stage.inputs[port]].shape[1:] if port in stage.inputs else ()
            chunks[stage.outputs[port]].append(array.reshape(128, *shape))
    for name, original in snapshot.items():
        np.testing.assert_array_equal(values[name], original)
    return {name: np.concatenate(parts)[:count] for name, parts in chunks.items()}


def _unit_direction(model, solver, direction):
    from neuron_sim.solver.cg import cg_first_direction as _cg_first_direction
    from neuron_sim.solver.newton_directions.newton_direction import kernel as _newton_direction

    grad = np.zeros((128, 1, 1, 1), np.float32)
    grad[:len(direction), 0, :, 0] = -direction
    unit = np.ones_like(grad)
    if solver == 'CG':
        leaf = _cg_first_direction.build(model)
        _, search = leaf.simulate_batch(unit, grad, np.zeros_like(unit), unit, unit)
    else:
        leaf = _newton_direction.build(model)
        search = leaf.simulate_batch(unit, grad[..., 0])
    return search.reshape(128, 1)[:len(direction)]


@pytest.mark.simulator
@pytest.mark.parametrize('solver', ['CG', 'Newton'])
@pytest.mark.parametrize('budget,cases', [(2, ('reject', 'idle')), (3, ('idle', 'earlier', 'reject'))])
def test_accepted_not_last_trial(solver, budget, cases):
    model, data, origin, direction = refresh_inputs(np.float32, cases, budget, solver)
    context = init_context(model, data, origin)
    start = _start(FULL)
    stage = resident_linesearch_args.build(model, start=start, search=solver, result='adopt')
    values = {name: getattr(data, name) for name in ('M', 'efc_J', 'efc_D', 'efc_active',
                                                    'efc_frictionloss', 'qfrc_smooth')}
    values.update({name: getattr(context, port) for port, name in start.items()})
    values[solver] = _unit_direction(model, solver, direction)
    np.testing.assert_array_equal(values[solver], direction)
    actual = _simulate(stage, values)
    steps = {'idle': 0., 'earlier': 2., 'reject': 0. if budget == 2 else .5}
    alpha = np.array([steps[case] for case in cases])
    before = _point(data, origin.astype(float))
    after = _point(data, origin + alpha[:, None] * direction)
    np.testing.assert_array_equal(actual['adopt_alpha'], alpha)
    np.testing.assert_array_equal(actual['adopt_improvement'], before['cost'] - after['cost'])
    for name in ('qacc', 'Ma', 'Jaref'):
        np.testing.assert_array_equal(actual[f'adopt_{name}'], after[name])


@pytest.mark.simulator
@pytest.mark.parametrize('solver,count', [('CG', 129), ('Newton', 257)])
def test_rebind_across_batches(solver, count):
    model = _free(solver, 2)
    lane = np.arange(count, dtype=np.float32)[:, None]
    values = dict(M=np.full_like(lane, 2), qfrc_smooth=2 * (lane + 4))
    start = {}
    for index, prefix in enumerate(('previous', 'current')):
        origin = lane + index
        gauss = (lane[:, 0] + 4 - origin[:, 0]) ** 2
        start.update(_start(BASE, prefix))
        for port, array in dict(qacc=origin, Ma=2 * origin, gauss=gauss, cost=gauss.copy()).items():
            values[start[port]] = array
        direction = f'{solver}_{index}'
        values[direction] = np.full_like(lane, 1 if index == 0 else -2)
        stage = resident_linesearch_args.build(model, start=start, search=direction, result=f'step{index}')
        values.update(_simulate(stage, values))
    for index, alpha, gain in ((0, 4., 16.), (1, -1.5, 9.)):
        np.testing.assert_array_equal(values[f'step{index}_alpha'], np.full(count, alpha))
        np.testing.assert_array_equal(values[f'step{index}_improvement'], np.full(count, gain))
        np.testing.assert_array_equal(values[f'step{index}_qacc'], lane + 4)
        np.testing.assert_array_equal(values[f'step{index}_Ma'], 2 * (lane + 4))


@pytest.mark.simulator
def test_resident_expansion():
    from neuron_sim.runtime import resident_plan as resident
    from neuron_sim.solver.core.solver_common import kernel as _solver

    model = _free('CG', 2)
    init = _solver.build(model)
    inputs = {name: name for name in init.input_names}
    outputs = _start(init.output_names)
    scratch = dict(Ma=resident.Tensor((1,)), cost=resident.Tensor(()), gauss=resident.Tensor(()),
                   h=resident.Tensor((1,)))
    first = resident.Stage('init', init, inputs, outputs, auxiliary=scratch)
    start = dict(_start(('Ma', 'cost', 'gauss')), qacc='qacc')
    stage = resident_linesearch_args.build(model, start=start, search='qacc_warmstart', result='step')
    values = {name: scratch.get(port, port) for port, name in outputs.items()}
    values.update({name: stage.auxiliary.get(port, port) for port, name in stage.outputs.items()})
    plan = resident.Plan(dict(inputs, qacc_warmstart='qacc_warmstart'), values, (first, stage), {'qacc': 'step_qacc'})
    program = resident.build(model, plan)
    assert program.steps[-1].inputs['Ma'] == 'current_Ma'
    assert program.commits == {'qacc': 'step_qacc'}
    assert len(set(program.slots.values())) == len(values)


@pytest.mark.parametrize('search', [None, '', 'current_Ma', 'M', 'step_alpha'])
def test_missing_or_aliased_direction(search):
    with pytest.raises(ValueError, match='line-search'):
        resident_linesearch_args.build(_free('CG', 2), start=_start(BASE), search=search, result='step')


def test_cannot_overwrite_start():
    with pytest.raises(ValueError, match='distinct versions'):
        resident_linesearch_args.build(_free('Newton', 2), start=_start(BASE), search='direction', result='current')


@pytest.mark.parametrize('missing', ['Ma', 'qacc', 'cost', 'gauss', 'Jaref', 'u', 'dm', 'fri'])
def test_incomplete_snapshot(missing):
    model = refresh_inputs(np.float32, ['idle'])[0]
    start = _start(FULL)
    del start[missing]
    with pytest.raises(ValueError, match='start'):
        resident_linesearch_args.build(model, start=start, search='direction', result='step')
