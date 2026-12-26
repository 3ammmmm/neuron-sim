"""Trace the production schedule with port tags, then replay independent lane events."""

from dataclasses import replace

import mujoco
import numpy as np
import pytest

from neuron_sim.solver.cg import cg_iteration_bindings as bindings
from neuron_sim.runtime import loader

pytestmark = pytest.mark.simulator

BODY = '<body><joint frictionloss="1"/><geom size=".1"/></body>'
CONE = '<geom type="plane" size="1 1 1"/><body><freejoint/><geom size=".1"/></body>'
PHYSICAL = ('qacc', 'efc_force', 'qfrc_constraint')
CACHE = ('Ma', 'Jaref', 'grad', 'cost', 'gauss', 'u', 'dm')
HISTORY = ('gradold', 'Mgradold', 'searchold')


def model(body=BODY, budget=3, tolerance=1e-6, solver='CG'):
    xml = f'''<mujoco><option solver="{solver}" iterations="{budget}" tolerance="{tolerance}"
              ls_iterations="3" cone="elliptic"/><worldbody>{body}</worldbody></mujoco>'''
    return loader.put_model(mujoco.MjModel.from_xml_string(xml)).cast(np.float32)


@pytest.mark.simulator
@pytest.mark.parametrize('body,budget,group', [(BODY, 0, 1), (BODY, 1, 2), (BODY, 4, 1), (CONE, 2, 1),
                                              (BODY.replace('frictionloss="1"', ''), 3, 1), ('', 3, 1)])
@pytest.mark.parametrize('tolerance', [0., 1e-6])
def test_full_schedule(body, budget, group, tolerance):
    from neuron_sim.solver.cg import cg_iteration
    from neuron_sim.solver.cg.solve_cg import kernel as solve_cg
    native = model(body, budget, tolerance)
    full = solve_cg.build(native, group)
    plan = bindings.build(native, group)
    constrained = body in (BODY, CONE)
    assert len(plan.rounds) == (budget if constrained else 0)
    assert plan.mode == ('validation' if tolerance else 'training')
    assert bool(plan.diagnostics) == bool(tolerance and constrained)
    calls = [plan.start, *plan.rounds]
    if plan.diagnostics:
        calls.append(plan.diagnostics)
    assert all(call.kernel is cg_iteration.build(native, group) for call in plan.rounds)
    data = loader.make_data(native, 7, np.float32)
    tags = {}
    for index, key in enumerate(solve_cg.BINDING.reads, 2):
        field = getattr(data, key)
        tag = 1 if field.dtype == np.bool_ else index
        field.fill(tag)
        tags['input.' + key] = tag

    def launch(kernel, *args):
        call = calls.pop(0)
        assert call.kernel is kernel and kernel.G == group
        assert tuple(call.inputs) == kernel.input_names
        assert tuple(call.outputs) == kernel.output_names
        for ref, array in zip(call.inputs.values(), args, strict=True):
            assert np.all(array == tags[ref])
        results = []
        for key, ref in call.outputs.items():
            assert ref not in tags
            tags[ref] = len(tags) + 2
            shape = getattr(data, key).shape[1:] if key in solve_cg.BINDING.writes else ()
            results.append(np.full((128, group, *shape), tags[ref], np.float32))
        return results

    result = full.run(data, launch)
    assert not calls
    assert tuple(plan.writeback) == solve_cg.BINDING.writes
    for key, ref in plan.writeback.items():
        value = getattr(result, key)
        if value.size:
            assert np.all(value == tags[ref])
        else:
            assert ref == 'empty.' + key


def test_non_cg_rejected():
    with pytest.raises(NotImplementedError, match='CG'):
        bindings.build(model(solver='Newton'))


@pytest.fixture(scope='module')
def plan():
    return bindings.build(model(CONE))


@pytest.mark.simulator
@pytest.mark.parametrize('body', [BODY, CONE])
@pytest.mark.parametrize('tolerance', [0., 1e-6])
def test_round_dependencies(body, tolerance):
    from neuron_sim.solver.cg.solve_cg import kernel as solve_cg
    plan = bindings.build(model(body, tolerance=tolerance))
    defined = set(plan.start.outputs.values()) | {'input.' + key for key in solve_cg.BINDING.reads} | {'zero'}
    for call in plan.rounds:
        entry, out = call.inputs, call.outputs
        for op in call.ops:
            assert defined.issuperset(op.reads)
            assert defined.isdisjoint(op.writes)
            defined.update(op.writes)
        assert defined.issuperset(out.values())
        by_name = {op.name: op for op in call.ops}
        pre = by_name['precondition']
        assert pre.reads == ('start.qLD', 'start.qLDiagInv', entry['grad'])
        assert by_name['curvature_restart'].reads == (entry['grad'], entry['gradold'], entry['searchold'])
        assert by_name['conjugate'].reads == (entry['grad'], entry['gradold'], *pre.writes,
                                               entry['Mgradold'], entry['searchold'])
        assert by_name['first_round'].reads == (entry['rounds'],)
        assert by_name['steepest'].reads == pre.writes
        assert out['direction'] in by_name['line_search'].reads
        assert entry['searchold'] not in by_name['line_search'].reads
        probes, last = by_name['line_search'].writes
        assert by_name['choose_step'].reads == (probes,)
        alpha, improvement = by_name['choose_step'].writes
        assert alpha != last
        assert by_name['advance'].reads == (entry['qacc'], entry['Ma'], entry['Jaref'], entry['M'],
                                            entry['efc_J'], out['direction'], alpha)
        assert by_name['reevaluate'].reads[:3] == by_name['advance'].writes
        assert by_name['gradient'].reads == (by_name['advance'].writes[1], entry['qfrc_smooth'],
                                             by_name['reevaluate'].writes[1])
        assert by_name['nonzero_step'].reads == (alpha,)
        assert ('above_tolerance' in by_name) == bool(tolerance)
        if tolerance:
            assert by_name['above_tolerance'].reads == (entry['M'], *by_name['gradient'].writes, improvement)
        increments = {op.writes[0]: op.reads for op in call.ops if op.name == 'increment_if'}
        assert increments[out['solver_niter']] == (entry['solver_niter'], out['committed'])
        assert increments[out['rounds']][0] == entry['rounds']


# Initial activity, nonzero steps, curvature restarts, tolerance stops,
# expected committed point after each call (0 = start), expected next activity.
EVENTS = {
    'ordinary': (True, '111', '000', '000', '123', '110'),
    'restart': (True, '111', '010', '000', '123', '110'),
    'zero_first': (True, '011', '000', '000', '000', '000'),
    'zero_second': (True, '101', '010', '000', '111', '100'),
    'stop_first': (True, '111', '000', '100', '111', '000'),
    'stop_second': (True, '111', '010', '010', '122', '100'),
    'empty': (False, '111', '000', '000', '000', '000'),
}


def replay(plan, lane):
    active, steps, restarts, stops, points, following = EVENTS[lane]
    values = {ref: ref for ref in plan.start.outputs.values()}
    values.update({'zero': 0, 'start.entry_active': active, 'start.solver_niter': 0})
    for index, call in enumerate(plan.rounds):
        out = call.outputs
        for op in call.ops:
            args = [values.get(ref, ref) for ref in op.reads]
            target = op.writes[0]
            match op.name:
                case 'first_round':
                    values[target] = args[0] == 0
                case 'curvature_restart':
                    values[target] = restarts[index] == '1'
                case 'nonzero_step':
                    values[target] = steps[index] == '1'
                case 'above_tolerance':
                    values[target] = stops[index] == '0'
                case 'within_budget':
                    values[target] = args[0] < 3
                case 'increment_if':
                    values[target] = args[0] + args[1]
                case 'all':
                    values[target] = all(args)
                case 'select':
                    values[target] = args[1] if args[0] else args[2]
                case 'advance':
                    assert args[-1] == f'round{index}.endpoint.alpha', 'adopted step'
                    values.update((ref, ref) for ref in op.writes)
                case _:
                    values.update((ref, ref) for ref in op.writes)
        point = int(points[index])
        assert values[out['next_active']] == (following[index] == '1')
        assert values[out['committed']] == (point == index + 1)
        assert values[out['rounds']] == index + 1
        for key in (*PHYSICAL, *CACHE):
            expected = f'round{point - 1}.endpoint.{key}' if point else 'start.' + key
            assert values[out[key]] == expected, key
        history = ('start.history',) * 3
        if point:
            old = 'start.grad' if point == 1 else f'round{point - 2}.endpoint.grad'
            direction = 'steepest' if point == 1 or restarts[point - 1] == '1' else 'ordinary'
            history = (old, f'round{point - 1}.Mgrad', f'round{point - 1}.{direction}')
        assert tuple(values[out[key]] for key in HISTORY) == history, 'history'
        for key in ('alpha', 'improvement'):
            assert values[out[key]] == (f'round{index}.endpoint.{key}' if point == index + 1 else 0)
    for key in PHYSICAL:
        assert values[plan.writeback[key]] == values[out[key]], 'writeback'


@pytest.mark.simulator
@pytest.mark.parametrize('lane', EVENTS)
def test_lane_events(plan, lane):
    replay(plan, lane)


@pytest.mark.simulator
@pytest.mark.parametrize('lane,key,source,error', [
    ('ordinary', 'advance', 'round1.last_probe.alpha', 'adopted step'),
    ('restart', 'gradold', 'round1.endpoint.grad', 'history'),
    ('stop_first', 'efc_force', 'round1.endpoint.efc_force', 'efc_force'),
    ('ordinary', 'writeback', 'round1.qacc', 'writeback'),
])
def test_reject_bad_bindings(plan, lane, key, source, error):
    if key == 'writeback':
        bad = replace(plan, writeback=dict(plan.writeback, qacc=source))
    else:
        first, second, last = plan.rounds
        ops = []
        for op in second.ops:
            if key == 'advance' and op.name == 'advance':
                op = replace(op, reads=(*op.reads[:-1], source))
            elif op.writes == (second.outputs.get(key),):
                mask, yes, no = op.reads
                reads = (mask, yes, source) if lane == 'stop_first' else (mask, source, no)
                op = replace(op, reads=reads)
            ops.append(op)
        bad = replace(plan, rounds=(first, replace(second, ops=tuple(ops)), last))
    with pytest.raises(AssertionError, match=error):
        replay(bad, lane)
