"""Check each full replay build against its own post-coloring trn2 allocation."""

import json
from dataclasses import dataclass, fields, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.solver.linesearch.solver_linesearch import reference as search
from neuron_sim.solver.core.solver_common.reference import init_context, update_constraint
from neuron_sim.primitives.support.reference import mul_m
from tests.support import fixtures as testing
from tests.support.chip_probe import resources
from tests.solver.linesearch import test_linesearch_full_call_replay as slide
from tests.solver.linesearch.test_budget_ports import public_history, unique_index
from tests.support.cases.accepted_budget_witness import accepted_budget_witness
from tests.support.cases.finite_budget_ports import BudgetPorts, EvaluationTrace, pack_budget_ports
from tests.solver.newton.test_newton_commit_point_behaviour import record
from tests.solver.linesearch.test_finite_budget import compare
from tests.solver.linesearch.test_budget_batch_exit import launch as launch_exit
from tests.constraint.core.test_efc_jac import compile_program
from tests.solver.newton.test_newton_commit_point import run
from tests.solver.linesearch.test_solver_linesearch import check_official
from tests.solver.linesearch.test_linesearch_batch import capture
from tests.solver.linesearch.test_solver_linesearch import scalar_problem


def pack(rows, calls, ends, width, level, folder):
    from neuron_sim.solver.linesearch import budget_trace_ports as packer
    from tests.support import kernel_contract_checks as _testing

    operands = packer.prepare_inputs(rows, calls, ends, width)
    count = len(rows)
    group = (count + 127) // 128
    kernel = packer.build(G=group, width=width, history_width=operands[0].shape[1])
    lanes = np.arange(128 * group) % count
    args = tuple(data[lanes].reshape(shape) for data, shape in zip(operands, kernel.shapes, strict=True))
    if level == 'nki':
        with _testing.simulator_only():
            outputs = kernel.simulate_batch(*args)
    else:
        outputs, _, _ = compile_program(kernel, args, folder)
    assert kernel.writes == tuple(field.name for field in fields(BudgetPorts))
    result = []
    for number, out in enumerate(outputs):
        records = width if number < 5 else 1
        assert out.shape == (128, group, records, 1)
        values = out.reshape(-1, records)[:count]
        result.append(values if number < 5 else values[:, 0])
    return BudgetPorts(*result)


def check_ports(actual, reference):
    for field in fields(reference):
        np.testing.assert_array_equal(getattr(actual, field.name), getattr(reference, field.name),
                                      strict=True, err_msg=field.name)


def endpoints(ports):
    env = np.arange(len(ports.budget))
    points = np.stack((ports.trial_alpha, ports.trial_cost, ports.slope, ports.curvature), axis=-1)
    return tuple(points[env, index] for index in (ports.lo_index, ports.hi_index, ports.source_index))


def check_physics(point, start, direction, qacc, cost):
    testing.assert_fields({'qacc': start + direction * point[:, 0], 'solver_cost': point[:, 1]},
                          {'qacc': qacc, 'solver_cost': cost}, 'solve_newton@training', dtype=np.float32)


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
def test_budget_four(level, tmp_path):
    witness = accepted_budget_witness(4)
    real = witness.evaluations
    assert [record.origin for record in real] == ['start', 'initial Newton', 'secant', 'midpoint']
    assert witness.accepted is real[2] and witness.last_trial is real[3]
    rows = np.array([record.probe for record in real], np.float32)
    calls = np.arange(len(real))
    actual = pack([rows], [calls], [(2, 3, 2)], 5, level, tmp_path / 'pack')
    check_ports(actual, pack_budget_ports([EvaluationTrace(rows, 2, 3)], [2], 5))
    for point, expected in zip(endpoints(actual), (real[2], real[3], witness.accepted), strict=True):
        check_physics(point, witness.source.qacc_smooth.item(), witness.search.item(), expected.qacc,
                      [expected.cost - witness.start.cost])

    index, alpha, delta = launch_exit((actual.trial_alpha, actual.trial_cost, actual.slope, actual.done_before,
                                       actual.budget), 1, level, tmp_path / 'exit')
    np.testing.assert_array_equal(index, actual.source_index, strict=True)
    solved, = testing.staged(witness.mjm, [witness.source], 'mj_fwdConstraint')
    assert solved.solver[0].neval == actual.budget.item() == 4
    check_physics(np.stack((alpha, delta), axis=-1), witness.source.qacc_smooth.item(), witness.search.item(),
                  solved.qacc, [-solved.solver[0].improvement])


def observed(targets):
    probes, rounds, chosen = public_history(targets, np.float32)
    calls, ends = [], []
    for env, rows in enumerate(probes):
        valid = list(range(len(rows)))
        points = rows
        calls.append(valid)
        ends.append([valid[unique_index(points, side[env])] for side in rounds[-1][1:]]
                    + [valid[unique_index(points[:, :2], chosen[env])]])
    return np.stack([np.pad(rows, ((0, 8 - len(rows)), (0, 0))) for rows in probes]), calls, ends


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('count,first', [(1, 0.8125), (7, 1.984375), (129, 0.8125)])
def test_solo_and_mixed(count, first, level, tmp_path):
    pair = (first, 0.8125 if first > 1 else 1.984375)
    targets = [pair[env % 2] for env in range(count)]
    rows, calls, ends = observed(targets)
    traces, adopted = {}, {}
    for target in set(targets):
        solo, (valid,), ((lo, hi, source),) = observed([target])
        assert len(valid) == (3 if target > 1 else 4)
        traces[target] = EvaluationTrace(solo[0, valid], valid.index(lo), valid.index(hi))
        adopted[target] = valid.index(source)
    reference = pack_budget_ports([traces[target] for target in targets], [adopted[target] for target in targets], 8)
    actual = pack(rows, calls, ends, 8, level, tmp_path / 'pack')
    check_ports(actual, reference)
    for point, expected in zip(endpoints(actual), endpoints(reference), strict=True):
        check_physics(point, -3, 1, -3 + expected[:, 0], expected[:, 1])

    columns = [array.copy() for array in (actual.trial_alpha, actual.trial_cost, actual.slope)]
    for column, poison in zip(columns, (64., -1024., 0.), strict=True):
        column[actual.done_before != 0] = poison
    index, alpha, delta = launch_exit((*columns, actual.done_before, actual.budget), 2, level, tmp_path / 'exit')
    np.testing.assert_array_equal(index, reference.source_index, strict=True)
    selected = endpoints(reference)[-1]
    np.testing.assert_array_equal(alpha, selected[:, 0], strict=True)
    np.testing.assert_array_equal(delta, selected[:, 1], strict=True)


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
def test_invalid_calls_and_duplicate_values(level, tmp_path):
    valid = [0, 2, 4]
    points = np.array([[0., 0., -2., 1.], [1., -1., 0., 2.], [1., -1., 0., 2.]], np.float32)
    histories = []
    for poison in ((0., 0., 0., 0.), (64., -1024., 0., -8.)):
        rows = np.tile(np.float32(poison), (6, 1))
        rows[valid] = points
        histories.append(rows)
    reference = pack_budget_ports([EvaluationTrace(points, 2, 0)] * 2, [1, 1], 4)
    actual = pack(histories, [valid] * 2, [(4, 0, 2)] * 2, 4, level, tmp_path / 'pack')
    check_ports(actual, reference)


@pytest.mark.simulator
@pytest.mark.parametrize('valid,ends,width', [([0, 1, 2], (0, 1, 2), 2), ([0, 2], (0, 1, 2), 3),
                                             ([0, 0], (0, 0, 0), 2), ([0, 3], (0, 3, 0), 2)])
def test_invalid_mapping_rejected(valid, ends, width):
    from neuron_sim.solver.linesearch import budget_trace_ports as packer

    with pytest.raises(ValueError, match='environment 0:'):
        packer.prepare_inputs([np.zeros((3, 4), np.float32)], [valid], [ends], width)


CASES = (('commit_point', 2, 3), ('budget_four', 2, 4), ('slide_replay', 1, 2), ('scalar_batch', 129, 4),
         ('scalar_batch', 7, 5), ('slide_replay', 129, 2), ('scalar_batch', 130, 3), ('slide_replay', 2, 3))


def problem(name, count, width, folder):
    if name == 'scalar_batch':
        targets = np.resize([0.8125, 1.984375], count)
        return None, None, *scalar_problem([-3] * count, targets, np.float32, iterations=width, tolerance=0.02)
    if name == 'slide_replay':
        path = folder / 'before.npz'
        slide.freeze(path, count, True)
        packet = slide.load(path, slide.INPUTS)
        xml = packet['xml'].item().replace('ls_iterations="4"', f'ls_iterations="{width}"')
        extra = '<joint joint1="slide" solimp=".7 .8 .001"/>'
        packet['xml'] = np.array(xml.replace('</equality>', extra + '</equality>'))
        return slide.rebuild(packet)
    witness = accepted_budget_witness(width)
    model = loader.put_model(witness.mjm).cast(np.float32)
    sources = [witness.source] * count
    data = loader.put_data(witness.mjm, sources, model, np.float32)
    lanes = [record(7 - width, True, np.float32), record(width, False, np.float32)]
    if name == 'budget_four':
        lanes.reverse()
    start = np.float32([[lane.start] for lane in lanes])
    direction = np.float32([[lane.direction] for lane in lanes])
    return witness.mjm, sources, model, data, replace(init_context(model, data, start), search=direction)


def observe(inputs):
    """Carry call ordinals alongside the captured points, even for identical probes."""
    probe, select = search._probe, search._select
    counts = np.zeros(inputs[1].nenv, np.int32)
    ordinals = {}

    def remember(point, indices):
        ordinals[id(point.alpha)] = point.alpha, indices
        return point

    def evaluate(function, alpha, active, previous):
        point = probe(function, alpha, active, previous)
        prior = ordinals.get(id(previous.alpha), (None, -1))[1]
        indices = np.where(active, counts, prior)
        counts[:] += active
        return remember(point, indices)

    def choose(mask, yes, no):
        indices = np.where(mask, ordinals[id(yes.alpha)][1], ordinals[id(no.alpha)][1])
        return remember(select(mask, yes, no), indices)

    with patch.object(search, '_probe', evaluate), patch.object(search, '_select', choose):
        histories, (_, alpha, _) = capture(inputs)
    np.testing.assert_array_equal(counts, list(map(len, histories)))
    return histories, ordinals[id(alpha)][1]


def kernel_endpoints(name, points):
    last = len(points) - 1
    if name == 'slide_replay' or len(points) == 2:
        return 0, last
    if name == 'scalar_batch' and abs(points[-1, 2]) < 0.02:
        return last, last
    return np.flatnonzero(points[:, 2] < 0)[-1], np.flatnonzero(points[:, 2] > 0)[-1]


@dataclass(frozen=True)
class Allocation:
    declaration: dict
    function: object
    shapes: tuple
    neff: Path
    stats: dict


def compile_replay(kernel, args, folder):
    from nki._standalone.execute import _resolve_framework_and_get_kernel_frontend
    from nki.compiler import driver

    from neuron_sim.solver.linesearch import budget_trace_ports as ports
    from tests.support import kernel_contract_checks as _testing

    declaration = _testing.instruction_report(kernel)
    compile_neff = driver._compile_bir_to_neff
    artifacts = []

    def compile_graph(graph, options, inputs):
        flags = (*options.neuronx_cc_args, '--internal-print-after=coloring_allocator_sb')
        compiled = compile_neff(graph, replace(options, neuronx_cc_args=flags), inputs)
        assert compiled.target == 'trn2' and options.enable_simulation
        assert Path(compiled.neff_path) == folder / 'kernel.neff'
        assert tuple(spec.name for spec in compiled.input_specs) == ports.BINDING.reads
        shapes = tuple(tuple(spec.shape) for spec in compiled.input_specs)
        artifacts.append((shapes, Path(compiled.neff_path), resources(folder)))
        return compiled

    target = 'nki._standalone.execute._resolve_framework_and_get_kernel_frontend'
    with (patch(target, wraps=_resolve_framework_and_get_kernel_frontend) as frontend,
          patch.object(driver, '_compile_bir_to_neff', compile_graph)):
        outputs, _, _ = compile_program(kernel, args, folder)
    frontend.assert_called_once()
    function, _, *arguments = frontend.call_args.args
    artifact, = artifacts
    allocation = Allocation(declaration, function, *artifact)
    assert allocation.function is kernel.function
    assert allocation.shapes == kernel.shapes == tuple(arg.shape for arg in arguments)
    assert all(actual is expected for actual, expected in zip(arguments, args, strict=True))
    return outputs, allocation


def check_capacity(allocation):
    from neuron_sim.runtime import conv as _conv

    used = allocation.stats['sbuf_bytes_per_partition']
    limit = allocation.declaration['sbuf_bytes_per_partition']
    assert 0 < used <= limit <= _conv.CAPACITY, f'SBUF {used} allocated, {limit} declared'


def verify_layout(allocation, group, width):
    check_capacity(allocation)
    used = allocation.stats['sbuf_bytes_per_partition']
    low = dict(allocation.declaration, sbuf_bytes_per_partition=used - 1)
    with pytest.raises(AssertionError, match='SBUF'):
        check_capacity(replace(allocation, declaration=low))
    bir, = (allocation.neff.parent / 'sg00').glob('bir_debug.*after-coloring_allocator_sb*.json')
    function, = json.loads(bir.read_text())['functions']
    sizes = [loc['dims'][1] for alloc in function['allocations'] for loc in alloc['memorylocations']
             if loc['type'] == 'SB' and not loc.get('runtime_reserved')]
    inputs = [width] * 5 + [3]
    outputs = [width] * 5 + [1] * 4
    scratch = [width] * 3 + [1] * 2
    assert sorted(sizes) == sorted(4 * group * rows for rows in inputs + outputs + scratch)
    assert allocation.declaration['sbuf_bytes_per_partition'] == sum(sizes)


def unpack(outputs, group, count, width):
    values = []
    for number, field in enumerate(outputs):
        rows = width if number < 5 else 1
        assert field.shape == (128, group, rows, 1)
        flat = field.reshape(-1, rows)[:count]
        values.append(flat if number < 5 else flat[:, 0])
    return BudgetPorts(*values)


def update(inputs, alpha):
    model, data, ctx = inputs
    step = alpha[:, None]
    velocity = np.einsum('erv,ev->er', data.efc_J, ctx.search)
    return update_constraint(model, data, replace(ctx, qacc=ctx.qacc + step * ctx.search,
                                                 Ma=ctx.Ma + step * mul_m(model, data, ctx.search),
                                                 Jaref=ctx.Jaref + step * velocity))


def check_record(case, actual, reference, level, folder, metrics, name):
    from neuron_sim.solver.linesearch import accepted_trace_record as accepted

    mjm, sources, *inputs = case
    model, data, ctx = inputs
    group = (data.nenv + 127) // 128
    records = [update(inputs, alpha) for alpha in actual.trial_alpha.T]
    banks = (actual.source_index, actual.trial_alpha, np.stack([point.cost for point in records], axis=1),
             np.stack([point.efc_force for point in records], axis=1))
    result = run(accepted.build(model, group), banks, 'nki' if level == 'simulator' else 'trn2', folder)
    alpha, delta = result['alpha'][:, 0], result['delta_cost'][:, 0]
    expected, step, change = reference
    got = dict(ls_step=alpha, ls_improvement=-delta, efc_force=result['efc_force'])
    want = dict(ls_step=step, ls_improvement=-change, efc_force=expected.efc_force)
    compare(level, got, want)
    if mjm is not None:
        refreshed = update(inputs, alpha)
        actual_update = SimpleNamespace(alpha=alpha, improvement=-delta, qacc=refreshed.qacc,
                                        Ma=refreshed.Ma, Jaref=refreshed.Jaref)
        check_official(metrics, mjm, sources, model, data, ctx, actual_update, level, name)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('name,count,width', [*CASES, *reversed(CASES)])
def test_physical_allocation(name, count, width, tmp_path, monkeypatch):
    from neuron_sim.solver.linesearch import budget_trace_ports as ports
    from tests.support import kernel_contract_checks as _testing

    from tests.support.mujoco_reference import metrics

    case = problem(name, count, width, tmp_path)
    inputs = case[2:]
    histories, reference = capture(inputs)
    independent, adopted = observe(inputs)
    traces = [EvaluationTrace(rows, *kernel_endpoints(name, rows)) for rows in independent]
    expected = pack_budget_ports(traces, adopted, width)
    selected = np.arange(count), expected.source_index
    np.testing.assert_array_equal(expected.trial_alpha[selected], reference[1], strict=True)
    np.testing.assert_array_equal(expected.trial_cost[selected], reference[2], strict=True)
    sources = [len(rows) - 1 for rows in histories]
    if name in ('commit_point', 'budget_four'):
        assert expected.budget.tolist() == ([2, width] if name == 'commit_point' else [width, 2])
        witness = accepted_budget_witness(width)
        sources[int(name == 'commit_point')] = witness.evaluations.index(witness.accepted)
    if name == 'budget_four':
        assert histories[0][adopted[0], 0] != histories[0][-1, 0]
    if name == 'scalar_batch':
        np.testing.assert_array_equal(expected.budget, np.minimum(width, np.resize([4, 3], count)))
    calls = [range(len(rows)) for rows in histories]
    ends = [(*kernel_endpoints(name, rows), index) for rows, index in zip(histories, sources, strict=True)]
    padded = [np.pad(rows, ((0, width - len(rows)), (0, 0)), constant_values=91) for rows in histories]
    operands = ports.prepare_inputs(padded, calls, ends, width)
    np.testing.assert_array_equal(operands[4], np.where(expected.done_before, -1, np.arange(width)))
    group = (count + 127) // 128
    kernel = ports.build(G=group, width=width, history_width=width)
    assert kernel.shapes == tuple((128, group, size, 1) for size in [width] * 5 + [3])
    lanes = np.arange(128 * group) % count
    args = tuple(field[lanes].reshape(shape) for field, shape in zip(operands, kernel.shapes, strict=True))
    with _testing.simulator_only():
        simulated = kernel.simulate_batch(*args)
    compiled, allocation = compile_replay(kernel, args, tmp_path / 'ports')
    verify_layout(allocation, group, width)
    for level, outputs in [('simulator', simulated), ('compiled', compiled)]:
        actual = unpack(outputs, group, count, width)
        check_ports(actual, expected)
        check_record(case, actual, reference, level, tmp_path / level, metrics, name)
