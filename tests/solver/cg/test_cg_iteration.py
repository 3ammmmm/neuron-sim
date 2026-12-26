# Copyright 2021 DeepMind Technologies Limited
# Copyright 2025 The Newton Developers
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Adapted from https://github.com/google-deepmind/mujoco_warp; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c, mujoco_warp/_src/solver.py.
"""One fused CG round against the reference iteration and MuJoCo, and each build bound to its own trn2 program.
"""

from collections import namedtuple
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

import neuron_sim
from neuron_sim.runtime import layout_constraint, loader
from tests.support import fixtures as testing
from neuron_sim.solver.cg.solve_cg import reference as solve_cg
from neuron_sim.solver.cg.cg_continue import cg_continue
from tests.support.chip_probe import resources
from tests.solver.cg.test_cg_zero_step_trace import friction_batch
from tests.constraint.core.test_efc_jac import compile_program
from tests.support.cases.cg_direction_cases import DirectionInputs, reference_direction
from tests.solver.core.test_cg_zero_step_row_force import MODEL
from tests.support.mujoco_reference import metrics
from tests.support.mujoco_reference import runner
from tests.support.mujoco_reference import segments


def compare(name, actual, expected, field, segment, model, level):
    from tests.support import kernel_contract_checks as _testing

    tier = 'kernel' if level == 'compiled' else 'float32'
    # The tolerance table must hold this segment and field at this tier: lookup raises when it does not.
    metrics.Tolerances.load().for_model(model).lookup(segment, field, tier)
    if level == 'compiled':
        _testing.assert_kernel_fields(segment, model, {field: actual}, {field: expected})
    else:
        testing.assert_fields({field: actual}, {field: expected}, segment, model, np.float32)


def make_problem(case, mode):
    if case == 'boxstack':
        replay = runner.build_case(segments.get('solve_cg'), 'boxstack', str(neuron_sim.asset('boxstack/boxstack.xml')),
                                   variant='training', seed=6, group=0, nenv=2, opt={'ls_iterations': 3})
        mjm, sources = replay.mjm_e, replay.inputs
        name = 'boxstack'
    elif case == 'cone':
        mjm = mujoco.MjModel.from_xml_string('''<mujoco><option solver="CG" cone="elliptic" tolerance="0"
            iterations="4" ls_iterations="1"><flag warmstart="disable" island="disable"/></option><worldbody>
            <geom type="plane" size="1 1 1"/><body pos="0 0 .09"><freejoint/>
            <geom type="sphere" mass="1" size=".1"/></body></worldbody></mujoco>''')
        sources = testing.staged(mjm, testing.states(mjm, 2), 'mj_forward')
        name = '*'
    else:
        mjm, sources = friction_batch()
        mjm.opt.iterations = 4
        mjm.opt.tolerance = 0 if mode == 'training' else 1e-8
        if case == 'restart':
            mjm.opt.tolerance = 0.0015
        name = MODEL
    model = loader.put_model(mjm).cast(np.float32)
    data = loader.put_data(mjm, sources, model, np.float32)
    old = solve_cg.init(model, data)
    ctx = solve_cg.iteration(model, data, old) if case == 'boxstack' else old
    return mjm, sources, name, model, data, old, ctx


def launch(kernel, model, data, ctx, old, case, count, level, tmp_path):
    from tests.support import kernel_contract_checks as _testing

    padded = 128 * kernel.G
    lanes = np.arange(padded) % data.nenv
    if case == 'budget':
        lanes[:] = 1
    active = np.arange(padded) % 4 != 3
    rounds = np.full(padded, int(case in ('boxstack', 'restart')), np.int32)
    if case == 'budget':
        rounds[:] = model.opt.iterations
    values = {**vars(data), **vars(ctx), 'gradold': old.grad, 'Mgradold': old.Mgrad, 'searchold': old.search}
    if case == 'first':
        values.update(gradold=-old.grad, searchold=old.grad)
    inputs = {key: values[key][lanes] for key in kernel.input_names if key in values}
    inputs.update(entry_active=active, rounds=rounds)
    args = tuple(np.ascontiguousarray(inputs[key], dtype=dtype).reshape(shape) for key, dtype, shape in
                 zip(kernel.input_names, kernel.dtypes, kernel.shapes, strict=True))
    if level == 'simulator':
        with _testing.simulator_only():
            result = kernel.simulate_batch(*args)
    else:
        result, _, stats = compile_program(kernel, args, tmp_path)
    got = {key: value.reshape(padded, -1)[:count] for key, value in zip(kernel.output_names, result, strict=True)}
    return got, inputs, lanes[:count], active[:count], rounds[:count]


@pytest.mark.parametrize('level', [pytest.param('simulator', marks=pytest.mark.simulator),
                                   pytest.param('compiled', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case,mode,count', [('boxstack', 'training', 7), ('first', 'training', 129),
                                            ('first', 'validation', 7), ('restart', 'validation', 7),
                                            ('restart', 'training', 7), ('budget', 'training', 1),
                                            ('cone', 'training', 7)])
def test_round(case, mode, count, level, tmp_path):
    from neuron_sim.solver.cg import cg_iteration

    mjm, sources, name, model, data, old, ctx = make_problem(case, mode)
    expected = solve_cg.iteration(model, data, ctx)
    kernel = cg_iteration.build(model, (count + 127) // 128, mode=mode)
    got, inputs, lanes, active, rounds = launch(kernel, model, data, ctx, old, case, count, level, tmp_path)
    entry = active & (rounds < model.opt.iterations)
    commit = entry & (expected.alpha[lanes] != 0)
    segment = 'solve_cg@' + mode

    def check(key, want, field):
        compare(key, got[key], want.reshape(got[key].shape), field, segment, name, level)

    if case == 'boxstack':
        _, beta, signed = reference_direction(DirectionInputs(old.search, ctx.grad, old.grad, ctx.Mgrad, old.Mgrad))
        clipped = -ctx.Mgrad + np.maximum(0, beta)[:, None] * old.search
        assert (beta < 0).any() and (beta > 0).any()
        with pytest.raises(AssertionError):
            compare('clipped', clipped[beta < 0], signed[beta < 0], 'qacc', segment, name, level)
        wrong = solve_cg.iteration(model, data, replace(ctx, search=clipped))
        with pytest.raises(AssertionError):
            compare('clipped step', wrong.alpha[beta < 0], expected.alpha[beta < 0], 'ls_step', segment, name, level)
    elif case == 'first':
        assert expected.alpha[0] == 0 and expected.alpha[1] > 0
    check('direction', ctx.search[lanes], 'qacc')
    check('alpha', np.where(commit, expected.alpha[lanes], 0), 'ls_step')
    check('improvement', np.where(commit, expected.improvement[lanes], 0), 'ls_improvement')
    for key in ('alpha', 'improvement'):
        np.testing.assert_array_equal(got[key][~commit], 0.)
    next_round = rounds + (rounds < model.opt.iterations)
    continuing = commit & (next_round < model.opt.iterations)
    if mode == 'validation':
        continuing &= ~solve_cg._converged(model, expected)[lanes]
    if case == 'restart':
        assert np.any(commit) and bool(np.any(continuing)) == (mode == 'training')
    for key, want in [('committed', commit), ('next_active', continuing), ('rounds', next_round),
                      ('solver_niter', ctx.solver_niter[lanes] + commit)]:
        np.testing.assert_array_equal(got[key][:, 0], want, err_msg=key)
    history = dict(gradold=ctx.grad, Mgradold=ctx.Mgrad, searchold=ctx.search)
    exact_grad = got['Ma'] - data.qfrc_smooth[lanes] - got['qfrc_constraint']
    np.testing.assert_array_equal(got['grad'], np.where(commit[:, None], exact_grad, ctx.grad[lanes]))
    for key, field in dict(qacc='qacc', efc_force='efc_force', qfrc_constraint='qfrc_constraint', Ma='qfrc_constraint',
                           Jaref='Jaref', cost='solver_cost', gauss='solver_cost',
                           gradold='qfrc_constraint', Mgradold='qacc', searchold='qacc').items():
        before = inputs[key][:count].reshape(count, -1)
        after = (history[key] if key in history else getattr(expected, key))[lanes].reshape(count, -1)
        np.testing.assert_array_equal(got[key][~commit], before[~commit], err_msg=key)
        check(key, np.where(commit[:, None], after, before), field)

    if case == 'cone':
        assert commit.any() and np.any(expected.u != ctx.u)
        for key in ('u', 'dm'):
            before, after = (getattr(state, key)[lanes].reshape(count, -1) for state in (ctx, expected))
            np.testing.assert_array_equal(got[key][~commit], before[~commit])
            compare(key, got[key], np.where(commit[:, None], after, before), 'solve_m_residual', 'solve_m', '*', level)

    check_reference(mjm, sources, model, name, ctx, got, lanes, entry, commit, segment, level)


def check_reference(mjm, sources, model, name, ctx, got, lanes, entry, commit, segment, level):
    tier = 'kernel' if level == 'compiled' else 'float32'
    tols = metrics.Tolerances.load()
    for lane in np.unique(lanes[entry]):
        index = np.flatnonzero(entry & (lanes == lane))[0]
        source = sources[lane]
        dest = layout_constraint._destinations(mjm, source, model, layout_constraint.make_constraint_layout(model))
        rows = np.flatnonzero(dest >= 0)
        slots = dest[rows]
        search, alpha = got['direction'][index], got['alpha'][index, 0]
        checks = metrics.check_line_search(mjm, source, ctx.qacc[lane], search, alpha, got['improvement'][index, 0],
                                           segment, tols, tier, name)
        checks += metrics.check_line_update(mjm, source, ctx.qacc[lane], search, alpha, got['qacc'][index],
                                            got['Ma'][index], got['Jaref'][index, slots], rows, tier,
                                            ctx.Ma[lane], ctx.Jaref[lane, slots])
        if commit[index]:
            cert = metrics.check_cg_direction(mjm, source, ctx.qacc[lane], search, ctx.grad[lane], ctx.Mgrad[lane],
                                              alpha, segment, tols, tier, name, grad=got['grad'][index],
                                              Ma0=ctx.Ma[lane], Jaref0=ctx.Jaref[lane, slots], rows=rows)
            assert cert
            checks += cert
        assert checks and all(row.ok for row in checks), [row.line() for row in checks]


CASES = (('first', 'training', 1), ('boxstack', 'training', 7),
         ('restart', 'training', 7), ('restart', 'validation', 129))
Replay = namedtuple('Replay', 'scene sources name model data old current lanes rounds packet')


def _allocation(declaration, used):
    from neuron_sim.runtime import conv as _conv

    assert 0 < used <= declaration['sbuf_allocated'] <= _conv.CAPACITY, (used, declaration)
    assert used == declaration['sbuf_allocated']


def _compile(kernel, args, folder):
    from nki import _config
    from nki.compiler import driver

    compile_neff = driver._compile_bir_to_neff
    artifacts = []

    def observe(graph, options, inputs):
        assert '--internal-print-after=coloring_allocator_sb' in _config.neuron_cc_flags.value
        assert Path(options.artifacts_dir) == folder and options.enable_simulation
        assert len(inputs) == len(args)
        for index, arg in enumerate(args):
            assert inputs[f'arg{index}'] is arg
        artifact = compile_neff(graph, options, inputs)
        artifacts.append(artifact)
        return artifact

    key = kernel.build_key
    with patch.object(driver, '_compile_bir_to_neff', observe), kernel.compilation(folder):
        outputs, seconds, opcodes = compile_program(kernel, args, folder)
    artifact, = artifacts
    assert artifact.target == 'trn2' and seconds > 0 and sum(opcodes.values()) > 0
    assert Path(artifact.neff_path) == folder / 'kernel.neff'
    assert kernel.build_key == key and key[0] is kernel.function
    for index, (spec, arg) in enumerate(zip(artifact.input_specs, args, strict=True)):
        assert (spec.name, tuple(spec.shape), str(spec.dtype)) == (f'arg{index}', arg.shape, str(arg.dtype))
    for spec, output in zip(artifact.output_specs, outputs, strict=True):
        assert (tuple(spec.shape), str(spec.dtype)) == (output.shape, str(output.dtype))
    stats = resources(folder)
    assert stats['neff_bytes'] > 0
    used = stats['sbuf_bytes_per_partition']
    declaration = dict(sbuf_allocated=kernel.sbuf_allocated)
    _allocation(declaration, used)
    with pytest.raises(AssertionError):
        _allocation(dict(declaration, sbuf_allocated=used - 1), used)
    return outputs


def _problem(case, mode, count, reverse):
    from neuron_sim.solver.cg import cg_iteration

    scene, sources, name, model, data, old, current = make_problem(case, mode)
    if case == 'boxstack':
        sources = [*sources, sources[0]]
        data = loader.put_data(scene, sources, model, np.float32)
        old = solve_cg.init(model, data)
        advanced = solve_cg.iteration(model, data, old)
        current = solve_cg._select(np.arange(data.nenv) == 2, old, advanced)
        assert (current.alpha[:2] > 0).all()
    history = DirectionInputs(old.search, current.grad, old.grad, current.Mgrad, old.Mgrad)
    curvature, beta, direction = reference_direction(history)
    if case == 'boxstack':
        assert beta[0] < 0 < beta[1] and curvature[2] < mujoco.mjMINVAL
        assert np.any(direction[0] != -current.Mgrad[0])
    lanes = np.arange(count) % data.nenv
    if reverse:
        lanes = data.nenv - 1 - lanes
    if count == 129:
        lanes[-1] = 1 - lanes[0]
    rounds = int(case != 'first')
    fields = dict(vars(data), **vars(current))
    fields.update(gradold=old.grad, Mgradold=old.Mgrad, searchold=old.search,
                  rounds=np.full(data.nenv, rounds, np.int32), entry_active=np.ones(data.nenv, np.int32))
    packet = SimpleNamespace(nenv=count, **{key: fields[key][lanes] for key in cg_iteration.BINDING.reads})
    return Replay(scene, sources, name, model, data, old, current, lanes, rounds, packet)


def _directions(problem, direction, segment, tier):
    scene, sources, name, model, _, old, current, lanes, _, _ = problem
    layout = layout_constraint.make_constraint_layout(model)
    tols = metrics.Tolerances.load()
    for lane in np.unique(lanes):
        values = direction[lanes == lane]
        np.testing.assert_array_equal(values, np.broadcast_to(values[0], values.shape))
        source = sources[lane]
        dest = layout_constraint._destinations(scene, source, model, layout)
        rows = np.flatnonzero(dest >= 0)
        previous = (old.search[lane], old.grad[lane], old.Mgrad[lane]) if current.alpha[lane] else (None,) * 3
        checks = metrics.check_cg_direction(scene, source, old.qacc[lane], *previous, current.alpha[lane],
                                            segment, tols, tier, name, search=values[0], Ma0=old.Ma[lane],
                                            Jaref0=old.Jaref[lane, dest[rows]], rows=rows)
        assert checks and all(row.ok for row in checks), [row.line() for row in checks]


def _check(problem, mode, got, level):
    from tests.support import kernel_contract_checks as _testing

    scene, sources, name, model, data, _, current, lanes, rounds, packet = problem
    segment = f'solve_cg@{mode}'
    tier = 'kernel' if level == 'compiled' else 'float32'
    _directions(problem, got['direction'], segment, tier)
    if name == 'boxstack':
        with pytest.raises(AssertionError, match='cg:search'):
            _directions(problem, packet.searchold, segment, tier)
    candidate = solve_cg.iteration(model, data, current)
    accepted = candidate.alpha != 0
    selected = solve_cg._select(accepted, candidate, current)
    continuing = accepted & cg_continue(model, data, -candidate.improvement, candidate.grad, rounds + 1, mode)
    commit = accepted[lanes]
    if mode == 'validation':
        assert (accepted & ~continuing).any() and (~accepted).any()
        assert commit[0] != commit[-1]
        with pytest.raises(AssertionError, match='qacc:'):
            testing.assert_fields({'qacc': packet.qacc}, {'qacc': selected.qacc[lanes]}, segment, name, np.float32)
    elif rounds:
        assert continuing.any()
    np.testing.assert_array_equal(got['committed'][:, 0], commit)
    np.testing.assert_array_equal(got['next_active'][:, 0], continuing[lanes])
    np.testing.assert_array_equal(got['rounds'][:, 0], packet.rounds + 1)
    np.testing.assert_array_equal(got['searchold'], np.where(commit[:, None], got['direction'], packet.searchold))
    np.testing.assert_array_equal(got['gradold'], np.where(commit[:, None], packet.grad, packet.gradold))
    gradient = got['Ma'] - packet.qfrc_smooth - got['qfrc_constraint']
    np.testing.assert_array_equal(got['grad'], np.where(commit[:, None], gradient, packet.grad))
    expected = dict(vars(selected), Mgradold=current.Mgrad)
    fields = dict(qacc='qacc', efc_force='efc_force', qfrc_constraint='qfrc_constraint', Ma='qfrc_constraint',
                  Jaref='Jaref', cost='solver_cost', gauss='solver_cost', alpha='ls_step', improvement='ls_improvement',
                  Mgradold='qacc')
    table = metrics.Tolerances.load().for_model(name)
    ratios = {}
    for key, field in fields.items():
        actual = got[key]
        want = expected[key][lanes].reshape(actual.shape)
        if key in ('alpha', 'improvement'):
            want = np.where(commit[:, None], want, 0.)
        else:
            before = getattr(packet, key).reshape(actual.shape)
            want = np.where(commit[:, None], want, before)
            np.testing.assert_array_equal(actual[~commit], before[~commit])
        testing.assert_fields({field: actual}, {field: want}, segment, name, np.float32)
        if level == 'compiled':
            _testing.assert_kernel_fields(segment, name, {field: actual}, {field: want})
        floor, bound = table.lookup(segment, field, tier)
        ratios[key] = np.max(np.abs(actual.astype(np.float64) - want) / (np.abs(want) + floor)) / bound
    check_reference(scene, sources, model, name, current, got, lanes, packet.entry_active.astype(bool),
                    commit, segment, level)


@pytest.fixture(scope='module', params=[False, True], ids=['forward', 'reverse'])
def builds(request):
    from neuron_sim.solver.cg import cg_iteration

    records = []
    for case, mode, count in CASES[::-1] if request.param else CASES:
        problem = _problem(case, mode, count, request.param)
        kernel = cg_iteration.build(problem.model, G=1, mode=mode)
        assert all(kernel.function is not other.function for _, _, other in records)
        records.append((problem, mode, kernel))
    return records


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('index', range(len(CASES)))
def test_public_round(builds, index, tmp_path):
    from neuron_sim.solver.cg import cg_iteration
    from tests.support import kernel_contract_checks as _testing

    problem, mode, kernel = builds[index]
    model, packet = problem.model, problem.packet
    count = packet.nenv
    before = [other.sbuf_allocated for _, _, other in builds]
    assert kernel is cg_iteration.build(model, G=1, mode=mode)
    assert kernel.sbuf_allocated is None
    binding = cg_iteration.BINDING
    assert kernel.G == 1
    assert (kernel.segment, kernel.reads, kernel.writes) == (binding.segment, binding.reads, binding.writes)
    assert kernel.input_names == tuple(key for key in binding.reads if getattr(packet, key).size)
    assert kernel.output_names == tuple(key for key in binding.writes if key not in ('u', 'dm'))
    assert not packet.u.size and not packet.dm.size
    results = {'simulator': [], 'compiled': []}
    for batch, args in enumerate(kernel.batches(packet)):
        start = 128 * batch
        valid = min(128, count - start)
        indices = np.where(np.arange(128) < valid, start + np.arange(128), 0)
        for key, arg, shape, dtype in zip(kernel.input_names, args, kernel.shapes, kernel.dtypes, strict=True):
            tail = getattr(packet, key).shape[1:]
            assert shape == (128, 1, *(tail + (1, 1))[:2])
            assert arg.shape == shape and arg.dtype == dtype
            np.testing.assert_array_equal(arg, getattr(packet, key)[indices].reshape(shape))
        with _testing.simulator_only():
            simulated = kernel.simulate_batch(*args)
        compiled = _compile(kernel, args, tmp_path / f'batch-{batch}')
        for previous, (_, _, other) in zip(before, builds, strict=True):
            if other is not kernel:
                assert other.sbuf_allocated == previous
        for level, outputs in zip(results, (simulated, compiled), strict=True):
            chunk = {}
            for key, value in zip(kernel.output_names, outputs, strict=True):
                width = model.nv if key == 'direction' else 1
                if hasattr(packet, key):
                    width = getattr(packet, key).size // count
                assert value.shape == (128, 1, width, 1)
                chunk[key] = value[:valid, 0, :, 0]
            results[level].append(chunk)
    for level, chunks in results.items():
        assert len(chunks) == (count + 127) // 128
        _check(problem, mode, {key: np.concatenate([chunk[key] for chunk in chunks])
                               for key in kernel.output_names}, level)
