from dataclasses import replace
from inspect import getclosurevars
from unittest.mock import Mock

import numpy as np
import pytest

from neuron_sim.runtime import loader, plan
from neuron_sim.solver.core.solver_build_options import make_solver_build_options
from neuron_sim.types import DisableBit, SolverType


@pytest.fixture(scope='module')
def base():
    source = loader.compile_source('''<mujoco><worldbody><body>
        <joint type="slide" frictionloss="0.1"/><geom type="sphere" size="0.1"/>
    </body></worldbody></mujoco>''')
    return loader.put_model(source).cast(np.float32)


def configured(base, **changes):
    return replace(base, opt=replace(base.opt, **changes))


def spy(monkeypatch, module, name):
    wrapped = Mock(wraps=getattr(module, name))
    monkeypatch.setattr(module, name, wrapped)
    return wrapped


@pytest.fixture
def searches(monkeypatch):
    from neuron_sim.solver.linesearch.solver_linesearch import kernel as _solver_linesearch

    prepare = _solver_linesearch._prepare
    records = []

    def observe(arena, model, *args):
        evaluate = Mock(wraps=prepare(arena, model, *args))
        records.append((model.opt, evaluate))
        return evaluate

    monkeypatch.setattr(_solver_linesearch, '_prepare', observe)
    return records


@pytest.mark.simulator
@pytest.mark.parametrize('entry', ['solve_cg', 'solve_newton', 'newton_islands'])
@pytest.mark.parametrize('outer,inner,tolerance,warm', [
    (0, 4, 1e-6, False), (1, 0, 0., True), (3, 1, 2e-5, True),
    (7, 2, 0., False), (2, 6, 3e-4, False), (9, 3, 0., True),
])
def test_full_build(base, monkeypatch, searches, entry, outer, inner, tolerance, warm):
    from neuron_sim.solver.cg import cg_zero_step_exit as _cg_zero_step_exit
    from neuron_sim.solver.newton import solve_newton_iter as _solve_newton_iter
    from neuron_sim.solver.core.solver_common import kernel as _solver
    from neuron_sim.solver.sleep.newton_islands import kernel as newton_islands
    from neuron_sim.solver.cg.solve_cg import kernel as solve_cg
    from neuron_sim.solver.newton.solve_newton import kernel as solve_newton

    entry = {'solve_cg': solve_cg, 'solve_newton': solve_newton, 'newton_islands': newton_islands}[entry]
    flags = DisableBit.GRAVITY
    if entry is not newton_islands:
        flags |= DisableBit.ISLAND
    if not warm:
        flags |= DisableBit.WARMSTART
    solver = SolverType.CG if entry is solve_cg else SolverType.NEWTON
    model = configured(base, solver=solver, disableflags=flags, iterations=outer, ls_iterations=inner,
                       tolerance=tolerance, ls_tolerance=0.073)
    segment = entry.BINDING.segment
    assert segment in [step.name for step in plan.build_plan(model).steps]
    start = spy(monkeypatch, solve_cg, '_start')
    control = spy(monkeypatch, _cg_zero_step_exit, 'emit')
    leaf = spy(monkeypatch, solve_newton, '_leaf')
    stop = spy(monkeypatch, _solve_newton_iter, '_stop')
    initialize = spy(monkeypatch, _solver, 'emit_init_context')
    built = entry.build(model)
    options = make_solver_build_options(model, segment=segment)
    assert options.solver == solver and options.segment == segment
    assert options.build_kwargs == {}
    assert options.iterations == outer
    assert options.ls_iterations == inner
    assert options.tolerance == tolerance and options.ls_tolerance == 0.073
    assert options.warmstart is warm
    if entry is solve_cg:
        assert initialize.call_count == (3 if warm else 1)
        assert options.mode == start.call_args.args[-1]
        assert options.iterations == getclosurevars(built.run).nonlocals['budget']
        assert not options.early_exit
        assert control.call_count == int(outer > 0)
        if outer:
            assert control.call_args.kwargs == {'mode': options.mode, 'iterations': options.iterations}
    else:
        used_warm = any(call.args[2]['qacc'] is call.args[0].fields['qacc_warmstart']
                        for call in initialize.call_args_list)
        assert used_warm == options.warmstart
        loops = [(op[0], op[1]) for op in leaf.call_args.args[-1] if op[0] in ('newton', 'island_loop')]
        assert loops == [('island_loop' if options.early_exit else 'newton', options.iterations)]
        assert options.mode == ('validation' if stop.called else 'training')
    assert len(searches) == (0 if entry is solve_cg and not outer else 1)
    for opt, evaluate in searches:
        assert (options.ls_iterations, options.tolerance, options.ls_tolerance) == (
            opt.ls_iterations, opt.tolerance, opt.ls_tolerance)
        assert options.ls_evaluations == evaluate.call_count


@pytest.mark.simulator
@pytest.mark.parametrize('inner,expected', [(0, 2), (1, 2), (2, 2), (5, 5), (10, 10)])
def test_standalone_linesearch(base, searches, inner, expected):
    from neuron_sim.solver.linesearch.solver_linesearch import kernel as _solver_linesearch

    model = configured(base, iterations=3, ls_iterations=inner)
    _solver_linesearch.build(model)
    options = make_solver_build_options(model)
    assert options.ls_iterations == inner
    assert options.ls_evaluations == searches[0][1].call_count == expected


@pytest.mark.simulator
@pytest.mark.parametrize('mode,tolerance', [('training', 0.02), ('validation', 0.), (None, 0.), (None, 1e-8)])
def test_cg_round_mode(base, monkeypatch, mode, tolerance):
    from neuron_sim.solver.cg import cg_zero_step_exit as _cg_zero_step_exit, cg_iteration

    model = configured(base, solver=SolverType.CG, tolerance=tolerance, iterations=4, ls_iterations=3)
    control = spy(monkeypatch, _cg_zero_step_exit, 'emit')
    reference = cg_iteration.build(model, mode=mode)
    options = make_solver_build_options(model, segment='cg_iteration', mode=mode)
    assert options.mode == control.call_args.kwargs['mode']
    assert options.build_kwargs == {'mode': options.mode}
    assert cg_iteration.build(model, **options.build_kwargs) is reference
    assert options.tolerance == tolerance


def test_same_layout_alternating_models(base):
    first = configured(base, iterations=2, ls_iterations=7, tolerance=0., disableflags=DisableBit.WARMSTART)
    second = configured(base, iterations=7, ls_iterations=2, tolerance=1e-4, disableflags=0)
    for model, expected in [(first, (2, 7, 'training', False)), (second, (7, 2, 'validation', True)),
                            (first, (2, 7, 'training', False))]:
        options = make_solver_build_options(model)
        assert (options.iterations, options.ls_iterations, options.mode, options.warmstart) == expected


def test_direct_defaults(base):
    options = make_solver_build_options(base)
    assert options.segment == 'solve_newton' and not options.early_exit
    assert options.chunk_size is None and options.build_kwargs == {}
    assert (options.iterations, options.ls_iterations, options.mode) == (100, 50, 'validation')


@pytest.mark.simulator
def test_empty_cg_layout():
    from neuron_sim.solver.cg.solve_cg import kernel as solve_cg

    source = loader.compile_source('<mujoco><option solver="CG" iterations="7"/></mujoco>')
    model = loader.put_model(source).cast(np.float32)
    options = make_solver_build_options(model)
    assert options.segment == 'solve_cg'
    assert options.iterations == getclosurevars(solve_cg.build(model).run).nonlocals['budget'] == 0
    assert model.opt.iterations == 7


@pytest.mark.simulator
def test_chunk_size_is_not_a_budget(base):
    from neuron_sim.solver.newton.solve_newton import kernel as solve_newton

    model = configured(base, iterations=7, ls_iterations=4)
    options = make_solver_build_options(model, chunk_size=3)
    assert options.build_kwargs == {'chunk_size': 3}
    assert (options.iterations, options.ls_iterations, options.early_exit) == (7, 4, False)
    assert len(solve_newton.build(model, **options.build_kwargs).launches) == 3


@pytest.mark.parametrize('kwargs', [{'mode': 'training'}, {'mode': 'unknown'}, {'chunk_size': 0},
                                    {'chunk_size': True}, {'segment': 'solve_cg'},
                                    {'segment': 'newton_islands', 'chunk_size': 2}])
def test_invalid_build_arguments(base, kwargs):
    with pytest.raises(ValueError):
        make_solver_build_options(base, **kwargs)


@pytest.mark.parametrize('changes,segment', [
    ({'solver': SolverType.PGS}, None),
    ({'noslip_iterations': 1}, None),
    ({'disableflags': DisableBit.ISLAND}, 'newton_islands'),
])
def test_unsupported_model(base, changes, segment):
    with pytest.raises(NotImplementedError):
        make_solver_build_options(configured(base, **changes), segment=segment)
