"""The fused step with a dense mass matrix and the Newton Hessian on the matrix engine.

Both switches change only the summation order of the Newton solve, so the results are compared with the
plain fused step at the kernel tolerance of the Newton solve, never bit for bit. That tolerance is the one of
the validation point (tolerance 1e-8, at most 100 rounds), so the comparison runs the solve to convergence there
(``convergence_exit`` stops it once converged). After one round qacc is ``qacc0 + alpha H^-1 g``: a rounding
of H moves it by the condition number of H times that rounding (6e-3 on the humanoid), which no converged
tolerance bounds.
"""

import copy
from collections import Counter

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import launcher, layout_constraint, loader, plan
from tests.runtime.fused.test_fused_step import identical, validation
from tests.runtime.fused.test_fused_step_balance_engines import prepare, record
from tests.runtime.fused.test_fused_step_convergence_exit import names
from tests.support import fixtures as testing
from tests.support.mujoco_reference import metrics, mjref, runner

KEY = 'solve_newton@validation'
SOLVED = ('qacc', 'qfrc_constraint', 'efc_force')
OPTIONS = ('dense_inertia', 'matrix_engine_hessian')
# Vector instructions saved per Newton round, at least: the dense mass product of the line search replaces
# 891 sparse ones on the humanoid, and the Hessian starts from one copy instead of a fill and 39 run copies.
SAVED_PER_ROUND = 850
BLOCK = 128


def solver_model(name, **options):
    """The validation model as ``prepare`` builds it (one round, islands off), with other solver options."""
    source = validation(name)
    source.opt.iterations, source.opt.ls_iterations = 1, 3
    for key, value in options.items():
        setattr(source.opt, key, value)
    return loader.put_model(source).cast(np.float32)


def converged(name, size):
    """The validation model, data and input states with the point's own Newton budget; three line-search steps
    as ``prepare``."""
    source = validation(name)
    source.opt.ls_iterations = 3
    model = loader.put_model(source).cast(np.float32)
    states = testing.states(source, size, 14)
    return source, states, model, loader.put_data(source, states, model, np.float32)


def op_names(blocks):
    """Every op name of the lowered blocks, the names inside the solver loop bodies included."""
    found = []

    def walk(items):
        for item in items:
            if isinstance(item, tuple):
                found.append(item[0])
                walk(item[1])
            else:
                found.append(item)

    for _kind, ops in blocks:
        walk(names(ops))
    return Counter(found)


def case_tolerances(source, states, name):
    """Per environment, the table widened for that input as the runner widens a kernel against its reference
    (runner.case_tolerances at 'kernel': 4 x what MuJoCo's own solve makes of it rounded to float32, in float32
    arithmetic and in eight summation orders), on the step's input state (metrics.solver_case)."""
    table = metrics.Tolerances.load()
    rounded = mjref.round_model_f32(source)
    widened = []
    for state in states:
        data = copy.copy(state)
        mjref.round_data_f32(data)
        with mjref.unblocked():
            for stage in ('mj_fwdPosition', 'mj_fwdVelocity', 'mj_fwdActuation', 'mj_fwdAcceleration'):
                getattr(mjref.mj, stage)(rounded, data)
        mjref.round_data_f32(data)
        case = metrics.solver_case(rounded, data, KEY, model=name)
        widened.append(runner.case_tolerances(case, table, 'kernel').for_model(name))
    return widened


def within_tolerance(name, expected, actual, writes, widened):
    """The Newton outputs agree at the kernel tolerance; every other written field is finite.

    qacc is held to the table. The forces of each environment get the runner's widening for its input
    (``widened``, case_tolerances): near the solution J qacc and aref cancel, so the forces carry the rounding of
    two numbers much larger than their difference (mjref.constraint_force_arith; boxstack at the validation
    point: the plain step's own float32 forces are 2.4e-5 off float64 forces at its own qacc on efc_force,
    against a table tolerance of 1.03e-5).
    """
    table = metrics.Tolerances.load().for_model(name)
    for field in SOLVED:
        assert field in writes, field
        want = np.asarray(expected[field], dtype=np.float64)
        got = np.asarray(actual[field], dtype=np.float64)
        assert want.shape == got.shape, field
        assert np.isfinite(got).all(), field
        for env, tolerances in enumerate(widened):
            floor, tolerance = (table if field == 'qacc' else tolerances).lookup(KEY, field, 'kernel')
            error = np.abs(got[env] - want[env]) / (np.abs(want[env]) + floor)
            assert error.max(initial=0.) <= tolerance, (field, env, float(error.max(initial=0.)), tolerance)
    for field in set(writes) - set(SOLVED):
        assert np.isfinite(actual[field]).all(), field


@pytest.mark.simulator
@pytest.mark.parametrize('option', OPTIONS)
@pytest.mark.parametrize('name,K,size', [('humanoid', 1, 7), ('humanoid', 2, 7), ('boxstack', 1, 1)])
def test_solve_within_tolerance(monkeypatch, name, K, size, option):
    """Each switch is emitted, keeps the step's fields and matches the plain step at the kernel tolerance."""
    from neuron_sim.runtime.fused import fused_step
    from neuron_sim.solver.newton import hessian_matrix_engine

    model, data = prepare(name, size)
    assert hessian_matrix_engine.applies(model)
    lowered = record(monkeypatch, fused_step)
    plain = fused_step.build(model, K=K)
    plain_ops = op_names(lowered[-1])
    kernel = fused_step.build(model, K=K, **{option: True})
    ops = op_names(lowered[-1])
    assert (plain.dense_inertia, plain.matrix_engine_hessian) == (False, False)
    assert kernel.dense_inertia is True
    assert kernel.matrix_engine_hessian is (option == 'matrix_engine_hessian')
    assert (kernel.reads, kernel.writes) == (plain.reads, plain.writes)
    assert not any(plain_ops[op] for op in hessian_matrix_engine.OPS)
    if kernel.matrix_engine_hessian:
        # J^T is built once per solve; the Hessian runs once before the rounds and once in the round body.
        assert (ops['te_jacobian_t'], ops['te_hessian']) == (1, 2)
    else:
        assert not any(ops[op] for op in hessian_matrix_engine.OPS)
    source, states, model, data = converged(name, size)
    plain = fused_step.build(model, K=K, convergence_exit=True)
    kernel = fused_step.build(model, K=K, convergence_exit=True, **{option: True})
    assert plain.convergence_exit is kernel.convergence_exit is True
    assert kernel.matrix_engine_hessian is (option == 'matrix_engine_hessian')
    within_tolerance(name, vars(plain.simulate(data)), vars(kernel.simulate(data)), plain.writes,
                     case_tolerances(source, states, name))


@pytest.mark.simulator
@pytest.mark.parametrize('K', [1, 2])
def test_engine_tallies(K):
    """Dense inertia removes Vector work; only the matrix Hessian adds matrix-engine instructions.

    The humanoid has no box pairs, so the collision blocks are built the same way in every variant and the
    differences come from the Newton solve alone.
    """
    from neuron_sim.runtime.fused import fused_step

    model, _ = prepare('humanoid', 1)
    plain = fused_step.build(model, K=K)
    dense = fused_step.build(model, K=K, dense_inertia=True)
    matrix = fused_step.build(model, K=K, matrix_engine_hessian=True)
    rounds, nv = int(model.opt.iterations), model.nv
    blocks = -(-layout_constraint.make_constraint_layout(model).nefc_max // BLOCK)
    assert dense.instructions['Vector'] <= plain.instructions['Vector'] - SAVED_PER_ROUND * rounds * K
    assert dense.instructions['Tensor'] == plain.instructions['Tensor']
    assert matrix.instructions['Tensor'] > 0
    # Per solve: J^T once (blocks * nv transposes), then the Hessian before the rounds and in each round.
    per_hessian = blocks + BLOCK * blocks + nv
    assert matrix.instructions['Tensor'] - dense.instructions['Tensor'] == K * (blocks * nv
                                                                               + (1 + rounds) * per_hessian)
    for engine in set(plain.instructions) - {'Vector', 'Tensor'}:
        assert dense.instructions[engine] == matrix.instructions[engine] == plain.instructions[engine], engine


@pytest.mark.simulator
def test_cache_keys():
    """The plain step keeps its cache key; each switch adds its own, and the matrix Hessian implies dense."""
    from neuron_sim.runtime.fused import fused_step

    model, _ = prepare('humanoid', 1)
    plain = fused_step.build(model)
    assert model._tables[(fused_step.__name__, 1, 1, False)] is plain
    dense = fused_step.build(model, dense_inertia=True)
    assert model._tables[(fused_step.__name__, 1, 1, False, False, False, True, False)] is dense
    matrix = fused_step.build(model, matrix_engine_hessian=True)
    assert model._tables[(fused_step.__name__, 1, 1, False, False, False, True, True)] is matrix
    assert fused_step.build(model, dense_inertia=True, matrix_engine_hessian=True) is matrix
    assert len({id(plain), id(dense), id(matrix)}) == 3
    assert (fused_step.max_envs_per_partition(model, matrix_engine_hessian=True)
            <= fused_step.max_envs_per_partition(model))


@pytest.mark.simulator
@pytest.mark.parametrize('scene', ['elliptic', 'cg'])
def test_switches_where_they_do_not_apply(monkeypatch, scene):
    """Elliptic cones keep the Hessian on the Vector engine; the conjugate gradient solve ignores both."""
    from neuron_sim.runtime.fused import fused_step
    from neuron_sim.solver.newton import hessian_matrix_engine

    if scene == 'elliptic':
        model = solver_model('humanoid', cone=mujoco.mjtCone.mjCONE_ELLIPTIC)
        assert hessian_matrix_engine.reason(model) == 'the model has elliptic cones'
        assert fused_step.matrix_engine_reason(model) == 'the model has elliptic cones'
    else:
        model = solver_model('humanoid', solver=mujoco.mjtSolver.mjSOL_CG)
    lowered = record(monkeypatch, fused_step)
    plain = fused_step.build(model)
    plain_ops = op_names(lowered[-1])
    kernel = fused_step.build(model, matrix_engine_hessian=True)
    ops = op_names(lowered[-1])
    assert kernel.matrix_engine_hessian is False
    assert not any(ops[op] for op in hessian_matrix_engine.OPS)
    assert (kernel.reads, kernel.writes) == (plain.reads, plain.writes)
    if scene == 'elliptic':
        assert kernel.dense_inertia is True
    else:
        assert kernel.dense_inertia is False
        assert ops == plain_ops
        assert kernel.instructions == plain.instructions


@pytest.mark.simulator
def test_run_plan_route():
    """The setting runs the plan as the fused step with both switches and reports them."""
    from neuron_sim.runtime.fused import fused_step

    model, data = prepare('humanoid', 3)
    expected = fused_step.build(model, matrix_engine_hessian=True).simulate(data)
    with plan.fused(), launcher.matrix_engine_hessian():
        result = launcher.run_plan(model, data, device='sim')
    route = launcher.last_run()
    assert route['path'] == 'step'
    assert route['dense_inertia'] is True and route['matrix_engine_hessian'] is True
    assert route['envs_per_partition'] == 1
    assert route['convergence_exit'] is False and route['balance_engines'] is False
    assert 'settings_ignored' not in route
    identical(vars(expected), vars(result), fused_step.build(model).writes)


@pytest.mark.simulator
@pytest.mark.parametrize('option', OPTIONS)
@pytest.mark.parametrize('value', [1, 'yes', None, np.bool_(True)])
def test_flag_must_be_boolean(option, value):
    from neuron_sim.runtime.fused import fused_step

    model, _ = prepare('pendula', 1)
    with pytest.raises(TypeError, match=f'{option} takes a boolean'):
        fused_step.build(model, **{option: value})
    with pytest.raises(TypeError, match=f'{option} takes a boolean'):
        fused_step.max_envs_per_partition(model, **{option: value})
