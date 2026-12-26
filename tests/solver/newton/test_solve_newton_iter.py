from dataclasses import replace

import numpy as np
import pytest

from neuron_sim.primitives.support.reference import full_m
from neuron_sim.runtime import layout_constraint, loader
from neuron_sim.runtime.flags import bit
from neuron_sim.solver.core.solver_common import reference as _solver
from neuron_sim.solver.core.solver_common.static import cone_rows
from neuron_sim.solver.newton.solve_newton import reference as solve_newton
from neuron_sim.types import make_data_class
from tests.primitives.test_chol import check_residual
from tests.primitives.test_matvec import compare as compare_products
from tests.runtime.test_newton_stop_replay_reference import make_newton_stop_replay
from tests.solver.core.test_solver_common import MODELS, compare, run_wrapper
from tests.solver.linesearch.test_solver_linesearch import KEY, check_updates
from tests.support import fixtures as testing
from tests.support.solver.newton_iter_inputs import pack


@pytest.fixture(scope='module', params=MODELS)
def problem(request):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref
    from tests.support.mujoco_reference import runner
    from tests.support.mujoco_reference import segments

    name, index = request.param
    case = runner.build_case(segments.get('solve_newton'), name, mjref.model_files(name)[index],
                             variant='training', nenv=128, opt={'ls_iterations': 4})
    model = loader.put_model(case.mjm_e).cast(np.float32)
    data = loader.put_data(case.mjm_e, case.inputs, model, np.float32)
    yield metrics, case, model, data, solve_newton.init(model, data)


def hessian(model, data, state):
    jac = data.efc_J.astype(np.float64)
    weighted = jac * (data.efc_D * state.active)[..., None]
    cones = cone_rows(model)
    if cones.slots.size:
        projected = np.einsum('ecij,ecjv->eciv', state.h, jac[:, cones.rows])
        weighted[:, cones.rows[cones.valid]] += projected[:, cones.valid]
    mass = full_m(model, data).astype(np.float64)
    value = mass + np.einsum('eri,erj->eij', jac, weighted)
    scale = abs(mass) + np.einsum('eri,erj->eij', abs(jac), abs(weighted))
    return value, scale


@pytest.mark.simulator
def test_lower_triangle(problem):
    from neuron_sim.solver.newton import solve_newton_iter as kernel
    from tests.support import kernel_contract_checks as _testing

    _, case, model, data, ctx = problem
    state = solve_newton.iteration(model, data, ctx)
    expected, scale = hessian(model, data, state)
    if cone_rows(model).slots.size:
        assert np.any(state.h)
    inputs = dict(M=data.M, efc_J=data.efc_J, efc_D=data.efc_D, active=state.active, h=state.h,
                  H=np.zeros_like(expected, dtype=np.float32))
    packed = make_data_class(inputs)(nenv=data.nenv, dtype=np.float32, **inputs)
    with _testing.simulator_only():
        result = kernel.build(model, hessian_only=True).simulate(packed)
    np.testing.assert_array_equal(np.triu(result.H, 1), 0.)
    compare_products([result.H], [(np.tril(expected), np.tril(scale))])


def check_step(metrics, case, model, data, ctx, actual):
    tols = metrics.Tolerances.load()
    layout = layout_constraint.make_constraint_layout(model)
    errors = {}
    for env, source in enumerate(case.inputs):
        slots = layout_constraint._destinations(case.mjm_e, source, model, layout)
        assert (slots >= 0).all()
        step = metrics.check_line_search(case.mjm_e, source, ctx.qacc[env], ctx.search[env], actual.alpha[env],
                                         actual.improvement[env], KEY, tols, 'kernel', model=case.model)
        update = check_updates(metrics, case.mjm_e, source, model, data, ctx, actual, env)
        direction = metrics.check_newton_direction(
            case.mjm_e, source, actual.qacc[env], KEY, tols, 'kernel', model=case.model,
            search=actual.search[env], grad=actual.grad[env], Mgrad=actual.Mgrad[env], Ma=actual.Ma[env],
            Jaref=actual.Jaref[env, slots], state=actual.active[env, slots])
        for field in step + update + direction:
            assert field.ok, (env, field.line())
            errors[field.field] = max(errors.get(field.field, 0.), field.err)
    return errors


@pytest.mark.parametrize('level', [pytest.param('simulator', marks=pytest.mark.simulator),
                                   pytest.param('compiled', marks=pytest.mark.compiled)])
def test_iteration(problem, level, tmp_path):
    from neuron_sim.solver.newton import solve_newton_iter as kernel

    metrics, case, model, data, ctx = problem
    reference = solve_newton.iteration(model, data, ctx)
    wrapper = kernel.build(model)
    actual = run_wrapper(wrapper, pack(data, ctx), level, tmp_path)
    check_step(metrics, case, model, data, ctx, actual)
    for key in ('prev_cost', 'solver_niter', 'not_spd', 'fri'):
        np.testing.assert_array_equal(getattr(actual, key), getattr(reference, key))
    np.testing.assert_array_equal(actual.flags, data.flags)
    assert not actual.done.any()
    np.testing.assert_array_equal(actual.search, -actual.Mgrad)
    replay = _solver.update_constraint(model, data, replace(ctx, qacc=actual.qacc, Ma=actual.Ma, Jaref=actual.Jaref))
    keys = ('active', 'dm', 'u', 'h', 'efc_force', 'qfrc_constraint', 'cost', 'gauss')
    compare(case.model, wrapper, actual, replay, data.replace(qacc=actual.qacc), keys=keys)
    matrix, _ = hessian(model, data, actual)
    check_residual(matrix, actual.Mgrad[..., None], actual.grad[..., None], 'kernel')


def small_problem(count, tolerance=0., iterations=8):
    mjm = testing.model('quadratic_frictionloss')
    mjm.opt.tolerance, mjm.opt.iterations, mjm.opt.ls_iterations = tolerance, iterations, 4
    model = loader.put_model(mjm).cast(np.float32)
    data = loader.put_data(mjm, testing.staged(mjm, testing.states(mjm, count), 'mj_forward'), model, np.float32)
    return model, data, solve_newton.init(model, data)


@pytest.mark.simulator
@pytest.mark.parametrize('count', [1, 7, 129])
def test_padding(count):
    from neuron_sim.solver.newton import solve_newton_iter as kernel
    from tests.support import kernel_contract_checks as _testing

    model, data, ctx = small_problem(count)
    packed = pack(data, ctx)
    wrapper = kernel.build(model)
    with _testing.simulator_only():
        actual = wrapper.simulate(packed)
        args = list(wrapper.batches(packed))[-1]
        valid = (count - 1) % 128 + 1
        for value in args:
            value[valid:] = 0
        changed = wrapper.simulate_batch(*args)
    for key, value in zip(wrapper.output_names, changed, strict=True):
        real = getattr(actual, key)[-valid:]
        np.testing.assert_array_equal(value[:valid].reshape(real.shape), real)


@pytest.mark.simulator
def test_three_iterations():
    from neuron_sim.solver.newton import solve_newton_iter as kernel
    from tests.support import kernel_contract_checks as _testing

    model, data, ctx = small_problem(7)
    wrapper = kernel.build(model)
    actual = pack(data, ctx)
    for _ in range(3):
        ctx = solve_newton.iteration(model, data, ctx)
        actual = run_wrapper(wrapper, actual, 'simulator', None)
        for key, value in vars(ctx).items():
            got = getattr(actual, key)
            if value.dtype.kind != 'f':
                np.testing.assert_array_equal(got, value)
            else:
                field = {'Ma': 'qfrc_constraint', 'search': 'qacc', 'Mgrad': 'qacc', 'grad': 'qfrc_constraint',
                         'cost': 'solver_cost', 'prev_cost': 'solver_cost', 'gauss': 'solver_cost',
                         'improvement': 'ls_improvement', 'alpha': 'ls_step'}.get(key, key)
                if field in ('u', 'h', 'dm', 'fri'):
                    np.testing.assert_array_equal(got, value)
                else:
                    _testing.assert_kernel_fields(KEY, 'quadratic_frictionloss', {field: got}, {field: value})


@pytest.mark.simulator
def test_mixed_stopping_times():
    from neuron_sim.solver.newton import solve_newton_iter as kernel

    model, data, reference = make_newton_stop_replay(np.float32)
    actual = pack(data, solve_newton.init(model, data))
    wrapper = kernel.build(model)
    for step in range(1, int(reference['solver_niter'].max()) + 1):
        previous = actual
        actual = run_wrapper(wrapper, previous, 'simulator', None)
        for key in wrapper.writes:
            np.testing.assert_array_equal(getattr(actual, key)[previous.done], getattr(previous, key)[previous.done])
        np.testing.assert_array_equal(actual.done, reference['solver_niter'] <= step)
    np.testing.assert_array_equal(actual.solver_niter, reference['solver_niter'])


@pytest.mark.parametrize('iterations,level', [pytest.param(1, 'simulator', marks=pytest.mark.simulator),
                                              pytest.param(8, 'simulator', marks=pytest.mark.simulator),
                                              pytest.param(8, 'compiled', marks=pytest.mark.compiled)])
def test_done_and_flags(iterations, level, tmp_path):
    from neuron_sim.solver.newton import solve_newton_iter as kernel

    model, data, ctx = small_problem(7, 1e-8, iterations)
    packed = pack(data, ctx)
    packed.flags[:] = (1 << 29) | 1
    packed.done[::2] = True
    packed.M[:2] = 0
    packed.efc_D[:2] = 0
    packed.search[3] = 0
    packed.not_spd[5] = True
    actual = run_wrapper(kernel.build(model), packed, level, tmp_path)
    for key in kernel.BINDING.writes:
        np.testing.assert_array_equal(getattr(actual, key)[::2], getattr(packed, key)[::2])
    assert actual.not_spd[1]
    assert actual.flags[1] == packed.flags[1] | (1 << bit('SOLVER_NOT_SPD'))
    assert actual.done[3] and actual.alpha[3] == 0 and actual.solver_niter[3] == (iterations == 1)
    assert actual.not_spd[5]
    expected = packed.flags.copy()
    expected[[1, 5]] |= 1 << bit('SOLVER_NOT_SPD')
    np.testing.assert_array_equal(actual.flags, expected)


@pytest.mark.simulator
@pytest.mark.parametrize('name,index', MODELS)
def test_capacity(name, index):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.newton import solve_newton_iter as kernel

    model = loader.put_model(testing.model(name, index))
    peak = kernel.build(model).sbuf_peak
    assert peak <= _conv.CAPACITY
    if layout_constraint.sbuf_bytes(model, 4) > _conv.CAPACITY:
        with pytest.raises(_conv.CapacityError, match='nv=.*nefc_max=.*W=.*available=.*max_contact_points'):
            kernel.build(model, 4)
    else:
        assert kernel.build(model, 4).sbuf_peak == 4 * peak
