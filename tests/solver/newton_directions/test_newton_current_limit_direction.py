from dataclasses import replace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.solver.core.solver_common import reference as solver
from neuron_sim.solver.newton_directions.newton_direction.reference import newton_direction
from neuron_sim.primitives.support.reference import mul_m
from neuron_sim.types import make_data_class
from tests.constraint.core.test_efc_jac import compile_program
from tests.primitives.test_chol import _assert_close, check_residual
from tests.constraint.core.test_newton_limit_curvature_reference import _curvature


def limit_problem(count):
    mjm = mujoco.MjModel.from_xml_string('''<mujoco><option solver="Newton" jacobian="dense"/>
      <worldbody><body><joint type="slide"/><geom size=".1" mass="2" contype="0" conaffinity="0"/>
      <body><joint type="slide" range="-1 1"/><geom size=".1" mass="3"/></body></body></worldbody>
    </mujoco>''')
    source = mujoco.MjData(mjm)
    source.qpos[1] = 1.125
    mujoco.mj_forward(mjm, source)
    assert source.nefc == 1 and source.efc_type[0] == mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT
    model = loader.put_model(mjm).cast(np.float32)
    data = loader.put_data(mjm, [source] * count, model, np.float32)
    return mjm, source, model, data


def reference_matrices(mjm, source, qacc, active):
    mass = np.empty((mjm.nv, mjm.nv))
    mujoco.mj_fullM(mjm, source, mass)
    jac = source.efc_J.reshape(1, mjm.nv)
    matrices = np.repeat(mass[None], len(qacc), axis=0)
    for env, accel in enumerate(qacc):
        residual = jac @ accel - source.efc_aref
        assert abs(residual[0]) > 1
        mujoco.mj_constraintUpdate(mjm, source, residual, None)
        quadratic = source.efc_state[0] == mujoco.mjtConstraintState.mjCNSTRSTATE_QUADRATIC
        assert active[env] == quadratic
        if quadratic:
            matrices[env] += source.efc_D[0] * np.outer(jac[0], jac[0])
    return matrices


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('count,group', [(1, 1), (7, 1), (129, 2)])
@pytest.mark.parametrize('level', ['nki', 'trn2'])
def test_transition_direction(level, count, group, tmp_path):
    from neuron_sim.solver.newton_directions import newton_current_limit_direction as kernel
    from tests.support import kernel_contract_checks as _testing

    mjm, source, model, data = limit_problem(count)
    row, = np.flatnonzero(data.efc_active[0])
    grad = np.tile(np.array([0., 1.], np.float32), (count, 1))
    initially_active = np.arange(count) % 3 == 1
    program = kernel.build(model, group)
    ctx = previous = None
    for iteration, active in enumerate((initially_active, ~initially_active)):
        qacc = np.zeros_like(grad)
        qacc[:, 1] = (data.efc_aref[:, row] + np.where(active, -2, 3)) / data.efc_J[:, row, 1]
        if ctx is None:
            ctx = solver.init_context(model, data, qacc)
        else:
            residual = np.einsum('erv,ev->er', data.efc_J, qacc) - data.efc_aref
            ctx = solver.update_constraint(model, data, replace(ctx, qacc=qacc, Jaref=residual,
                                                               Ma=mul_m(model, data, qacc)))
        np.testing.assert_array_equal(ctx.active[:, row], active)
        matrices = reference_matrices(mjm, source, qacc, active)
        expected = np.linalg.solve(matrices, -grad[..., None])[..., 0]
        numpy_ref = newton_direction(_curvature(model, data, ctx), grad)
        fields = dict(M=data.M, active=ctx.active[:, row], efc_D=data.efc_D[:, row], efc_J=data.efc_J[:, row],
                      grad=grad, direction=np.full_like(grad, np.nan))
        packet = make_data_class(fields)(nenv=count, dtype=np.float32, **fields)
        if level == 'nki':
            with _testing.simulator_only():
                direction = program.simulate(packet).direction
        else:
            batch, = program.batches(packet)
            path = tmp_path / str(iteration)
            path.mkdir()
            result, _, _ = compile_program(program, batch, path)
            assert result.shape == (128, group, model.nv)
            direction = result.reshape(-1, model.nv)[:count]
        assert direction.shape == grad.shape and direction.dtype == np.float32
        _assert_close(direction, numpy_ref)
        _assert_close(direction, expected)
        check_residual(matrices, direction[..., None], -grad[..., None], 'kernel')
        if previous is not None:
            for env in range(count):
                with pytest.raises(AssertionError, match='solve_m_residual: .* > '):
                    _assert_close(previous[env], expected[env])
        previous = direction.copy()


@pytest.mark.simulator
@pytest.mark.parametrize('group', [1, 2, 4])
def test_capacity(group):
    from neuron_sim.solver.newton_directions import newton_current_limit_direction as kernel
    from tests.support import kernel_contract_checks as _testing

    _testing.check_capacity(kernel.BINDING.segment, 'humanoid', group)


@pytest.mark.compiled
def test_compiles():
    from neuron_sim.solver.newton_directions import newton_current_limit_direction as kernel
    from tests.support import kernel_contract_checks as _testing

    assert _testing.check_compiles(kernel.BINDING.segment, 'pendula') > 0
