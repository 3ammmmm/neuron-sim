from dataclasses import replace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.solver.core.solver_common import reference as solver
from neuron_sim.solver.cg.cg_apply_step import apply_step


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('moving', [0, 1])
def test_exact(dtype, moving):
    qacc = np.array([[3, -2], [-1, 4]], dtype=dtype)
    residual = np.array([[1, -4, 2], [5, -3, 6]], dtype=dtype)
    search = np.array([[-2, 4], [6, -2]], dtype=dtype)
    jv = np.array([[8, -2, -4], [-6, 4, 2]], dtype=dtype)
    alpha = np.zeros(2, dtype=dtype)
    alpha[moving] = 0.5
    want_qacc, want_residual = qacc.copy(), residual.copy()
    want_qacc[moving] = ([2, 0], [2, 3])[moving]
    want_residual[moving] = ([5, -5, 0], [2, -1, 7])[moving]

    trial, jar = apply_step(qacc, residual, search, jv, alpha)
    np.testing.assert_array_equal(trial, want_qacc, strict=True)
    np.testing.assert_array_equal(jar, want_residual, strict=True)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('steps', [(0., 0.5), (0.5, 0.)])
def test_constraint_forces(dtype, steps):
    name = 'constraints'
    mjm = testing.model(name)
    mjm.opt.solver = mujoco.mjtSolver.mjSOL_CG
    sources = testing.staged(mjm, testing.states(mjm, 2), 'mj_forward')
    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, sources, model, dtype)
    ctx = solver.init_context(model, data, data.qacc_smooth)
    search = data.qvel
    jv = np.einsum('erv,ev->er', data.efc_J, search)
    assert np.all(np.any(data.efc_active & (ctx.Jaref != 0) & (jv != 0), axis=1))
    trial, jar = apply_step(ctx.qacc, ctx.Jaref, search, jv, np.asarray(steps, dtype=dtype))
    result = solver.update_constraint(model, data, replace(ctx, qacc=trial, Jaref=jar))

    for source, alpha in zip(sources, steps, strict=True):
        source.qacc[:] = source.qacc_smooth + alpha * source.qvel
        product = np.empty(source.nefc)
        mujoco.mj_mulJacVec(mjm, source, product, source.qacc)
        mujoco.mj_constraintUpdate(mjm, source, product - source.efc_aref, None)
    reference = loader.put_data(mjm, sources, model)
    fields = ('qacc', 'efc_force')
    testing.assert_fields({key: getattr(result, key) for key in fields},
                          {key: getattr(reference, key) for key in fields}, 'solve_cg@training', name, dtype)
