"""Committed CG step and its projected row forces against the reference and MuJoCo, simulated and compiled.
"""

from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import compiled as compiled_support
from tests.support import fixtures as testing
from neuron_sim.solver.core.solver_common import reference as _solver
from neuron_sim.solver.cg.cg_apply_step import apply_step
from neuron_sim.solver.core.solver_final_generalized_force import final_generalized_force
from neuron_sim.types import make_data_class
from tests.solver.core.test_cg_zero_step_row_force import MODEL, c_point

SEGMENT = 'solve_cg@training'


def execute(kernel, fields, compiled, folder, launch=True):
    """``launch=False``: the simulated call has no kernel work (every written field is empty), so nothing
    launches."""
    from tests.support import kernel_contract_checks as _testing

    nenv = len(fields['qacc'])
    data = make_data_class(fields)(nenv=nenv, dtype=np.float32, **fields)
    if not compiled:
        with _testing.simulator_only(launch):
            result = kernel.simulate(data)
        return {name: getattr(result, name) for name in kernel.writes}
    compiler = compiled_support.fresh()
    args, = kernel.batches(data)
    neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    physical = dict(zip(kernel.output_names, outputs, strict=True))
    if '_empty' in physical:
        assert not fields['qacc'].shape[1] and not physical['_empty'].any()
        physical = dict.fromkeys(kernel.writes, physical['_empty'][:, :, :0])
    return {name: value.reshape(128 * kernel.G, fields[name].shape[1])[:nenv] for name, value in physical.items()}


@pytest.mark.simulator
@pytest.mark.parametrize('compiled', [False, pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('nenv,first', [(1, 0), (7, 0), (129, 1)])
def test_accepted_pair(nenv, first, compiled, tmp_path):
    from neuron_sim.solver.cg import cg_commit_force as commit
    from tests.support import kernel_contract_checks as _testing

    mjm = testing.model(MODEL)
    mjm.opt.solver = mujoco.mjtSolver.mjSOL_CG
    source = mujoco.MjData(mjm)
    mujoco.mj_fwdPosition(mjm, source)
    mujoco.mj_fwdVelocity(mjm, source)
    model = loader.put_model(mjm).cast(np.float32)
    data = loader.put_data(mjm, [source] * nenv, model, np.float32)
    row = np.flatnonzero(source.efc_type == mujoco.mjtConstraint.mjCNSTR_FRICTION_DOF)[0]
    dof = source.efc_id[row]
    width = source.efc_R[row] * source.efc_frictionloss[row]
    start = np.zeros(mjm.nv)
    start[dof] = source.efc_aref[row] - width / 2
    direction = np.zeros_like(start)
    direction[dof] = width
    qacc = np.broadcast_to(start, data.qacc.shape).astype(np.float32)
    search = np.broadcast_to(direction, qacc.shape).astype(np.float32)
    moved = (np.arange(nenv) + first) % 2
    alpha = np.array([0., .75], np.float32)[moved]
    proposed = np.where(moved, alpha, np.float32(1.))
    current = _solver.init_context(model, data, qacc)
    candidate = _solver.init_context(model, data, qacc + proposed[:, None] * search)
    trial, residual = apply_step(qacc, current.Jaref, search, np.einsum('erv,ev->er', data.efc_J, search), alpha)
    accepted = _solver.update_constraint(model, data, replace(candidate, qacc=trial, Jaref=residual))
    numpy_ref = dict(qacc=accepted.qacc, qfrc_constraint=final_generalized_force(accepted.efc_force, data.efc_active,
                                                                          data.efc_J))
    projected = final_generalized_force(candidate.efc_force, data.efc_active, data.efc_J)
    assert np.all(numpy_ref['qfrc_constraint'][moved == 0, dof] * projected[moved == 0, dof] < 0)
    points = [c_point(mjm, source, model, start + step * direction) for step in (0., .75)]
    reference = {name: np.concatenate([getattr(point, name) for point in points])[moved] for name in numpy_ref}
    active = data.efc_active
    fields = dict(qacc=qacc, search=search, alpha=alpha, current_force=np.where(active, current.efc_force, 12.),
                  candidate_force=np.where(active, candidate.efc_force, -15.), efc_active=active,
                  efc_J=np.where(active[:, :, None], data.efc_J, 2.), qfrc_constraint=np.full_like(qacc, 19.))
    got = execute(commit.build(model, (nenv + 127) // 128), fields, compiled, tmp_path)
    _testing.assert_kernel_fields(SEGMENT, MODEL, got, numpy_ref)
    testing.assert_fields(got, reference, SEGMENT, MODEL, np.float32)


@pytest.mark.simulator
@pytest.mark.parametrize('compiled', [False, pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
def test_environment_local_projection(compiled, tmp_path):
    from neuron_sim.solver.cg import cg_commit_force as commit

    mjm = mujoco.MjModel.from_xml_string('<mujoco><worldbody><body><joint type="ball" frictionloss="1"/>'
                                         '<geom size=".1"/></body></worldbody></mujoco>')
    model = loader.put_model(mjm)
    jac = np.arange(1, 28, dtype=np.float32).reshape(3, 3, 3)
    current = np.array([[2., -1., 3.]] * 3, np.float32)
    alpha = np.array([0., .5, 1.], np.float32)
    active = np.array([[True, False, True], [True, True, False], [False, False, False]])
    fields = dict(qacc=current, search=-current, alpha=alpha, current_force=current, candidate_force=-current,
                  efc_active=active, efc_J=jac, qfrc_constraint=np.full_like(current, 19.))
    got = execute(commit.build(model), fields, compiled, tmp_path)
    force = np.stack((2 * jac[0, 0] + 3 * jac[0, 2], -2 * jac[1, 0] + jac[1, 1], np.zeros(3, np.float32)))
    np.testing.assert_array_equal(got['qfrc_constraint'], force, strict=True)
    np.testing.assert_array_equal(got['qacc'], (1 - alpha[:, None]) * current, strict=True)


@pytest.mark.simulator
@pytest.mark.parametrize('compiled', [False, pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('body', ['', '<body><joint/><geom size=".1"/></body>'], ids=['empty', 'no_rows'])
def test_empty_layout(body, compiled, tmp_path):
    from neuron_sim.solver.cg import cg_commit_force as commit

    mjm = mujoco.MjModel.from_xml_string(f'<mujoco><worldbody>{body}</worldbody></mujoco>')
    model = loader.put_model(mjm)
    data = loader.put_data(mjm, [mujoco.MjData(mjm)], model, np.float32)
    fields = dict(qacc=data.qacc + 1., search=data.qacc + 4., alpha=np.array([.5], np.float32),
                  current_force=data.efc_force, candidate_force=data.efc_force, efc_active=data.efc_active,
                  efc_J=data.efc_J, qfrc_constraint=data.qfrc_constraint + 9.)
    got = execute(commit.build(model), fields, compiled, tmp_path, launch=bool(model.nv))
    np.testing.assert_array_equal(got['qacc'], data.qacc + 3., strict=True)
    np.testing.assert_array_equal(got['qfrc_constraint'], np.zeros_like(data.qacc), strict=True)


@pytest.mark.simulator
@pytest.mark.parametrize('group', [1, 2, 4])
def test_capacity(group):
    from neuron_sim.solver.cg import cg_commit_force as commit
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    assert 0 < _testing.check_capacity(commit.BINDING.segment, 'humanoid', group) <= _conv.CAPACITY


@pytest.mark.simulator
@pytest.mark.compiled
def test_compile():
    from neuron_sim.solver.cg import cg_commit_force as commit
    from tests.support import kernel_contract_checks as _testing

    _testing.check_compiles(commit.BINDING.segment, 'humanoid')
