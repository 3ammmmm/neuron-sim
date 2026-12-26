"""Solver exit writeback of the generalized constraint force against the reference, simulated and compiled.
"""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.solver.core.solver_final_generalized_force import final_generalized_force
from neuron_sim.types import make_data_class
from tests.support import compiled as compiled_support
from tests.support import fixtures as testing
from tests.support.cases.cases import CASES, rebuild


def check_writeback(model, data, group, compiled, folder, segment, name, snapshot=None, launch=True):
    """``launch=False``: the simulated call has no kernel work (qfrc_constraint is empty), so nothing launches."""
    from neuron_sim.solver.core import solver_final_constraint_force as final
    from tests.support import kernel_contract_checks as _testing

    kernel = final.build(model, group)
    expected = final_generalized_force(data.efc_force, data.efc_active, data.efc_J)
    old = data.qfrc_constraint.copy()
    assert np.all(old != 0)
    if compiled:
        compiler = compiled_support.fresh()
        chunks = []
        for index, args in enumerate(kernel.batches(data)):
            neff, output = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(folder / str(index)),
                                                 simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            if not model.nv:
                assert kernel.output_names == ('_empty',)
                output = output[:, :, :0]
            chunks.append(output.reshape(128 * group, model.nv))
        actual = np.concatenate(chunks)[:data.nenv]
    else:
        with _testing.simulator_only(launch):
            actual = kernel.simulate(data).qfrc_constraint
    got = {'qfrc_constraint': actual}
    _testing.assert_kernel_fields(segment, name, got, {'qfrc_constraint': expected})
    if snapshot is not None:
        testing.assert_fields(got, {'qfrc_constraint': snapshot}, segment, name, np.float32)
    else:
        np.testing.assert_array_equal(actual, expected, strict=True)
    np.testing.assert_array_equal(actual[~data.efc_active.any(axis=1)], 0.)
    np.testing.assert_array_equal(data.qfrc_constraint, old)


@pytest.mark.simulator
@pytest.mark.parametrize('compiled', [False, pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('recipe', CASES, ids=lambda recipe: recipe.label())
def test_final_snapshot(recipe, compiled, tmp_path):
    mjm, source = rebuild(recipe)
    mujoco.mj_forward(mjm, source)
    model = loader.put_model(mjm)
    data = loader.put_data(mjm, [source], model, dtype=np.float32)
    data.qfrc_constraint.fill(-19.)
    segment = 'solve_cg' if recipe.solver == mujoco.mjtSolver.mjSOL_CG else 'solve_newton'
    check_writeback(model, data, 1, compiled, tmp_path, segment + '@training', recipe.xml.split('/')[0],
                    source.qfrc_constraint[None])


@pytest.mark.simulator
@pytest.mark.parametrize('compiled', [False, pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('nenv,group,loss', [(7, 1, 1), (129, 2, 1), (1, 1, 0)])
def test_mixed_rows(nenv, group, loss, compiled, tmp_path):
    mjm = mujoco.MjModel.from_xml_string(f'<mujoco><worldbody><body><joint type="ball" frictionloss="{loss}"/>'
                                         '<geom size=".1"/></body></worldbody></mujoco>')
    model = loader.put_model(mjm)
    rows = loader.put_data(mjm, [mujoco.MjData(mjm)], model).efc_active.shape[1]
    assert rows == (3 if loss else 0)
    rng = np.random.default_rng(25)
    active = (np.arange(nenv)[:, None] % 3 != 0) & ((np.arange(rows) != 1) | (np.arange(nenv)[:, None] % 3 == 2))
    fields = dict(efc_J=rng.integers(1, 6, (nenv, rows, model.nv)).astype(np.float32),
                  efc_force=rng.integers(-8, 0, (nenv, rows)).astype(np.float32), efc_active=active,
                  qfrc_constraint=np.full((nenv, model.nv), 31., np.float32))
    data = make_data_class(fields)(nenv=nenv, dtype=np.float32, **fields)
    check_writeback(model, data, group, compiled, tmp_path, 'solve_cg@training', '*')


@pytest.mark.simulator
@pytest.mark.parametrize('compiled', [False, pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
def test_zero_dofs(compiled, tmp_path):
    mjm = mujoco.MjModel.from_xml_string('<mujoco/>')
    model = loader.put_model(mjm)
    data = loader.put_data(mjm, [mujoco.MjData(mjm)], model, dtype=np.float32)
    check_writeback(model, data, 1, compiled, tmp_path, 'solve_cg@training', '*', launch=False)


@pytest.mark.simulator
@pytest.mark.parametrize('group', [1, 4])
def test_capacity(group):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.core import solver_final_constraint_force as final
    from tests.support import kernel_contract_checks as _testing

    peak = _testing.check_capacity(final.BINDING.segment, 'humanoid', group)
    assert peak == 4 * group * (2 * 74 * 27 + 3 * 74 + 27) <= _conv.CAPACITY
