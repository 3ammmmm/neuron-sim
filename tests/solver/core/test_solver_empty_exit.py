"""Solver exit force in batches that mix rowless and constrained environments, simulated and compiled.
"""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.types import make_data_class
from tests.runtime.test_solver_empty_environment import BOXSTACK, mixed_inputs
from tests.support import compiled as compiled_support
from tests.support import fixtures as testing


def run(kernel, data, compiled, folder, launch=True):
    """``launch=False``: the simulated call has no kernel work (qfrc_constraint is empty), so nothing launches."""
    from tests.support import kernel_contract_checks as _testing

    if not compiled:
        with _testing.simulator_only(launch):
            return kernel.simulate(data).qfrc_constraint
    compiler = compiled_support.fresh()
    dofs = data.qfrc_constraint.shape[1]
    chunks = []
    for index, args in enumerate(kernel.batches(data)):
        neff, output = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(folder / str(index)),
                                             simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        chunks.append(output[:, :, :dofs, :].reshape(128 * kernel.G, dofs))
    return np.concatenate(chunks)[:data.nenv]


@pytest.mark.simulator
@pytest.mark.parametrize('compiled', [False, pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('recipe', BOXSTACK, ids=lambda recipe: recipe.solver.name)
@pytest.mark.parametrize('nenv,empty,group', [(3, 0, 1), (7, 3, 2), (3, 2, 1), (129, 128, 1)])
def test_mixed_exit(nenv, empty, group, recipe, compiled, tmp_path):
    from neuron_sim.solver.core import solver_empty_exit as exit_force
    from tests.support import kernel_contract_checks as _testing

    mjm, sources, model, batch, refs = mixed_inputs(recipe, empty_first=False)
    mujoco.mj_fwdConstraint(mjm, sources[0])
    roles = (np.arange(nenv) == empty).astype(int)
    existing = np.stack([sources[role].qfrc_constraint for role in roles]).astype(np.float32)
    reference = np.stack([refs[role].qfrc_constraint for role in roles])
    neighbor = empty - 1 if empty else 1
    assert existing[empty].all() and existing[neighbor].any()
    fields = dict(efc_active=batch.efc_active[roles], qfrc_constraint=existing)
    data = make_data_class(fields)(nenv=nenv, dtype=np.float32, **fields)
    actual = run(exit_force.build(model, group), data, compiled, tmp_path)
    segment = f'solve_{recipe.solver.name.removeprefix("mjSOL_").lower()}@validation'
    got = {'qfrc_constraint': actual}
    testing.assert_fields(got, {'qfrc_constraint': reference}, segment, 'boxstack', np.float32)
    _testing.assert_kernel_fields(segment, 'boxstack', got, {'qfrc_constraint': reference.astype(np.float32)})
    np.testing.assert_array_equal(actual[empty], 0.)
    np.testing.assert_array_equal(actual[roles == 0], existing[roles == 0], strict=True)


@pytest.mark.simulator
@pytest.mark.parametrize('compiled', [False, pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
def test_preserve_supplied_force(compiled, tmp_path):
    from neuron_sim.solver.core import solver_empty_exit as exit_force

    _, _, model, batch, _ = mixed_inputs(BOXSTACK[0], empty_first=False)
    mask = np.zeros((3, batch.efc_active.shape[1]), dtype=bool)
    mask[0, -1] = mask[2, 0] = True
    force = np.arange(1, 3 * model.nv + 1, dtype=np.float32).reshape(3, model.nv)
    fields = dict(efc_active=mask, qfrc_constraint=force)
    data = make_data_class(fields)(nenv=3, dtype=np.float32, **fields)
    expected = force.copy()
    expected[1] = 0.
    actual = run(exit_force.build(model, 2), data, compiled, tmp_path)
    np.testing.assert_array_equal(actual, expected, strict=True)


@pytest.mark.simulator
@pytest.mark.parametrize('compiled', [False, pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('body', ['', '<body><joint/><geom size=".1"/></body>'], ids=['no-dofs', 'no-rows'])
def test_empty_layout(body, compiled, tmp_path):
    from neuron_sim.solver.core import solver_empty_exit as exit_force

    mjm = mujoco.MjModel.from_xml_string(f'<mujoco><worldbody>{body}</worldbody></mujoco>')
    model = loader.put_model(mjm)
    data = loader.put_data(mjm, [mujoco.MjData(mjm)], model, dtype=np.float32)
    assert data.efc_active.shape == (1, 0)
    data.qfrc_constraint.fill(19.)
    actual = run(exit_force.build(model), data, compiled, tmp_path, launch=bool(model.nv))
    np.testing.assert_array_equal(actual, np.zeros_like(data.qfrc_constraint), strict=True)


@pytest.mark.simulator
@pytest.mark.parametrize('group', [1, 2, 4])
def test_capacity(group):
    from neuron_sim.solver.core import solver_empty_exit as exit_force
    from tests.support import kernel_contract_checks as _testing

    peak = _testing.check_capacity(exit_force.BINDING.segment, 'boxstack', group)
    model = testing.model('boxstack')
    data = loader.put_data(model, [mujoco.MjData(model)], loader.put_model(model))
    assert peak == 4 * group * (data.efc_active.shape[1] + 2 * model.nv + 1)
