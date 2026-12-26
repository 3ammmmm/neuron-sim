from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import layout_constraint, loader
from neuron_sim.solver.linesearch.search_row_slope import search_row_slope
from neuron_sim.solver.linesearch.trial_row_residual.reference import trial_row_residual
from neuron_sim.types import make_data_class
from tests.constraint.core.test_efc_jac import compile_program
from tests.support import fixtures as testing
from tests.support.cases.cases import CASES, rebuild


@pytest.mark.parametrize('recipe', CASES, ids=lambda recipe: recipe.label())
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_reference_trial_row_residual(recipe, dtype):
    model, state = rebuild(recipe)
    mujoco.mj_fwdVelocity(model, state)
    mujoco.mj_fwdActuation(model, state)
    mujoco.mj_fwdAcceleration(model, state)
    jacobian = state.efc_J.reshape(state.nefc, model.nv)
    assert state.nefc != model.nv
    column = np.argmax(np.minimum(jacobian.max(axis=0), -jacobian.min(axis=0)))
    assert jacobian[:, column].min() < 0 < jacobian[:, column].max()

    alpha = np.array([0, 0.25, 1, 0.5], dtype=dtype)
    qacc = np.broadcast_to(state.qacc_smooth.astype(dtype), (alpha.size, model.nv))
    search = np.zeros_like(qacc)
    search[:, column] = [32, 32, -32, 16]
    rows = np.broadcast_to(jacobian.astype(dtype), (alpha.size, *jacobian.shape))
    active = np.ones(rows.shape[:2], dtype=bool)
    active[1, 1::2] = False
    active[-1] = False
    start = np.einsum('erv,ev->er', rows, qacc) - state.efc_aref.astype(dtype)
    slope = search_row_slope(rows, active, search)
    start[~active], slope[~active] = 17, -5
    for array in (start, slope, alpha, active):
        array.setflags(write=False)

    actual = trial_row_residual(start, slope, alpha, active)
    assert actual.shape == active.shape and actual.dtype == dtype
    np.testing.assert_array_equal(actual[~active], 0)
    np.testing.assert_array_equal(actual[0], start[0])
    solver = recipe.solver.name.removeprefix('mjSOL_').lower()
    for env, step in enumerate(alpha):
        trial = qacc[env] + step * search[env]
        expected = jacobian @ trial.astype(np.float64) - state.efc_aref
        mask = active[env]
        testing.assert_fields({'Jaref': actual[env, mask]}, {'Jaref': expected[mask]},
                              f'solve_{solver}@training', Path(recipe.xml).stem, dtype)


@pytest.mark.parametrize('level', [pytest.param(1, marks=pytest.mark.simulator),
                                   pytest.param(2, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('recipe,count', list(zip(CASES, (1, 7, 129, 7), strict=True)),
                         ids=[recipe.label() for recipe in CASES])
def test_kernel_trial_row_residual(recipe, count, level, tmp_path):
    from neuron_sim.solver.linesearch.trial_row_residual import kernel as _trial_row_residual
    from tests.support import kernel_contract_checks as _testing

    mjm, state = rebuild(recipe)
    mujoco.mj_fwdVelocity(mjm, state)
    mujoco.mj_fwdActuation(mjm, state)
    mujoco.mj_fwdAcceleration(mjm, state)
    model = loader.put_model(mjm)
    layout = layout_constraint.make_constraint_layout(model)
    slots = layout_constraint._destinations(mjm, state, model, layout)
    jacobian = state.efc_J.reshape(state.nefc, mjm.nv)
    column = np.argmax(np.minimum(jacobian.max(axis=0), -jacobian.min(axis=0)))
    assert jacobian[:, column].min() < 0 < jacobian[:, column].max()
    lane = np.arange(count)
    qacc = np.tile(state.qacc_smooth.astype(np.float32), (count, 1))
    qacc[:, column] += lane % 7
    direction = np.where(lane % 2, -32, 16).astype(np.float32)
    start = np.full((count, layout.nefc_max), 17, np.float32)
    slope = np.full_like(start, -5)
    start[:, slots] = qacc @ jacobian.astype(np.float32).T - state.efc_aref.astype(np.float32)
    slope[:, slots] = direction[:, None] * jacobian[:, column].astype(np.float32)
    active = np.zeros(start.shape, bool)
    active[:, slots] = True
    active[1::3, slots[1::2]] = False
    active[3::5] = False
    group = (count + 127) // 128
    kernel = _trial_row_residual.build(model, group)
    name = Path(recipe.xml).stem
    assert kernel.sbuf_peak == _testing.check_capacity(kernel.segment, name, group)
    solver = recipe.solver.name.removeprefix('mjSOL_').lower()
    segment = f'solve_{solver}@training'
    previous = start.copy()
    for probe, steps in enumerate(([0.75, -1, 0.5], [0, 0.25, -0.5])):
        alpha = np.array(steps, np.float32)[lane % 3]
        data = make_data_class((*kernel.reads, *kernel.writes))(
            nenv=count, dtype=np.float32, Jaref=start, Jv=slope, alpha=alpha, efc_active=active, trial_Jaref=previous)
        expected = trial_row_residual(start, slope, alpha, active)
        if level == 1:
            with _testing.simulator_only():
                actual = kernel.simulate(data).trial_Jaref
        else:
            args, = kernel.batches(data)
            folder = tmp_path / str(probe)
            folder.mkdir()
            physical, seconds, opcodes = compile_program(kernel, args, folder)
            assert physical.shape == args[0].shape
            actual = physical.reshape(-1, layout.nefc_max)[:count]
        if probe:
            assert np.any(previous[active] != expected[active])
        _testing.assert_kernel_fields(segment, name, {'Jaref': actual[active]}, {'Jaref': expected[active]})
        np.testing.assert_array_equal(actual[~active], 0)
        zero = (alpha[:, None] == 0) & active
        np.testing.assert_array_equal(actual[zero], start[zero])
        trial = qacc.copy()
        trial[:, column] += alpha * direction
        reference = trial.astype(np.float64) @ jacobian.T - state.efc_aref
        live = active[:, slots]
        testing.assert_fields({'Jaref': actual[:, slots][live]}, {'Jaref': reference[live]}, segment, name, np.float32)
        previous = actual


@pytest.mark.compiled
def test_compiles():
    from tests.support import kernel_contract_checks as _testing

    assert _testing.check_compiles('_trial_row_residual', 'humanoid') > 0


@pytest.mark.simulator
def test_borrowed_slots_survive_next_probe():
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.linesearch.trial_row_residual import kernel as _trial_row_residual

    cx = _conv.Context(2)
    inputs = tuple(cx.temp(rows, 1) for rows in (5, 5, 1, 5))
    protected = {tile.slot for tile in inputs}
    for _ in range(2):
        begin = len(cx.ops)
        result = _trial_row_residual.emit(cx, *inputs)
        assert result.slot not in protected
        assert protected.isdisjoint(dest[0] for _, dest, _, _ in cx.ops[begin:])
        protected.add(result.slot)
        assert protected.isdisjoint(cx.free)


@pytest.mark.parametrize('level', [pytest.param(1, marks=pytest.mark.simulator),
                                   pytest.param(2, marks=pytest.mark.compiled)])
def test_no_rows(level, tmp_path):
    from neuron_sim.solver.linesearch.trial_row_residual import kernel as _trial_row_residual
    from tests.support import kernel_contract_checks as _testing

    model = loader.put_model(mujoco.MjModel.from_xml_string('<mujoco/>'))
    kernel = _trial_row_residual.build(model)
    data = make_data_class(('alpha', 'trial_Jaref'))(nenv=7, dtype=np.float32, alpha=np.arange(7, dtype=np.float32),
                                                     trial_Jaref=np.empty((7, 0), np.float32))
    if level == 1:
        with _testing.simulator_only(launch=False):  # trial_Jaref is empty: nothing to launch (Kernel.idle)
            assert kernel.simulate(data).trial_Jaref.shape == (7, 0)
    else:
        args, = kernel.batches(data)
        anchor, _, _ = compile_program(kernel, args, tmp_path)
        np.testing.assert_array_equal(anchor, np.zeros((128, 1, 1, 1), np.float32), strict=True)
