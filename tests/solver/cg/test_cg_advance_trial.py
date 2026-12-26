"""CG trial point of the kernel against the reference step and MuJoCo constraint forces, simulated and compiled.
"""

from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import compiled as compiled_support
from tests.support import fixtures as testing
from neuron_sim.solver.core.solver_common import reference as solver
from neuron_sim.solver.cg.cg_apply_step import apply_step


def _wrapper(group, dofs, rows):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.solver.cg import cg_advance_trial as _cg_advance_trial
    from neuron_sim.runtime import conv as _conv

    cx = _conv.Context(group)
    inputs = [cx.temp(size, 1) for size in (dofs, rows, dofs, rows, 1)]
    outputs = tuple(tile.slot for tile in _cg_advance_trial.emit(cx, *inputs))
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    assert cx.peak == 4 * group * (3 * (dofs + rows) + 1) <= _conv.CAPACITY

    @nki.jit
    def kernel(qacc, residual, search, jv, alpha):
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, source in enumerate((qacc, residual, search, jv, alpha)):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        result = []
        for index in outputs:
            out = nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    return kernel


def _run(fields, compiled, tmp_path):
    import nki

    from tests.support import kernel_contract_checks as _testing

    nenv = len(fields[0])
    group = (nenv + 127) // 128
    kernel = _wrapper(group, fields[0].shape[1], fields[1].shape[1])
    lanes = np.arange(128 * group) % nenv
    args = [field[lanes].reshape(128, group, -1, 1) for field in fields]
    if compiled:
        compiler = compiled_support.fresh()
        neff, outputs = compiler.compile_trn2(kernel, *args, artifacts_dir=str(tmp_path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    else:
        with _testing.simulator_only():
            outputs = nki.simulate(kernel)(*args)
    for output, initial in zip(outputs, args[:2], strict=True):
        assert output.shape == initial.shape and output.dtype == np.float32
    return tuple(output.reshape(len(lanes), -1)[:nenv] for output in outputs)


@pytest.mark.simulator
@pytest.mark.parametrize('compiled', [False, pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('nenv,offset', [(1, 1), (7, 0), (129, 2)])
def test_marked_columns(nenv, offset, compiled, tmp_path):
    rng = np.random.default_rng(158)
    qacc, residual, search, jv = [rng.integers(low, low + 12, (nenv, width)).astype(np.float32)
                                  for low, width in ((-7, 3), (20, 5), (1, 3), (-18, 5))]
    alpha = np.array([0, 0.25, 0.5], np.float32)[(np.arange(nenv) + offset) % 3]
    fields = qacc, residual, search, jv, alpha
    actual = _run(fields, compiled, tmp_path)
    for trial, expected in zip(actual, apply_step(*fields), strict=True):
        np.testing.assert_array_equal(trial, expected, strict=True)


@pytest.mark.simulator
@pytest.mark.parametrize('compiled', [False, pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
def test_constraint_forces(compiled, tmp_path):
    from tests.support import kernel_contract_checks as _testing

    name, segment = 'constraints', 'solve_cg@training'
    alpha = np.array([0, 0.25, 0.5], np.float32)
    mjm = testing.model(name)
    mjm.opt.solver = mujoco.mjtSolver.mjSOL_CG
    sources = testing.staged(mjm, testing.states(mjm, len(alpha)), 'mj_forward')
    model = loader.put_model(mjm).cast(np.float32)
    data = loader.put_data(mjm, sources, model, np.float32)
    ctx = solver.init_context(model, data, data.qacc_smooth)
    jv = np.einsum('erv,ev->er', data.efc_J, data.qvel)
    assert np.all(np.any(data.efc_active & (ctx.Jaref != 0) & (jv != 0), axis=1))
    fields = ctx.qacc, ctx.Jaref, data.qvel, jv, alpha

    def observable(qacc, residual):
        result = solver.update_constraint(model, data, replace(ctx, qacc=qacc, Jaref=residual))
        return {'qacc': result.qacc, 'efc_force': result.efc_force}

    actual = observable(*_run(fields, compiled, tmp_path))
    _testing.assert_kernel_fields(segment, name, actual, observable(*apply_step(*fields)))
    for source, step in zip(sources, alpha, strict=True):
        source.qacc[:] = source.qacc_smooth + step * source.qvel
        product = np.empty(source.nefc)
        mujoco.mj_mulJacVec(mjm, source, product, source.qacc)
        mujoco.mj_constraintUpdate(mjm, source, product - source.efc_aref, None)
    reference = loader.put_data(mjm, sources, model)
    testing.assert_fields(actual, {key: getattr(reference, key) for key in actual}, segment, name, np.float32)
