from pathlib import Path

import numpy as np
import pytest

from neuron_sim.solver.core.solver_common.reference import init_context
from tests.solver.core.test_cg_warmstart_inputs import cg_warmstart_inputs


def _case():
    model, data, _ = cg_warmstart_inputs(np.float32)
    warm, smooth = data.qacc_warmstart, data.qacc_smooth
    costs = [init_context(model, data, candidate).cost for candidate in (warm, smooth)]
    jacobian, aref, active = (field.copy() for field in (data.efc_J, data.efc_aref, data.efc_active))
    for field in (jacobian, aref, active):
        field[1] = np.roll(field[1], 1, axis=0)
    aref[~active] = 13
    reference = np.zeros_like(aref)
    for env, mask in enumerate(active):
        rows = jacobian[env, mask].astype(np.float64)
        candidates = [rows @ trial[env] - aref[env, mask] for trial in (warm, smooth)]
        assert np.any(candidates[0] != candidates[1]), 'active rows must distinguish starts'
        reference[env, mask] = candidates[env]
    return model, (warm, smooth, *costs, jacobian, aref, active.astype(np.int32)), reference, active


@pytest.mark.simulator
@pytest.mark.parametrize('compiled', [False, pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('nenv,first', [(1, 0), (1, 1), (7, 0), (129, 1)],
                         ids=['warm', 'smooth', 'mixed', 'mixed-G2'])
def test_initial_residual(nenv, first, compiled, tmp_path, monkeypatch):
    import nki

    from neuron_sim.solver.cg import cg_initial_row_residual as _cg_initial_row_residual
    from tests.support import kernel_contract_checks as _testing

    model, inputs, reference, active = _case()
    group = (nenv + 127) // 128
    kernel = _cg_initial_row_residual.build(model, group)
    indices = np.arange(nenv)
    order = (indices + indices // 2 + first) % 2
    args = []
    for field, shape in zip(inputs, kernel.shapes, strict=True):
        packed = np.zeros(shape, dtype=field.dtype)
        packed.reshape(128 * group, -1)[:nenv] = field[order].reshape(nenv, -1)
        args.append(packed)
    if compiled:
        from tests.support.compiled import compile_trn2

        neff, actual = compile_trn2(kernel.function, *args, artifacts_dir=str(tmp_path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    else:
        with _testing.simulator_only():
            actual = nki.simulate(kernel.function)(*args)
    assert actual.shape == (128, group, reference.shape[1], 1)
    actual = actual.reshape(128 * group, -1)[:nenv]
    mask = active[order]
    _testing.assert_kernel_fields('solve_cg@training', 'boxstack', {'Jaref': actual[mask]},
                                  {'Jaref': reference[order][mask]})
    assert not np.any(actual[~mask])


@pytest.mark.simulator
@pytest.mark.compiled
def test_compile_and_capacity():
    from tests.support import kernel_contract_checks as _testing

    assert _testing.check_compiles('_cg_initial_row_residual', 'boxstack') > 0
    for group in (1, 2, 4):
        assert _testing.check_capacity('_cg_initial_row_residual', 'boxstack', group) > 0
