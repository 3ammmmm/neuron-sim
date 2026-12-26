"""CG direction choice of the kernel against the reference restart selection, simulated and compiled.
"""

from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from neuron_sim.solver.cg.cg_restart_select import cg_restart_select
from neuron_sim.solver.cg.cg_search_direction import cg_search_direction
from tests.support.cases.cg_direction_cases import direction_cases, reference_direction


@pytest.mark.simulator
@pytest.mark.parametrize('compiled', [False, pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('nenv,swap', [(1, False), (7, False), (7, True), (129, True)])
def test_choice(nenv, swap, compiled, tmp_path, monkeypatch):
    import nki

    from neuron_sim.solver.cg import cg_direction_choice as _cg_direction_choice
    from tests.support import kernel_contract_checks as _testing

    indices = np.arange(nenv) % 2
    if swap:
        indices[[0, 1]] = indices[[1, 0]]
    inputs = direction_cases(np.array(['restart', 'ordinary'])[indices], np.float32)
    inputs.search[:] = (3, -1)
    dy = np.sum(inputs.search * (inputs.grad - inputs.gradold), axis=1)
    columns = inputs.grad, inputs.grad - 1, inputs.Mgrad, inputs.Mgradold, inputs.search
    ordinary = cg_search_direction(*columns)[1]
    assert np.all(np.all(ordinary != -inputs.Mgrad, axis=1))
    restart = dy < mujoco.mjMINVAL
    if nenv > 1:
        assert restart[0] != restart[1]
    expected = cg_restart_select(restart, inputs.Mgrad, ordinary)
    np.testing.assert_array_equal(expected, reference_direction(inputs)[2], strict=True)

    dofs = inputs.search.shape[1]
    group = (nenv + 127) // 128
    kernel = _cg_direction_choice.build(SimpleNamespace(nv=dofs), group)
    lanes = np.arange(128 * group) % nenv
    args = [field[lanes].reshape(shape) for field, shape in zip((dy, *columns), kernel.shapes, strict=True)]
    if compiled:
        from tests.support.compiled import compile_trn2

        neff, output = compile_trn2(kernel.function, *args, artifacts_dir=str(tmp_path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    else:
        with _testing.simulator_only():
            output = nki.simulate(kernel.function)(*args)
    assert output.shape == (128, group, dofs, 1)
    actual = output.reshape(-1, dofs)[:nenv]
    np.testing.assert_array_equal(actual, expected, strict=True)
    _testing.assert_kernel_fields('solve_m', '*', {'qacc_smooth': -actual}, {'qacc_smooth': -expected})


@pytest.mark.simulator
@pytest.mark.compiled
def test_compile_and_capacity():
    from neuron_sim.solver.cg import cg_direction_choice as _cg_direction_choice
    from tests.support import kernel_contract_checks as _testing

    segment = _cg_direction_choice.BINDING.segment
    assert _testing.check_compiles(segment, 'pendula') > 0
    for group in (1, 2, 4):
        assert _testing.check_capacity(segment, 'pendula', group) > 0
