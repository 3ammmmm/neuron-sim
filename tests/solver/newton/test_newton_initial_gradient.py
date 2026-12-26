import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.types import make_data_class
from tests.constraint.core.test_efc_jac import compile_program
from tests.solver.core.test_newton_initial_choice import rebuild_newton_initial_choice
from tests.solver.newton.test_newton_selected_start_gradient import _equality_reference, _selected_gradient


def _run(kernel, data, level, tmp_path):
    import nki

    from tests.support import kernel_contract_checks as _testing

    args, = kernel.batches(data)
    if level == 'nki':
        with _testing.simulator_only():
            return nki.simulate(kernel.function)(*args)
    outputs, _, _ = compile_program(kernel, args, tmp_path)
    return outputs


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('nenv,swapped', [(1, False), (7, False), (7, True), (129, True)])
def test_initial_gradient(level, nenv, swapped, tmp_path):
    from neuron_sim.solver.newton import newton_initial_gradient as initial
    from tests.support import kernel_contract_checks as _testing

    model, data, witness = rebuild_newton_initial_choice(np.float32, swapped=swapped)
    warm, smooth = (_equality_reference(data, candidate) for candidate in (data.qacc_warmstart, data.qacc_smooth))
    assert np.all(warm[2] != smooth[2])
    choice, start, numpy_ref = _selected_gradient(model, data)
    np.testing.assert_array_equal(choice, [not swapped, swapped])
    np.testing.assert_array_equal(choice, witness.use_warmstart)
    mass, constraint, grad = (np.where(witness.use_warmstart[:, None], left, right)
                              for left, right in zip(warm, smooth, strict=True))

    kernel = initial.build(model, (nenv + 127) // 128)
    order = np.arange(nenv) % 2
    inputs = {name: getattr(data, name)[order] for name in kernel.reads}
    batch = make_data_class(inputs)(nenv=nenv, dtype=np.float32, **inputs)
    outputs = _run(kernel, batch, level, tmp_path)

    for out in outputs:
        assert out.shape == (128, kernel.G, model.nv, 1)
    out_start, out_mass, out_constraint, out_grad = (out.reshape(-1, model.nv)[:nenv] for out in outputs)
    for name, actual, reference, closed in (('solver_grad', out_grad, numpy_ref.grad, grad),
                                            ('qacc', out_start, start, witness.qacc),
                                            ('qfrc_smooth', out_mass, numpy_ref.Ma, mass),
                                            ('qfrc_constraint', out_constraint, numpy_ref.qfrc_constraint, constraint)):
        segment = 'acceleration' if name == 'qfrc_smooth' else 'solve_newton@training'
        _testing.assert_kernel_fields(segment, '*', {name: actual}, {name: reference[order]})
        np.testing.assert_array_equal(actual, closed[order].astype(np.float32), strict=True, err_msg=name)


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
def test_no_rows(level, tmp_path):
    from neuron_sim.solver.newton import newton_initial_gradient as initial

    mjm = mujoco.MjModel.from_xml_string('''<mujoco><option gravity="0 0 0"/><worldbody><body>
        <joint type="slide"/><geom size=".1" mass="2"/></body></worldbody></mujoco>''')
    source = mujoco.MjData(mjm)
    source.qfrc_applied[:] = 6
    mujoco.mj_forward(mjm, source)
    model = loader.put_model(mjm)
    data = loader.put_data(mjm, [source], model, np.float32)
    kernel = initial.build(model)
    assert 'efc_J' not in kernel.input_names
    outputs = _run(kernel, data.replace(qacc_warmstart=np.zeros_like(data.qacc)), level, tmp_path)
    for out, expected in zip(outputs, (3., 6., 0., 0.), strict=True):
        np.testing.assert_array_equal(out, np.full_like(out, expected))


@pytest.mark.compiled
def test_compile_and_capacity():
    from neuron_sim.solver.newton import newton_initial_gradient as initial
    from tests.support import kernel_contract_checks as _testing

    segment = initial.BINDING.segment
    assert _testing.check_compiles(segment, 'boxstack') > 0
    for group in (1, 2, 4):
        assert _testing.check_capacity(segment, 'boxstack', group) > 0
