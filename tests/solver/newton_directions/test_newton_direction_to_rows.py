import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.solver.newton.newton_search_row_rate import newton_search_row_rate
from neuron_sim.types import make_data_class
from tests.constraint.core.test_efc_jac import compile_program
from tests.solver.linesearch.test_search_row_slope import XML, jac_vec


def case(count, change):
    mjm = mujoco.MjModel.from_xml_string(XML.replace('axis="0 1 0"', 'axis="1 1 0"'))
    mjm.eq_data[1, 2] = .25
    model = loader.put_model(mjm)
    mass = np.tile(np.array([[1, -2, 0], [-2, 5, 0], [0, 0, 1]], np.float32), (count, 1, 1))
    grad = np.tile(np.array([2, -3, 1], np.float32), (count, 1))
    eq_jac = np.tile(np.array([[1, -2, 0], [0, 1, .5]], np.float32), (count, 1, 1))
    weights = np.full((count, 2), 3, np.float32)
    eq_active = np.zeros_like(weights, bool)
    eq_active[:, 0] = True
    phase = np.arange(count) % 3
    if change == 'curvature':
        weights[:, 0] = np.where(phase == 1, 3, 0)
    elif change == 'noncollinear':
        weights[:, 0] = np.where(phase == 1, 3, 15)
    hessian = mass.astype(np.float64) + weights[:, :1, None] * np.outer(eq_jac[0, 0], eq_jac[0, 0])
    direction = np.linalg.solve(hessian, -grad[..., None])[..., 0]
    if change == 'noncollinear':
        assert np.linalg.matrix_rank(direction[:2]) == 2

    base = np.array([.25, -1, 1], np.float32)
    states = []
    endpoints = np.zeros((2, count, 2))
    for env in range(count):
        state = mujoco.MjData(mjm)
        zpos = phase[env] if change == 'rows' else 0
        ypos = -.5 * zpos + .25 * zpos**2
        state.qpos[:] = (2 * ypos, ypos, zpos)
        state.eq_active[:] = (1, change != 'curvature')
        mujoco.mj_forward(mjm, state)
        for step in (0, 1):
            endpoints[step, env, state.efc_id] = jac_vec(mjm, state, base + step * direction[env]) - state.efc_aref
        states.append(state)
    loaded = loader.put_data(mjm, states, model, np.float32)
    jac = np.where(loaded.efc_active[..., None], loaded.efc_J, np.float32(8))
    initial = np.where(loaded.efc_active, jac @ base - loaded.efc_aref, 0)
    numpy_ref = newton_search_row_rate(mass, eq_jac, weights, eq_active, grad, jac, loaded.efc_active)
    if count > 1:
        assert not np.array_equal(numpy_ref[0], numpy_ref[1])
    csr_rows = np.repeat(np.arange(mjm.nv), mjm.M_rownnz)
    fields = dict(M=mass[:, csr_rows, mjm.M_colind], grad=grad, eq_J=eq_jac, eq_D=weights, eq_active=eq_active,
                  efc_J=jac, efc_active=loaded.efc_active, Jv=np.full_like(numpy_ref, np.nan))
    return model, make_data_class(fields)(nenv=count, dtype=np.float32, **fields), numpy_ref, initial, endpoints


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('level', ['nki', 'trn2'])
@pytest.mark.parametrize('count,change', [(1, 'base'), (7, 'curvature'), (129, 'rows'), (129, 'noncollinear')])
def test_direction_to_rows(level, count, change, tmp_path, monkeypatch):
    from neuron_sim.solver.newton_directions import newton_direction_to_rows as kernel
    from tests.support import kernel_contract_checks as _testing
    from tests.support.mujoco_reference import metrics

    model, data, numpy_ref, initial, endpoints = case(count, change)
    program = kernel.build(model, (count + 127) // 128)
    if level == 'nki':
        with _testing.simulator_only():
            actual = program.simulate(data).Jv
    else:
        args, = program.batches(data)
        output, seconds, counts = compile_program(program, args, tmp_path)
        assert output.shape == (128, program.G, numpy_ref.shape[1], 1)
        actual = output.reshape(-1, numpy_ref.shape[1])[:count]

    bounds = metrics.Tolerances.load(metrics.assets_dir() / 'tolerances_extra.json').lookup(
        'solve_cg@training', 'Jaref', 'float32')
    for step in (0, 1):
        measured = initial + step * actual
        result = metrics.check_array('Jaref', measured, endpoints[step], *bounds, np.float32)
        assert result.ok, result.line()
    np.testing.assert_array_equal(actual, numpy_ref, strict=True)
    np.testing.assert_array_equal(actual, endpoints[1] - endpoints[0])


@pytest.mark.simulator
@pytest.mark.parametrize('group', [1, 2, 4])
def test_capacity(group):
    from neuron_sim.solver.newton_directions import newton_direction_to_rows as kernel
    from tests.support import kernel_contract_checks as _testing

    _testing.check_capacity(kernel.BINDING.segment, 'humanoid', group)


@pytest.mark.compiled
def test_compiles():
    from neuron_sim.solver.newton_directions import newton_direction_to_rows as kernel
    from tests.support import kernel_contract_checks as _testing

    assert _testing.check_compiles(kernel.BINDING.segment, 'pendula') > 0
