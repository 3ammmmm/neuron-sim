import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.solver.newton.newton_generalized_gradient import newton_generalized_gradient
from tests.constraint.core.test_efc_jac import compile_program
from tests.support import fixtures as testing


def evaluate(model, data, trial, force, group, level, tmp_path):
    import nki

    from neuron_sim.solver.newton import newton_trial_gradient as gradient
    from tests.support import kernel_contract_checks as _testing

    numpy_ref = newton_generalized_gradient(model, data, trial, force)
    kernel = gradient.build(model, group)
    args, = kernel.batches(data.replace(qacc=trial, efc_force=force))
    if level == 'nki':
        with _testing.simulator_only():
            outputs = nki.simulate(kernel.function)(*args)
    else:
        outputs, seconds, counts = compile_program(kernel, args, tmp_path)
    result = tuple(out.reshape(128 * group, model.nv)[:data.nenv] for out in outputs)
    for out, name in zip(result, kernel.writes, strict=True):
        np.testing.assert_array_equal(out, getattr(numpy_ref, name), strict=True)
    return result


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('nenv,group,rows', [(1, 1, True), (7, 1, True), (129, 2, True), (7, 1, False)])
def test_trial_gradient(nenv, group, rows, level, tmp_path):
    equality = '<equality><joint joint1="outer" joint2="inner"/><joint joint1="outer"/></equality>' if rows else ''
    mjm = mujoco.MjModel.from_xml_string(f'''<mujoco><option gravity="0 0 0"/>
      <worldbody><body><joint name="outer" type="slide"/><geom size=".1" mass="1"/>
        <body><joint name="inner" type="slide"/><geom size=".1" mass="2"/></body>
      </body></worldbody>{equality}</mujoco>''')
    source = mujoco.MjData(mjm)
    source.qfrc_applied[:] = [1, -2]
    mujoco.mj_forward(mjm, source)
    model = loader.put_model(mjm)
    data = loader.put_data(mjm, [source] * nenv, model, np.float32)
    order = np.arange(nenv) % 4
    trial = np.array([[1, 2], [1, 3], [1, 3], [0, 0]], np.float32)[order]
    force = np.zeros_like(data.efc_force)
    if rows:
        force[:, :source.nefc] = np.array([[2, 3], [2, 3], [4, -1], [0, 0]])[order]
    else:
        assert force.shape == (nenv, 0)
    mass, constraint, grad = evaluate(model, data, trial, force, group, level, tmp_path)
    c_mass = np.empty((nenv, mjm.nv), np.float64)
    c_constraint = np.zeros_like(c_mass)
    for env in range(nenv):
        mujoco.mj_mulM(mjm, source, c_mass[env], trial[env].astype(np.float64))
        if rows:
            mujoco.mj_mulJacTVec(mjm, source, c_constraint[env], force[env, :source.nefc].astype(np.float64))
    testing.assert_fields({'qfrc_smooth': mass}, {'qfrc_smooth': c_mass}, 'acceleration', dtype=np.float32)
    testing.assert_fields({'qfrc_constraint': constraint}, {'qfrc_constraint': c_constraint},
                          'solve_newton@training', dtype=np.float32)
    expected = [[1, 10], [3, 12], [5, 14], [-1, 2]] if rows else [[6, 8], [8, 10], [8, 10], [-1, 2]]
    np.testing.assert_array_equal(grad, np.array(expected, np.float32)[order], strict=True)


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
def test_state_dependent_matrices(level, tmp_path):
    mjm = mujoco.MjModel.from_xml_string('''<mujoco><option gravity="0 0 0"/>
      <worldbody><body><joint name="hinge" axis="0 0 1"/><inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
        <body pos="1 1 0"><joint name="slide" type="slide" axis="1 0 0"/>
          <inertial pos="0 0 0" mass="2" diaginertia="1 1 1"/></body></body></worldbody>
      <equality><joint joint1="hinge" joint2="slide" polycoef="0 1 1 0 0"/></equality></mujoco>''')
    states = [mujoco.MjData(mjm) for _ in range(2)]
    states[1].qpos[1] = 1
    for state in states:
        mujoco.mj_forward(mjm, state)
    model = loader.put_model(mjm)
    data = loader.put_data(mjm, states, model, np.float32)
    mass, constraint, grad = evaluate(model, data, np.ones_like(data.qacc), np.full_like(data.efc_force, 3),
                                      2, level, tmp_path)
    testing.assert_fields({'qfrc_smooth': mass}, {'qfrc_smooth': np.array([[4., 0.], [10., 0.]])},
                          'acceleration', dtype=np.float32)
    testing.assert_fields({'qfrc_constraint': constraint}, {'qfrc_constraint': np.array([[3., -3.], [3., -9.]])},
                          'solve_newton@training', dtype=np.float32)
    np.testing.assert_array_equal(grad, [[1, 3], [7, 9]])


@pytest.mark.simulator
@pytest.mark.compiled
def test_compile_and_capacity():
    from neuron_sim.solver.newton import newton_trial_gradient as gradient
    from tests.support import kernel_contract_checks as _testing

    name = gradient.BINDING.segment
    assert _testing.check_compiles(name, 'humanoid') > 0
    for group in (1, 2, 4):
        peak = _testing.check_capacity(name, 'humanoid', group)
        assert peak > 0
