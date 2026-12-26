import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.solver.newton.newton_generalized_gradient import newton_generalized_gradient


@pytest.fixture(params=[np.float32, np.float64])
def witness(request):
    dtype = request.param
    mjm = mujoco.MjModel.from_xml_string('''<mujoco>
      <option gravity="0 0 0"/>
      <worldbody><body><joint name="outer" type="slide"/><geom size=".1" mass="1"/>
        <body><joint name="inner" type="slide"/><geom size=".1" mass="2"/></body>
      </body></worldbody>
      <equality><joint joint1="outer" joint2="inner"/><joint joint1="outer"/></equality>
    </mujoco>''')
    source = mujoco.MjData(mjm)
    source.qfrc_applied[:] = [1, -2]
    mujoco.mj_forward(mjm, source)
    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, [source] * 3, model, dtype)
    qacc = np.array([[1, 2], [1, 3], [1, 3]], dtype=dtype)
    forces = np.array([[2, 3], [2, 3], [4, -1]], dtype=dtype)
    efc_force = np.zeros_like(data.efc_force)
    efc_force[:, :source.nefc] = forces
    result = newton_generalized_gradient(model, data, qacc, efc_force)
    return mjm, source, qacc, forces, result


def test_mass_product(witness):
    mjm, source, qacc, _, result = witness
    reference = np.empty(qacc.shape, dtype=np.float64)
    for trial, product in zip(qacc, reference, strict=True):
        mujoco.mj_mulM(mjm, source, product, trial.astype(np.float64))
    testing.assert_fields({'qfrc_smooth': result.Ma}, {'qfrc_smooth': reference},
                          'acceleration', dtype=qacc.dtype)


def test_transposed_row_product(witness):
    mjm, source, _, forces, result = witness
    reference = np.empty((len(forces), mjm.nv), dtype=np.float64)
    for rows, product in zip(forces, reference, strict=True):
        mujoco.mj_mulJacTVec(mjm, source, product, rows.astype(np.float64))
    testing.assert_fields({'qfrc_constraint': result.qfrc_constraint}, {'qfrc_constraint': reference},
                          'solve_newton@training', dtype=forces.dtype)


def test_exact_gradient(witness):
    _, source, qacc, _, result = witness
    np.testing.assert_array_equal(source.qfrc_smooth, [1, -2])
    assert result.grad.dtype == qacc.dtype
    np.testing.assert_array_equal(result.grad, [[1, 10], [3, 12], [5, 14]])
