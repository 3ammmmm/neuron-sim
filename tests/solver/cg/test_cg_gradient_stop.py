import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.solver.cg.cg_gradient_stop import gradient_stop


@pytest.fixture
def mjm():
    return mujoco.MjModel.from_xml_string('''
        <mujoco><option solver="CG"/><statistic meaninertia="1"/>
          <worldbody><body><joint/><geom size=".1"/>
            <body><joint/><geom size=".1"/></body>
          </body></worldbody>
        </mujoco>''')


def check(mjm, dtype, matrices, gradients, tolerance):
    mjm.opt.tolerance = tolerance
    model = loader.put_model(mjm).cast(dtype)
    mass = np.asarray(matrices, dtype=dtype)
    grad = np.asarray(gradients, dtype=dtype)
    rows = np.repeat(np.arange(mjm.nv), mjm.M_rownnz)
    data = loader.make_data(model, len(grad), dtype).replace(M=mass[:, rows, mjm.M_colind])
    expected = []
    for matrix, vector in zip(mass, grad, strict=True):
        trace = sum(float(matrix[dof, dof]) for dof in range(mjm.nv))
        scale = 1 / max(mujoco.mjMINVAL, trace)
        expected.append(scale * mujoco.mju_norm(vector.astype(np.float64)) < mjm.opt.tolerance)
    np.testing.assert_array_equal(gradient_stop(model, data, grad), np.array(expected), strict=True)
    return expected


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_mixed_trace(mjm, dtype):
    matrices = [[[8, 1], [1, 4]], [[2, 1], [1, 2]], [[4, 0], [0, 4]]]
    grad = [[3, -4], [3, -4], [0, 0]]
    expected = check(mjm, dtype, matrices, grad, 1)
    assert expected == [True, False, True]
    norm = mujoco.mju_norm(np.array(grad[0], dtype=np.float64))
    old_stop = norm / (mjm.nv * mjm.stat.meaninertia) < mjm.opt.tolerance
    assert old_stop != expected[0]


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('diag,grad,tolerance', [(4, [3, 4], 0.625), (2, [0, 0], 0), (1e-17, [3e-16, 0], 0.5)])
def test_scalar_boundaries(mjm, dtype, diag, grad, tolerance):
    check(mjm, dtype, [[[diag, 0], [0, diag]]], [grad], tolerance)
