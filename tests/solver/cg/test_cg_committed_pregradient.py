import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.solver.cg.cg_committed_pregradient import cg_committed_pregradient
from neuron_sim.solver.core.solver_common.reference import init_context
from tests.solver.core.test_cg_zero_step_row_force import c_point


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('moving', [0, 1])
def test_committed_pregradient(dtype, moving):
    mjm = mujoco.MjModel.from_xml_string('''<mujoco>
      <option solver="CG" gravity="0 0 0"/>
      <worldbody><body><joint type="slide" frictionloss="1"/><geom size=".1" mass="2"/>
        <body><joint type="slide" frictionloss="2"/><geom size=".1" mass="2"/></body>
      </body></worldbody></mujoco>''')
    source = mujoco.MjData(mjm)
    source.qfrc_applied[:] = [3, -1]
    mujoco.mj_forward(mjm, source)
    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, [source, source], model, dtype)
    retained = np.array([[1, -2], [2, -3]], dtype=dtype)
    candidate = np.array([[-2, 3], [-1, 4]], dtype=dtype)
    result = cg_committed_pregradient(model, data, retained, init_context(model, data, retained).efc_force,
                                      candidate, init_context(model, data, candidate).efc_force, np.arange(2) == moving)

    committed = retained.copy()
    committed[moving] = candidate[moving]
    points = [c_point(mjm, source, model, endpoint) for endpoint in committed]
    want = {name: np.concatenate([getattr(point, name) for point in points])
            for name in ('qacc', 'efc_force', 'qfrc_constraint')}
    mass = np.empty((mjm.nv, mjm.nv))
    mujoco.mj_fullM(mjm, source, mass)
    grad = committed @ mass.T - source.qfrc_smooth - want['qfrc_constraint']
    mgrad = np.linalg.solve(mass, grad.T).T
    assert np.all(np.any(mgrad != 0, axis=1))
    np.testing.assert_array_equal(result.grad, grad.astype(dtype), strict=True)
    np.testing.assert_array_equal(result.Mgrad, mgrad.astype(dtype), strict=True)
    testing.assert_fields(result._asdict(), want, 'solve_cg@training', dtype=dtype)
    smooth = result.qacc @ mass.astype(dtype).T - result.qfrc_constraint - result.grad
    testing.assert_fields({'qfrc_smooth': smooth}, {'qfrc_smooth': np.stack([source.qfrc_smooth] * 2)},
                          'acceleration', dtype=dtype)
