import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.constraint.core.constraint_assemble import reference as constraint_assemble
from neuron_sim.solver.newton.newton_equality_loss_block import equality_loss_block
from neuron_sim.solver.core.solver_common.reference import init_context


@pytest.fixture(params=[np.float32, np.float64])
def arm(request):
    mjm = mujoco.MjModel.from_xml_string('''<mujoco><default><joint axis="0 0 1" armature="0.1"/>
      <geom type="capsule" size="0.05" fromto="0 0 0 1 0 0" mass="1" contype="0" conaffinity="0"/>
      </default><worldbody><body><joint name="shoulder"/><geom/><body pos="1 0 0"><joint name="elbow"/>
      <geom/></body></body></worldbody><equality><joint joint1="shoulder" joint2="elbow" polycoef="0 0.5 0 0 0"
      solimp=".8 .8 .01"/></equality><tendon><fixed frictionloss="16"><joint joint="shoulder" coef="2"/>
      <joint joint="elbow" coef="1"/></fixed></tendon></mujoco>''')
    model = loader.put_model(mjm).cast(request.param)
    sources = [mujoco.MjData(mjm) for _ in range(2)]
    for source, angle in zip(sources, [0., 0.7], strict=True):
        source.qpos[1] = angle
        mujoco.mj_forward(mjm, source)
    reference = loader.put_data(mjm, sources, model, request.param)
    data = constraint_assemble.run(model, reference.replace(efc_J=np.zeros_like(reference.efc_J),
                                                            efc_active=np.zeros_like(reference.efc_active)))
    fields = ('efc_active', 'efc_J', 'efc_D')
    testing.assert_fields({key: getattr(data, key) for key in fields}, {key: getattr(reference, key) for key in fields},
                          'constraint_assemble', dtype=request.param)
    assert data.efc_active.all() and np.all(data.efc_J != 0)
    return mjm, sources, model, data


@pytest.mark.parametrize(('fraction', 'eq_active'), [([0., 0.], [True, True]), ([1.5, -1.5], [True, True]),
                                                     ([0., -1.5], [True, True]), ([0., -1.5], [False, True])])
def test_block_action(arm, fraction, eq_active):
    mjm, sources, model, data = arm
    bound = data.efc_frictionloss[:, 1:] / data.efc_D[:, 1:]
    residual = np.asarray(fraction, dtype=data.dtype)[:, None] * bound
    active = data.efc_active.copy()
    active[:, 0] = eq_active
    data = data.replace(efc_active=active, efc_aref=np.concatenate((np.zeros_like(residual), -residual), axis=1))
    block = equality_loss_block(model, data, residual)
    for axis in range(mjm.nv):
        direction = np.eye(mjm.nv, dtype=data.dtype)[axis]
        offset = np.broadcast_to(direction / 32, data.qacc.shape)
        before, after = (init_context(model, data, endpoint) for endpoint in (-offset, offset))
        quadratic = np.abs(residual[:, 0]) < bound[:, 0]
        for endpoint in (before, after):
            jar = endpoint.Jaref[:, 1]
            assert (np.abs(jar[quadratic]) < bound[quadratic, 0]).all()
            assert (np.sign(residual[~quadratic, 0]) * jar[~quadratic] > bound[~quadratic, 0]).all()
        np.testing.assert_array_equal(before.efc_force[~quadratic, 1], after.efc_force[~quadratic, 1])
        mass_column = np.empty(data.qacc.shape)
        for source, column in zip(sources, mass_column, strict=True):
            mujoco.mj_mulM(mjm, source, column, direction.astype(np.float64))
        assert np.all(mass_column[:, 1 - axis] != 0)
        force_delta = after.qfrc_constraint - before.qfrc_constraint
        action = block @ direction
        testing.assert_fields({'qfrc_constraint': (mass_column.astype(data.dtype) - action) / 16},
                              {'qfrc_constraint': force_delta}, 'solve_newton@training', dtype=data.dtype)
        testing.assert_fields({'M': action + 16 * force_delta}, {'M': mass_column}, 'crb', dtype=data.dtype)
