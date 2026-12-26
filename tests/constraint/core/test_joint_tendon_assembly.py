"""Joint and tendon equalities retain their own rows through assembly."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.launcher import run_segment
from neuron_sim.constraint.core.constraint_equality_tendon.static import STAGES
from neuron_sim.constraint.core.constraint_assemble.reference import finish


@pytest.fixture(scope='module')
def mjm():
    bodies = ''.join(f'<body><joint name="{name}" type="slide"/>'
                     '<inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/></body>'
                     for name in ('driver', 'follower', 'pull', 'return'))
    return mujoco.MjModel.from_xml_string(f'''<mujoco><option jacobian="dense"/>
      <worldbody>{bodies}</worldbody><tendon>
        <fixed name="left"><joint joint="pull" coef="2"/></fixed>
        <fixed name="right"><joint joint="return" coef="-.5"/></fixed>
      </tendon><equality>
        <tendon name="length" tendon1="left" tendon2="right" polycoef=".25 -1 .5 0 0"
                solref="-32 -4" solimp=".5 .75 1"/>
        <joint name="position" joint1="driver" joint2="follower" polycoef="-.5 .75 -.25 0 0"
               solref="-16 -2" solimp=".8 .9 2"/>
      </equality></mujoco>''')


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('offsets', [(0, 0), (.25, 0), (0, -.5)], ids=['base', 'joint', 'tendon'])
def test_joint_tendon_rows(mjm, offsets, dtype):
    source = mujoco.MjData(mjm)
    source.qpos[:] = [.125, -.25, -.125, .5]
    source.qpos[[1, 3]] += offsets
    source.qvel[:] = [.25, -.5, .75, .125]
    model = loader.put_model(mjm).cast(dtype)
    prepared, = testing.staged(mjm, [source], *STAGES)
    assert prepared.nefc == 0
    data = loader.put_data(mjm, [prepared], model, dtype)
    assert not data.efc_active.any()
    joint = run_segment(model, data, 'constraint_equality_joint', device='reference')
    np.testing.assert_array_equal(joint.efc_active, [[True, False]])
    rows = run_segment(model, joint, 'constraint_equality_tendon', device='reference')

    reference, = testing.staged(mjm, [source], 'mj_forward')
    assert reference.nefc == reference.ne == 2
    order = []
    for name in ('position', 'length'):
        row, = np.flatnonzero((reference.efc_type == mujoco.mjtConstraint.mjCNSTR_EQUALITY)
                              & (reference.efc_id == mjm.equality(name).id))
        order.append(row)
    expected = {name: getattr(reference, name)[order] for name in ('efc_type', 'efc_id', 'efc_pos')}
    expected.update(efc_active=np.ones(reference.nefc, dtype=bool), efc_J=reference.efc_J.reshape(2, mjm.nv)[order])
    testing.assert_fields({name: getattr(rows, name)[0] for name in expected}, expected,
                          'constraint_assemble', dtype=dtype)

    result = finish(model, rows)
    expected.update({name: getattr(reference, name)[order] for name in ('efc_D', 'efc_aref')})
    testing.assert_fields({name: getattr(result, name)[0] for name in expected}, expected,
                          'constraint_assemble', dtype=dtype)
