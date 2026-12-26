"""A coupled tendon keeps its equality when a limit switches sides or releases."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.launcher import run_segment
from neuron_sim.constraint.core.constraint_assemble.static import BINDING
from neuron_sim.constraint.core.constraint_equality_tendon.static import STAGES


@pytest.fixture(scope='module')
def mjm():
    return mujoco.MjModel.from_xml_string('''<mujoco><option jacobian="dense"/>
      <worldbody>
        <body><joint name="pull" type="slide"/><inertial pos="0 0 0" mass="2" diaginertia="1 1 1"/></body>
        <body><joint name="return" type="slide"/><inertial pos="0 0 0" mass="3" diaginertia="1 1 1"/></body>
      </worldbody><tendon>
        <fixed name="other"><joint joint="return" coef="-.5"/></fixed>
        <fixed name="shared" limited="true" range="-1 1" margin=".0625" solreflimit="-64 -4">
          <joint joint="pull" coef="2"/>
        </fixed>
      </tendon><equality>
        <tendon name="coupling" tendon1="shared" tendon2="other" polycoef=".25 1 .5 0 0"
                solref="-32 -2" solimp=".5 .75 2"/>
      </equality></mujoco>''')


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('side, position', [('upper', .625), ('lower', -.75), ('free', .125)])
def test_shared_tendon(mjm, dtype, side, position):
    model = loader.put_model(mjm).cast(dtype)
    previous, source = mujoco.MjData(mjm), mujoco.MjData(mjm)
    previous.qpos[:] = [-.625 if side == 'upper' else .75, -.5]
    source.qpos[:] = [position, .5]
    source.qvel[:] = [.375, -.25]
    old, current = testing.staged(mjm, [previous, source], *STAGES)
    assert old.nefc == current.nefc == 0
    prior = run_segment(model, loader.put_data(mjm, [old], model, dtype), 'constraint_assemble', device='reference')
    np.testing.assert_array_equal(prior.efc_active, [[True, side == 'upper', side != 'upper']])
    data = loader.put_data(mjm, [current], model, dtype).replace(**{
        name: getattr(prior, name) for name in BINDING.writes
    })

    reference, = testing.staged(mjm, [source], 'mj_fwdPosition', 'mj_referenceConstraint')
    active = np.array([True, side == 'lower', side == 'upper'])
    limit = mujoco.mjtConstraint.mjCNSTR_LIMIT_TENDON
    tendon_id = mjm.tendon('shared').id
    types = np.array([mujoco.mjtConstraint.mjCNSTR_EQUALITY, limit, limit], dtype=np.int32)
    ids = np.array([mjm.equality('coupling').id, tendon_id, tendon_id])
    np.testing.assert_array_equal(reference.efc_type, types[active])
    np.testing.assert_array_equal(reference.efc_id, ids[active])
    jac = reference.efc_J.reshape(reference.nefc, mjm.nv)
    assert reference.efc_pos[0] != 0 and np.count_nonzero(jac[0]) == 2
    if side != 'free':
        assert reference.efc_pos[1] < 0 and (jac[1, 0] > 0 if side == 'lower' else jac[1, 0] < 0)

    expected = dict(efc_type=types, efc_id=ids, efc_active=active, efc_J=np.zeros((3, mjm.nv)), efc_pos=np.zeros(3))
    expected['efc_J'][active] = jac
    expected['efc_pos'][active] = reference.efc_pos
    equality = run_segment(model, data, 'constraint_equality_tendon', device='reference')
    rows = run_segment(model, equality, 'constraint_limit_tendon', device='reference')
    testing.assert_fields({name: getattr(rows, name)[0] for name in expected}, expected,
                          'constraint_assemble', dtype=dtype)

    result = run_segment(model, data, 'constraint_assemble', device='reference')
    expected.update(efc_D=np.full(3, 1 / dtype(1e-15), dtype=np.float64), efc_aref=np.zeros(3))
    expected['efc_D'][active] = reference.efc_D
    expected['efc_aref'][active] = reference.efc_aref
    testing.assert_fields({name: getattr(result, name)[0] for name in expected}, expected,
                          'constraint_assemble', dtype=dtype)
