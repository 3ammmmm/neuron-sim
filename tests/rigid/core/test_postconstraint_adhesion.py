import copy

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime.layout_contact import slot_of_contact
from neuron_sim.runtime.loader import put_data, put_model
from tests.support.fixtures import assert_fields
from neuron_sim.rigid.core.postconstraint_adhesion import postconstraint_adhesion


@pytest.fixture(params=['pyramidal', 'elliptic'])
def solved(request):
    scene = mujoco.MjModel.from_xml_string(f'''
      <mujoco><option cone="{request.param}"/>
        <worldbody><geom name="floor" type="plane" size="2 2 .1"/>
          <body name="feet" pos="0 0 .24"><freejoint/>
            <geom pos="-.5 0 0" size=".25" mass="1"/><geom pos=".5 0 0" size=".25" mass="1"/>
          </body>
        </worldbody><actuator><adhesion body="feet" ctrlrange="0 1"/></actuator>
      </mujoco>''')
    source = mujoco.MjData(scene)
    source.ctrl[:] = .5
    mujoco.mj_forward(scene, source)
    assert source.ncon == 2 and np.all(source.contact.efc_address >= 0)
    assert np.all(source.contact.adhesion == 0) and source.actuator_force[0] != 0
    return scene, source


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('case', ['contact', 'actuator', 'zero'])
def test_postconstraint_adhesion(solved, dtype, case):
    scene, source = solved
    before, after = copy.copy(source), copy.copy(source)
    if case == 'contact':
        after.contact[1].adhesion = 64
    elif case == 'actuator':
        before.contact[1].adhesion = after.contact[1].adhesion = 8
        after.actuator_force[0] += 16

    snapshots = [before, after]
    model = put_model(scene)
    data = put_data(scene, snapshots, model, dtype)
    adhesion = np.zeros_like(data.contact_dist)
    local = np.empty((2, source.ncon, 6))
    for env, snapshot in enumerate(snapshots):
        slots = slot_of_contact(scene, snapshot, model)
        assert np.all(slots >= 0)
        adhesion[env, slots] = snapshot.contact.adhesion
        for index in range(source.ncon):
            mujoco.mj_contactForce(scene, snapshot, index, local[env, index])
        mujoco.mj_rnePostConstraint(scene, snapshot)

    expected = np.stack([snapshot.cfrc_ext for snapshot in snapshots])
    actual = postconstraint_adhesion(model, data, adhesion)
    assert actual.dtype == dtype
    assert_fields({'cfrc_ext': actual}, {'cfrc_ext': expected}, 'rne_postconstraint', dtype=dtype)
    if case == 'contact':
        delta = np.zeros_like(local[0])
        delta[1, 0] = -64
        np.testing.assert_array_equal(local[1] - local[0], delta)
        wrench_delta = expected[1, 1] - expected[0, 1]
        assert np.any(wrench_delta[:3]) and np.any(wrench_delta[3:])
        assert 0 < actual[1, 1, 5] < actual[0, 1, 5]
        assert np.any(actual[1, 1, :3] != actual[0, 1, :3])
        assert_fields({'cfrc_ext': actual[1:] - actual[:1]}, {'cfrc_ext': expected[1:] - expected[:1]},
                      'rne_postconstraint', dtype=dtype)
    else:
        np.testing.assert_array_equal(local[0], local[1])
        np.testing.assert_array_equal(expected[0], expected[1])
        np.testing.assert_array_equal(actual[0], actual[1])
        assert np.all(local[0, :, 0] > 0) and np.any(actual[0, 1, 3:])
