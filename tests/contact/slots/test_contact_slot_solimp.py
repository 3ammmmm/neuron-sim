"""Check solimp ownership across the holes of an uncapped plane–sphere group."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.contact.slots.uncapped_contact_slots import slot_of_candidate
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.contact.core.contact_assemble import reference as contact_assemble


@pytest.fixture(scope='module', params=[np.float32, np.float64], ids=['float32', 'float64'])
def witness(request):
    dtype = request.param
    mjm = mujoco.MjModel.from_xml_string('''<mujoco>
      <default><geom contype="0" conaffinity="0" size=".25"/>
        <joint type="slide" axis="0 0 1"/></default>
      <worldbody><geom name="floor" type="plane" size="3 3 .125"/>
        <body pos="-1 0 .125"><joint/><geom name="left"/></body>
        <body pos="0 0 .125"><joint/><geom name="middle"/></body>
        <body pos="1 0 .125"><joint/><geom name="right"/></body>
      </worldbody><contact>
        <pair geom1="floor" geom2="left" solimp=".72 .84 .011 .21 2"/>
        <pair geom1="floor" geom2="middle" solimp=".78 .89 .023 .43 3"/>
        <pair geom1="floor" geom2="right" solimp=".81 .96 .037 .65 4"/>
      </contact></mujoco>''')
    mjm.pair_solimp[:] = mjm.pair_solimp.astype(dtype)
    model = loader.put_model(mjm)
    layout = make_contact_layout(model)
    assert layout.npair == layout.ncand == layout.ncon_max == 3
    sources = [mujoco.MjData(mjm) for _ in range(2)]
    for env, source in enumerate(sources):
        source.qpos[env] = .5
    poses = testing.staged(mjm, sources, 'mj_kinematics')
    data = loader.make_data(model, len(poses), dtype).replace(
        geom_xpos=np.stack([pose.geom_xpos for pose in poses]).astype(dtype),
        geom_xmat=np.stack([pose.geom_xmat.reshape(-1, 3, 3) for pose in poses]).astype(dtype))
    result = contact_assemble.run(model, data)
    references = testing.staged(mjm, poses, 'mj_collision')
    return dtype, mjm, layout, result, references


@pytest.mark.parametrize(('env', 'raised'), [(0, 'left'), (1, 'middle')], ids=['first_hole', 'middle_hole'])
def test_fixed_slot_solimp(witness, env, raised):
    dtype, mjm, layout, result, references = witness
    source = references[env]
    contacts = {tuple(contact.geom): contact for contact in source.contact}
    assert result.ncon[env] == source.ncon == len(contacts) == 2
    for position, ball in enumerate(('left', 'middle', 'right')):
        pair = (mjm.geom('floor').id, mjm.geom(ball).id)
        slot = slot_of_candidate(layout, 3, position)
        want = {'contact_geom': pair, 'contact_cand': -1 if ball == raised else position}
        if ball == raised:
            assert pair not in contacts
        else:
            want['contact_solimp'] = contacts[pair].solimp
        got = {field: getattr(result, field)[env, slot] for field in want}
        testing.assert_fields(got, want, 'contact_assemble', dtype=dtype)
