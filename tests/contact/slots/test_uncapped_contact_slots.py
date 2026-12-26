import mujoco
import numpy as np
import pytest

from neuron_sim.contact.core.contact_assemble import reference as contact_assemble
from neuron_sim.contact.slots.uncapped_contact_slots import slot_of_candidate
from neuron_sim.runtime import loader
from neuron_sim.runtime.layout_contact import make_contact_layout
from tests.support import fixtures as testing


@pytest.mark.parametrize(('dims', 'hits'), [
    ((3, 3, 3), (False, True, True)),
    ((3, 3, 3), (True, False, True)),
    ((3, 3, 3), (True, True, True)),
    ((3, 1, 3, 3), (False, True, True, True)),
], ids=['first_empty', 'middle_empty', 'all_hit', 'preceding_group'])
def test_slot_of_candidate(dims, hits):
    bodies = ''.join(f'<body pos="{index} 0 {0.05 if hit else 1}"><freejoint/>'
                     f'<geom name="s{index}" size=".1"/></body>' for index, hit in enumerate(hits))
    pairs = ''.join(f'<pair geom1="floor" geom2="s{index}" condim="{dim}"/>' for index, dim in enumerate(dims))
    mjm = mujoco.MjModel.from_xml_string(f'''<mujoco><default><geom contype="0" conaffinity="0"/></default>
        <worldbody><geom name="floor" type="plane" size="5 5 .1"/>{bodies}</worldbody>
        <contact>{pairs}</contact></mujoco>''')
    model = loader.put_model(mjm)
    layout = make_contact_layout(model)
    poses = testing.staged(mjm, [mujoco.MjData(mjm)], 'mj_kinematics')
    result = contact_assemble.run(model, loader.put_data(mjm, poses, model, np.float32))

    records = result.contact_cand[0]
    slots = np.flatnonzero(records >= 0)
    np.testing.assert_array_equal(np.sort(records[slots]), np.flatnonzero(hits))
    for slot in slots:
        candidate = int(records[slot])
        dim = dims[candidate]
        assert result.contact_dim[0, slot] == dim
        assert slot_of_candidate(layout, dim, dims[:candidate].count(dim)) == slot
