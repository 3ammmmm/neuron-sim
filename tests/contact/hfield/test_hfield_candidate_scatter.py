"""Height-field candidates written into reserved prism slots, checked against hand-labelled slots and MuJoCo contacts.
"""

import mujoco
import numpy as np
import pytest

from neuron_sim.contact.core.contact_compact.reference import assemble
from neuron_sim.contact.core.contact_params import make_contact_params
from neuron_sim.contact.hfield.hfield_candidate_scatter import scatter
from neuron_sim.runtime import loader
from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST, make_contact_layout
from tests.support import fixtures as testing


def buffers(nenv, ncand, dtype):
    tag = 1 + np.arange(nenv * ncand, dtype=dtype).reshape(nenv, ncand)
    return (-tag, tag[:, :, None] + np.arange(3, dtype=dtype),
            tag[:, :, None, None] + np.arange(9, dtype=dtype).reshape(3, 3))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv,empty', [(2, True), (2, False), (129, False)])
def test_reserved_slots(dtype, nenv, empty):
    source = buffers(nenv, 10, dtype)
    expected = [field.copy() for field in source]
    for field, fill in zip(expected, (CONTACT_INACTIVE_DIST, 0, 0), strict=True):
        field[:, 2:8] = fill

    records = []
    for env in range(nenv):
        if empty:
            continue
        # Absolute slots are hand-labelled independently of the scatter table.
        active = [(2, 0, 7), (0, 1, 3)] if env % 2 == 0 else [(2, 0, 7), (1, 2, 6)]
        for prism, offset, slot in active:
            tag = 1000 + 10 * env + slot
            records.append((env, prism, offset, tag))
            expected[0][env, slot] = -tag
            expected[1][env, slot] = tag + np.arange(3)
            expected[2][env, slot] = tag + np.arange(9).reshape(3, 3)
    env, prism, offset, tag = np.array(records, dtype=np.intp).reshape(-1, 4).T
    result = scatter(*source, [(2, 2), (4, 3), (7, 1)], env, prism, offset, -tag,
                     tag[:, None] + np.arange(3), tag[:, None, None] + np.arange(9).reshape(3, 3))
    np.testing.assert_array_equal(result['cand_dist'] < 0, expected[0] < 0)
    for name, want in zip(('cand_dist', 'cand_pos', 'cand_frame'), expected, strict=True):
        np.testing.assert_array_equal(result[name], want, strict=True)


def test_cannot_spill_into_next_prism():
    with pytest.raises(ValueError, match='outside prism'):
        scatter(*buffers(1, 5, np.float64), [(1, 2), (3, 1)], [0], [0], [2], [-1], [[1]*3], [np.eye(3)])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_c_prisms_after_depth_cut(dtype):
    mjm = mujoco.MjModel.from_xml_string('''<mujoco>
      <custom><numeric name="max_contact_points" data="1"/></custom>
      <asset><hfield name="flat" nrow="2" ncol="2" size="1 1 1 .125"/></asset>
      <worldbody><geom type="hfield" hfield="flat"/><body><freejoint/>
        <geom type="box" size=".125 .125 .125"/></body></worldbody></mujoco>''')
    model = loader.put_model(mjm)
    layout = make_contact_layout(model)
    assert (layout.ncand, layout.ncon_max) == (4, 1)
    references = []
    records = []
    for env, (xpos, ypos) in enumerate(((.4, -.4), (-.4, .4), (.037, .037))):
        data = mujoco.MjData(mjm)
        data.qpos[:3] = np.array([xpos, ypos, .1], dtype=dtype)
        mujoco.mj_forward(mjm, data)
        contacts = list(data.contact)
        references.append(contacts)
        assert len(contacts) == (1, 1, 2)[env]
        for contact in reversed(contacts):
            prism = int(contact.pos[0] > contact.pos[1])
            records.append((env, prism, contact))

    envs, prisms, contacts = zip(*records, strict=True)
    fields = scatter(*buffers(3, 4, dtype), [(0, 2), (2, 2)], envs, prisms, np.zeros(4, dtype=int),
                     [con.dist for con in contacts], [con.pos for con in contacts],
                     [con.frame.reshape(3, 3) for con in contacts])
    np.testing.assert_array_equal(fields['cand_dist'] < 0, [[0, 0, 1, 0], [1, 0, 0, 0], [1, 0, 1, 0]])
    result = assemble(layout, make_contact_params(model), pair_hit=np.ones((3, 1), bool), **fields)
    testing.assert_fields(result, dict(ncon=[1, 1, 1], contact_overflow=[0, 0, 1]), 'contact_assemble', dtype=dtype)
    for env, contacts in enumerate(references):
        depths = np.array([con.dist for con in contacts], dtype=dtype)
        winners = np.flatnonzero(depths == depths.min())
        if env == 2:
            assert len(winners) == 2
        if dtype == np.float64:
            winners = winners[:1]
        by_slot = {2 * int(contacts[index].pos[0] > contacts[index].pos[1]): contacts[index] for index in winners}
        slot = result['contact_cand'][env, 0]
        assert slot in by_slot
        contact = by_slot[slot]
        want = dict(contact_geom=contact.geom, contact_dist=contact.dist, contact_pos=contact.pos,
                    contact_frame=contact.frame.reshape(3, 3))
        testing.assert_fields({name: result[name][env, 0] for name in want}, want, 'contact_assemble', dtype=dtype)
