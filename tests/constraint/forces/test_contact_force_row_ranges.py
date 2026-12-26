"""Fixed-slot contact force row ranges in the NKI simulator and as a trn2 compiled program.
"""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime.loader import put_model
from neuron_sim.contact.slots.fixed_slot_force_span import fixed_slot_force_span
from neuron_sim.types import ConeType
from tests.constraint.core.test_efc_jac import compile_program


def make_model(cone):
    bodies = ''.join(f'<body pos="{slot} 0 1"><joint frictionloss="1"/><geom name="s{slot}"/></body>'
                     for slot in range(3))
    pairs = ''.join(f'<pair geom1="floor" geom2="s{slot}" condim="6"/>' for slot in range(3))
    return mujoco.MjModel.from_xml_string(f'''<mujoco><option cone="{cone}"/>
        <default><geom size=".25" contype="0" conaffinity="0"/></default>
        <worldbody><geom name="floor" type="plane" size="4 4 .25"/>{bodies}</worldbody>
        <contact>{pairs}</contact></mujoco>''')


def assemble(mjm, contacts, width):
    data = mujoco.MjData(mjm)
    mujoco.mj_kinematics(mjm, data)
    mujoco.mj_comPos(mjm, data)
    for slot, dim in contacts:
        contact = mujoco.MjContact()
        contact.geom[:] = [mjm.geom('floor').id, mjm.geom(f's{slot}').id]
        contact.flex[:] = contact.elem[:] = contact.vert[:] = -1
        contact.dim, contact.dist = dim, -.125
        contact.frame[:] = [0, 0, 1, 1, 0, 0, 0, 1, 0]
        contact.friction[:] = 1
        assert mujoco.mj_addContact(mjm, data, contact) == 0
    mujoco.mj_makeConstraint(mjm, data)
    records = np.tile(np.array([-1, 3, 6], np.int32), (3, 1))
    rows = np.full((3, width), -1, np.int32)
    is_contact = data.efc_type >= int(mujoco.mjtConstraint.mjCNSTR_CONTACT_FRICTIONLESS)
    for compact, (slot, _) in enumerate(contacts):
        contact = data.contact[compact]
        owned = np.flatnonzero(is_contact & (data.efc_id == compact))
        assert 0 < len(owned) <= width
        records[slot] = slot, contact.efc_address, contact.dim
        rows[slot, :len(owned)] = owned
    return records, rows


@pytest.mark.simulator
@pytest.mark.parametrize('compiled', [False, pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('cone', ['pyramidal', 'elliptic'])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_same_frame(nenv, cone, compiled, tmp_path):
    from neuron_sim.constraint.forces import contact_force_row_ranges as device
    from tests.support import kernel_contract_checks as _testing

    mjm = make_model(cone)
    model = put_model(mjm).cast(np.float32)
    width = 10 if model.opt.cone == ConeType.PYRAMIDAL else 6
    group = (nenv + 127) // 128
    kernel = device.build(model, group)
    scenes = [assemble(mjm, contacts, width) for contacts in (
        [(2, 6), (0, 3)], [(2, 3), (0, 6)], [(0, 1), (1, 4), (2, 3)], [])]
    records, rows = (field.copy() for field in scenes[2])
    records[0, 1] = -1
    rows[0] = -1
    records[1, 1] += 2**24 + 1
    rows[1, rows[1] >= 0] += 2**24 + 1
    scenes.append((records, rows))
    scene_ids = np.full(128 * group, 3)
    scene_ids[:nenv] = np.arange(nenv) % len(scenes)
    if nenv > 128:
        scene_ids[128] = 1
    records, expected = (np.stack(field)[scene_ids] for field in zip(*scenes, strict=True))
    candidate, address, dim = records.transpose(2, 0, 1)
    spans = fixed_slot_force_span(dim, address, candidate >= 0, model.opt.cone)
    indices = spans[..., :1] + np.arange(width, dtype=np.int32)
    live = (spans[..., :1] >= 0) & (indices < spans[..., 1:])
    np.testing.assert_array_equal(np.where(live, indices, -1), expected, strict=True)
    args = [np.ascontiguousarray(col).reshape(kernel.shapes[index])
            for index, col in enumerate((candidate, address, dim))]
    if compiled:
        actual, _, _ = compile_program(kernel, args, tmp_path)
    else:
        with _testing.simulator_only():
            actual = kernel.simulate_batch(*args)
    for tile, reference in zip(actual, (expected, live.astype(np.int32)), strict=True):
        np.testing.assert_array_equal(tile, reference.reshape(128, group, 3, width), strict=True)
