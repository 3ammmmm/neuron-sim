from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.contact.slots.single_candidate_slot_map import single_candidate_slot_map
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.contact.core.contact_assemble import reference as contact_assemble
from neuron_sim.contact.slots.capped_slot_source import capped_slot_source
from neuron_sim.contact.hfield.contact_group_slot_map import contact_group_slot_map
from neuron_sim.types import ConstraintType
from tests.scenarios.test_contact_slot_row_owner import contact_row_owners
from tests.support.contact.contact_row_id_exchange import contact_row_id_exchange


def _scene(fixed, capped, dtype):
    dims = [fixed, capped, capped, fixed, capped]
    bodies = ''.join(f'<body pos="{index} 0 0"><joint/><geom name="s{index}"/></body>' for index in range(5))
    pairs = ''.join(f'<pair geom1="floor" geom2="s{index}" condim="{dim}"/>' for index, dim in enumerate(dims))
    mjm = mujoco.MjModel.from_xml_string(f'''<mujoco><default><geom size=".125" contype="0" conaffinity="0"/>
        <joint type="slide" axis="0 0 1"/></default><custom><numeric name="max_contact_points" data="2"/></custom>
        <worldbody><geom name="floor" type="plane" size="5 5 .125"/>{bodies}</worldbody>
        <contact>{pairs}</contact></mujoco>''')
    sources = []
    for pose in ([.5, .03, .10, .08, .06], [.08, .09, .03, .5, .09], [.5] * 5, [.04, .07, .01, .08, .06]):
        source = mujoco.MjData(mjm)
        source.qpos[:] = np.asarray(pose, dtype=dtype)
        mujoco.mj_kinematics(mjm, source)
        source.geom_xpos[:] = source.geom_xpos.astype(dtype)
        source.geom_xmat[:] = source.geom_xmat.astype(dtype)
        mujoco.mj_collision(mjm, source)
        sources.append(source)
    model = loader.put_model(mjm)
    data = loader.make_data(model, len(sources), dtype).replace(
        geom_xpos=np.array([source.geom_xpos for source in sources], dtype=dtype),
        geom_xmat=np.array([source.geom_xmat.reshape(-1, 3, 3) for source in sources], dtype=dtype))
    return make_contact_layout(model), sources, contact_assemble.run(model, data)


def _group(layout, sources, result, dim, fixed):
    slots = np.flatnonzero(layout.contact_dim == dim)
    original = [np.flatnonzero(source.contact.dim == dim) for source in sources]
    counts = np.array([len(rows) for rows in original])
    local_to_record = np.full((len(sources), counts.max()), -1, dtype=np.int32)
    geom = np.full((*local_to_record.shape, 2), -1, dtype=np.int32)
    slot_to_local = np.full((len(sources), len(slots)), -1, dtype=np.int32)
    for env, (source, rows) in enumerate(zip(sources, original, strict=True)):
        local_to_record[env, :len(rows)] = rows
        if dim == fixed:
            geom[env, :len(rows)] = source.contact.geom[rows]
        else:
            retained = capped_slot_source(result, env, slots, source.contact)
            active = retained >= 0
            slot_to_local[env, active] = np.searchsorted(rows, retained[active])
    if dim == fixed:
        _, inverse = single_candidate_slot_map(layout, dim, geom, counts)
        slot_to_local = inverse[:, slots]
    return slots[0], slot_to_local, local_to_record


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize(('fixed', 'capped'), [(1, 3), (3, 1)], ids=['fixed-first', 'capped-first'])
def test_mixed_group_maps(fixed, capped, dtype):
    layout, sources, result = _scene(fixed, capped, dtype)
    groups = [_group(layout, sources, result, dim, fixed) for dim in sorted((fixed, capped))]
    ncon = [source.ncon for source in sources]
    assert ncon == [4, 4, 0, 5]
    slot_to_record, record_to_slot = contact_group_slot_map(ncon, layout.ncon_max, groups)
    assert slot_to_record.shape == (4, 4) and record_to_slot.shape == (4, 5)
    for env, source in enumerate(sources):
        contact = source.contact
        by_geom = {tuple(pair): row for row, pair in enumerate(contact.geom)}
        expected = np.full(layout.ncon_max, -1)
        reverse = np.full(max(ncon), -1)
        for slot in np.flatnonzero(result.contact_cand[env] >= 0):
            row = by_geom[tuple(result.contact_geom[env, slot])]
            assert contact.dim[row] == layout.contact_dim[slot] and reverse[row] == -1
            expected[slot] = row
            reverse[row] = slot
        if env < 2:
            fixed_rows = expected[layout.contact_dim == fixed]
            assert fixed_rows[env] == -1 and fixed_rows[1 - env] >= 0
            rows = np.flatnonzero(contact.dim == capped)
            ranked = rows[np.argsort(contact.dist[rows], kind='stable')]
            selected = expected[layout.contact_dim == capped]
            assert len(ranked) == 3 and len(selected) == 2
            if env == 1 and dtype == np.float32:
                assert contact.dist[ranked[1]] == contact.dist[ranked[2]]
                assert selected[0] == ranked[0] and selected[1] in ranked[1:]
            else:
                np.testing.assert_array_equal(selected, ranked[:2])
        np.testing.assert_array_equal(slot_to_record[env], expected)
        np.testing.assert_array_equal(record_to_slot[env], reverse)
        active = np.flatnonzero(expected >= 0)
        np.testing.assert_array_equal(record_to_slot[env, slot_to_record[env, active]], active)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_c_row_identity(dtype):
    """The group maps send C constraint row ids to the slots that own them, and back again."""
    balls = ''.join(f'<body pos="{slot} 0 .125"><joint type="slide" axis="0 0 1"/>'
                    f'<geom name="ball{slot}" type="sphere" size=".25" contype="0" conaffinity="1"/></body>'
                    for slot in range(4))
    mjm = mujoco.MjModel.from_xml_string(f'<mujoco><worldbody><geom name="floor" type="plane" size="4 4 1" '
                                         f'contype="1" conaffinity="0"/>{balls}</worldbody></mujoco>')
    candidates = [SimpleNamespace(slot=slot, geom=(mjm.geom('floor').id, mjm.geom(f'ball{slot}').id))
                  for slot in range(4)]
    sources = [mujoco.MjData(mjm) for _ in range(2)]
    for hole, source in enumerate(sources, start=1):
        source.qpos[hole] = dtype(.51)
        mujoco.mj_forward(mjm, source)
    layout = make_contact_layout(loader.put_model(mjm))
    ncon = np.array([source.ncon for source in sources])
    geom = np.stack([source.contact.geom for source in sources])
    _, slot_to_local = single_candidate_slot_map(layout, 3, geom, ncon)
    local_to_record = np.broadcast_to(np.arange(geom.shape[1]), geom.shape[:2])
    groups = [(0, slot_to_local, local_to_record)]
    slot_to_record, record_to_slot = contact_group_slot_map(ncon, layout.ncon_max, groups)

    c_ids = np.stack([source.efc_id for source in sources])
    slots = np.array([[slot for slot, _, _ in contact_row_owners(source, candidates)]
                      for source in sources], dtype=c_ids.dtype)
    assert not np.array_equal(slots[0, c_ids[0] == 1], slots[1, c_ids[1] == 1])
    assert all(np.any(np.diff(np.unique(env)) > 1) for env in slots)
    assert all(np.count_nonzero(env == slot) > 1 for env in slots for slot in np.unique(env))

    types = np.insert(np.stack([source.efc_type for source in sources]), 1, ConstraintType.EQUALITY, axis=1)
    c_ids = np.insert(c_ids, 1, 1, axis=1)
    slots = np.insert(slots, 1, 1, axis=1)
    fixed_ids = contact_row_id_exchange(types, c_ids, record_to_slot)
    np.testing.assert_array_equal(fixed_ids, slots, strict=True)
    restored = contact_row_id_exchange(types, fixed_ids, slot_to_record)
    np.testing.assert_array_equal(restored, c_ids, strict=True)
    np.testing.assert_array_equal(np.delete(restored, 1, axis=1), np.stack([source.efc_id for source in sources]))
