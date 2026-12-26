"""Track solved contact pulls through mixed-group truncation and slot reuse."""

import copy

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.contact.core.contact_params import make_contact_params
from neuron_sim.contact.slots.capped_contact_import.reference import capped_contact_import
from neuron_sim.contact.core.contact_force import contact_force
from neuron_sim.contact.hfield.contact_group_slot_map import contact_group_slot_map
from neuron_sim.rigid.core.postconstraint_adhesion import postconstraint_adhesion
from neuron_sim.solver.postconstraint.postconstraint_contact_wrench.reference import postconstraint_contact_wrench
from neuron_sim.contact.slots.uncapped_contact_import import uncapped_contact_import
from tests.contact.hfield.test_contact_group_slot_map import _group
from tests.contact.slots.test_capped_contact_import import FIELDS
from tests.rigid.core.test_postconstraint_multi_adhesion import _compare, _reference
from tests.contact.slots.test_mixed_group_forward_records import _frame


def _scene(cone, fixed, capped):
    positions = ('1.1875 0 0', '0 1.1875 0', '0 -1.1875 0', '-1.1875 0 0', '0 0 1.1875')
    walls = ''.join(f'<geom name="wall{index}" pos="{pos}" size="1"/>' for index, pos in enumerate(positions))
    pairs = ''.join(f'<pair geom1="wall{index}" geom2="tip" condim="{dim}" gap="{.125 if index == 0 else 0}"/>'
                    for index, dim in enumerate((fixed, capped, capped, fixed, capped)))
    return mujoco.MjModel.from_xml_string(f'''<mujoco><option cone="{cone}"/>
      <custom><numeric name="max_contact_points" data="2"/></custom>
      <default><geom contype="0" conaffinity="0"/></default><worldbody>{walls}
      <body name="pad"><freejoint/><inertial mass="2" diaginertia="1 1 1" pos=".5 -.25 .125"/>
      <geom name="tip" size=".25"/></body></worldbody><contact>{pairs}</contact></mujoco>''')


def _owners(scene, contact, fixed, layout, data, env):
    fixed_slots = np.flatnonzero(layout.contact_dim == fixed)
    capped_slots = np.flatnonzero(layout.contact_dim != fixed)
    assert len(fixed_slots) == len(capped_slots) == 2
    owners = np.full(layout.ncon_max, -1)
    fixed_pairs = scene.pair_geom1[scene.pair_dim == fixed].tolist()
    for row in np.flatnonzero(contact.dim == fixed):
        owners[fixed_slots[fixed_pairs.index(contact.geom[row, 0])]] = row
    rows = np.flatnonzero(contact.dim != fixed)
    ranked = rows[np.argsort(contact.dist[rows], kind='stable')]
    for slot, row in zip(capped_slots, ranked, strict=False):
        if data.dtype == np.float32:
            band = 16 * np.finfo(np.float32).eps * abs(contact.dist[row])
            legal = rows[np.abs(contact.dist[rows] - contact.dist[row]) <= band]
            row, = legal[np.all(contact.geom[legal] == data.contact_geom[env, slot], axis=1)]
        owners[slot] = row
    kept = owners[owners >= 0]
    assert len(np.unique(kept)) == len(kept)
    return owners


def _exchange(adhesion, sources, to_record):
    adhesion.fill(0)
    for env, source in enumerate(sources):
        live = to_record[env] >= 0
        adhesion[env, live] = source.contact.adhesion[to_record[env, live]]


def _check_forces(scene, model, data, sources, address, adhesion, retained):
    from tests.support.mujoco_reference import metrics

    starts = make_constraint_layout(model).contact_efc_address
    data.efc_active.fill(False)
    data.efc_force.fill(np.nan)
    expected = []
    for env, (source, (slots, rows)) in enumerate(zip(sources, retained, strict=True)):
        snapshot = copy.copy(source)
        snapshot.contact.efc_address[~np.isin(np.arange(source.ncon), rows)] = -1
        expected.append(_reference(scene, snapshot))
        data.subtree_com[env] = source.subtree_com
        for slot, row in zip(slots, rows, strict=True):
            indices = np.flatnonzero(source.efc_id == row)
            if address[env, slot] < 0:
                assert not indices.size and source.contact[row].exclude and adhesion[env, slot] > 0
                continue
            assert indices[0] == address[env, slot]
            target = starts[slot] + np.arange(indices.size)
            data.efc_active[env, target] = True
            data.efc_force[env, target] = source.efc_force[indices]

    local = contact_force(model, data)
    assert local.dtype == data.dtype
    np.testing.assert_array_equal(local[address < 0], 0)
    local[..., 0] -= np.where(address >= 0, adhesion, 0)
    for env, (source, (slots, rows)) in enumerate(zip(sources, retained, strict=True)):
        result = metrics.check_contact_force(scene, source, local[env, slots], data.dtype.name, ids=rows)
        assert result.ok, result.line()
        for slot, row in zip(slots, rows, strict=True):
            isolated = np.zeros_like(local)
            isolated[env, slot] = local[env, slot]
            contribution = postconstraint_contact_wrench(model, data, isolated)
            _compare(contribution[env], _reference(scene, source, row), data.dtype)
    total = np.stack(expected)
    actual = postconstraint_adhesion(model, data, adhesion)
    _compare(actual, total, data.dtype)
    np.testing.assert_array_equal(actual, postconstraint_contact_wrench(model, data, local))
    return actual, total


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('cone', ['elliptic', 'pyramidal'])
@pytest.mark.parametrize('fixed,capped', [(1, 3), (3, 1)])
@pytest.mark.parametrize('nenv', [1, 2])
def test_adhesion_exchange(monkeypatch, dtype, cone, fixed, capped, nenv):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    scene = _scene(cone, fixed, capped)
    if dtype == np.float32:
        scene = mjref.round_model_f32(scene)
    model = loader.put_model(scene).cast(dtype)
    layout = make_contact_layout(model)
    candidate = {key: entries[0][1] for key, entries in layout.candidates.items()}
    cap = np.flatnonzero(layout.contact_dim == capped)
    params = make_contact_params(model)
    table = metrics.Tolerances.load()
    data = loader.make_data(model, nenv, dtype)
    adhesion = np.full_like(data.contact_dist, np.nan)
    poses = [(.125, 0, .0625), (-.125, -.03125, 0), (-.21875, .03125, 0), (3, 3, 3)]
    for step, pose in enumerate(poses):
        batch = [(*xyz, 1, 0, 0, 0) for xyz in (pose, poses[0])[:nenv]]
        sources, packed, points = _frame(scene, model, batch, dtype, candidate)
        for env, source in enumerate(sources):
            source.contact.adhesion[:] = (source.contact.geom[:, 0] + 1) * 512 + env * 64
            for field in (source.efc_force, source.subtree_com, source.contact.frame, source.contact.pos,
                          source.contact.friction):
                field[:] = field.astype(dtype)
        points['active'] = points['dist'] < params.margin + params.gap
        detected = [records | {'active': np.ones(len(records['dim']), bool)} for records in packed]
        before = data
        data, address = uncapped_contact_import(data, layout, fixed, points, detected)
        data, address = capped_contact_import(data, packed, cap[0], len(cap), capped, address)
        groups = [_group(layout, sources, data, dim, fixed) for dim in (fixed, capped)]
        to_record, to_slot = contact_group_slot_map([src.ncon for src in sources], layout.ncon_max, groups)
        previous = adhesion.copy()
        _exchange(adhesion, sources, to_record)
        retained, records, replay = [], [], []
        for env, source in enumerate(sources):
            contact = source.contact
            owners = _owners(scene, contact, fixed, layout, data, env)
            slots = np.flatnonzero(owners >= 0)
            rows = owners[slots]
            retained.append((slots, rows))
            inverse = np.full(to_slot.shape[1], -1)
            inverse[rows] = slots
            np.testing.assert_array_equal(to_record[env], owners)
            np.testing.assert_array_equal(to_slot[env], inverse)
            np.testing.assert_array_equal(data.contact_cand[env] >= 0, owners >= 0)
            np.testing.assert_array_equal(address[env, owners < 0], -1)
            np.testing.assert_array_equal(adhesion[env, owners < 0], 0)
            np.testing.assert_array_equal(adhesion[env, to_slot[env, rows]], contact.adhesion[rows])
            np.testing.assert_array_equal(address[env, slots], contact.efc_address[rows])
            actual = {'contact_' + name: getattr(data, 'contact_' + name)[env, slots] for name in FIELDS}
            expected = {'contact_' + name: packed[env][name][rows] for name in FIELDS}
            expected['contact_frame'] = expected['contact_frame'].reshape(-1, 3, 3)
            testing.assert_fields(actual, expected, 'narrowphase_sphere_sphere', dtype=dtype)
            kept = {name: values[rows] for name, values in packed[env].items()}
            records.append(kept)
            if dtype == np.float32:
                replay.append(metrics.replay32_source(scene, source.geom_xpos, source.geom_xmat, kept))
        match = metrics.match_contacts(scene, records, loader.get_data(model, data), 'contact_assemble', table,
                                       data.dtype.name, dtype, params=True, replay=replay or None)
        for result in match.results:
            assert result.ok, result.line()
        assert match.count == np.count_nonzero(address >= 0)
        actual_total, total = _check_forces(scene, model, data, sources, address, adhesion, retained)
        assert data.ncon[0] == (3, 4, 3, 0)[step]
        if step < 3:
            assert sources[0].ncon == data.ncon[0] + 1
        if step == 0:
            first = sources[0].contact
            deepest, cutoff, alternate = np.sort(first.dist[first.dim == capped])
            assert deepest < cutoff == alternate
        if step == 1:
            assert np.count_nonzero((address[0] < 0) & (to_record[0] >= 0)) == 1
            slot = cap[0]
            assert not np.array_equal(before.contact_geom[0, slot], data.contact_geom[0, slot])
            for stale in (False, True):
                corrupted = adhesion.copy()
                if stale:
                    corrupted[0, slot] = previous[0, slot]
                else:
                    corrupted[0, cap] = adhesion[0, cap[::-1]]
                bad = postconstraint_adhesion(model, data, corrupted)
                wrong = copy.copy(sources[0])
                slots, rows = retained[0]
                wrong.contact.efc_address[~np.isin(np.arange(wrong.ncon), rows)] = -1
                wrong.contact.adhesion[rows] = corrupted[0, slots]
                delta = bad[0] - actual_total[0]
                expected_delta = _reference(scene, wrong) - total[0]
                _compare(delta, expected_delta, dtype)
                body = scene.body('pad').id
                for part in (slice(3), slice(3, 6)):
                    assert delta[body, part] @ expected_delta[body, part] > 0
