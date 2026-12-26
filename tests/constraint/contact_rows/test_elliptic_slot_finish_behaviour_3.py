import copy

import mujoco
import numpy as np
import pytest

from tests.support.contact.contact_import_env import contact_import_env
from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.constraint.contact_rows.elliptic_slot_finish.reference import elliptic_slot_finish
from neuron_sim.constraint.contact_rows.elliptic_slot_rows import elliptic_slot_rows


def _scene(capacity):
    bodies, pairs = [], []
    for index, dim in enumerate((3, 3, 6, 6, 6)):
        bodies.append(f'<body pos="{index} 0 1"><freejoint/><geom name="b{index}" size=".25" mass="1"/></body>')
        pairs.append(f'<pair geom1="floor" geom2="b{index}" condim="{dim}" margin=".01" '
                     f'friction="1 .6 .3 .2 .1" solref="{.03 + index * .01} .8" '
                     f'solreffriction="{.07 + index * .01} 1" solimp="{.5 + index * .05} .9 .06 .5 2"/>')
    return mujoco.MjModel.from_xml_string(f'''<mujoco><option cone="elliptic" jacobian="dense" impratio="4"/>
      <custom><numeric name="max_contact_points" data="{capacity}"/></custom>
      <default><geom contype="0" conaffinity="0"/></default><worldbody><geom name="floor" type="plane" size="8 2 1"/>
      {''.join(bodies)}</worldbody><contact>{''.join(pairs)}</contact></mujoco>''')


def _assemble(mjm, model, source, data, address, owners):
    valid = data.contact_cand >= 0
    slots = np.flatnonzero(valid[0])
    jac = np.zeros((2, 2, 1, valid.size, model.nv, 3), data.dtype)
    for slot in slots:
        for side, geom in enumerate(data.contact_geom[0, slot]):
            linear, angular = np.empty((2, 3, model.nv))
            mujoco.mj_jac(mjm, source, linear, angular, data.contact_pos[0, slot].astype(np.float64),
                          mjm.geom_bodyid[geom])
            jac[side, :, 0, slot] = linear.T, angular.T
    compact = elliptic_slot_rows(np.full((1, source.nefc, model.nv), np.nan, data.dtype), data.contact_frame,
                                 data.contact_dim, address, valid, *jac[0], *jac[1])
    layout = make_constraint_layout(model)
    data.qvel[0] = source.qvel
    for slot in slots:
        dim = data.contact_dim[0, slot]
        packed = address[0, slot] + np.arange(dim)
        rows = layout.contact_efc_address[slot] + np.arange(dim)
        data.efc_active[0, rows] = True
        data.efc_type[0, rows] = source.efc_type[packed]
        data.efc_id[0, rows] = owners[0, packed]
        data.efc_J[0, rows] = compact[0, packed]
        dist, margin = data.contact_dist[0, slot], data.contact_includemargin[0, slot]
        data.efc_pos[0, rows[0]], data.efc_margin[0, rows[0]] = dist, margin
        data.efc_pos_imp[0, rows] = dist - margin
        weight = model.body_invweight0[model.geom_bodyid[data.contact_geom[0, slot]], 0].sum()
        friction = data.contact_friction[0, slot, :dim - 1]
        data.efc_invweight[0, rows[0]] = weight
        data.efc_invweight[0, rows[1:]] = weight / model.opt.impratio * (friction[0] / friction)**2
    return elliptic_slot_finish(model, data)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('case,heights', [('hole', (1, .231, 1, .224, .243)), ('empty', (1,) * 5),
                                          ('full', (.24,) * 5), ('cutoff', (1, .23, .21, .24, .24))])
def test_import_to_elliptic_rows(dtype, case, heights, monkeypatch):
    from tests.support.mujoco_reference import mjref

    mjm = _scene(2 if case == 'cutoff' else 3)
    if dtype == np.float32:
        mjm = mjref.round_model_f32(mjm)
    source = mujoco.MjData(mjm)
    source.qpos.reshape(-1, 7)[:, 2] = np.asarray(heights, dtype=dtype)
    source.qvel[:] = np.linspace(.13, .91, mjm.nv).astype(dtype) if case != 'full' else 0
    mujoco.mj_forward(mjm, source)
    ref = copy.copy(source)
    model = loader.put_model(mjm).cast(dtype)
    data, address, owners = contact_import_env(model, loader.make_data(model, 1, dtype), source)
    result = _assemble(mjm, model, source, data, address, owners)

    balls = {mjm.geom(f'b{index}').id: index for index in range(5)}
    assert ref.ncon == sum(height < .25 for height in heights)
    selected = set()
    expected_active = np.zeros_like(result.efc_active)
    expected_address = np.full_like(address, -1)
    for record, contact in enumerate(ref.contact):
        ball = balls[contact.geom[1]]
        slot = ball
        packed = contact.efc_address + np.arange(contact.dim)
        np.testing.assert_array_equal(ref.efc_id[packed], record)
        if case == 'cutoff' and ball >= 3:
            tied = np.flatnonzero((ref.contact.dim == 6) & (ref.contact.dist == contact.dist))
            assert len(tied) == 2
            if dtype == np.float32:
                keep = np.array_equal(data.contact_geom[0, 3], contact.geom)
            else:
                keep = record == tied[0]
            if not keep:
                np.testing.assert_array_equal(owners[0, packed], -1)
                continue
            slot = 3
        selected.add(slot)
        expected_address[0, slot] = contact.efc_address
        rows = (3 * min(slot, 2) + 6 * max(slot - 2, 0)) + np.arange(contact.dim)
        expected_active[0, rows] = True
        jac = ref.efc_J.reshape(-1, mjm.nv)[packed]
        if case == 'hole' and ball == 4:
            assert record != slot and not np.any(jac[1:3, 6 * record:6 * record + 6])
            assert np.linalg.matrix_rank(jac[1:3, 6 * ball:6 * ball + 6]) == 2
        np.testing.assert_array_equal(data.contact_geom[0, slot], contact.geom)
        testing.assert_fields({'efc_id': result.efc_id[0, rows], 'efc_J': result.efc_J[0, rows]},
                              {'efc_id': np.full(contact.dim, slot), 'efc_J': jac},
                              'constraint_contact_elliptic', dtype=dtype)
        fields = ('efc_D', 'efc_aref')
        testing.assert_fields({key: getattr(result, key)[0, rows] for key in fields},
                              {key: getattr(ref, key)[packed] for key in fields}, 'constraint_assemble', dtype=dtype)
    assert len(selected) == ref.ncon - (case == 'cutoff')
    np.testing.assert_array_equal(address, expected_address)
    np.testing.assert_array_equal(data.contact_cand >= 0, expected_address >= 0)
    np.testing.assert_array_equal(result.efc_active, expected_active)
