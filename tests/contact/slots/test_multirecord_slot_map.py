import mujoco
import numpy as np
import pytest

from neuron_sim.contact.core.contact_assemble import reference as contact_assemble
from neuron_sim.contact.core.contact_params import make_contact_params
from neuron_sim.contact.slots.multirecord_slot_map import multirecord_slot_map
from neuron_sim.runtime import loader
from neuron_sim.runtime.layout_contact import make_contact_layout
from tests.support import fixtures as testing

MODEL = '''<mujoco><default><geom contype="0" conaffinity="0"/></default><worldbody>
  <geom name="floor" type="plane" size="4 4 .1"/>
  <body pos="-2 0 .15"><joint axis="0 0 1" type="slide"/><geom name="left" size=".25"/></body>
  <body pos="-1 0 .15"><joint axis="0 0 1" type="slide"/><geom name="middle" size=".25"/></body>
  <body pos="1 0 .15"><joint axis="0 0 1" type="slide"/><geom name="right" size=".25"/></body>
  <body><freejoint/><geom name="cap" type="capsule" size=".06 .10"/></body>
  <geom name="box" type="box" pos="0 0 2" size=".09 .07 .05"/></worldbody><contact>
  <pair geom1="floor" geom2="left"/><pair geom1="floor" geom2="middle" condim="1"/>
  <pair geom1="floor" geom2="right"/><pair geom1="cap" geom2="box"/></contact></mujoco>'''
FIELDS = ('pos', 'dist', 'frame')
SEGMENT = 'narrowphase_capsule_box'


def _scene(dtype, poses, tied):
    from tests.support.mujoco_reference import mjref

    mjm = mujoco.MjModel.from_xml_string(MODEL)
    if dtype == np.float32:
        mjm = mjref.round_model_f32(mjm)
    model = loader.put_model(mjm)
    data = loader.make_data(model, len(poses), dtype)
    contacts = []
    for env, (left, right, lift) in enumerate(poses):
        source = mujoco.MjData(mjm)
        source.qpos[:3] = left, 0., right
        source.qpos[3:] = [.10, .08, 2.16, 1, 0, 0, 0] if tied else [.035, 0, 2.10, .5, .5, .5, .5]
        source.qpos[5] += lift
        source.qpos[:] = source.qpos.astype(dtype)
        mujoco.mj_kinematics(mjm, source)
        source.geom_xpos[:] = source.geom_xpos.astype(dtype)
        source.geom_xmat[:] = source.geom_xmat.astype(dtype)
        data.geom_xpos[env] = source.geom_xpos
        data.geom_xmat[env] = source.geom_xmat.reshape(-1, 3, 3)
        mujoco.mj_collision(mjm, source)
        contacts.append(mjref.contacts(mjm, source))
    return mjm, model, contact_assemble.run(model, data), contacts


@pytest.mark.parametrize(('dtype', 'tied'), [(np.float64, False), (np.float32, False), (np.float32, True)])
@pytest.mark.parametrize('poses', [[(.5, 0, 0), (0, .5, 0)], [(0, 0, 0)], [(.5, .5, 1)]],
                         ids=['exchange', 'full', 'empty'])
def test_slot_map(dtype, tied, poses):
    from tests.support.mujoco_reference import metrics

    mjm, model, data, sources = _scene(dtype, poses, tied)
    layout = make_contact_layout(model)
    params = make_contact_params(model.cast(dtype))
    group = np.flatnonzero(params.dim == 3)
    group_slots = np.flatnonzero(layout.contact_dim == 3)
    cap = mjm.geom('cap').id
    for env, source in enumerate(sources):
        left, right, lift = poses[env]
        records = source if env % 2 else {name: values[::-1] for name, values in source.items()}
        points = records['pos'][records['geom'][:, 0] == cap]
        assert len(points) == (0 if lift else 2)
        if not lift:
            assert np.array_equal(*points) == tied
        candidates = {name: getattr(data, 'cand_' + name)[env] for name in FIELDS}
        candidates['active'] = candidates['dist'] < params.includemargin
        to_slot, to_row = multirecord_slot_map(layout, 3, candidates, records)
        assert to_slot.shape == records['dim'].shape and to_row.shape == layout.contact_dim.shape

        rows = np.flatnonzero(records['dim'] == 3)
        expected_slots = group_slots[np.array([not left, not right, not lift, not lift])]
        np.testing.assert_array_equal(np.sort(to_slot[rows]), expected_slots)
        np.testing.assert_array_equal(to_slot[records['dim'] != 3], -1)
        np.testing.assert_array_equal(np.flatnonzero(to_row != -1), expected_slots)
        np.testing.assert_array_equal(to_row[to_slot[rows]], rows)

        by_slot = group[np.searchsorted(group_slots, to_slot[rows])]
        got = {'contact_' + name: candidates[name][by_slot] for name in FIELDS}
        want = {'contact_' + name: records[name][rows].reshape(got['contact_' + name].shape) for name in FIELDS}
        got['contact_geom'], want['contact_geom'] = params.geom[by_slot], records['geom'][rows]
        testing.assert_fields(got, want, SEGMENT, dtype=dtype)

        assembled = {name: getattr(data, name)[env:env + 1] for name in
                     ('contact_geom', 'contact_includemargin', 'contact_pos', 'contact_dist', 'contact_frame')}
        match = metrics.match_contacts(mjm, [records], assembled, SEGMENT, metrics.Tolerances.load(),
                                       np.dtype(dtype).name, dtype, pointwise=True)
        assert all(check.ok for check in match.results), [check.line() for check in match.results if not check.ok]
        for slot in expected_slots:
            reference = match.slot_to_mj[0][slot]
            if not tied or records['geom'][reference, 0] != cap:
                assert to_row[slot] == reference
