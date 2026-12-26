"""Compare fixed-slot netforce with independent compact MuJoCo solves."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime.layout_contact import make_contact_layout
from tests.support.contact.contact_row_identity import contact_row_identity
from neuron_sim.sensors.contact.contact_netforce_writeback import reference as contact_netforce_writeback
from tests.contact.slots.test_mixed_group_forward_records import _frame

XML = '''<mujoco>
  <option cone="elliptic" gravity="0 0 0"/>
  <default>
    <geom contype="0" conaffinity="0" size=".25"/>
    <joint type="slide" axis="1 0 0"/>
  </default>
  <custom><numeric name="max_contact_points" data="2"/></custom>
  <worldbody>
    <geom name="base" size="1"/>
    <body><joint frictionloss=".5"/><geom name="guard"/></body>
    <body><joint/><geom name="left"/></body>
    <body><joint axis="0 1 0"/><geom name="target" size="1"/></body>
    <body><joint/><geom name="right"/></body>
    <body><joint/><geom name="spare"/></body>
  </worldbody>
  <contact>
    <pair geom1="base" geom2="guard" condim="1"/>
    <pair geom1="left" geom2="target" condim="3"/>
    <pair geom1="target" geom2="right" condim="3"/>
    <pair geom1="base" geom2="spare" condim="3"/>
  </contact>
  <sensor>
    <contact geom1="target" reduce="netforce" data="force"/>
    <contact geom2="target" reduce="netforce" data="force"/>
  </sensor>
</mujoco>'''

TAIL = {
    'add': (1.1, -1.17, 0, -1.04, 1.5),
    'cancel': (1.1, -1.08, 0, 1.08, 1.5),
    'single': (1.1, -1.5, 0, 1.09, 1.03),
    'empty': (1.1, -1.5, 0, 1.5, 1.03),
}


def _batch(mjm, model, data, poses):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    layout = make_contact_layout(model)
    candidate = {key: entries[0][1] for key, entries in layout.candidates.items()}
    sources, records, points = _frame(mjm, model, poses, data.dtype, candidate)
    width = max(source.nefc for source in sources)

    def rows(field):
        return np.stack([np.pad(getattr(src, field), (0, width - src.nefc), constant_values=-1) for src in sources])

    imported, address, owners = contact_row_identity(
        data, layout, 1, 3, points, records, rows('efc_type'), rows('efc_id'))
    refs = [mjref.contacts(mjm, src) for src in sources]
    replay = None
    if data.dtype == np.float32:
        replay = [metrics.replay32_source(mjm, src.geom_xpos, src.geom_xmat, ref)
                  for src, ref in zip(sources, refs, strict=True)]
    match = metrics.match_contacts(mjm, refs, loader.get_data(model, imported), 'contact_assemble',
                                   metrics.Tolerances.load(), np.dtype(data.dtype).name, data.dtype,
                                   params=True, replay=replay)
    assert match.count == sum(src.ncon for src in sources)
    assert all(item.ok for item in match.results), [item.line() for item in match.results if not item.ok]

    static = make_constraint_layout(model).contact_efc_address
    force = np.zeros_like(data.efc_force)
    active = np.zeros_like(data.efc_active)
    for env, source in enumerate(sources):
        source.efc_force[:] = source.efc_force.astype(data.dtype)
        source.contact.frame[:] = source.contact.frame.astype(data.dtype)
        mujoco.mj_sensorAcc(mjm, source)
        if data.dtype == np.float64:
            ranked = sorted((item for item in source.contact if item.dim == 3), key=lambda item: item.dist)
            slots = (imported.contact_cand[env] >= 0) & (imported.contact_dim[env] == 3)
            np.testing.assert_array_equal(address[env, slots], [item.efc_address for item in ranked])
        for slot in np.flatnonzero(imported.contact_cand[env] >= 0):
            start = address[env, slot]
            assert start >= 0 and static[slot] >= 0
            record = source.contact[source.efc_id[start]]
            assert record.efc_address == start and record.dim == imported.contact_dim[env, slot]
            np.testing.assert_array_equal(record.geom, imported.contact_geom[env, slot])
            compact = slice(start, start + record.dim)
            assert np.all(owners[env, compact] == slot)
            dest = slice(static[slot], static[slot] + record.dim)
            force[env, dest] = source.efc_force[compact]
            active[env, dest] = True

    result = contact_netforce_writeback.run(model, imported.replace(efc_force=force, efc_active=active))
    expected = np.stack([src.sensordata for src in sources])
    assert result.sensordata.dtype == data.dtype
    testing.assert_fields({'sensordata': result.sensordata}, {'sensordata': expected}, 'sensor_acc', dtype=data.dtype)
    return result, address, expected


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('case', TAIL)
def test_netforce_tail(monkeypatch, dtype, case):
    from tests.support.mujoco_reference import mjref

    mjm = mujoco.MjModel.from_xml_string(XML)
    if dtype == np.float32:
        mjm = mjref.round_model_f32(mjm)
    model = loader.put_model(mjm).cast(dtype)
    poses = [(1.5, -1.02 - env / 10000, 0, 1.15, 1.5) for env in range(129)]
    before, old_address, original = _batch(mjm, model, loader.make_data(model, 129, dtype), poses)
    prefix = before.sensordata[:-1].copy()
    poses[-1] = TAIL[case]
    after, address, expected = _batch(mjm, model, before, poses)
    single, _, _ = _batch(mjm, model, loader.make_data(model, 1, dtype), poses[-1:])
    testing.assert_fields({'sensordata': after.sensordata[-1:]}, {'sensordata': single.sensordata},
                          'sensor_acc', dtype=dtype)
    np.testing.assert_array_equal(after.sensordata[:-1], prefix)
    np.testing.assert_array_equal(address[:-1], old_address[:-1])
    for other in (expected[0], expected[127], original[-1]):
        assert not np.array_equal(expected[-1, :3], other[:3])
    assert not np.array_equal(address[-1], address[0])
    target = mjm.geom('target').id
    selected = (after.contact_cand[-1] >= 0) & np.any(after.contact_geom[-1] == target, axis=1)
    assert selected.sum() == {'add': 2, 'cancel': 2, 'single': 1, 'empty': 0}[case]
    slots = np.flatnonzero(selected)
    starts = make_constraint_layout(model).contact_efc_address[slots]
    loads = after.efc_force[-1, starts]
    assert np.all(loads > 0)
    if case in ('add', 'cancel'):
        assert set(after.contact_geom[-1, slots, 0]) == {target, mjm.geom('left').id}
    if case == 'add':
        assert abs(expected[-1, 0]) > loads.max()
    elif case == 'single':
        assert expected[-1, 0] != 0
    else:
        testing.assert_fields({'sensordata': after.sensordata[-1:]}, {'sensordata': np.zeros_like(expected[-1:])},
                              'sensor_acc', dtype=dtype)
