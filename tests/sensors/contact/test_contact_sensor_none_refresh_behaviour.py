import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime.layout_contact import make_contact_layout
from tests.support.contact.contact_row_identity import contact_row_identity
from neuron_sim.sensors.core.sensor.static import table
from tests.support.sensors import contact_unreduced_force_writeback
from neuron_sim.sensors.contact.contact_sensor_flip.reference import flip
from neuron_sim.sensors.contact.contact_sensor_none_refresh import refresh
from neuron_sim.contact.slots.fixed_slot_force_span import fixed_slot_force_span
from neuron_sim.contact.slots.sensor_contact_match.reference import match
from neuron_sim.types import SensorType
from tests.contact.slots.test_mixed_group_forward_records import _frame


def _model(dtype):
    from tests.support.mujoco_reference import mjref

    bodies = ''.join(f'<body><joint name="j{idx}" type="slide" axis="{axis}"/>'
                     f'<geom name="ball{idx}" size=".25"/></body>'
                     for idx, axis in enumerate(('1 0 0', '0 1 0', '0 0 1', '-1 0 0', '0 -1 0')))
    pairs = ''.join(f'<pair geom1="{base}" geom2="ball{idx}" condim="{dim}"/>'
                    for idx, (base, dim) in enumerate([('target', 3)] * 2 + [('other', 1)] * 3))
    mjm = mujoco.MjModel.from_xml_string(f'''<mujoco>
      <default><geom contype="0" conaffinity="0"/></default>
      <custom><numeric name="max_contact_points" data="2"/></custom>
      <worldbody><geom name="target" size="1"/><geom name="other" size="1"/>{bodies}</worldbody>
      <contact>{pairs}</contact><sensor><jointvel joint="j0"/>
        <contact name="geometry" geom2="target" data="dist pos normal" reduce="none" num="2"/>
        <contact name="forces" geom1="target" data="force" reduce="none" num="2"/>
      <jointvel joint="j1"/></sensor></mujoco>''')
    return mjref.round_model_f32(mjm) if dtype == np.float32 else mjm


def _import(model, data, layout, sources, packed, candidates):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    mjm = sources[0].model
    width = max(source.nefc for source in sources)
    types = np.full((data.nenv, width), -1, dtype=np.int32)
    records = np.full_like(types, -1)
    for env, source in enumerate(sources):
        types[env, :source.nefc] = source.efc_type
        records[env, :source.nefc] = source.efc_id
    data, address, ids = contact_row_identity(data, layout, 3, 1, candidates, packed, types, records)
    reference = [mjref.contacts(mjm, source) for source in sources]
    replay = None
    if data.dtype == np.float32:
        replay = [metrics.replay32_source(mjm, source.geom_xpos, source.geom_xmat, rows)
                  for source, rows in zip(sources, reference, strict=True)]
    result = metrics.match_contacts(mjm, reference, loader.get_data(model, data), 'contact_assemble',
                                    metrics.Tolerances.load(), np.dtype(data.dtype).name, data.dtype, replay=replay)
    for report in result.results:
        assert report.ok, report.line()

    spans = fixed_slot_force_span(data.contact_dim, address, data.contact_cand >= 0, model.opt.cone)
    static = make_constraint_layout(model).contact_efc_address
    forces = np.zeros_like(data.efc_force)
    active = np.zeros_like(data.efc_active)
    np.testing.assert_array_equal(address >= 0, data.contact_cand >= 0)
    for env, slot in zip(*np.nonzero(address >= 0), strict=True):
        start, stop = spans[env, slot]
        assert np.all(ids[env, start:stop] == slot)
        source = sources[env]
        np.testing.assert_array_equal(source.contact.geom[records[env, start]], data.contact_geom[env, slot])
        dest = slice(static[slot], static[slot] + stop - start)
        forces[env, dest] = source.efc_force[start:stop]
        active[env, dest] = True
    return data.replace(efc_force=forces, efc_active=active)


def _reference(mjm, sources, previous, dtype):
    for env, source in enumerate(sources):
        source.sensordata[:] = previous[env]
        for field in ('dist', 'pos', 'frame', 'friction'):
            values = getattr(source.contact, field)
            values[:] = values.astype(dtype)
        source.efc_force[:] = source.efc_force.astype(dtype)
        mujoco.mj_sensorPos(mjm, source)
        mujoco.mj_sensorAcc(mjm, source)
    return np.stack([source.sensordata for source in sources])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('counts', [(2, 1), (1, 0), (0, 2)], ids=['full-one', 'one-zero', 'zero-full'])
def test_contact_refresh(monkeypatch, dtype, counts):
    mjm = _model(dtype)
    model = loader.put_model(mjm).cast(dtype)
    layout = make_contact_layout(model)
    candidate = {key: start for key, ((_, start, width),) in layout.candidates.items() if width == 1}
    sensors = table(model, (SensorType.CONTACT,))
    geometry = mjm.sensor('geometry').id
    start, middle, stop = mjm.sensor_adr[1:]
    data = loader.make_data(model, 129, dtype)
    data.sensordata[:] = 1 + np.arange(data.sensordata.size, dtype=dtype).reshape(data.sensordata.shape)
    expected = data.sensordata.copy()
    prefix = [(1.07 + env / 10000, 1.5 if env % 2 == 0 else 1.16) for env in range(128)]
    tail = [(1.5, 1.5), (1.5, 1.13), (1.04, 1.13)]
    for step, count in enumerate(counts):
        poses = [(*pose, 1.11, 1.11, 1.5) for pose in [*prefix, tail[count]]]
        sources, packed, candidates = _frame(mjm, model, poses, dtype, candidate)
        previous = data.sensordata
        previous.setflags(write=False)
        data = _import(model, data, layout, sources, packed, candidates)
        expected = _reference(mjm, sources, expected, dtype)
        matched = match(sensors, data.contact_geom, data.contact_cand >= 0)
        assert matched[-1, 0].sum() == count
        reverse = flip(sensors, data.contact_geom, matched)
        data = refresh(model, data, geometry, matched[:, 0], flip=reverse[:, 0])
        np.testing.assert_array_equal(data.sensordata[:, :start], previous[:, :start])
        np.testing.assert_array_equal(data.sensordata[:, middle:], previous[:, middle:])
        position = data.sensordata
        position.setflags(write=False)
        data = contact_unreduced_force_writeback.run(model, data)
        np.testing.assert_array_equal(data.sensordata[:, :middle], position[:, :middle])
        np.testing.assert_array_equal(data.sensordata[:, stop:], previous[:, stop:])
        for interval, segment in ((slice(start, middle), 'sensor_pos'), (slice(middle, stop), 'sensor_acc')):
            actual = data.sensordata[:, interval]
            want = expected[:, interval]
            testing.assert_fields({'sensordata': actual}, {'sensordata': want}, segment, dtype=dtype)
            assert np.all(want[-1].reshape(2, -1)[:count, 0] != 0)
            np.testing.assert_array_equal(actual[-1].reshape(2, -1)[count:], 0)
        if step:
            np.testing.assert_array_equal(data.sensordata[:-1], previous[:-1])
