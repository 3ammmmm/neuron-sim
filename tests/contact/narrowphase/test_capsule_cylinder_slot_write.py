"""Compare pair-local writes to narrowphase_capsule_cylinder.candidates with the same precomputed query records."""

from itertools import permutations

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST, make_contact_layout
from neuron_sim.contact.narrowphase.narrowphase_capsule_cylinder import reference as narrowphase_capsule_cylinder
from neuron_sim.contact.narrowphase.narrowphase_sdf import reference as narrowphase_sdf
from neuron_sim.contact.narrowphase.capsule_cylinder_slot_write import write_slots
from tests.runtime.test_narrowphase_capsule_cylinder_slot import _inputs

_FIELDS = ('cand_dist', 'cand_pos', 'cand_frame')
_SEGMENT = 'narrowphase_capsule_cylinder'


def _scene():
    return mujoco.MjModel.from_xml_string('''<mujoco>
      <option><flag nativeccd="disable" multiccd="enable"/></option>
      <default><geom contype="0" conaffinity="0"/></default><worldbody>
        <geom name="floor" type="plane" size="1 1 .1" pos="0 0 -4"/>
        <geom name="cyl" type="cylinder" size=".3 .4"/>
        <geom name="other" type="cylinder" size=".3 .4" pos="2 0 0"/>
        <body><freejoint/><geom name="cap" type="capsule" size=".1 .2"/></body>
      </worldbody><contact><pair geom1="floor" geom2="cap"/><pair geom1="cap" geom2="cyl" margin=".01" gap=".005"/>
        <pair geom1="cyl" geom2="other"/></contact></mujoco>''')


def _seed(model, data):
    before, family, after = make_contact_layout(model).families
    assert family.name == 'capsule_cylinder' and family.slots.stop - family.slots.start == 5
    assert before.slots.stop == family.slots.start > 0 and family.slots.stop == after.slots.start
    for name in _FIELDS:
        field = getattr(data, name)
        field[:] = -1 - np.arange(field.size).reshape(field.shape)
    return family.slots


def _records(valid, dtype, offset):
    def values(tail):
        shape = valid.shape + tail
        field = (offset + np.arange(np.prod(shape), dtype=dtype)).reshape(shape)
        field[~valid] = np.nan
        return field

    return valid, values(()), values((3,)), values((3, 3))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('mask,nenv', [([], 1), ([False, True], 1), ([True, False, True, False, True], 3)],
                         ids=['empty', 'single', 'holes'])
def test_rewrite_pair(monkeypatch, dtype, mask, nenv):
    model = loader.put_model(_scene())
    data = loader.make_data(model, nenv, dtype)
    slots = _seed(model, data)
    buffers = {name: getattr(data, name) for name in _FIELDS}
    original = {name: values.copy() for name, values in buffers.items()}
    reduced = np.stack([np.roll(np.array(mask, dtype=bool), env) for env in range(nenv)])
    for epoch, valid in enumerate((np.ones((nenv, 5), dtype=bool), reduced)):
        records = _records(valid, dtype, 100 * (epoch + 1))
        monkeypatch.setattr(narrowphase_sdf, 'capsule_cylinder_contacts', lambda *_, result=records, **__: result)
        reference = narrowphase_capsule_cylinder.candidates(model, data)
        write_slots(slots.start, *records, **buffers)
        occupied = np.zeros((nenv, 5), dtype=bool)
        occupied[:, :valid.shape[1]] = valid
        np.testing.assert_array_equal(data.cand_dist[:, slots] != CONTACT_INACTIVE_DIST, occupied)
        for name, values in buffers.items():
            actual = values[:, slots]
            want = getattr(reference, name)[:, slots]
            testing.assert_fields({name: actual}, {name: want}, _SEGMENT, dtype=dtype)
            np.testing.assert_array_equal(actual[~occupied], CONTACT_INACTIVE_DIST if name == 'cand_dist' else 0)
            np.testing.assert_array_equal(values[:, :slots.start], original[name][:, :slots.start])
            np.testing.assert_array_equal(values[:, slots.stop:], original[name][:, slots.stop:])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_legacy_query(monkeypatch, dtype):
    poses = [(0, height, (1, 0, 0, 0)) for height in (.82, .713, .705)]
    model, data, refs = _inputs(_scene(), poses, dtype)
    slots = _seed(model, data)
    query = narrowphase_sdf.capsule_cylinder_contacts
    queries = []

    def capture(*args, **kwargs):
        records = query(*args, **kwargs)
        queries.append(records)
        return records

    monkeypatch.setattr(narrowphase_sdf, 'capsule_cylinder_contacts', capture)
    reference = narrowphase_capsule_cylinder.candidates(model, data)
    records, = queries
    buffers = {name: getattr(data, name) for name in _FIELDS}
    write_slots(slots.start, *records, **buffers)
    for name, values in buffers.items():
        np.testing.assert_array_equal(values, getattr(reference, name))
    assert refs[0].ncon == 0 and refs[1].ncon == 1 and refs[2].ncon > 1
    for env, ref in enumerate(refs):
        valid = data.cand_dist[env, slots] != CONTACT_INACTIVE_DIST
        np.testing.assert_array_equal(valid, records[0][env])
        assert valid.sum() == ref.ncon
        got = {name: values[env, slots][valid] for name, values in buffers.items()}
        order = np.arange(ref.ncon)
        if dtype == np.float32 and ref.ncon > 1:
            order = list(min(permutations(order), key=lambda indices:
                             np.sum((got['cand_pos'] - ref.contact.pos[list(indices)])**2)))
        want = dict(cand_dist=ref.contact.dist[order], cand_pos=ref.contact.pos[order],
                    cand_frame=ref.contact.frame[order].reshape(-1, 3, 3))
        testing.assert_fields(got, want, _SEGMENT, dtype=dtype)
