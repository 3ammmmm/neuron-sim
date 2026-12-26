import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST, make_contact_layout
from neuron_sim.contact.narrowphase.narrowphase_ellipsoid_cylinder.static import BINDING
from neuron_sim.contact.narrowphase.ellipsoid_cylinder_pair.reference import ellipsoid_cylinder_pair
from neuron_sim.contact.narrowphase.ellipsoid_cylinder_slot_write import ellipsoid_cylinder_slot_write
from neuron_sim.contact.narrowphase.narrowphase_ellipsoid_cylinder.reference import candidates
from tests.contact.narrowphase.test_ellipsoid_cylinder_entry import BOTTOM, CAP, FIELDS, GAP, SEGMENT, TIE, _model, _record, _reference
from tests.contact.narrowphase.test_ellipsoid_cylinder_feature import _rounded_candidate


def _seed(data):
    for name in FIELDS:
        array = getattr(data, name)
        array[:] = 10 + np.arange(array.size).reshape(array.shape)
    for array in vars(data).values():
        if isinstance(array, np.ndarray):
            array.flags.writeable = False
    return data


def _write(data, slot, record):
    result = ellipsoid_cylinder_slot_write(data, slice(slot, slot + 1), *record)
    changed = {key for key, value in vars(data).items() if getattr(result, key) is not value}
    assert changed == set(BINDING.writes) == set(FIELDS)
    other = np.arange(data.cand_dist.shape[1]) != slot
    for name in FIELDS:
        np.testing.assert_array_equal(getattr(result, name)[:, other], getattr(data, name)[:, other])
    return result


def _at(data, env, slot):
    return {name: getattr(data, name)[env, slot] for name in FIELDS}


def _inactive(got):
    assert got['cand_dist'] == CONTACT_INACTIVE_DIST
    np.testing.assert_array_equal(got['cand_pos'], 0)
    np.testing.assert_array_equal(got['cand_frame'], 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_zero_margin_records(dtype):
    mjm = _model(dtype)
    model = loader.put_model(mjm)
    poses = [(CAP, GAP), (GAP, BOTTOM), (TIE, GAP)]
    refs = [_reference(mjm, locations, dtype) for locations in poses]
    data = _seed(loader.make_data(model, len(refs), dtype).replace(
        geom_xpos=np.stack([ref.geom_xpos for ref in refs]).astype(dtype),
        geom_xmat=np.stack([ref.geom_xmat for ref in refs]).reshape(len(refs), -1, 3, 3).astype(dtype)))
    entry = candidates(model, data)
    layout = make_contact_layout(model)
    result = data
    for index, name in enumerate(('first', 'second')):
        pair = (mjm.geom(name).id, mjm.geom('cylinder').id)
        ((pair_id, slot, width),) = layout.candidates[(*sorted(pair), 3)]
        assert width == 1 and pair_id != slot and 0 < slot < layout.ncand - 1
        inputs = [value for geom in pair for value in
                  (data.geom_xpos[:, geom], data.geom_xmat[:, geom], mjm.geom_size[geom].astype(dtype))]
        record = ellipsoid_cylinder_pair(*inputs)
        result = _write(result, slot, record)
        active = [locations[index] != GAP for locations in poses]
        np.testing.assert_array_equal(record[0], active)
        np.testing.assert_array_equal(result.cand_dist[:, slot] < 0, active)
        for env, ref in enumerate(refs):
            contacts = [contact for contact in ref.contact if tuple(contact.geom) == pair]
            assert len(contacts) == int(active[env])
            got = _at(result, env, slot)
            testing.assert_fields(got, _at(entry, env, slot), SEGMENT, dtype=dtype)
            if not contacts:
                _inactive(got)
                continue
            want = _record(contacts[0])
            if dtype == np.float32 and poses[env][index] == TIE:
                fields = {(kind, field): getattr(ref, 'geom_' + field)[geom] for kind, geom in
                          zip(('ellipsoid', 'cylinder'), pair, strict=True) for field in ('xpos', 'xmat')}
                want = _rounded_candidate({'contact_frame': got['cand_frame']}, fields,
                                          {key: np.asarray(value)[None] for key, value in want.items()})
            testing.assert_fields(got, {key.replace('contact_', 'cand_'): value for key, value in want.items()},
                                  SEGMENT, dtype=dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_clear_previous_record(dtype):
    mjm = _model(dtype)
    model = loader.put_model(mjm)
    data = _seed(loader.make_data(model, 1, dtype))
    pair = sorted((mjm.geom('second').id, mjm.geom('cylinder').id))
    ((_, slot, width),) = make_contact_layout(model).candidates[(*pair, 3)]
    assert width == 1
    dist = np.array([-.125], dtype)
    pos = np.array([[1, 2, 3]], dtype)
    frame = np.array([[[0, 1, 0], [0, 0, 1], [1, 0, 0]]], dtype)
    first = _write(data, slot, (np.array([True]), dist, pos, frame))
    want = dict(cand_dist=dist[0], cand_pos=pos[0], cand_frame=frame[0])
    testing.assert_fields(_at(first, 0, slot), want, SEGMENT, dtype=dtype)
    result = _write(first, slot, (np.array([False]), dist, pos, frame))
    _inactive(_at(result, 0, slot))
    testing.assert_fields(_at(first, 0, slot), want, SEGMENT, dtype=dtype)
