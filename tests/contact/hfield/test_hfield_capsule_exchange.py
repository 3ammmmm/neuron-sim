import mujoco
import numpy as np
import pytest

from tests.support.contact.hfield_capsule_exchange import hfield_capsule_exchange
from neuron_sim.contact.hfield.hfield_capsule_pair import hfield_capsule_pair
from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST
from tests.contact.hfield.test_hfield_capsule_pair_slots import FAR, GAP, SEGMENT, SINGLE, _scene, _storage
from tests.contact.hfield.test_hfield_capsule_retained_origin import _by_prism, _collide, _legal_selection
from tests.support import fixtures as testing


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('case,points', [('cross-cell', [SINGLE, FAR, GAP]), ('gap', [GAP]),
                                         ('empty', [FAR]), ('filtered', [(.418, .243, .32)])])
def test_exchange(monkeypatch, dtype, case, points):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    model, hfield, size = _scene(dtype, case == 'filtered')
    centers = np.array(points, dtype=dtype)
    origins = np.zeros_like(centers)
    rotations = np.broadcast_to(np.eye(3, dtype=dtype), (len(points), 3, 3))
    args = hfield, origins, rotations, centers, rotations, size, (0, 1)
    intervals, buffers = _storage(hfield, len(points), dtype)
    nslot = buffers['cand_dist'].shape[1]
    packed = []
    for origin, center in zip(origins, centers, strict=True):
        records = mjref.contacts(model, _collide(model, origin, center))
        packed.append({name: values[::-1] for name, values in records.items()})

    forward, inverse = hfield_capsule_exchange(*args, intervals, nslot, packed)
    assert forward.shape == (len(points), max(len(records['dist']) for records in packed))
    assert inverse.shape == (len(points), nslot)
    assert forward.dtype == inverse.dtype == np.int32
    numpy_ref = hfield_capsule_pair(*args)
    starts = intervals[:, 0]
    for env, records in enumerate(packed):
        count = len(records['dist'])
        slots = forward[env, :count]
        assert np.isin(slots, starts).all()
        np.testing.assert_array_equal(forward[env, count:], -1)
        expected_inverse = np.full(nslot, -1)
        expected_inverse[slots] = np.arange(count)
        np.testing.assert_array_equal(inverse[env], expected_inverse)
        np.testing.assert_array_equal(inverse[env, slots], np.arange(count))

        sources = {slot: prism for prism, slot in enumerate(starts)}
        prisms = np.array([sources[slot] for slot in slots], dtype=int)
        pre = _by_prism(hfield, float(size[0]), centers[env])
        assert set(prisms) <= pre.keys()
        assert _legal_selection(pre, prisms, dtype)
        if case == 'filtered':
            assert len(pre) > count == mujoco.mjMAXCONPAIR
        elif tuple(points[env]) == GAP:
            assert len(pre) == count == 2 and np.ptp(prisms) > 1 and prisms.min() > 0
        elif tuple(points[env]) == SINGLE:
            assert len(pre) == count == 1
        else:
            assert len(pre) == count == 0

        got = dict(contact_includemargin=np.zeros((1, nslot), dtype=dtype))
        for name in ('geom', 'dist', 'pos', 'frame'):
            actual = getattr(numpy_ref, name)[env, prisms]
            if count:
                field = 'contact_' + name
                expected = np.stack([pre[prism][field] for prism in prisms])
                testing.assert_fields({field: actual}, {field: expected}, SEGMENT, dtype=dtype)
                testing.assert_fields({field: actual}, {field: records[name].reshape(actual.shape)},
                                      SEGMENT, dtype=dtype)
            storage = np.full((1, nslot, *actual.shape[1:]), CONTACT_INACTIVE_DIST if name == 'dist' else 0,
                              dtype=actual.dtype)
            storage[0, slots] = actual
            got['contact_' + name] = storage
        match = metrics.match_contacts(model, [records], got, SEGMENT, metrics.Tolerances.load(),
                                       np.dtype(dtype).name, dtype, pointwise=True)
        assert all(check.ok for check in match.results), [check.line() for check in match.results if not check.ok]
    if case == 'cross-cell':
        assert not np.intersect1d(forward[0, :1], forward[-1]).size


def test_other_pair_and_missing_record():
    model, hfield, size = _scene(np.float64, False)
    center = np.array([SINGLE])
    origin = np.zeros_like(center)
    rotation = np.eye(3)[None]
    intervals, buffers = _storage(hfield, 1, center.dtype)
    args = hfield, origin, rotation, center, rotation, size, (0, 1), intervals, buffers['cand_dist'].shape[1]
    data = _collide(model, origin[0], center[0])
    assert data.ncon == 1
    prism, = _by_prism(hfield, float(size[0]), center[0])
    records = {name: np.repeat(getattr(data.contact, name), 2, axis=0) for name in ('geom', 'dist', 'pos', 'frame')}
    records['geom'][0] = (2, 3)
    forward, inverse = hfield_capsule_exchange(*args, [records])
    slot = intervals[prism, 0]
    np.testing.assert_array_equal(forward, [[-1, slot]])
    assert inverse[0, slot] == 1 and (inverse != -1).sum() == 1
    with pytest.raises(ValueError, match='0 C records for 1 retained prisms'):
        hfield_capsule_exchange(*args, [{name: values[:1] for name, values in records.items()}])
