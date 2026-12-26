import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST, make_contact_layout
from tests.support.fixtures import assert_fields
from neuron_sim.contact.narrowphase.ellipsoid_ellipsoid_contacts import contacts
from neuron_sim.contact.narrowphase.ellipsoid_ellipsoid_slot_write import write_slot
from neuron_sim.contact.narrowphase.narrowphase_ellipsoid_ellipsoid.reference import run
from tests.contact.narrowphase.test_ellipsoid_ellipsoid_contacts import _axial_candidates, _model, _reference, _rotation
from tests.runtime.test_narrowphase_ellipsoid_ellipsoid_slot import SEGMENT, _scene

FIELDS = ('pair_hit', 'cand_dist', 'cand_pos', 'cand_frame')


def _buffers(data):
    return tuple(getattr(data, field) for field in FIELDS)


def _family(model):
    return next(group for group in make_contact_layout(model).families if group.name == 'ellipsoid_ellipsoid')


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('offset', [0, 1])
def test_write_only_owned_slot(dtype, offset):
    model, _ = _scene(dtype)
    data = loader.make_data(model, 3, dtype)
    pair, slot = 1 + offset, 2 + offset
    valid = np.array([True, False, True])
    dist = np.array([.125, -.5, -.25], dtype=dtype)
    pos = np.arange(9, dtype=dtype).reshape(3, 3)
    frame = np.stack([np.roll(np.eye(3, dtype=dtype), shift, axis=0) for shift in range(3)])
    data.pair_hit[:] = True
    data.pair_hit[:, pair] = ~valid
    for values in _buffers(data)[1:]:
        values[:] = np.arange(values.size).reshape(values.shape) + 17
    before = [values.copy() for values in _buffers(data)]

    write_slot(_family(model), offset, *_buffers(data), valid, dist, pos, frame)

    np.testing.assert_array_equal(data.pair_hit[:, pair], valid)
    for index, values, original in zip((pair, slot, slot, slot), _buffers(data), before, strict=True):
        other = np.arange(values.shape[1]) != index
        np.testing.assert_array_equal(values[:, other], original[:, other])
    for values, given, inactive in zip(_buffers(data)[1:], (dist, pos, frame),
                                       (CONTACT_INACTIVE_DIST, 0, 0), strict=True):
        np.testing.assert_array_equal(values[valid, slot], given[valid])
        np.testing.assert_array_equal(values[~valid, slot], inactive)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_tangents_follow_given_record(dtype):
    model, _ = _scene(dtype)
    data = loader.make_data(model, 1, dtype)
    args = (_family(model), 0, *_buffers(data), np.array([True]), np.array([-.1], dtype), np.ones((1, 3), dtype))
    frame = np.eye(3, dtype=dtype)[None]
    write_slot(*args, frame)
    first = data.cand_frame[:, 2].copy()
    np.testing.assert_array_equal(first, frame)
    turned = frame[:, [0, 2, 1]].copy()
    turned[:, 2] *= -1
    write_slot(*args, turned)
    np.testing.assert_array_equal(data.cand_frame[:, 2, 0], first[:, 0])
    np.testing.assert_array_equal(data.cand_frame[:, 2, 1:], turned[:, 1:])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_mixed_pairs_against_run_and_c(dtype):
    model, sizes = _scene(dtype)
    data = loader.make_data(model, 3, dtype)
    hits = np.array([[True, False], [False, True], [True, True]])
    data.geom_xmat[:] = np.eye(3)
    data.geom_xpos[:, 3, 0] = np.where(hits[:, 0], .254, .33)
    data.geom_xmat[:, 4] = _rotation([1, 2, 3], .35, dtype)
    data.geom_xmat[:, 5] = _rotation([2, -1, 3], .58, dtype)
    data.geom_xpos[:, 5] = [.1065, .019, -.007]
    data.geom_xpos[~hits[:, 1], 5, 0] += .2
    formal = run(model, data)
    for offset, first in enumerate((2, 4)):
        pair_sizes = sizes[2 * offset:2 * offset + 2]
        centers = data.geom_xpos[:, first:first + 2]
        rotations = data.geom_xmat[:, first:first + 2]
        record = contacts(*pair_sizes, centers[:, 0], rotations[:, 0], centers[:, 1], rotations[:, 1], model.opt)
        write_slot(_family(model), offset, *_buffers(data), *record)
        np.testing.assert_array_equal(data.pair_hit[:, 1 + offset], hits[:, offset])
        reference = _model(pair_sizes, model.opt)
        for env, hit in enumerate(hits[:, offset]):
            want = _reference(reference, centers[env], rotations[env], int(hit))
            if not hit:
                continue
            got = {name: getattr(data, name)[env, 2 + offset] for name in FIELDS[1:]}
            if offset == 0 and dtype == np.float32:
                mirrors = _axial_candidates(pair_sizes, centers[env], rotations[env], model.opt, want)
                want = mirrors[tuple(np.sign(got['cand_pos'][1:]))]
                np.testing.assert_array_equal(np.sign(got['cand_frame'][0, 1:]), np.sign(want['contact_frame'][0, 1:]))
            assert_fields(got, {key.replace('contact_', 'cand_'): value for key, value in want.items()},
                          SEGMENT, dtype=dtype)
            np.testing.assert_array_equal(got['cand_frame'], record[3][env])
    for actual, expected in zip(_buffers(data), _buffers(formal), strict=True):
        np.testing.assert_array_equal(actual, expected)
