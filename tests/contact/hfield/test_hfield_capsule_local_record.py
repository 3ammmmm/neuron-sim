from dataclasses import replace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.contact.core.mesh import make_convex
from neuron_sim.contact.hfield.hfield_capsule_pair import hfield_capsule_local_record, hfield_capsule_pair
from tests.contact.hfield.test_hfield_capsule_pair import INSIDE, SEPARATED, _scene


def _inputs(refs, dtype):
    model = loader.put_model(refs[0].model).cast(dtype)
    terrain, capsule = 1, 2
    field = make_convex(model).hfields[model.geom_dataid[terrain]]
    pos = np.array([ref.geom_xpos for ref in refs], dtype=dtype)
    mat = np.array([ref.geom_xmat for ref in refs], dtype=dtype).reshape(len(refs), -1, 3, 3)
    return (field, pos[:, terrain], mat[:, terrain], pos[:, capsule], mat[:, capsule],
            model.geom_size[capsule], (terrain, capsule))


def _check_contact(record, env, contact, dtype, expected_pos=None):
    np.testing.assert_array_equal(record.geom[env], contact.geom, strict=True)
    testing.assert_fields(dict(contact_dist=record.dist[env], contact_pos=record.pos[env],
                               contact_frame=record.frame[env]),
                          dict(contact_dist=contact.dist,
                               contact_pos=contact.pos if expected_pos is None else expected_pos,
                               contact_frame=contact.frame.reshape(3, 3)),
                          'narrowphase_hfield_capsule', dtype=dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('positions', [[INSIDE], [SEPARATED], [SEPARATED, INSIDE, SEPARATED]])
def test_uncapped_record(dtype, positions):
    _, refs = _scene(positions, dtype)
    record = hfield_capsule_local_record(*_inputs(refs, dtype), prism_index=12)
    expected = np.array([position == INSIDE for position in positions])
    np.testing.assert_array_equal([ref.ncon for ref in refs], expected.astype(int))
    np.testing.assert_array_equal(record.valid, expected, strict=True)
    for env in np.flatnonzero(expected):
        _check_contact(record, env, refs[env].contact[0], dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_axis_parallel_to_flat_top(dtype):
    _, refs = _scene([INSIDE], dtype)
    ref, = refs
    model = ref.model
    model.hfield_data[:] = 0
    model.geom_size[2, 1] = .125
    ref.geom_xpos[2] = (ref.geom_xpos[1] + [.25, .15, .125]).astype(dtype)
    ref.geom_xmat[2] = [0, 0, 1, 0, 1, 0, -1, 0, 0]
    mujoco.mj_collision(model, ref)
    assert ref.ncon == 1
    record = hfield_capsule_local_record(*_inputs(refs, dtype), prism_index=12)
    np.testing.assert_array_equal(record.valid, [True], strict=True)
    expected_pos = ref.contact[0].pos.copy()
    if dtype == np.float32:
        center = ref.geom_xpos[2, 0]
        half_length = model.geom_size[2, 1]
        expected_pos[0] = np.clip(record.pos[0, 0], center - half_length, center + half_length)
    _check_contact(record, 0, ref.contact[0], dtype, expected_pos)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_remote_heights_change_only_selection(dtype):
    original, refs = _scene([(.07, .13, .55)], dtype, crowded=True)
    field, *args = _inputs(refs, dtype)
    heights = field.hfield_data.copy()
    assert heights.shape == (14, 18)
    heights[:, :6] = .95
    modified = replace(field, hfield_data=heights)
    slot = 151
    row, col, tri = np.unravel_index(slot, (13, 17, 2))
    vertices = ([row + 1 - tri, row, row + 1], [col, col + tri, col + 1])
    np.testing.assert_array_equal(heights[vertices], field.hfield_data[vertices])

    changed = hfield_capsule_pair(modified, *args)
    for pair, retained in ((original, True), (changed, False)):
        np.testing.assert_array_equal(pair.valid.sum(axis=1), [50])
        np.testing.assert_array_equal(pair.valid[:, slot], [retained])

    before = hfield_capsule_local_record(field, *args, prism_index=slot)
    after = hfield_capsule_local_record(modified, *args, prism_index=slot)
    for record in (before, after):
        np.testing.assert_array_equal(record.valid, [True], strict=True)
        np.testing.assert_array_equal(record.geom, np.array([[1, 2]], np.int32), strict=True)
    for left, right in zip(before, after, strict=True):
        np.testing.assert_array_equal(left, right, strict=True)
    ordinal = original.valid[0, :slot].sum()
    _check_contact(before, 0, refs[0].contact[ordinal], dtype)
