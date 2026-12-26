# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_collision_driver.c (MuJoCo 4.1.0).
"""Check absolute slots with local queries, and the retained manifold with MuJoCo C."""

import mujoco
import numpy as np
import pytest

from neuron_sim.contact.core.mesh import make_convex
from neuron_sim.contact.hfield.hfield_capsule_pair import hfield_capsule_local_record
from neuron_sim.contact.hfield.hfield_capsule_pair_slots import pair_slots
from neuron_sim.runtime import loader
from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST
from tests.contact.hfield.test_hfield_capsule_retained_origin import _by_prism, _legal_selection, _model
from tests.support import fixtures as testing

SEGMENT = 'narrowphase_hfield_capsule'
GAP = (.62, .566, .383)
SINGLE = (.49, .566, .383)
FAR = (.5, .566, 1.5)


def _scene(dtype, crowded):
    radius = float(dtype(.87 if crowded else .19))
    model = _model(9, 13, [1.5, 1, .25, .5], radius)
    row, col = np.indices((9, 13))
    model.hfield_data[:] = ((3 * row + 5 * col + row * col) % 17 / 32).ravel()
    numpy_ref = loader.put_model(model).cast(dtype)
    return model, make_convex(numpy_ref).hfields[numpy_ref.geom_dataid[0]], numpy_ref.geom_size[1]


def _storage(hfield, nenv, dtype):
    count = 2 * np.prod(np.subtract(hfield.hfield_data.shape, 1))
    prism = np.arange(count)
    intervals = np.column_stack((3 + 4 * prism[::-1], 1 + prism % 3))
    marker = np.arange(nenv * (4 * count + 5), dtype=dtype).reshape(nenv, -1) + 1
    return intervals, dict(cand_dist=-marker, cand_pos=np.repeat(marker[..., None], 3, axis=-1),
                           cand_frame=np.tile(marker[..., None, None], (1, 1, 3, 3)))


def _run(scene, points, intervals, buffers, rotated=False, crowded=False):
    model, hfield, size = scene
    dtype = buffers['cand_dist'].dtype
    points = np.array(points, dtype=dtype)
    rotation = np.broadcast_to(np.eye(3, dtype=dtype), (len(points), 3, 3)).copy()
    origin = np.zeros_like(points)
    margin = dtype.type(.017 if rotated else 0)
    if rotated:
        rotation[:] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
        origin[:] = [.24, -.13, .2]
    cap_rotation = rotation.copy()
    if rotated:
        cap_rotation[:] = rotation @ np.array([[1, 0, 0], [0, .8, -.6], [0, .6, .8]], dtype=dtype)
    centers = origin + np.matvec(rotation, points)
    args = (hfield, origin, rotation, centers, cap_rotation, size, (0, 1))
    before = {name: values.copy() for name, values in buffers.items()}
    result = pair_slots(*args, intervals, **buffers, margin=margin)
    starts = intervals[:, 0]
    reserved = np.zeros(buffers['cand_dist'].shape[1], dtype=bool)
    for start, width in intervals:
        reserved[start:start + width] = True
    active = result['cand_dist'] != CONTACT_INACTIVE_DIST
    occupied = active[:, starts]
    local = [hfield_capsule_local_record(*args, prism, margin) for prism in range(len(intervals))]
    valid = np.stack([record.valid for record in local], axis=1)
    if not crowded:
        testing.assert_fields({'valid': occupied}, {'valid': valid}, SEGMENT, dtype=dtype)
    unused = reserved & ~np.isin(np.arange(len(reserved)), starts)
    assert not active[:, unused].any()
    for name, values in result.items():
        assert values.dtype == dtype
        np.testing.assert_array_equal(buffers[name], before[name])
        np.testing.assert_array_equal(values[:, ~reserved], before[name][:, ~reserved])
        np.testing.assert_array_equal(values[reserved & ~active], CONTACT_INACTIVE_DIST if name == 'cand_dist' else 0)

    model.geom_margin[0] = margin
    for env in range(len(points)):
        data = mujoco.MjData(model)
        mujoco.mj_kinematics(model, data)
        data.geom_xpos[:] = [origin[env], centers[env]]
        data.geom_xmat[:] = np.stack((rotation[env], cap_rotation[env])).reshape(2, 9)
        mujoco.mj_collision(model, data)
        sources = np.flatnonzero(occupied[env])
        assert len(sources) == data.ncon
        if crowded:
            assert valid[env].sum() > data.ncon == mujoco.mjMAXCONPAIR
        if not data.ncon:
            continue
        got = {name: values[env, starts[sources]] for name, values in result.items()}
        want = {name: np.stack([getattr(local[source], name[5:])[env] for source in sources]) for name in got}
        testing.assert_fields(got, want, SEGMENT, dtype=dtype)
        if crowded:
            records = _by_prism(hfield, float(size[0]), centers[env])
            np.testing.assert_array_equal(np.flatnonzero(valid[env]), list(records))
            assert _legal_selection(records, sources, dtype)
            want = {name: np.stack([records[source]['contact_' + name[5:]] for source in sources]) for name in got}
            testing.assert_fields(got, want, SEGMENT, dtype=dtype)
        if not crowded or dtype == np.float64:
            want = dict(cand_dist=data.contact.dist, cand_pos=data.contact.pos,
                        cand_frame=data.contact.frame.reshape(-1, 3, 3))
            testing.assert_fields(got, want, SEGMENT, dtype=dtype)
    return result, occupied


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('kind,points', [('empty', [FAR]), ('single', [SINGLE]), ('gap', [GAP]),
                                         ('rotated', [(.62, .566, .30), FAR, SINGLE]),
                                         ('crowded', [(.418, .243, .32)])])
def test_pose_slots(dtype, kind, points):
    scene = _scene(dtype, kind == 'crowded')
    intervals, buffers = _storage(scene[1], len(points), dtype)
    _, occupied = _run(scene, points, intervals, buffers, rotated=kind == 'rotated', crowded=kind == 'crowded')
    if kind == 'gap':
        hits = np.flatnonzero(occupied[0])
        assert hits[0] > 0 and np.any(np.diff(hits) > 1)
    elif kind == 'single':
        assert occupied.sum() == 1
    elif kind == 'empty':
        assert not occupied.any()
    elif kind == 'rotated':
        assert occupied[0].any() and not occupied[1].any()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_cross_cell_reuse(dtype):
    scene = _scene(dtype, False)
    intervals, buffers = _storage(scene[1], 1, dtype)
    by_frame = []
    for xpos in (.45, .49, .51, .55, .60, .62):
        buffers, occupied = _run(scene, [(xpos, *GAP[1:])], intervals, buffers)
        by_frame.append(set(np.flatnonzero(occupied[0]) // 2))
    assert by_frame[0] and by_frame[-1] and by_frame[0].isdisjoint(by_frame[-1])
    assert not by_frame[2]
