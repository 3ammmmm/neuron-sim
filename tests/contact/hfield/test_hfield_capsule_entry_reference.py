# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_collision_driver.c (MuJoCo 4.1.0).
"""Same-frame C reference for an uncompressed heightfield–capsule candidate table."""
# Adapted from MuJoCo 4.1.0 engine_collision_driver.c: check retained prism identities, including ties.

import copy
from functools import partial

import mujoco
import numpy as np
import pytest

from tests.support import fixtures as testing
from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST
from neuron_sim.contact.hfield.hfield_capsule_pair_slots import pair_slots
from tests.contact.hfield.test_hfield_capsule_pair_slots import FAR, GAP, SEGMENT, SINGLE, _scene, _storage
from tests.contact.hfield.test_hfield_capsule_retained_origin import _legal_selection

from tests.support.mujoco_reference import metrics
from tests.support.mujoco_reference import mjref


def _state(model, xpos, xmat):
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    data.geom_xpos[:] = xpos
    data.geom_xmat[:] = xmat.reshape(-1, 9)
    mujoco.mj_collision(model, data)
    return data


def _pair_rows(model, data, geom):
    contacts = mjref.contacts(model, data)
    keep = (contacts['geom'] == geom).all(axis=1)
    return {key: values[keep] for key, values in contacts.items()}


def _source_rows(model, xpos, xmat, geom):
    terrain = geom[0]
    asset = model.geom_dataid[terrain]
    rows, cols = model.hfield_nrow[asset], model.hfield_ncol[asset]
    addr = model.hfield_adr[asset]
    heights = model.hfield_data[addr:addr + rows * cols].reshape(rows, cols)
    cell = copy.copy(model)
    cell.hfield_nrow[asset] = cell.hfield_ncol[asset] = 2
    extent = model.hfield_size[asset, :2]
    half = extent / [cols - 1, rows - 1]
    cell.hfield_size[asset, :2] = half
    centers = xpos.astype(np.float64)
    basis = xmat[terrain, :, :2].astype(np.float64)
    sources = {}
    for row, col in np.ndindex(rows - 1, cols - 1):
        center = (2 * np.array([col, row]) + 1) * half - extent
        centers[terrain] = xpos[terrain] + basis @ center
        cell.hfield_data[addr:addr + 4] = heights[row:row + 2, col:col + 2].ravel()
        records = _pair_rows(cell, _state(cell, centers, xmat), geom)
        for index, pos in enumerate(records['pos']):
            tri = index
            if len(records['pos']) == 1:
                witness = pos - .5 * records['dist'][index] * records['frame'][index, :3]
                local = ((witness - centers[terrain]) @ basis) / half
                assert local[0] != local[1], 'ambiguous single hit on shared diagonal'
                tri = int(local[0] > local[1])
            sources[2 * (row * (cols - 1) + col) + tri] = {
                'contact_' + key: values[index] for key, values in records.items()}
    return sources


def assert_hfield_capsule_entry(model, geom_xpos, geom_xmat, intervals, before, candidates, geom=(0, 1)):
    """Check one ordered pair. Poses are batched world poses; before is a pre-call snapshot.

    intervals[prism] = (absolute start, width); both tables contain cand_dist/pos/frame.
    Returns retained prism IDs per environment, in source order (not absolute-slot order).
    """
    dtype = geom_xpos.dtype
    model = copy.copy(model)
    for field in ('geom_size', 'geom_rbound', 'geom_margin', 'geom_gap', 'hfield_size', 'pair_margin', 'pair_gap'):
        values = getattr(model, field)
        values[:] = values.astype(dtype)
    model.opt.ccd_tolerance = dtype.type(model.opt.ccd_tolerance)
    nenv, nslot = before['cand_dist'].shape
    geom_xmat = geom_xmat.reshape(nenv, model.ngeom, 3, 3)
    assert geom_xmat.dtype == dtype and geom_xpos.shape == (nenv, model.ngeom, 3)
    asset = model.geom_dataid[geom[0]]
    assert intervals.shape == (2 * (model.hfield_nrow[asset] - 1) * (model.hfield_ncol[asset] - 1), 2)
    starts, widths = intervals.T
    assert np.issubdtype(intervals.dtype, np.integer) and (widths >= 0).all()
    allocated = np.flatnonzero(widths)
    owned = np.zeros(nslot, dtype=bool)
    for start, width in intervals:
        assert 0 <= start <= start + width <= nslot and not owned[start:start + width].any()
        owned[start:start + width] = True
    active = candidates['cand_dist'] != CONTACT_INACTIVE_DIST
    padding = owned.copy()
    padding[starts[allocated]] = False
    assert not active[:, padding].any(), 'record outside source start'
    for key in ('cand_dist', 'cand_pos', 'cand_frame'):
        values = candidates[key]
        assert values.dtype == dtype and values.shape == before[key].shape
        np.testing.assert_array_equal(values[:, ~owned], before[key][:, ~owned], err_msg='neighbor slots changed')
        np.testing.assert_array_equal(values[owned & ~active], CONTACT_INACTIVE_DIST if key == 'cand_dist' else 0)

    retained = []
    tols = metrics.Tolerances.load()
    for env, (xpos, xmat) in enumerate(zip(geom_xpos, geom_xmat, strict=True)):
        records = _pair_rows(model, _state(model, xpos, xmat), geom)
        sources = _source_rows(model, xpos, xmat, geom)
        prisms = allocated[active[env, starts[allocated]]]
        retained.append(prisms)
        assert len(prisms) == len(records['dist']) == min(len(sources), mujoco.mjMAXCONPAIR)
        assert set(prisms) <= sources.keys() and _legal_selection(sources, prisms, dtype), 'wrong source prisms'
        actual = {key: candidates[key][env, starts[prisms]] for key in ('cand_dist', 'cand_pos', 'cand_frame')}
        if len(prisms):
            local = {key: np.stack([sources[source]['contact_' + key[5:]] for source in prisms]).reshape(values.shape)
                     for key, values in actual.items()}
            testing.assert_fields(actual, local, SEGMENT, dtype=dtype)
            if dtype == np.float64:
                testing.assert_fields(actual, {key: records[key[5:]].reshape(values.shape)
                                               for key, values in actual.items()}, SEGMENT, dtype=dtype)

        got = {'contact_' + key[5:]: values[None] for key, values in actual.items()}
        got['contact_geom'] = np.broadcast_to(geom, (1, len(prisms), 2))
        got['contact_includemargin'] = records['includemargin'][None].astype(dtype)
        replay = [metrics.replay32_source(model, xpos, xmat, records)] if dtype == np.float32 else None

        match = partial(metrics.match_contacts, model, got=got, key=SEGMENT, tols=tols, level=dtype.name,
                        dtype=dtype, pointwise=True, replay=replay)
        checked = match([records])
        if dtype == np.float32 and len(sources) > len(prisms) and not all(check.ok for check in checked.results):
            legal = {key: np.stack([sources[source]['contact_' + key] for source in prisms]) for key in records}
            checked = match([legal])
        assert all(check.ok for check in checked.results), [check.line() for check in checked.results if not check.ok]
    return retained


def _entry(scene, points, intervals, buffers, rotated=False):
    model, hfield, size = scene
    dtype = size.dtype
    xpos = np.zeros((len(points), model.ngeom, 3), dtype=dtype)
    xpos[:, 1] = points
    xmat = np.broadcast_to(np.eye(3, dtype=dtype), (*xpos.shape, 3)).copy()
    if rotated:
        xmat[:, 0] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
        xmat[:, 1] = xmat[:, 0] @ np.array([[1, 0, 0], [0, .8, -.6], [0, .6, .8]], dtype=dtype)
        xpos[:, 0] = [.24, -.13, .2]
        xpos[:, 1] = xpos[:, 0] + np.matvec(xmat[:, 0], xpos[:, 1])
    before = {key: value.copy() for key, value in buffers.items()}
    result = pair_slots(hfield, xpos[:, 0], xmat[:, 0], xpos[:, 1], xmat[:, 1], size, (0, 1), intervals, **buffers)
    return (model, xpos, xmat, intervals, before), result


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('case,points', [('separated', [FAR]), ('batch', [SINGLE, GAP]),
                                         ('capped', [(.418, .243, .32)])])
def test_entry(dtype, case, points):
    scene = _scene(dtype, case == 'capped')
    args, result = _entry(scene, points, *_storage(scene[1], len(points), dtype))
    sources = assert_hfield_capsule_entry(*args, result)
    if case == 'batch':
        assert all(len(row) for row in sources) and not np.intersect1d(sources[0] // 2, sources[1] // 2).size
    else:
        assert len(sources[0]) == (mujoco.mjMAXCONPAIR if case == 'capped' else 0)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_cross_cell(dtype):
    scene = _scene(dtype, False)
    intervals, buffers = _storage(scene[1], 1, dtype)
    cells = []
    for point in (SINGLE, FAR, GAP):
        args, buffers = _entry(scene, [point], intervals, buffers)
        sources, = assert_hfield_capsule_entry(*args, buffers)
        cells.append(set(sources // 2))
    assert cells[0] and not cells[1] and cells[2] and cells[0].isdisjoint(cells[2])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_moved_to_neighbor(dtype):
    scene = _scene(dtype, False)
    intervals, before = _storage(scene[1], 1, dtype)
    args, result = _entry(scene, [SINGLE], intervals, before)
    sources, = assert_hfield_capsule_entry(*args, result)
    source, = intervals[sources, 0]
    for key, values in result.items():
        values[0, 0] = values[0, source]
        values[0, source] = CONTACT_INACTIVE_DIST if key == 'cand_dist' else 0
    with pytest.raises(AssertionError, match='neighbor slots changed'):
        assert_hfield_capsule_entry(*args, result)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_rotated_frame(dtype):
    scene = _scene(dtype, False)
    args, result = _entry(scene, [(.62, .566, .30), FAR], *_storage(scene[1], 2, dtype), rotated=True)
    hit, empty = assert_hfield_capsule_entry(*args, result)
    assert hit.size and not empty.size


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_alternate_tied_prism(dtype):
    scene = _scene(dtype, True)
    intervals, before = _storage(scene[1], 1, dtype)
    args, result = _entry(scene, [(.418, .243, .32)], intervals, before)
    kept, = assert_hfield_capsule_entry(*args, result)
    model, xpos, xmat = args[:3]
    sources = _source_rows(model, xpos[0], xmat[0], (0, 1))
    original, alternate = next((first, second) for first in kept for second in sources.keys() - set(kept)
                               if np.array_equal(sources[first]['contact_pos'], sources[second]['contact_pos'])
                               and _legal_selection(sources, np.where(kept == first, second, kept), np.float32))
    for key, values in result.items():
        values[0, intervals[alternate, 0]] = sources[alternate]['contact_' + key[5:]].reshape(values.shape[2:])
        values[0, intervals[original, 0]] = CONTACT_INACTIVE_DIST if key == 'cand_dist' else 0
    if dtype == np.float32:
        assert_hfield_capsule_entry(*args, result)
    else:
        with pytest.raises(AssertionError, match='wrong source prisms'):
            assert_hfield_capsule_entry(*args, result)
