# Copyright 2021 DeepMind Technologies Limited
# Copyright 2026 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_collision_nonconvex.c, src/engine/engine_collision_driver.c, src/engine/engine_collision_convex.c (MuJoCo 4.1.0).
# Changes: sphere bounds.
"""Rebuild current-frame heightfield sources independently of the candidate table."""
# Adapted from MuJoCo 4.1.0 engine_collision_driver.c and engine_collision_convex.c: isolated cell sources.

import copy
from itertools import product

import mujoco
import numpy as np
import pytest

from tests.support import fixtures as testing
from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST
from neuron_sim.runtime.loader import put_model
from neuron_sim.contact.core.mesh import HField, make_convex
from neuron_sim.contact.hfield.hfield_sphere_pair import reference as sphere
from neuron_sim.contact.hfield.hfield_candidate_scatter import scatter
from neuron_sim.contact.hfield.hfield_capsule_pair import _limit_contacts
from tests.contact.slots.test_hfield_sphere_slot_map_reference import _other_tied_face
from tests.contact.hfield.test_hfield_capsule_retained_origin import _legal_selection

SEGMENT = 'narrowphase_hfield_sphere'
FIELDS = {'dist': (), 'pos': (3,), 'frame': (3, 3)}
INTERIOR = (.487, .267, .171)
CORNER = (2.032, 1.517, .158)
OUT = (3.1, .21, .173)
CASES = {
    'interior': (-.66, -.37, .159), 'west': (-2.041, .31, .163), 'east': (2.034, -.466, .167),
    'south': (.524, -1.53, .172), 'north': (-.322, 1.54, .162),
    'sw': (-2.035, -1.522, .16), 'nw': (-2.034, 1.531, .16), 'se': (2.038, -1.518, .16), 'ne': CORNER,
    'outside': OUT, 'above': (.42, -.36, .63), 'masked': (.256, -.248, .299), 'capped': (.423, -.231, .27),
}


def boundary_scene(dtype, radius):
    mjm = mujoco.MjModel.from_xml_string(f'''<mujoco><asset>
      <hfield name="pad" size="1 1 1 .25" nrow="2" ncol="2"/>
      <hfield name="hill" size="2 1.5 .25 .5" nrow="13" ncol="17"/></asset>
      <default><geom contype="0" conaffinity="0"/></default><worldbody>
      <geom name="left" type="hfield" hfield="pad" pos="-5 0 0"/>
      <geom name="right" type="hfield" hfield="hill" pos="1 -.5 0" quat="0 0 0 1"/>
      <body><freejoint/><geom name="one" size=".14"/></body>
      <body><freejoint/><geom name="two" size="{radius}"/></body></worldbody><contact>
      <pair geom1="left" geom2="one"/><pair geom1="right" geom2="two" condim="6"/>
      </contact></mujoco>''')
    row, col = np.indices((13, 17))
    mjm.hfield_data[mjm.hfield_adr[1]:] = ((3 * row + 5 * col + row * col) % 17 / 32).ravel()
    for values in (mjm.geom_size, mjm.geom_rbound, mjm.hfield_size):
        values[:] = values.astype(dtype)
    model = put_model(mjm).cast(dtype)
    return mjm, make_convex(model).hfields


def _frame(mjm, center, dtype, tied):
    data = mujoco.MjData(mjm)
    data.qpos[:3] = (-4.5, -.5, -.125 if tied else .1)
    mujoco.mj_kinematics(mjm, data)
    data.qpos[7:10] = data.geom_xpos[1] + data.geom_xmat[1].reshape(3, 3) @ center
    mujoco.mj_kinematics(mjm, data)
    data.geom_xpos[:] = data.geom_xpos.astype(dtype)
    data.geom_xmat[:] = data.geom_xmat.astype(dtype)
    mujoco.mj_collision(mjm, data)
    return data


def _bounds(extent, count, low, high):
    first = max(0, int(np.floor((low + extent) / (2 * extent) * count)))
    stop = min(count, int(np.ceil((high + extent) / (2 * extent) * count)))
    if first == stop:
        first, stop = max(0, first - 1), min(count, stop + 1)
    return range(first, stop)


def boundary_sources(mjm, data, mjref):
    """Return global prism IDs in window order, after height pruning, and with isolated C hits."""
    size = mjm.hfield_size[1]
    origin = data.geom_xpos[1].copy()
    basis = data.geom_xmat[1].reshape(3, 3)
    local = basis.T @ (data.geom_xpos[3] - origin)
    radius = mjm.geom_size[3, 0]
    low, high = local - radius, local + radius
    if np.any(low > size[:3]) or np.any(high < -size[[0, 1, 3]]):
        return [], [], {}
    nr, nc = mjm.hfield_nrow[1] - 1, mjm.hfield_ncol[1] - 1
    rows = _bounds(size[1], nr, low[1], high[1])
    cols = _bounds(size[0], nc, low[0], high[0])
    addr = mjm.hfield_adr[1]
    grid = mjm.hfield_data[addr:].reshape(nr + 1, nc + 1)
    half = size[:2] / [nc, nr]
    cell = copy.copy(mjm)
    cell.hfield_nrow[1] = cell.hfield_ncol[1] = 2
    cell.hfield_size[1, :2] = half
    ref = mujoco.MjData(cell)
    ref.qpos[:] = data.qpos
    mujoco.mj_kinematics(cell, ref)
    ref.geom_xpos[:] = data.geom_xpos
    ref.geom_xmat[:] = data.geom_xmat
    window, visited, hits = [], [], {}
    for row, col in product(rows, cols):
        base = 2 * (row * nc + col)
        heights = grid[row:row + 2, col:col + 2].ravel()
        for tri in (0, 1):
            window.append(base + tri)
            if max(heights[0], heights[2 - tri], heights[3]) * float(size[2]) >= low[2]:
                visited.append(base + tri)
        cell.hfield_data[addr:addr + 4] = heights
        center = (2 * np.array([col, row]) + 1) * half - size[:2]
        ref.geom_xpos[1] = origin + basis[:, :2] @ center
        mujoco.mj_collision(cell, ref)
        records = mjref.contacts(cell, ref)
        indices = np.flatnonzero(records['geom'][:, 0] == 1)
        for tri, index in enumerate(indices):
            if len(indices) == 1:
                witness = records['pos'][index] - .5 * records['dist'][index] * records['frame'][index, :3]
                coord = (witness - ref.geom_xpos[1]) @ basis[:, :2] / half
                assert coord[0] != coord[1]
                tri = int(coord[0] > coord[1])
            hits[base + tri] = {key: value[index] for key, value in records.items()}
    return window, visited, hits


def _global_ids(ids, first, width, stride):
    row, col = np.divmod(ids // 2, width)
    return 2 * ((row + first[1]) * stride + col + first[0]) + ids % 2


def _local_pair(field, origin, rotation, center, radius, monkeypatch):
    size = field.hfield_size.copy()
    dims = np.array(field.hfield_data.shape[::-1]) - 1
    step = 2 * size[:2] / dims.astype(center.dtype)
    local = rotation.T @ (center - origin)
    if np.any(local - radius > size[:3]) or np.any(local + radius < -size[[0, 1, 3]]):
        empty = np.empty((1, 0), center.dtype)
        pair = sphere.PrismContacts(np.empty(0, int), empty.astype(bool), empty,
                                    np.empty((1, 0, 3), center.dtype), np.empty((1, 0, 3, 3), center.dtype))
        return pair, pair.prism_id, []
    first = np.maximum(0, np.floor((local[:2] + size[:2] - radius) / step).astype(int))
    stop = np.minimum(dims, np.ceil((local[:2] + size[:2] + radius) / step).astype(int))
    line = first == stop
    first -= line & (first > 0)
    stop += line & (stop < dims)
    grid = field.hfield_data[first[1]:stop[1] + 1, first[0]:stop[0] + 1]
    shift = ((first + stop) * .5 * step - size[:2]).astype(center.dtype)
    offset = origin + rotation[:, :2] @ shift
    size[:2] = (stop - first) * step * .5
    visited = []
    contact = sphere._prism_contact

    def trace(verts, *args):
        coords = np.rint((verts[:3, :2] + size[:2]) / step).astype(int) + first
        col, row = coords.min(axis=0)
        tri = int(coords[:, 0].sum() == 3 * col + 2)
        visited.append(2 * (row * dims[0] + col) + tri)
        return contact(verts, *args)

    with monkeypatch.context() as patch:
        patch.setattr(sphere, '_prism_contact', trace)
        pair = sphere.hfield_sphere_pair(HField(grid, size), offset[None], rotation[None], center[None], radius)
    ids = _global_ids(pair.prism_id, first, grid.shape[1] - 1, dims[0])
    return pair, ids, visited


def _write(buffers, start, width, pair, indices, offsets):
    intervals = [(start + index, 1) for index in range(width)]
    zeros = np.zeros(len(indices), dtype=int)
    return scatter(**buffers, intervals=intervals, env=zeros, prism=offsets, offset=zeros,
                   dist=pair.dist[0, indices], pos=pair.pos[0, indices], frame=pair.frame[0, indices])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('case', [*CASES, 'tour'])
def test_boundary_sources(case, dtype, monkeypatch):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    mjm, fields = boundary_scene(dtype, .83 if case == 'capped' else .19)
    radius = dtype(mjm.geom_size[3, 0])
    step = 2 * mjm.hfield_size[1, :2] / [mjm.hfield_ncol[1] - 1, mjm.hfield_nrow[1] - 1]
    width = min(mujoco.mjMAXCONPAIR, int(2 * np.prod(np.ceil(2 * radius / step) + 1)))
    shape = (1, 2 + width)
    buffers = {f'cand_{key}': np.full((*shape, *tail), np.nan, dtype) for key, tail in FIELDS.items()}
    tols = metrics.Tolerances.load()
    sizes = []
    path = ('west', 'east', 'south', 'north', 'sw', 'nw', 'se') if case == 'tour' else (case,)
    path = [CASES[key] for key in path]
    for frame, center in enumerate((INTERIOR, *path, CORNER, INTERIOR, OUT)):
        data = _frame(mjm, center, dtype, case == 'tour')
        xpos = data.geom_xpos.astype(dtype)
        xmat = data.geom_xmat.astype(dtype).reshape(-1, 3, 3)
        if not frame:
            pad = sphere.hfield_sphere_pair(fields[0], xpos[:1], xmat[:1], xpos[2:3], dtype(mjm.geom_size[2, 0]))
            active = np.flatnonzero(pad.valid[0])
            buffers = _write(buffers, 0, 2, pad, active, pad.prism_id[active])
            neighbor = {key: value[:, :2].copy() for key, value in buffers.items()}
        window, visited, hits = boundary_sources(mjm, data, mjref)
        pair, ids, trace = _local_pair(fields[1], xpos[1], xmat[1], xpos[3], radius, monkeypatch)
        np.testing.assert_array_equal(ids, window)
        np.testing.assert_array_equal(trace, visited)
        sizes.append(len(window))
        if frame == 1:
            if case == 'capped':
                assert len(hits) > mujoco.mjMAXCONPAIR
            elif case == 'masked':
                assert 0 < len(visited) < len(window)
            elif case in ('outside', 'above'):
                assert not window
            else:
                assert hits
        np.testing.assert_array_equal(ids[pair.valid[0]], list(hits))
        if hits:
            actual = {f'contact_{key}': getattr(pair, key)[pair.valid] for key in FIELDS}
            expected = {f'contact_{key}': np.stack([hit[key] for hit in hits.values()]).reshape(-1, *tail)
                        for key, tail in FIELDS.items()}
            testing.assert_fields(actual, expected, SEGMENT, dtype=dtype)
        kept = np.flatnonzero(_limit_contacts(pair.valid, pair.dist, pair.pos)[0])
        sources = ids[kept]
        assert len(sources) == min(len(hits), mujoco.mjMAXCONPAIR)
        records = {origin: {'contact_pos': hit['pos'], 'contact_dist': hit['dist']} for origin, hit in hits.items()}
        assert _legal_selection(records, sources, dtype)
        offsets = pair.prism_id[kept] if len(ids) <= width else np.arange(len(kept))
        buffers = _write(buffers, 2, width, pair, kept, offsets)
        for key, value in buffers.items():
            np.testing.assert_array_equal(value[:, :2], neighbor[key])
        slots = [1] + [2 + (window.index(source) if len(window) <= width else rank)
                       for rank, source in enumerate(sources)]
        live = buffers['cand_dist'][0] != CONTACT_INACTIVE_DIST
        np.testing.assert_array_equal(np.flatnonzero(live), slots)
        for key in ('cand_pos', 'cand_frame'):
            np.testing.assert_array_equal(buffers[key][0, ~live], 0)
        source = mjref.contacts(mjm, data)
        assert len(source['dist']) == len(slots)
        replay = None
        if dtype == np.float32:
            replay = [metrics.replay32_source(mjm, data.geom_xpos, data.geom_xmat, source)]
            if case == 'tour' and buffers['cand_frame'][0, 1, 0, 2] * source['frame'][0, 2] < 0:
                source = _other_tied_face(source, data.geom_xpos[2], mjm.geom_size[2, 0], 0)
            if len(hits) > width:
                source = {key: np.stack([values[0], *(hits[origin][key] for origin in sources)])
                          for key, values in source.items()}
        got = {key.replace('cand_', 'contact_'): value for key, value in buffers.items()}
        geoms = np.column_stack((mjm.pair_geom1, mjm.pair_geom2))
        got['contact_geom'] = np.repeat(geoms, [2, width], axis=0)[None]
        got['contact_includemargin'] = np.zeros(shape, dtype)
        np.testing.assert_array_equal(got['contact_geom'][0, slots], source['geom'])
        np.testing.assert_array_equal(np.repeat(mjm.pair_dim, [2, width])[slots], source['dim'])
        match = metrics.match_contacts(mjm, [source], got, SEGMENT, tols, np.dtype(dtype).name, dtype,
                                       pointwise=True, replay=replay)
        errors = [result.line() for result in match.results if not result.ok]
        assert not errors, errors
        assert sorted(match.slot_to_mj[0]) == slots
        testing.assert_fields({key: value[0, slots] for key, value in buffers.items()},
                              dict(cand_dist=source['dist'], cand_pos=source['pos'],
                                   cand_frame=source['frame'].reshape(-1, 3, 3)), SEGMENT, dtype=dtype)
    assert sizes[0] > sizes[-3] < sizes[-2] and sizes[-1] == 0
