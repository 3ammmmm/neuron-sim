"""Recover both families' sparse source slots after one body crosses a cell."""

from dataclasses import replace
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
import pytest

from tests.support import fixtures as testing
from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST, make_contact_layout
from neuron_sim.runtime.loader import put_model
from neuron_sim.contact.hfield.hfield_sphere_slot_ranges import hfield_sphere_slot_ranges
from neuron_sim.contact.core.mesh import make_convex
from neuron_sim.contact.hfield.hfield_mesh_pair_slots import pair_slots
from neuron_sim.contact.slots.multirecord_slot_map import multirecord_slot_map
from tests.support.contact.hfield_convex_exchange import hfield_convex_exchange
from tests.contact.hfield.test_hfield_candidate_scatter_behaviour import _write
from tests.contact.hfield.test_hfield_mesh_pair_slots import _tilted
from tests.contact.hfield.test_hfield_box_interval import _state
from tests.support.cases.hfield_convex_c_cases import BOX_XML, PENETRATING, TETRA_XML
from tests.contact.hfield.test_hfield_convex_pair import _overlap, _parallel_candidates, _prism, _solid


def _scene(kind, dtype):
    root = ET.fromstring(BOX_XML if kind == 'box' else TETRA_XML)
    ball = ET.SubElement(root.find('worldbody'), 'body')
    ET.SubElement(ball, 'freejoint')
    ET.SubElement(ball, 'geom', name='ball', type='sphere', size='.125')
    for geom in root.iter('geom'):
        geom.set('contype', '0')
    contact = ET.SubElement(root, 'contact')
    ET.SubElement(contact, 'pair', geom1='ground', geom2='solid', condim='6')
    ET.SubElement(contact, 'pair', geom1='ground', geom2='ball', condim='3')
    mjm = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
    for sizes in (mjm.geom_size, mjm.geom_rbound, mjm.hfield_size):
        sizes[:] = sizes.astype(dtype)
    model = put_model(mjm).cast(dtype)
    tables = make_convex(model)
    base = make_contact_layout(model)
    ranges, count = hfield_sphere_slot_ranges(tables.hfields, model.geom_dataid[base.pair_geom[:, 0]])
    np.testing.assert_array_equal(base.pair_dim, [3, 6])
    layout = replace(base, ncand=count, contact_dim=np.repeat(base.pair_dim, list(map(len, ranges))),
                     families=tuple(replace(family, slots=slice(span.start, span.stop))
                                    for family, span in zip(base.families, ranges, strict=True)),
                     candidates={key: ((pair, ranges[pair].start, len(ranges[pair])),)
                                 for key, ((pair, _, _),) in base.candidates.items()})
    return mjm, model, tables, layout, ranges


def _ball_sources(mjm, state):
    """The sphere intersects both triangles near the diagonal, but no cell edge."""
    ball = mjm.geom('ball').id
    center = state.geom_xpos[ball]
    extent = mjm.hfield_size[0, :2]
    cells = np.array([mjm.hfield_ncol[0], mjm.hfield_nrow[0]]) - 1
    step = 2 * extent / cells
    cell, local = np.divmod(center[:2] + extent, step)
    radius = mjm.geom_size[ball, 0]
    assert np.min(np.minimum(local, step - local)) > radius
    assert np.hypot(center[2], (local[0] - local[1]) / np.sqrt(2)) < radius
    return 2 * int(cell[1] * cells[0] + cell[0]) + np.arange(2)


def _check_pair(mjm, state, records, kind, span, geoms, dim, fields, maps, dtype):
    from tests.support.mujoco_reference import metrics

    rows = np.flatnonzero(np.all(records['geom'] == geoms, axis=1))
    ref = {name: values[rows] for name, values in records.items()}
    np.testing.assert_array_equal(ref['dim'], dim)
    if kind == 'sphere':
        sources = _ball_sources(mjm, state)
    else:
        vertices = _solid(mjm, state, kind)
        prisms = [_prism(mjm, state, index) for index in range(len(span))]
        sources = np.flatnonzero([_overlap(prism, vertices) for prism in prisms])
        if dtype == np.float32:
            for local, (index, row) in enumerate(zip(sources, rows, strict=True)):
                legal = _parallel_candidates(prisms[index], vertices, state.contact[row])
                actual = fields['pos'][span.start + index]
                ref['pos'][local] = legal[np.argmin(np.linalg.norm(legal - actual, axis=1))]

    slots = span.start + sources
    assert len(slots) == len(rows) > 0 and np.any(slots != rows)
    forward = np.full(state.ncon, -1)
    reverse = np.full(len(fields['dist']), -1)
    forward[rows], reverse[slots] = slots, rows
    np.testing.assert_array_equal(maps[0], forward)
    np.testing.assert_array_equal(maps[1], reverse)
    np.testing.assert_array_equal(np.flatnonzero(fields['active'][span]), sources)
    table = {'contact_geom': np.tile(geoms, (1, len(span), 1)),
             'contact_includemargin': np.zeros((1, len(span)), dtype)}
    segment = 'narrowphase_hfield_' + kind
    for name in ('dist', 'pos', 'frame'):
        values = fields[name][span]
        assert values.dtype == dtype
        np.testing.assert_array_equal(values[~fields['active'][span]], CONTACT_INACTIVE_DIST if name == 'dist' else 0)
        key = 'contact_' + name
        table[key] = values[None]
        testing.assert_fields({key: values[sources]}, {key: ref[name].reshape(values[sources].shape)},
                              segment, dtype=dtype)
    match = metrics.match_contacts(mjm, [ref], table, segment, metrics.Tolerances.load(),
                                   np.dtype(dtype).name, dtype, pointwise=True)
    errors = [result.line() for result in match.results if not result.ok]
    assert not errors, errors
    return slots


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('kind', ['box', 'mesh'])
@pytest.mark.parametrize('moving', ['convex', 'sphere'])
@pytest.mark.parametrize('nenv', [1, 2])
def test_shared_sources(monkeypatch, dtype, kind, moving, nenv):
    from tests.support.mujoco_reference import mjref

    mjm, model, tables, layout, ranges = _scene(kind, dtype)
    buffers = {name: np.full((nenv, layout.ncand, *tail), np.nan, dtype) for name, tail in
               [('cand_dist', ()), ('cand_pos', (3,)), ('cand_frame', (3, 3))]}
    moved = int(moving == 'convex')
    still = 1 - moved
    previous = []
    for step in (0, 1):
        states = []
        for env in range(nenv):
            phase = step ^ env
            pose = list(_tilted(.24 * phase))
            pose[2] = .35 if kind == 'box' else .41
            solid = pose if moved else PENETRATING
            ball = (-.22 if moved or not phase else .78, -.25, .1, 1, 0, 0, 0)
            state = _state(mjm, (*solid, *ball), dtype)
            mujoco.mj_collision(mjm, state)
            states.append(state)
        packed = [mjref.contacts(mjm, state) for state in states]
        xpos = np.stack([state.geom_xpos for state in states]).astype(dtype)
        xmat = np.stack([state.geom_xmat for state in states]).astype(dtype).reshape(nenv, -1, 3, 3)
        for pair in ((0, 1) if step == 0 else (1, 0)):
            if pair == 1 and kind == 'mesh':
                hull = tables.hulls[tables.geom_convex[layout.pair_geom[pair, 1]]]
                buffers = pair_slots(layout, pair, tables.hfields[0], hull, xpos, xmat, **buffers)
            else:
                buffers = _write(model, tables, layout, pair, ranges[pair], xpos, xmat, buffers)
        to_slot, to_row = hfield_convex_exchange(layout, 6, buffers, packed)
        for env, state in enumerate(states):
            fields = {name.removeprefix('cand_'): values[env] for name, values in buffers.items()}
            fields['active'] = fields['dist'] < 0
            maps = (multirecord_slot_map(layout, 3, fields, packed[env]), (to_slot[env], to_row[env]))
            slots = [_check_pair(mjm, state, packed[env], family, ranges[pair], layout.pair_geom[pair],
                                 layout.pair_dim[pair], fields, maps[pair], dtype)
                     for pair, family in enumerate(('sphere', kind))]
            assert sum(map(len, slots)) == state.ncon
            if step == 0:
                previous.append((slots, {name: values[ranges[still]].copy() for name, values in fields.items()}))
            else:
                old, saved = previous[env]
                np.testing.assert_array_equal(slots[still], old[still])
                for name, values in saved.items():
                    np.testing.assert_array_equal(fields[name][ranges[still]], values, strict=True)
                assert not np.intersect1d(old[moved] // 2, slots[moved] // 2).size
                np.testing.assert_array_equal(maps[moved][1][old[moved]], -1)
