"""Two pose-to-interval writers must coexist in one persistent candidate table."""

from dataclasses import replace
from itertools import product
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST, make_contact_layout
from neuron_sim.contact.hfield.hfield_sphere_slot_ranges import hfield_sphere_slot_ranges
from neuron_sim.contact.core.mesh import make_convex
from neuron_sim.contact.hfield.hfield_box_interval import write_interval
from neuron_sim.contact.hfield.hfield_mesh_pair_slots import pair_slots
from tests.contact.hfield.test_hfield_box_interval import _state
from tests.support.cases.hfield_convex_c_cases import BOX_XML, PENETRATING, TETRA_XML
from tests.contact.hfield.test_hfield_convex_pair import _overlap, _parallel_candidates, _prism


def _scene(dtype):
    root = ET.fromstring(TETRA_XML)
    world = root.find('worldbody')
    mesh = world.find('body')
    box = ET.fromstring(BOX_XML).find('worldbody/body')
    world.insert(list(world).index(mesh), box)
    box.find('geom').set('name', 'box')
    mesh.find('geom').set('name', 'mesh')
    ET.SubElement(mesh, 'geom', name='guard', type='box', size='.1 .1 .1', pos='0 0 4')
    for body in (box, mesh):
        for geom in body.findall('geom'):
            geom.set('contype', '0')
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
    model.geom_size[:] = model.geom_size.astype(dtype)
    model.hfield_size[:] = model.hfield_size.astype(dtype)
    numpy_ref = loader.put_model(model).cast(dtype)
    tables = make_convex(numpy_ref)
    layout = make_contact_layout(numpy_ref)
    names = ('box', 'mesh', 'guard')
    expected_pairs = [(model.geom('ground').id, model.geom(name).id) for name in names]
    np.testing.assert_array_equal(layout.pair_geom, expected_pairs)
    ranges, stop = hfield_sphere_slot_ranges(tables.hfields, numpy_ref.geom_dataid[layout.pair_geom[:, 0]])
    candidates = {(*geoms, layout.pair_dim[pair]): ((pair, slots.start, len(slots)),)
                  for pair, (geoms, slots) in enumerate(zip(expected_pairs, ranges, strict=True))}
    layout = replace(layout, candidates=candidates, ncand=stop,
                     families=(replace(layout.families[0], slots=slice(0, stop)),),
                     contact_dim=np.repeat(layout.pair_dim, [len(slots) for slots in ranges]))
    return model, layout, tables


def _check_pair(model, state, buffers, slots, prisms, kind, dtype):
    solid = model.geom(kind).id
    contacts = [contact for contact in state.contact if tuple(contact.geom) == (model.geom('ground').id, solid)]
    vertices = (np.array(list(product((-1, 1), repeat=3))) * model.geom_size[solid] if kind == 'box'
                else model.mesh_vert.astype(np.float64))
    vertices = vertices @ state.geom_xmat[solid].reshape(3, 3).T + state.geom_xpos[solid]
    active = np.array([_overlap(prism, vertices) for prism in prisms])
    segment = f'narrowphase_hfield_{kind}'
    testing.assert_fields({'valid': buffers['cand_dist'][0, slots] < 0}, {'valid': active}, segment, dtype=dtype)
    for name, value in buffers.items():
        np.testing.assert_array_equal(value[0, slots][~active], CONTACT_INACTIVE_DIST if name == 'cand_dist' else 0)
    for prism, contact in zip(np.flatnonzero(active), contacts, strict=True):
        actual = {name: value[0, slots.start + prism] for name, value in buffers.items()}
        testing.assert_fields(actual, dict(cand_dist=contact.dist, cand_frame=contact.frame.reshape(3, 3)),
                              segment, dtype=dtype)
        witnesses = _parallel_candidates(prisms[prism], vertices, contact) if dtype == np.float32 else [contact.pos]
        for index, pos in enumerate(witnesses):
            try:
                testing.assert_fields(actual, dict(cand_pos=pos), segment, dtype=dtype)
                break
            except AssertionError:
                if index + 1 == len(witnesses):
                    raise
    return np.flatnonzero(active)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('moving', ['box', 'mesh'])
@pytest.mark.parametrize('flat', [False, True], ids=['shared-prism', 'stationary-face'])
def test_shared_table(dtype, moving, flat):
    model, layout, tables = _scene(dtype)
    width = 2 * (model.hfield_nrow[0] - 1) * (model.hfield_ncol[0] - 1)
    slots = {'box': slice(0, width), 'mesh': slice(width, 2 * width)}
    tag = np.arange(1, layout.ncand + 1, dtype=dtype)[None, :]
    buffers = dict(cand_dist=-tag, cand_pos=tag[..., None] + np.arange(3, dtype=dtype),
                   cand_frame=tag[..., None, None] + np.arange(9, dtype=dtype).reshape(3, 3))
    quat = np.array([.94, .19, -.23, .11])
    still = 'mesh' if moving == 'box' else 'box'
    for step, horizontal in enumerate((0., .24)):
        poses = [PENETRATING if kind == still and flat else
                 (horizontal if kind == moving else 0., .48, height, *(quat / np.linalg.norm(quat)))
                 for kind, height in [('box', .35), ('mesh', .41)]]
        state = _state(model, np.concatenate(poses), dtype)
        xpos = state.geom_xpos.astype(dtype)[None, ...]
        xmat = state.geom_xmat.astype(dtype).reshape(1, -1, 3, 3)
        mujoco.mj_collision(model, state)
        prisms = [_prism(model, state, prism) for prism in range(width)]
        sources = {}
        for pair, kind in enumerate(('box', 'mesh')):
            ground, solid = layout.pair_geom[pair]
            hull = tables.hulls[tables.geom_convex[solid]]
            outside = np.ones(layout.ncand, dtype=bool)
            outside[slots[kind]] = False
            untouched = {name: value[:, outside] for name, value in buffers.items()}
            if kind == 'box':
                buffers = write_interval(layout, pair, tables.hfields[0], hull, xpos[:, ground], xmat[:, ground],
                                         xpos[:, solid], xmat[:, solid], **buffers)
            else:
                buffers = pair_slots(layout, pair, tables.hfields[0], hull, xpos, xmat, **buffers)
            for name, value in buffers.items():
                np.testing.assert_array_equal(value[:, outside], untouched[name])
            sources[kind] = _check_pair(model, state, buffers, slots[kind], prisms, kind, dtype)
        assert sources[moving].size == 1
        if step == 0:
            if not flat:
                np.testing.assert_array_equal(sources['box'], sources['mesh'])
            old_cell = sources[moving][0] // 2
            stationary = {name: value[:, slots[still]].copy() for name, value in buffers.items()}
        else:
            assert sources[moving][0] // 2 != old_cell
            for name, value in buffers.items():
                np.testing.assert_array_equal(value[:, slots[still]], stationary[name])
        assert sources[still].size > 1 if flat else sources[still].size == 1
