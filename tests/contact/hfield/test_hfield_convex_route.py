from dataclasses import replace
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST, make_contact_layout
from neuron_sim.contact.hfield.hfield_sphere_slot_ranges import hfield_sphere_slot_ranges
from neuron_sim.contact.core.mesh import make_convex
from neuron_sim.contact.hfield.hfield_convex_route.reference import route
from tests.support.cases.hfield_convex_c_cases import BOX_XML, TETRA_XML


def scene(dtype, variable):
    root = ET.fromstring(TETRA_XML)
    asset, body = root.find('asset'), root.find('worldbody/body')
    ET.SubElement(asset, 'hfield', name='strip', nrow='2', ncol='3', size='1 1 1 .1')
    world = root.find('worldbody')
    ET.SubElement(world, 'geom', name='strip', type='hfield', hfield='strip')
    box = ET.fromstring(BOX_XML).find('worldbody/body/geom')
    body.append(box)
    box.set('name', 'box')
    contact = ET.SubElement(root, 'contact')
    objects = ('left', 'box', 'solid', 'right')
    for name in objects:
        if name in ('left', 'right'):
            ET.SubElement(body, 'geom', name=name, type='box', size='.1 .1 .1')
        ground = 'ground' if variable and name == 'box' else 'strip'
        ET.SubElement(contact, 'pair', geom1=ground, geom2=name)
    for geom in world.iter('geom'):
        geom.set('contype', '0')
        geom.set('conaffinity', '0')
    mjm = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
    model = loader.put_model(mjm).cast(dtype)
    layout = make_contact_layout(model)
    objects_by_pair = [mjm.geom(index).name for index in layout.pair_geom[:, 1]]
    assert objects_by_pair == list(objects)
    if variable:
        slots, stop = hfield_sphere_slot_ranges(make_convex(model).hfields, model.geom_dataid[layout.pair_geom[:, 0]])
        candidates = {key: ((pair, slots[pair].start, len(slots[pair])),)
                      for key, ((pair, _, _),) in reversed(layout.candidates.items())}
        layout = replace(layout, candidates=candidates, ncand=stop,
                         families=(replace(layout.families[0], slots=slice(0, stop)),),
                         contact_dim=np.repeat(layout.pair_dim, [len(interval) for interval in slots]))
    return layout, objects_by_pair


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('variable', [False, True], ids=['native', 'unequal'])
def test_pair_routing(dtype, variable):
    layout, objects = scene(dtype, variable)
    nenv = 7
    tag = np.arange(nenv * layout.ncand, dtype=dtype).reshape(nenv, -1) + 1
    buffers = {'cand_dist': -tag, 'cand_pos': tag[..., None] + np.arange(3, dtype=dtype),
               'cand_frame': tag[..., None, None] + np.eye(3, dtype=dtype)}
    expected = {key: value.copy() for key, value in buffers.items()}
    box_width = 32 if variable else 4
    for name, start, width in [('solid', 4 + box_width, 4), ('box', 4, box_width)]:
        env, prism = np.indices((nenv, width))
        valid = (env + prism + (name == 'box')) % 3 == 0
        valid[0], valid[-1] = False, True
        label = (1000 * (1 + (name == 'box')) + 40 * env + prism).astype(dtype)
        pos = np.stack((label, -label, label + 1), axis=-1)
        axis = (env + prism) % 3
        normal = np.eye(3, dtype=dtype)[axis]
        frames = np.array([np.eye(3), [[0, 1, 0], [0, 0, 1], [1, 0, 0]],
                           [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]], dtype=dtype)
        records = valid, -label, pos, normal
        buffers = route(layout, objects.index(name), records, **buffers)
        slots = slice(start, start + width)
        expected['cand_dist'][:, slots] = np.where(valid, -label, CONTACT_INACTIVE_DIST)
        expected['cand_pos'][:, slots] = np.where(valid[..., None], pos, 0)
        expected['cand_frame'][:, slots] = np.where(valid[..., None, None], frames[axis], 0)
        testing.assert_fields(buffers, expected, 'narrowphase_hfield_convex', dtype=dtype)
        np.testing.assert_array_equal(buffers['cand_dist'] < 0, expected['cand_dist'] < 0)
        np.testing.assert_array_equal(buffers['cand_pos'][..., 0], expected['cand_pos'][..., 0])
