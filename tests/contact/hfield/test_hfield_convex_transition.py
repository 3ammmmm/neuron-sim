"""Check two successive route writes against fresh C witnesses on the height-field terrain."""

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
from neuron_sim.contact.hfield.hfield_convex_pair import contacts
from neuron_sim.contact.hfield.hfield_convex_route.reference import route
from tests.support.cases.hfield_convex_c_cases import BOX_XML, TETRA_XML
from tests.contact.hfield.test_hfield_convex_cross_cell_source import _source


def _scene(xml, dtype):
    root = ET.fromstring(xml)
    body = root.find('worldbody/body')
    neighbors = dict(type='box', size='.1 .1 .1', pos='0 0 4')
    body.insert(list(body).index(body.find('geom')), ET.Element('geom', name='left', **neighbors))
    ET.SubElement(body, 'geom', name='right', **neighbors)
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
    model.geom_size[:] = model.geom_size.astype(dtype)
    model.hfield_size[:] = model.hfield_size.astype(dtype)
    numpy_ref = loader.put_model(model).cast(dtype)
    tables = make_convex(numpy_ref)
    layout = make_contact_layout(numpy_ref)
    names = [model.geom(index).name for index in layout.pair_geom[:, 1]]
    assert names == ['left', 'solid', 'right']
    ranges, stop = hfield_sphere_slot_ranges(tables.hfields, numpy_ref.geom_dataid[layout.pair_geom[:, 0]])
    candidates = {key: ((pair, ranges[pair].start, len(ranges[pair])),)
                  for key, ((pair, _, _),) in layout.candidates.items()}
    family = replace(layout.families[0], slots=slice(0, stop))
    layout = replace(layout, candidates=candidates, ncand=stop, families=(family,),
                     contact_dim=np.repeat(layout.pair_dim, [len(interval) for interval in ranges]))
    pair = names.index('solid')
    ground, solid = layout.pair_geom[pair]
    terrain = tables.hfields[numpy_ref.geom_dataid[ground]]
    hull = tables.hulls[tables.geom_convex[solid]]
    return model, layout, pair, ranges[pair], terrain, hull


def _poses(model, locations, height, dtype):
    quat = np.array([.94, .19, -.23, .11])
    states = []
    for location in locations:
        state = mujoco.MjData(model)
        state.qpos[:3] = np.array([location, .48, height], dtype=dtype)
        state.qpos[3:] = (quat / np.linalg.norm(quat)).astype(dtype)
        mujoco.mj_kinematics(model, state)
        state.geom_xpos[:] = state.geom_xpos.astype(dtype)
        state.geom_xmat[:] = state.geom_xmat.astype(dtype)
        states.append(state)
    return states


@pytest.mark.parametrize('kind,xml,height', [('box', BOX_XML, .35), ('mesh', TETRA_XML, .41)])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [1, 2])
def test_transition(kind, xml, height, dtype, nenv):
    model, layout, pair, interval, terrain, hull = _scene(xml, dtype)
    ground, solid = layout.pair_geom[pair]
    tag = np.arange(1, nenv * layout.ncand + 1, dtype=dtype).reshape(nenv, -1)
    seeds = dict(cand_dist=-tag, cand_pos=tag[..., None] + np.arange(3, dtype=dtype),
                 cand_frame=tag[..., None, None] + np.arange(9, dtype=dtype).reshape(3, 3))
    buffers = {name: value.copy() for name, value in seeds.items()}
    target = slice(interval.start, interval.stop)
    segment = f'narrowphase_hfield_{kind}'
    cells = []
    for locations in [(0., .24), (.24, 0.)]:
        states = _poses(model, locations[:nenv], height, dtype)
        xpos = np.stack([state.geom_xpos for state in states]).astype(dtype)
        xmat = np.stack([state.geom_xmat for state in states]).astype(dtype).reshape(nenv, -1, 3, 3)
        records = contacts(terrain, hull, xpos[:, ground], xmat[:, ground], xpos[:, solid], xmat[:, solid])
        buffers = route(layout, pair, records, **buffers)
        frame_cells = []
        for env, ref in enumerate(testing.staged(model, states, 'mj_collision')):
            assert ref.ncon == 1
            contact = ref.contact[0]
            np.testing.assert_array_equal(contact.geom, [ground, solid])
            assert contact.dist < 0
            row, col, triangle = _source(model, contact)
            frame_cells.append((row, col))
            prism = 2 * (row * (model.hfield_ncol[0] - 1) + col) + triangle
            slot = interval[prism]
            active = np.arange(len(interval)) == prism
            testing.assert_fields({'valid': buffers['cand_dist'][env, target] < 0}, {'valid': active},
                                  segment, dtype=dtype)
            testing.assert_fields({name: value[env, slot] for name, value in buffers.items()},
                                  dict(cand_dist=contact.dist, cand_pos=contact.pos,
                                       cand_frame=contact.frame.reshape(3, 3)), segment, dtype=dtype)
            for name, value in buffers.items():
                np.testing.assert_array_equal(value[env, target][~active],
                                              CONTACT_INACTIVE_DIST if name == 'cand_dist' else 0)
        for name, value in buffers.items():
            np.testing.assert_array_equal(value[:, :interval.start], seeds[name][:, :interval.start])
            np.testing.assert_array_equal(value[:, interval.stop:], seeds[name][:, interval.stop:])
        cells.append(frame_cells)
    assert all(before != after for before, after in zip(*cells, strict=True))
