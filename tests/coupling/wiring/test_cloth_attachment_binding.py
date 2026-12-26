"""``sim.tool('cloth_attachment_binding', ...)`` against ``cloth_attachment_binding.bind`` on the same cloth model."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from neuron_sim import coupling
from neuron_sim.coupling.cloth_rigid import cloth_attachment_binding as binding
from neuron_sim.coupling.cloth_rigid.cloth_attachment_binding import AttachmentId
from neuron_sim.sim import Sim
from tests.coupling.cloth_rigid.test_cloth_attachment_binding import ANCHORS, FREE, GATED, scene

XML = '''<mujoco><option timestep="0.03125" gravity="0 0 0"/>
<worldbody><body><joint type="slide" axis="1 0 0"/><inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/></body>
</worldbody></mujoco>'''
TABLES = ('faces', 'seam_sides', 'anchor_id', 'body', 'local_offset', 'attachment_id', 'attachment_face',
          'attachment_seam', 'attachment_anchor', 'weights', 'stiffness', 'damping')


def _same(actual, expected):
    assert actual.model is expected.model
    assert actual.nbody == expected.nbody
    for name in TABLES:
        equal(getattr(actual, name), getattr(expected, name), err_msg=name)


def test_declaration_with_mesh_before_attach():
    model, _, _ = scene(3)
    sim = Sim(XML, 3, 'reference')
    table = sim.tool('cloth_attachment_binding', mesh=model, anchors=ANCHORS, attachments=[FREE, GATED])
    _same(table, binding.bind(model, sim._model.nbody, ANCHORS, [FREE, GATED]))
    with pytest.raises(KeyError, match='not attached'):
        sim.tool('cloth_attachment_binding', anchors=ANCHORS, attachments=[FREE])


@pytest.mark.simulator
def test_declaration_on_the_attached_link():
    model, data, _ = scene(3, np.float32)
    sim = Sim(XML, 3, 'reference')
    table = binding.bind(model, sim._model.nbody, ANCHORS, [FREE, GATED])
    sim.attach(coupling.Options(coupling.Link('cloth', 'rigid', mesh=model, snapshot=data,
                                              attachments=table.links(data.env_id))))
    swapped = sim.tool('cloth_attachment_binding', anchors=ANCHORS, attachments=[GATED, FREE])
    _same(swapped, binding.bind(model, sim._model.nbody, ANCHORS, [GATED, FREE]))
    sim.solver('coupling').write(attachments=swapped.links(data.env_id, active={AttachmentId(0): False}))
    state = sim.solver('coupling').read('exchange_attachment_id', 'exchange_active')
    equal(state['exchange_attachment_id'], [[9, 0]] * 3)
    equal(state['exchange_active'], [[True, False]] * 3)
