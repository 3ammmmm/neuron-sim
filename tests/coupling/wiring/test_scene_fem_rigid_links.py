"""scene_fem_rigid_links as a tool: the explicit FEM-to-rigid attachments of a scene dictionary, built into the
declaration the fem-rigid link takes, against binding the same attachments directly."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import coupling
from neuron_sim.coupling.fem_rigid.fem_rigid_exchange import reference as fem_rigid_exchange
from neuron_sim.coupling.fem_rigid.fem_rigid_exchange import static as exchange
from neuron_sim.coupling.fem_rigid.scene_fem_rigid_links import parse_fem_rigid_links
from neuron_sim.sim import Sim
from tests.fem.core.test_fem_step_state import _case

XML = '''<mujoco><option timestep="0.015625" gravity="0 0 0"/>
<worldbody><body name="arm"><joint type="hinge" axis="0 0 1"/>
<inertial pos=".125 0 0" mass="2" diaginertia=".5 .5 1"/></body></worldbody></mujoco>'''
ARRAYS = ('node_id', 'element_id', 'link_id', 'tets', 'owner', 'weights', 'body_id', 'local_anchor')


def _scene(mesh):
    return {'bodies': {'arm': {'xpos': [.125, 0, 0], 'xquat': [1, 0, 0, 0]}},
            'assets': {'block': {'reference': mesh.reference, 'tets': mesh.tets}},
            'links': [{'body': 'arm', 'asset': 'block', 'tet': 0, 'point': [.25, .25, .125]},
                      {'body': 'arm', 'asset': 'block', 'tet': 1, 'weights': [.25, .25, .25, .25]}]}


def _linked(declaration, count):
    mesh, nodes = _case(count)
    controls = exchange.make_data(declaration, count)
    controls.active[:] = True
    controls.stiffness[:] = [2, 1]
    controls.damping[:] = [.125, .25]
    sim = Sim(XML, count, 'reference')
    sim.attach(coupling.Options(coupling.Link('fem', 'rigid', mesh=mesh, data=nodes, declaration=declaration,
                                              controls=controls)))
    sim.step()
    return sim.solver('coupling').read('qfrc_coupling', 'position')


def test_scene_fem_rigid_links_tool():
    mesh, _ = _case(3)
    scene = _scene(mesh)
    sim = Sim(XML, 3, 'reference')
    result = sim.tool('scene_fem_rigid_links', scene=scene, node_id=mesh.node_id, element_id=mesh.element_id)
    parsed = parse_fem_rigid_links(scene)
    assert len(result.links) == len(parsed)
    for link, reference in zip(result.links, parsed, strict=True):
        assert (link.body_id, link.asset, link.tet) == (reference.body_id, reference.asset, reference.tet)
        for name in ('nodes', 'weights', 'point', 'local_anchor'):
            assert_array_equal(getattr(link, name), getattr(reference, name))
    expected = fem_rigid_exchange.bind(mesh.reference, mesh.tets, np.stack([link.point for link in parsed]),
                                       np.array([[0], [1]]), np.array([1, 1]),
                                       np.stack([link.local_anchor for link in parsed]), sim._model.nbody,
                                       node_id=mesh.node_id, element_id=mesh.element_id)
    for name in ARRAYS:
        assert_array_equal(getattr(result.declaration, name), getattr(expected, name), err_msg=name)
    actual, reference = _linked(result.declaration, 3), _linked(expected, 3)
    for name in actual:
        assert_array_equal(actual[name], reference[name], err_msg=name)
