"""fem_interface_tie as a load term: two faces of one tetrahedron tied to two faces of the other.

The normal of each tie point is the current normal of its side-A triangle.
"""

import numpy as np

from neuron_sim import ops
from tests.fem.core.test_fem_step_state import _case
from tests.fem.wiring.test_fem_surface_load import boundary, check_load


def test_fem_interface_tie_term():
    mesh, data = _case()
    surface = boundary(mesh, data)
    nodes_a, nodes_b = surface.faces[surface.owner == 0][:2], surface.faces[surface.owner == 1][:2]
    weights = np.tile(np.array([.25, .25, .5], np.float32), (2, 1))
    constants = dict(nodes_a=nodes_a, weights_a=weights, nodes_b=nodes_b, weights_b=weights, area=.5,
                     normal_stiffness=40., tangent_stiffness=10., normal_damping=1., tangent_damping=.5, active=True)

    def force(mesh, entry):
        position, velocity = entry['position'], entry['velocity']
        corners = position[:, nodes_a]
        normal = np.cross(corners[:, :, 1] - corners[:, :, 0], corners[:, :, 2] - corners[:, :, 0])
        assert normal.shape == (len(position), 2, 3) and np.all(np.any(normal != 0, axis=-1))
        tie = ops.reference('fem_interface_tie')(position, velocity, nodes_a, weights, position, velocity, nodes_b,
                                                 weights, normal, .5, 40., 10., 1., .5, active=True)
        return tie.side_a.node_force + tie.side_b.node_force

    check_load('fem_interface_tie', constants, dict(active=False), force)


def test_padded_rows_that_are_not_live_are_not_read():
    """Inactive or zero-area rows may hold padding ids (out of range or -1), as the operator allows."""
    from numpy.testing import assert_array_equal

    from neuron_sim.fem.wiring import fem_interface_tie as glue

    mesh, data = _case()
    surface = boundary(mesh, data)
    nodes_a, nodes_b = surface.faces[surface.owner == 0][:2], surface.faces[surface.owner == 1][:2]
    weights = np.tile(np.array([.25, .25, .5], np.float32), (3, 1))
    zero = np.zeros_like(data.position)
    coefficients = (40., 10., 1., .5)
    expected = glue.run(zero, data.position, data.velocity, nodes_a, weights[:2], nodes_b, weights[:2], .5,
                        *coefficients, True, 'reference')['external_force']
    for pad in (mesh.nnode, mesh.nnode + 9, -1):
        padded_a, padded_b = (np.concatenate([nodes, np.full((1, 3), pad, nodes.dtype)])
                              for nodes in (nodes_a, nodes_b))
        for area, active in ((.5, np.array([True, True, False])), (np.array([.5, .5, 0], np.float32), True)):
            actual = glue.run(zero, data.position, data.velocity, padded_a, weights, padded_b, weights, area,
                              *coefficients, active, 'reference')['external_force']
            assert_array_equal(actual, expected)


def test_a_collapsed_triangle_holds_only_its_environment():
    """A live tie whose side-A triangle has collapsed in one environment has no normal there: that environment
    keeps its external force and the others get the same force as without it."""
    from numpy.testing import assert_array_equal

    from neuron_sim.fem.wiring import fem_interface_tie as glue

    mesh, data = _case(3)
    surface = boundary(mesh, data)
    nodes_a, nodes_b = surface.faces[surface.owner == 0][:2], surface.faces[surface.owner == 1][:2]
    weights = np.tile(np.array([.25, .25, .5], np.float32), (2, 1))
    coefficients = (40., 10., 1., .5)
    load = np.arange(data.position.size, dtype=np.float32).reshape(data.position.shape)
    clean = glue.run(load, data.position, data.velocity, nodes_a, weights, nodes_b, weights, .5, *coefficients,
                     True, 'reference')['external_force']
    for broken in ('collapsed', 'nan', 'inf'):
        position = data.position.copy()
        if broken == 'collapsed':
            position[1, nodes_a[0]] = position[1, nodes_a[0, 0]]
        else:
            position[1, nodes_a[0, 1]] = np.nan if broken == 'nan' else np.inf
        out = glue.run(load, position, data.velocity, nodes_a, weights, nodes_b, weights, .5, *coefficients, True,
                       'reference')['external_force']
        assert_array_equal(out[[0, 2]], clean[[0, 2]], err_msg=broken)
        assert_array_equal(out[1], load[1], err_msg=broken)
    position = data.position.copy()
    position[:, nodes_a[0]] = position[:, nodes_a[0, :1]]
    out = glue.run(load, position, data.velocity, nodes_a, weights, nodes_b, weights, .5, *coefficients, True,
                   'reference')['external_force']
    assert_array_equal(out, load)
