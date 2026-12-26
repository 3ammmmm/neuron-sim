"""tactile_taxels on a decomposed mesh: a geom grid covers and reads every convex piece of the mesh.

The pad is the groove mesh (MJCF geom 0, three convex pieces, model geoms 0 to 2; it fills x and y in [0, 3]
and z in [0, 1]) with a ball resting on its top faces; in the third environment the ball rests on a later piece.
"""

import numpy as np
import pytest
from numpy.testing import assert_allclose

import neuron_sim as ns

pytest.importorskip('scipy')

from tests.contact.core.test_nonconvex_mesh import scene, surface  # noqa: E402
from tests.contact.wiring.test_nonconvex_contacts import ball_resting_on_the_groove  # noqa: E402


@pytest.fixture(scope='module')
def sim():
    return ball_resting_on_the_groove()


def pad_frame(sim, element):
    """World position ``(3,)`` and rotation ``(3, 3)`` of model geom ``element`` in the first environment."""
    frame = sim.read('geom_xpos', 'geom_xmat')
    return frame['geom_xpos'][0, element], frame['geom_xmat'][0, element].reshape(3, 3)


def top_face(sim, element):
    """The face of the geom frame whose outward normal is world +z."""
    _, rotation = pad_frame(sim, element)
    axis = int(np.argmax(np.abs(rotation[2])))
    return ('+' if rotation[2, axis] > 0 else '-') + 'xyz'[axis]


def test_geom_grid_covers_every_piece(sim):
    pieces = tuple(int(g) for g in np.flatnonzero(np.asarray(sim._model.geom_source) == 0))
    assert pieces == (0, 1, 2)
    grid = ns.sensors.taxel_grid(sim, geom='solid', face='+z')
    assert grid.element == 0 and grid.geoms == pieces
    # The grid box (u, v, n half sizes about the box centre) holds every vertex of the mesh.
    origin = grid.center - grid.depth * grid.axes[2]
    half = np.array([*grid.half, grid.depth])
    position, rotation = pad_frame(sim, grid.element)
    vertices = surface('groove')[0].astype(np.float64)
    local = ((vertices - position) @ rotation - origin) @ grid.axes.T
    assert (np.abs(local) <= half + 1e-9).all()
    # and is larger than the first piece's own box
    first = np.asarray(sim._model.geom_aabb, dtype=np.float64).reshape(-1, 6)[grid.element, 3:]
    assert np.prod(half) > np.prod(first) + 1e-9


def test_geom_grid_reads_contacts_on_every_piece(sim):
    grid = ns.sensors.taxel_grid(sim, geom='solid', shape=(3, 3), face=top_face(sim, 0))
    reading = sim.query('tactile_taxels', grid=grid)
    assert (reading.count >= 1).all()
    weight = float(np.asarray(sim._model.body_mass)[1]) * 9.81
    # the pad carries the weight of the ball in every environment, the one on a later piece included
    assert_allclose(reading.total[:, 2], -weight, rtol=5e-2)
    assert_allclose(reading.normal.sum(axis=(1, 2)), weight, rtol=5e-2)


def test_geom_grid_on_an_undecomposed_mesh_is_unchanged():
    plain = ns.Sim(scene('groove'), 1, 'cpu', np.float64)
    grid = ns.sensors.taxel_grid(plain, geom='solid')
    assert grid.geoms == (grid.element,)
    aabb = np.asarray(plain._model.geom_aabb, dtype=np.float64).reshape(-1, 6)[grid.element]
    assert_allclose(grid.center - grid.depth * grid.axes[2], aabb[:3], atol=1e-12)
    assert grid.half == (float(aabb[3]), float(aabb[4])) and grid.depth == float(aabb[5])
