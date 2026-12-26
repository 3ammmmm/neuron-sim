"""The step variant ``wall='ghost'`` against ``sph_ghost_wall`` on the frame the step starts from."""

import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim import ops
from tests.runtime.test_step_extension_behaviour import XML
from tests.sph.wiring.test_sph_compression_loss import state
from tests.sph.wiring.test_sph_implicit_viscosity import close, groups, kicked, variant

WALLS = ns.sph.Config(4, 6, nboundary=2, nwall=1, nboundary_pair=4, origin=(-.5,) * 3, cell_size=.5,
                      viscosity=.03125)
NORMAL = np.broadcast_to(np.float32([0., 0., 1.]), (2, 2, 3)).copy()
GRAVITY = (0., 0., -1.)


def walled():
    """The four-particle state with two wall samples of one wall below it, each paired with two particles."""
    data = state(WALLS)
    data.boundary_pos[:] = [[0., 0., -.125], [.1875, .1875, -.125]]
    data.boundary_mass[:] = 1.
    data.boundary_valid[:] = True
    data.wall_id[:] = 0
    data.boundary_pair[:] = [[0, 0], [1, 0], [2, 1], [3, 1]]
    data.boundary_pair_valid[:] = True
    return data


def test_ghost_wall_variant():
    actual, fields, plain = variant(walled(), WALLS, wall='ghost', slip='slip', boundary_normal=NORMAL,
                                    gravity=GRAVITY)

    def expected(group, radius):
        ghost = ops.reference('sph_ghost_wall')(
            group['pos'], group['vel'], group['mass'], group['density'], group['pressure'], group['active'],
            group['boundary_pos'], NORMAL[:len(group['pos'])], group['boundary_mass'], group['boundary_valid'],
            group['wall_id'], group['wall_center'], group['wall_vel'], group['wall_omega'], group['boundary_pair'],
            group['boundary_pair_valid'], radius, WALLS.viscosity, GRAVITY, slip='slip')
        pos, vel, _ = kicked(group, group['force'] + np.where(group['active'][..., None], ghost[3] + ghost[4], 0))
        return {'pos': pos, 'vel': vel, 'reaction': ghost[5]}

    want = groups(fields, expected)
    assert not np.allclose(want['vel'], plain['vel'], rtol=0, atol=1e-7)
    close(actual, want)


def test_ghost_wall_slip_needs_normals():
    with pytest.raises(ValueError, match='boundary_normal'):
        ns.Sim(XML, 2, device='reference').attach(ns.sph.Options(WALLS, walled(), wall='ghost', slip='slip'))
