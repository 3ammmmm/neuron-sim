"""The ``before`` term ``sph_wetting`` against the operator on the frame the step starts from."""

import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim import ops
from neuron_sim.sph.wiring._frame import neighbor_lists
from tests.sph.wiring.test_sph_compression_loss import CONFIG, before_term, one, same, simulation, state

WALLS = ns.sph.Config(4, 6, nboundary=2, nwall=1, nboundary_pair=4, origin=(-.5,) * 3, cell_size=.5,
                      viscosity=.03125)
ANGLE = np.array([[np.pi / 3]])
BOUNDARY = ('boundary_pos', 'boundary_mass', 'boundary_valid', 'wall_id', 'boundary_pair', 'boundary_pair_valid')


def _walled():
    data = state(WALLS)
    data.boundary_pos[:] = [[0., -.125, 0.], [.25, -.125, 0.]]
    data.boundary_mass[:] = .5
    data.boundary_valid[:] = True
    data.wall_id[:] = 0
    data.boundary_pair[:] = [[0, 0], [1, 1], [2, 0], [3, 1]]
    data.boundary_pair_valid[:] = True
    return data


def test_wetting_before_step():
    wetting, advance = ops.reference('sph_wetting'), ops.reference('sph_particle_step')

    def update(fields, dt, solver):
        walls = solver.read(*BOUNDARY)
        ids, flags = neighbor_lists(fields['pair'], fields['pair_valid'], fields['valid'].shape[1])
        vel = fields['vel'].copy()
        for env in range(len(vel)):
            row, wall = one(fields, env), one(walls, env)
            result = wetting(row['pos'], row['mass'], row['density'], row['valid'], row['material_id'],
                             ids[env:env + 1], flags[env:env + 1], wall['boundary_pos'], wall['boundary_mass'] / 1.,
                             wall['boundary_valid'], wall['wall_id'], wall['boundary_pair'],
                             wall['boundary_pair_valid'], fields['support'][env], .5, ANGLE)
            vel[env] = advance(row['pos'], row['vel'], row['mass'], result['force'], 0, dt[env:env + 1],
                               row['valid'])[1][0]
        return {'vel': vel}

    expected = before_term(_walled(), update, WALLS)
    term = ops.Use('sph_wetting', surface_tension=.5, contact_angle=ANGLE, rest_density=1.)
    sim = simulation(_walled(), WALLS, terms=(term,))
    sim.step()
    same(sim, expected)


def test_wetting_needs_wall_samples():
    term = ops.Use('sph_wetting', surface_tension=.5, contact_angle=ANGLE, rest_density=1.)
    sim = simulation(state(), CONFIG, terms=(term,))
    with pytest.raises(ValueError, match='wall samples'):
        sim.step()
