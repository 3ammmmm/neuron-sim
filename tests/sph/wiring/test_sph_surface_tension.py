"""The ``before`` term ``sph_surface_tension`` against the operator on the frame the step starts from."""

from neuron_sim import ops
from neuron_sim.sph.wiring._frame import neighbor_lists
from tests.sph.wiring.test_sph_compression_loss import before_term, one, same, simulation, state


def test_surface_tension_before_step():
    tension = ops.reference('sph_surface_tension')

    def update(fields, dt, solver):
        ids, flags = neighbor_lists(fields['pair'], fields['pair_valid'], fields['valid'].shape[1])
        vel = fields['vel'].copy()
        for env in range(len(vel)):
            row = one(fields, env)
            vel[env] = tension(row['pos'], row['vel'], row['mass'], row['density'], ids[env:env + 1],
                               flags[env:env + 1], fields['support'][env], .5, dt[env:env + 1],
                               row['valid'])['vel'][0]
        return {'vel': vel}

    expected = before_term(state(), update)
    sim = simulation(state(), terms=(ops.Use('sph_surface_tension', surface_tension=.5),))
    sim.step()
    same(sim, expected)
