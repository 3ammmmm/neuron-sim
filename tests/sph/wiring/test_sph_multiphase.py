"""The ``before`` term ``sph_multiphase`` against the operator on the frame the step starts from."""

from neuron_sim import ops
from tests.sph.wiring.test_sph_compression_loss import before_term, one, same, simulation, state


def _two_phases():
    data = state()
    data.material_id[:, 2:] = 1
    return data


def test_multiphase_before_step():
    multiphase = ops.reference('sph_multiphase')

    def update(fields, dt, solver):
        vel = fields['vel'].copy()
        for env in range(len(vel)):
            row = one(fields, env)
            vel[env] = multiphase(row['pos'], row['vel'], row['mass'], row['density'], row['material_id'],
                                  fields['support'][env], 4., dt[env:env + 1], row['valid'], row['pair'],
                                  row['pair_valid'])['vel'][0]
        return {'vel': vel}

    expected = before_term(_two_phases(), update)
    sim = simulation(_two_phases(), terms=(ops.Use('sph_multiphase', pair_coefficient=4.),))
    sim.step()
    same(sim, expected)
