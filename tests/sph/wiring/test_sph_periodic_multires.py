"""The step variant ``advance='periodic'`` with ``support='particle'`` against ``sph_periodic_multires``."""

from neuron_sim import ops
from tests.sph.wiring.test_sph_implicit_viscosity import close, groups
from tests.sph.wiring.test_sph_periodic_step import BOX, box_state, periodic


def test_periodic_multires_variant():
    data = box_state()
    data.smoothing_length[:] = [.5, .4375, .375, .5]
    sim, fields = periodic(data, support='particle')

    def expected(group, radius):
        params = group['material_params']
        result = ops.reference('sph_periodic_multires')(
            group['pos'], group['vel'], group['mass'], group['valid'], BOX.origin, BOX.box_size, BOX.periodic,
            group['smoothing_length'], params[..., 0], params[..., 1], group['external_force'], group['dt'],
            group['crossings'], eos='linear')
        return {name: result[name] for name in ('pos', 'vel', 'crossings', 'density')}

    want = groups(fields, expected)
    assert want['crossings'][:, 3, 0].tolist() == [1, 1]
    close(sim.solver('sph').read(*want), want)
