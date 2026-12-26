"""The step variant ``pressure='dual'`` against ``sph_dual_pressure`` on the frame the step starts from."""

import numpy as np

from neuron_sim import ops
from neuron_sim.sph.core.sph_fluid_step.reference import _poly6
from tests.sph.wiring.test_sph_compression_loss import state
from tests.sph.wiring.test_sph_implicit_viscosity import close, groups, kicked, variant


def test_dual_pressure_variant():
    actual, fields, plain = variant(state(), pressure='dual', pressure_iterations=(4, 4))

    def expected(group, radius):
        _, vel, _ = kicked(group, group['viscous_force'])
        pair, flags = group['pair'], group['pair_valid']
        env, slot = np.nonzero(flags)
        grad_i = np.zeros((*flags.shape, 3), np.float32)
        grad_i[env, slot] = _poly6(group['pos'], group['mass'], group['active'], radius, env, pair[env, slot])[1]
        projected = ops.reference('sph_dual_pressure')(
            group['pos'], vel, group['mass'], group['density'], group['material_params'][..., 0], group['active'],
            np.zeros_like(group['valid']), pair, flags, grad_i, group['dt'], 4, 4)
        return {'pos': projected['pos'], 'vel': projected['vel']}

    want = groups(fields, expected)
    assert not np.allclose(want['vel'], plain['vel'], rtol=0, atol=1e-7)
    close(actual, want)
