"""The step variant ``pressure='rotating'`` against ``sph_rotating_equilibrium`` on the frame the step starts from."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.sph.wiring.test_sph_compression_loss import CONFIG, simulation, state
from tests.sph.wiring.test_sph_implicit_viscosity import close, groups, kicked
from tests.sph.wiring.test_sph_rotating_domain import FRAME, MOVED, framed

GRAVITY = (0., 0., -9.8125)
SURFACE = (0., 0., .5)


def test_rotating_equilibrium_variant():
    data = state()
    sim, fields = framed(data, CONFIG, pressure='rotating', gravity=GRAVITY, free_surface=SURFACE)

    def expected(group, radius):
        balance = ops.reference('sph_rotating_equilibrium')(
            group['pos'], group['vel'], group['mass'], group['valid'], group['density'], group['pressure'],
            group['material_params'][:, 0, 0], GRAVITY, SURFACE, radius, group['dt'], FRAME['omega'],
            FRAME['frame_pos'], FRAME['frame_quat'], FRAME['frame_vel'])
        pos, vel, _ = kicked(group, group['viscous_force'], balance['acceleration'])
        return {'pos': pos, 'vel': vel, 'frame_pos': balance['frame_pos'], 'frame_quat': balance['frame_quat']}

    want = groups(fields, expected)
    plain = simulation(data)
    plain.step()
    assert not np.allclose(want['vel'], plain.solver('sph').read('vel')['vel'], rtol=0, atol=1e-7)
    actual = sim.solver('sph').read('pos', 'vel', *MOVED)
    close({name: actual[name] for name in want}, want)
    assert_array_equal(actual['frame_vel'], np.broadcast_to(np.float32(FRAME['frame_vel']), (2, 3)))
    assert_array_equal(actual['frame_omega'], np.broadcast_to(np.float32(FRAME['omega']), (2, 3)))
