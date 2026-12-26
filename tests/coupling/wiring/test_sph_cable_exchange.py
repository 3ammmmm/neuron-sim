"""sph_cable_exchange on the joined sph-cable link: after one step, one call of the row replaces the SPH velocities
and adds the cable node forces to the cable's bound frame; then the Sim steps.

``joined`` attaches the SPH unit case and the cable case together on the simulator; the other tests of the
sph-cable link import it.
"""

import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim import ops
from tests.cable.core import test_cable_step_entry as cases
from tests.cable.wiring.test_cable_buoyancy import close
from tests.coupling.wiring.test_cable_pbd_heat import cable_options, cable_sim
from tests.coupling.wiring.test_cloth_cable_coupling import call, controls
from tests.coupling.wiring.test_cloth_pbd_heat import NENV
from tests.sph.wiring.test_sph_compression_loss import CONFIG, state

EDGES = np.array([[0, 1], [1, 2], [2, 3], [3, 4]])
USE = ops.Use('sph_cable_exchange', edges=EDGES, smoothing_length=10., axial_drag=.5, transverse_drag=2.)


def joined(*terms):
    """The SPH unit case and the cable case attached together on the simulator and, with ``terms``, the joined
    sph-cable link running them."""
    options = (ns.sph.Options(CONFIG, state(nenv=NENV)), cable_options())
    if terms:
        options += (ns.coupling.Options(ns.coupling.Link('sph', 'cable'), terms=terms),)
    return cable_sim(*options)


def cable_side(sim):
    """The committed cable as flat slots: position, velocity, inverse mass of the bound frame, held nodes."""
    snapshot = sim.solver('cable').committed()
    inverse = controls(sim)[..., 0].reshape(NENV, -1)
    live = snapshot['node_id'].reshape(NENV, -1) >= 0
    held = snapshot['fixed'].reshape(NENV, -1) | ~live | (inverse <= 0)
    return (snapshot['position'].reshape(NENV, -1, 3), snapshot['velocity'].reshape(NENV, -1, 3),
            np.where(held, 0, inverse).astype(np.float32), live, held)


@pytest.mark.simulator
def test_sph_cable_exchange():
    sim = joined(USE)
    sim.step()
    fluid = sim.solver('sph').read('pos', 'vel', 'mass', 'density', 'valid')
    position, velocity, inverse, live, held = cable_side(sim)
    before = controls(sim)
    call(sim, USE)
    expected = ops.reference('sph_cable_exchange')(
        fluid['pos'], fluid['vel'], fluid['mass'], fluid['density'], fluid['valid'], position, velocity, inverse,
        EDGES, 10., .5, 2., np.float32(cases.DT), node_valid=live, fixed=held)
    assert np.any(expected.particle_force)
    close(sim.solver('sph').read('vel')['vel'], expected.vel)
    close(controls(sim)[..., 1:4] - before[..., 1:4],
          np.where(held[..., None], 0, expected.node_force).reshape(before[..., 1:4].shape))
    sim.step()
