"""mpm_cable_exchange on the joined mpm-cable link: one call of the row replaces the MPM particle velocities and
adds the cable node impulses over the timestep to the cable's bound frame; then the Sim steps.

``joined`` attaches the MPM step-entry frame and the cable case together on the simulator; the other tests of
the mpm-cable link import it.
"""

import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim import ops
from tests.cable.core import test_cable_step_entry as cases
from tests.cable.wiring.test_cable_buoyancy import close
from tests.coupling.wiring.test_cable_pbd_heat import cable_options
from tests.coupling.wiring.test_cloth_cable_coupling import call, controls
from tests.coupling.wiring.test_cloth_pbd_heat import NENV
from tests.mpm.wiring.test_advance import _values

GRID_SHAPE = (3, 2, 2)
XML = f'''<mujoco><option timestep="{cases.DT}" gravity="0 0 0"/>
<custom><numeric name="cable_ncable" data="1"/><numeric name="cable_capacity" data="5"/>
<numeric name="mpm_nparticle" data="3"/><numeric name="mpm_grid_shape" data="3 2 2"/>
<numeric name="mpm_nneighbor" data="8"/></custom>
<worldbody><body><joint type="slide"/><geom size="0.1" mass="1"/></body></worldbody></mujoco>'''
USE = ops.Use('mpm_cable_exchange', edges=np.array([[0, 1], [1, 2], [2, 3]]), sample_edge=np.array([0, 2, 1]),
              coordinate=np.array([.5, .25, .75], np.float32), coefficient=.5)


def joined(*terms, mpm=(), added=None):
    """The MPM step-entry frame (with ``mpm`` terms and ``added`` fields) and the cable case attached together on
    the simulator and, with ``terms``, the joined mpm-cable link running them."""
    from neuron_sim.sim import Sim

    options = (ns.mpm.Options(state=_values(NENV), terms=mpm, added=added), cable_options())
    if terms:
        options += (ns.coupling.Options(ns.coupling.Link('mpm', 'cable'), terms=terms),)
    sim = Sim(XML, NENV, 'sim')
    sim.attach(*options)
    return sim


def grid(frame):
    """Origin and spacing of the MPM grid, which every environment of the frame shares."""
    from neuron_sim.mpm.wiring import _thermal

    origin, spacing = _thermal.geometry(frame['grid_position'], GRID_SHAPE, 0)
    for row in range(1, len(frame['grid_position'])):
        other = _thermal.geometry(frame['grid_position'], GRID_SHAPE, row)
        assert np.array_equal(other[0], origin) and np.array_equal(other[1], spacing)
    return origin, spacing


@pytest.mark.simulator
def test_mpm_cable_exchange():
    sim = joined(USE)
    frame = sim.solver('mpm').read('particle_position', 'particle_mass', 'particle_velocity', 'particle_valid',
                                   'grid_position')
    snapshot = sim.solver('cable').committed()
    before = controls(sim)
    call(sim, USE)
    inverse = before[..., 0].reshape(NENV, -1)
    held = snapshot['fixed'].reshape(NENV, -1) | (snapshot['node_id'].reshape(NENV, -1) < 0) | (inverse <= 0)
    origin, spacing = grid(frame)
    constants = USE.options()
    expected = ops.reference('mpm_cable_exchange')(
        frame['particle_position'], frame['particle_mass'], frame['particle_velocity'], frame['particle_valid'],
        snapshot['position'].reshape(NENV, -1, 3), snapshot['velocity'].reshape(NENV, -1, 3),
        np.where(held, 0, inverse).astype(np.float32), constants['coordinate'], .5, held, True, origin=origin,
        spacing=spacing, grid_shape=GRID_SHAPE, edges=constants['edges'], sample_edge=constants['sample_edge'])
    close(sim.solver('mpm').read('particle_velocity')['particle_velocity'], expected.particle_velocity)
    close(controls(sim)[..., 1:4] - before[..., 1:4],
          np.where(held[..., None], 0, expected.node_impulse / np.float32(cases.DT)).reshape(before[..., 1:4].shape))
    sim.step()


@pytest.mark.simulator
def test_a_nan_particle_velocity_holds_its_row():
    """A NaN velocity on a valid particle of environment 1 neither spreads nor stops the batch: the particle
    velocities of that row stay as they were, its cable takes no load, and the other rows exchange as in the run
    without it."""
    clean, held = joined(USE), joined(USE)
    frame = held.solver('mpm').read('particle_velocity', 'particle_valid')
    value = frame['particle_velocity'].copy()
    value[1, int(np.flatnonzero(frame['particle_valid'][1])[0])] = np.nan
    held.solver('mpm').write(particle_velocity=value)
    before = (held.solver('mpm').read('particle_velocity')['particle_velocity'], controls(held))
    call(clean, USE)
    call(held, USE)
    after = (held.solver('mpm').read('particle_velocity')['particle_velocity'], controls(held))
    expected = (clean.solver('mpm').read('particle_velocity')['particle_velocity'], controls(clean))
    for kept, new, want in zip(before, after, expected, strict=True):
        np.testing.assert_array_equal(new[1], kept[1])
        close(new[[0, 2]], want[[0, 2]])
    assert np.isfinite(controls(held)).all()
