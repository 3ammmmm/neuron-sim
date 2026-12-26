"""mpm_cloth_exchange on the joined mpm-cloth link: one call of the row replaces the MPM particle velocities and
adds the cloth node impulses over the timestep to ``cloth_applied_force``; then the Sim steps."""

import numpy as np
from numpy.testing import assert_allclose

import neuron_sim as ns
from neuron_sim import ops
from neuron_sim.sim import Sim
from tests.coupling.wiring.test_cloth_cable_coupling import call
from tests.coupling.wiring.test_cloth_pbd_heat import NENV, ZERO_LOAD, cloth_options
from tests.coupling.wiring.test_mpm_cable_exchange import GRID_SHAPE, grid
from tests.mpm.wiring.test_advance import DT, _values

XML = f'''<mujoco><option timestep="{DT}" gravity="0 0 0"/>
<custom><numeric name="mpm_nparticle" data="3"/><numeric name="mpm_grid_shape" data="3 2 2"/>
<numeric name="mpm_nneighbor" data="8"/></custom>
<worldbody><body><joint type="slide"/><geom size=".1" mass="1"/></body></worldbody></mujoco>'''
USE = ops.Use('mpm_cloth_exchange', face=np.array([[0, 1, 2], [0, 3, 1]]), sample_face=np.array([0, 1]),
              barycentric=np.array([[1 / 3, 1 / 3, 1 / 3], [.5, .25, .25]], np.float32), friction=.5)


def joined(*terms):
    """The MPM step-entry frame and the cloth panel (taking added forces) attached together and, with ``terms``,
    the joined mpm-cloth link running them."""
    options = (ns.mpm.Options(state=_values(NENV)), cloth_options(ZERO_LOAD, dt=DT))
    if terms:
        options += (ns.coupling.Options(ns.coupling.Link('mpm', 'cloth'), terms=terms),)
    sim = Sim(XML, NENV, 'reference')
    sim.attach(*options)
    return sim


def test_mpm_cloth_exchange():
    sim = joined(USE)
    frame = sim.solver('mpm').read('particle_position', 'particle_mass', 'particle_velocity', 'particle_valid',
                                   'grid_position')
    cloth = sim.solver('cloth').read('position', 'velocity', 'mass', 'fixed', 'count', 'cloth_applied_force')
    call(sim, USE)
    present = np.arange(cloth['position'].shape[1]) < cloth['count'].reshape(-1, 1)
    fixed = cloth['fixed'] | ~present | (cloth['mass'] <= 0)
    origin, spacing = grid(frame)
    constants = USE.options()
    expected = ops.reference('mpm_cloth_exchange')(
        frame['particle_position'], frame['particle_mass'], frame['particle_velocity'], frame['particle_valid'],
        origin, spacing, GRID_SHAPE, cloth['position'], cloth['velocity'],
        np.where(fixed, 0, cloth['mass']).astype(np.float32), fixed, constants['face'], constants['sample_face'],
        constants['barycentric'], .5)
    assert_allclose(sim.solver('mpm').read('particle_velocity')['particle_velocity'], expected.particle_velocity)
    assert_allclose(sim.solver('cloth').read('cloth_applied_force')['cloth_applied_force'],
                    cloth['cloth_applied_force'] + np.where(fixed[..., None], 0, expected.node_impulse / DT))
    sim.step()
