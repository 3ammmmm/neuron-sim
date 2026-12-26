"""sph_porous_cloth on the joined sph-cloth link, against the operator on the state both topics just advanced to."""

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from neuron_sim import ops
from tests.cloth.wiring import case
from tests.coupling.wiring.test_cloth_pbd_heat import ZERO_LOAD
from tests.coupling.wiring.test_sph_cloth_pressure import SAMPLES, joined

CONSTANTS = dict(triangles=SAMPLES['triangles'], smoothing_length=1.5, porosity=.5, impedance=2.)


def test_sph_porous_cloth():
    plain = joined(cloth=(ZERO_LOAD,))
    porous = joined(ops.Use('sph_porous_cloth', **CONSTANTS), cloth=(ZERO_LOAD,))
    plain.step()
    porous.step()
    fluid = plain.solver('sph').read('pos', 'vel', 'mass', 'density', 'pressure', 'valid')
    cloth = plain.solver('cloth').read('position', 'velocity', 'fixed', 'count', 'cloth_applied_force')
    present = np.arange(cloth['position'].shape[1]) < cloth['count'].reshape(-1, 1)
    fixed = cloth['fixed'] | ~present
    expected = ops.reference('sph_porous_cloth')(
        fluid['pos'], fluid['vel'], fluid['mass'], fluid['density'], fluid['pressure'], fluid['valid'],
        cloth['position'], cloth['velocity'], SAMPLES['triangles'], 1.5, .5, 2., np.float32(case.DT), fixed=fixed)
    force = np.where(fixed[..., None], 0, expected['node_force'])
    assert np.any(expected['coupled'])
    state = porous.solver('sph').read('mass', 'vel', 'valid')
    assert_allclose(state['mass'], expected['mass'])
    assert_allclose(state['vel'], expected['vel'])
    assert_array_equal(state['valid'], expected['valid'])
    applied = porous.solver('cloth').read('cloth_applied_force')['cloth_applied_force']
    assert_allclose(applied - cloth['cloth_applied_force'], force, atol=1e-6)


def test_frozen_particle_stays_valid():
    """A valid SPH particle of environment 1 with a NaN position (one the SPH step froze) is left out of the
    exchange and stays as the SPH step keeps it: valid, with its own position, velocity and mass."""
    from neuron_sim.coupling.wiring import sph_porous_cloth as wiring

    sim = joined(cloth=(ZERO_LOAD,))
    sim.step()
    solver = sim.solver('sph')
    fluid = solver.read('pos', 'vel', 'mass', 'valid')
    slot = (1, int(np.flatnonzero(fluid['valid'][1])[0]))
    pos = fluid['pos'].copy()
    pos[slot] = np.nan
    solver.write(pos=pos)
    wiring.entry(sim, 'reference', **CONSTANTS)
    state = solver.read('pos', 'vel', 'mass', 'valid')
    assert state['valid'][slot]
    assert np.isnan(state['pos'][slot]).all()
    assert_array_equal(state['vel'][slot], fluid['vel'][slot])
    assert_array_equal(state['mass'][slot], fluid['mass'][slot])
