"""sph_fem_permeation on the joined sph-fem link, against the operator on the state both topics just advanced to
and the face store the link carries."""

import numpy as np
from numpy.testing import assert_allclose

from neuron_sim import ops
from tests.coupling.wiring.test_fem_pbd_binding import DT, NENV
from tests.coupling.wiring.test_sph_fem_heat_exchange import joined

FACES = np.array([[3, 1, 5]])
INVENTORY = np.full((NENV, 1), .25, np.float32)
CONSTANTS = dict(faces=FACES, inventory=INVENTORY, permeability=.5, smoothing_length=.5)


def test_sph_fem_permeation():
    plain, porous = joined(), joined(ops.Use('sph_fem_permeation', **CONSTANTS))
    plain.step()
    porous.step()
    fluid = plain.solver('sph').read('pos', 'vel', 'mass', 'valid', 'pressure')
    solid = plain.solver('fem').read('position', 'velocity', 'inv_mass', 'fixed')
    expected = ops.reference('sph_fem_permeation')(
        fluid['pos'], fluid['vel'], fluid['mass'], fluid['valid'], fluid['pressure'], solid['position'],
        solid['velocity'], solid['fixed'], True, 0, INVENTORY, .5, .5, DT, faces=FACES)
    assert not np.array_equal(expected['mass'], fluid['mass'])
    assert_allclose(porous.solver('sph').read('mass')['mass'], expected['mass'])
    inverse = np.where(solid['fixed'], 0, solid['inv_mass'])
    assert_allclose(porous.solver('fem').read('velocity')['velocity'],
                    solid['velocity'] + (DT * inverse)[..., None] * expected['node_force'], atol=1e-6)
    assert_allclose(porous.solver('coupling').read('permeation_inventory')['permeation_inventory'],
                    expected['inventory'])


def test_frozen_particle_takes_no_part():
    """A valid SPH particle of environment 1 with a NaN position and velocity (one the SPH step froze) neither
    turns permeation off for its row nor writes NaN into the FEM: it keeps its mass, and the rest exchange as the
    operator gives with that particle not valid."""
    from neuron_sim.coupling.wiring import sph_fem_permeation as wiring

    sim = joined()
    sim.step()
    solver = sim.solver('sph')
    fluid = solver.read('pos', 'vel', 'mass', 'valid', 'pressure')
    slot = (1, int(np.flatnonzero(fluid['valid'][1])[-1]))
    pos, vel = fluid['pos'].copy(), fluid['vel'].copy()
    pos[slot] = np.nan
    vel[slot] = np.nan
    solver.write(pos=pos, vel=vel)
    solid = sim.solver('fem').read('position', 'velocity', 'inv_mass', 'fixed')
    valid = fluid['valid'].copy()
    valid[slot] = False

    def kept(value):
        return np.where(valid.reshape(valid.shape + (1,) * (value.ndim - 2)), value, 0).astype(value.dtype)

    expected = ops.reference('sph_fem_permeation')(
        kept(pos), kept(vel), kept(fluid['mass']), valid, kept(fluid['pressure']), solid['position'],
        solid['velocity'], solid['fixed'], True, 0, INVENTORY, .5, .5, DT, faces=FACES)
    result = wiring.entry(sim, INVENTORY, 'reference', **CONSTANTS)
    mass = expected['mass'].copy()
    mass[slot] = fluid['mass'][slot]
    assert_allclose(solver.read('mass')['mass'], mass)
    velocity = sim.solver('fem').read('velocity')['velocity']
    assert np.isfinite(velocity).all()
    inverse = np.where(solid['fixed'], 0, solid['inv_mass'])
    assert_allclose(velocity, solid['velocity'] + (DT * inverse)[..., None] * expected['node_force'], atol=1e-6)
    assert_allclose(result['inventory'], expected['inventory'])
    assert np.any(expected['transfer'][1] != 0)
