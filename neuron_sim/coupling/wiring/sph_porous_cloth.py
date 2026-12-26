"""Mass and momentum exchange through porous cloth triangles after each step of the joined sph-cloth link.

``triangles`` (F, 3) name cloth node slots (as the cloth state lays them out), wound from side 0 to side 1. The
particles are the SPH state after the step with the density and pressure of that step; the triangles are at the
cloth positions and velocities after the step. The operator's particle masses, velocities and validity replace
the SPH ``mass``, ``vel`` and ``valid``; its cloth node forces join the cloth's ``cloth_applied_force`` for the
coming step. Fixed cloth nodes and slots past the live count take no load.

Only a particle the exchange drains to zero mass loses ``valid``. A valid particle the operator leaves out (a
non-finite position, velocity, mass, density or pressure, or no positive mass or density: a particle the SPH
step froze or left out) keeps its ``valid`` with its mass and velocity, as the SPH step keeps it.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.coupling.wiring import _joined


def entry(sim, device, *, triangles, smoothing_length, porosity, impedance, active=True):
    fluid = sim.solver('sph').read('pos', 'vel', 'mass', 'density', 'pressure', 'valid')
    cloth = sim.solver('cloth').read('position', 'velocity', 'fixed', 'count')
    applied = _joined.cloth_force(sim, 'sph_porous_cloth')
    dtype = fluid['pos'].dtype
    fixed = cloth['fixed'] | ~_joined.cloth_present(cloth)
    result = ops.run('sph_porous_cloth', fluid['pos'], fluid['vel'], fluid['mass'], fluid['density'],
                     fluid['pressure'], fluid['valid'], cloth['position'].astype(dtype),
                     cloth['velocity'].astype(dtype), np.asarray(triangles), smoothing_length, porosity, impedance,
                     dtype.type(sim._model.opt.timestep), fixed=fixed, active=active, device=device)
    valid = np.asarray(fluid['valid'], bool)
    untouched = valid & ~live(fluid)
    sim.solver('sph').write(mass=np.asarray(_joined.output(result, 'mass'), fluid['mass'].dtype),
                            vel=np.asarray(_joined.output(result, 'vel'), fluid['vel'].dtype),
                            valid=np.where(untouched, valid, np.asarray(_joined.output(result, 'valid'), bool)))
    force = np.where(fixed[..., None], 0, _joined.output(result, 'node_force'))
    sim.solver('cloth').write(cloth_applied_force=applied + force.astype(applied.dtype))
    return result


def live(fluid):
    """(env, particle) bool: the particles the operator exchanges, as it selects them: valid, with finite positive
    mass and density, finite pressure and finite position and velocity."""
    mass, density = np.asarray(fluid['mass']), np.asarray(fluid['density'])
    return (np.asarray(fluid['valid'], bool) & (mass > 0) & (density > 0) & np.isfinite(mass) & np.isfinite(density)
            & np.isfinite(fluid['pressure']) & np.isfinite(fluid['pos']).all(axis=-1)
            & np.isfinite(fluid['vel']).all(axis=-1))
