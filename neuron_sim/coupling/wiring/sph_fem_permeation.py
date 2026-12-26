"""Mass and momentum exchange through porous FEM surface triangles after each step of the joined sph-fem link.

``faces`` (F, 3) are FEM nodes wound from the fluid side to the solid side. The particles are the SPH state after
the step with its pressure; the triangles are at the FEM positions after the step. The fluid mass each face takes
in or gives back is kept by the link as ``permeation_inventory`` (env, F), seeded by the constant ``inventory``.
The operator's particle masses replace the SPH ``mass`` (particle velocities are unchanged); its node forces over
the model timestep change the FEM ``velocity`` of the free nodes by their inverse masses.

A valid particle whose position, velocity, mass or pressure is not finite (a particle the SPH step froze) takes
no part: the operator sees it as not valid, and it keeps its mass. The other particles of its environment
permeate as usual, and no NaN reaches the FEM velocities.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.coupling.wiring import _joined
from neuron_sim.coupling.wiring.mpm_sph_heat import clean, live
from neuron_sim.runtime import attach
from neuron_sim.runtime.layout import FieldSpec

FIELD = 'permeation_inventory'


def state(sim, constants):
    """The face store of the link, seeded by the constant ``inventory``.

    ``faces`` must be an integer (face, 3) table and ``inventory`` finite, >= 0 (where ``face_valid``) and
    broadcastable to (env, face); an OptionsError names the constant (and the row) otherwise.
    """
    from neuron_sim.errors import OptionsError

    missing = [name for name in ('faces', 'inventory') if name not in constants]
    if missing:
        raise OptionsError(f"coupling Options.terms: 'sph_fem_permeation' needs the constants {', '.join(missing)}")
    faces = attach.constant('coupling', 'sph_fem_permeation', 'faces', constants['faces'], integer=True, ndim=2,
                            width=3)
    shape = (sim._data.nenv, len(faces))
    # the operator takes a finite inventory >= 0 on every face it uses; face_valid leaves faces out
    value = attach.constant('coupling', 'sph_fem_permeation', 'inventory', constants['inventory'],
                            attach.FINITE_NONNEGATIVE, shape=shape, env=True, where=constants.get('face_valid', True))
    return (FieldSpec(FIELD, shape[1:], 'real', 'coupling', FIELD),), {FIELD: _joined.real(value, shape,
                                                                                          sim._data.dtype)}


def entry(sim, stored, device, *, faces, inventory, permeability, smoothing_length, solid_pressure=0,
          face_valid=True):
    fluid = sim.solver('sph').read('pos', 'vel', 'mass', 'valid', 'pressure')
    solid = sim.solver('fem').read('position', 'velocity', 'inv_mass', 'fixed')
    dtype = fluid['pos'].dtype
    dt = dtype.type(sim._model.opt.timestep)
    sph_live = live(fluid['valid'], fluid['pos'], fluid['vel'], fluid['mass'], fluid['pressure'])
    out = fluid['valid'] & ~sph_live
    result = ops.run('sph_fem_permeation', clean(fluid['pos'], out), clean(fluid['vel'], out),
                     clean(fluid['mass'], out), sph_live, clean(fluid['pressure'], out),
                     solid['position'].astype(dtype), solid['velocity'].astype(dtype), solid['fixed'], face_valid,
                     solid_pressure, np.asarray(stored, dtype), permeability, smoothing_length, dt,
                     faces=np.asarray(faces), device=device)
    mass = np.asarray(result['mass'], fluid['mass'].dtype)
    sim.solver('sph').write(mass=np.where(out, fluid['mass'], mass))
    inverse = np.where(solid['fixed'], 0, solid['inv_mass'])
    velocity = solid['velocity'] + (dt * inverse)[..., None] * result['node_force']
    sim.solver('fem').write(velocity=velocity.astype(solid['velocity'].dtype))
    return {'inventory': np.asarray(result['inventory'], dtype), 'result': result}
