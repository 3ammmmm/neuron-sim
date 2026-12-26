"""Heat exchange between MPM and SPH particles after each step of the joined mpm-sph link.

The temperatures are the MPM added field ``temperature`` and the SPH ``temperature``, both taken from the state
after the step and both written back. The MPM material of each particle is the frame's added ``material_id``,
or material 0 when the frame keeps none; it selects the conductivity and the heat-capacity curve. The SPH
particles take ``sph_capacity`` (total J/K) and ``sph_material``; invalid particles of either side do not
exchange.

A valid particle whose position, temperature or (MPM) mass is not finite does not exchange either and keeps its
temperature: the SPH step freezes a particle whose position became non-finite and leaves it out, and one such
particle must not stop the term for every environment. The other particles of its environment and every other
environment exchange as usual.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.coupling.wiring import _joined


def entry(sim, device, *, sph_capacity, mpm_conductivity, sph_conductivity, knot_temperature, specific_heat,
          reference_temperature, reference_enthalpy, smoothing_length, substeps, sph_material=0, mpm_fixed=False,
          sph_fixed=False):
    frame = _joined.mpm_frame(sim, 'mpm_sph_heat', 'particle_position', 'particle_mass', 'particle_valid',
                              'temperature')
    fluid = sim.solver('sph').read('pos', 'temperature', 'valid')
    mass = frame['particle_mass']
    dtype = mass.dtype
    shape = fluid['temperature'].shape
    mpm_live = live(frame['particle_valid'], frame['particle_position'], frame['temperature'], mass)
    sph_live = live(fluid['valid'], fluid['pos'], fluid['temperature'])
    mpm_out = frame['particle_valid'] & ~mpm_live
    sph_out = fluid['valid'] & ~sph_live
    result = ops.run('mpm_sph_heat', clean(frame['particle_position'], mpm_out), clean(frame['temperature'], mpm_out),
                     clean(mass, mpm_out), _joined.mpm_material(sim, mass.shape), mpm_live,
                     _joined.mask(mpm_fixed, mass.shape),
                     clean(fluid['pos'], sph_out).astype(dtype), clean(fluid['temperature'], sph_out).astype(dtype),
                     _joined.real(sph_capacity, shape, dtype), np.array(np.broadcast_to(sph_material, shape)),
                     sph_live, _joined.mask(sph_fixed, shape), np.asarray(mpm_conductivity, dtype),
                     np.asarray(sph_conductivity, dtype), np.asarray(knot_temperature, dtype),
                     np.asarray(specific_heat, dtype), np.asarray(reference_temperature, dtype),
                     np.asarray(reference_enthalpy, dtype), smoothing_length, dtype.type(sim._model.opt.timestep),
                     int(substeps), device=device)
    mpm_temperature = np.asarray(_joined.output(result, 'mpm_temperature'), dtype)
    sim.solver('mpm').write(temperature=np.where(mpm_out, frame['temperature'], mpm_temperature).astype(dtype))
    sph_temperature = np.asarray(_joined.output(result, 'sph_temperature'), fluid['temperature'].dtype)
    sim.solver('sph').write(temperature=np.where(sph_out, fluid['temperature'], sph_temperature))
    return result


def live(valid, position, *fields):
    """(env, particle) bool: the ``valid`` particles whose ``position`` (env, particle, 3) and every field of
    ``fields`` (env, particle) or (env, particle, ...), such as a velocity, are finite in every component."""
    finite = np.asarray(valid, bool) & np.isfinite(position).all(axis=-1)
    for field in fields:
        field = np.isfinite(field)
        finite &= field.all(axis=tuple(range(finite.ndim, field.ndim)))
    return finite


def clean(field, out):
    """``field`` (env, particle, ...) with the particles ``out`` set to zero, so no operator sees their non-finite
    values; ``field`` itself when ``out`` is empty."""
    if not out.any():
        return field
    field = np.array(field, copy=True)
    field[out] = 0
    return field
