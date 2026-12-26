"""Heat exchange between MPM particles and points of the FEM surface after each step of the joined mpm-fem link.

``faces`` (triangle, 3) are FEM nodes and ``samples`` (sample, 2) pair a particle slot of the MPM frame with a
triangle; ``barycentric`` places the sample on it. The temperatures are the MPM added field ``temperature`` and
the FEM ``temperature``, both taken from the state after the step and both written back; the triangles are at
the FEM positions after the step. The MPM material of each particle is the frame's added ``material_id``, or
material 0 when the frame keeps none; it selects the heat-capacity curve.

A valid MPM particle whose temperature or mass is not finite does not exchange and keeps its temperature; the
other particles of its environment exchange as usual. An environment whose FEM diverged (a non-finite position or
temperature on a node of a triangle that a sample names) does not exchange: the operator sees a finite stand-in
for the row with the environment switched off, and both the MPM and the FEM temperatures of the row stay as the
step left them. When every environment is such a row the term does not run.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.coupling.wiring import _joined
from neuron_sim.coupling.wiring.mpm_sph_heat import clean


def entry(sim, device, *, knot_temperature, specific_heat, reference_temperature, reference_enthalpy, capacity,
          faces, samples, barycentric, area_fraction, conductance, sample_active=True, node_fixed=False,
          particle_fixed=False):
    frame = _joined.mpm_frame(sim, 'mpm_fem_surface_heat', 'particle_mass', 'particle_valid', 'temperature')
    solid = sim.solver('fem').read('position', 'temperature')
    mass = frame['particle_mass']
    dtype = mass.dtype
    faces, samples = np.asarray(faces), np.asarray(samples)
    bad = diverged(solid['position'], solid['temperature'], faces, samples)
    if bad.all():
        return None
    valid = frame['particle_valid']
    finite = np.isfinite(frame['temperature']) & np.isfinite(mass)
    mpm_live = np.asarray(valid, bool) & finite
    mpm_out = valid & ~finite
    result = ops.run('mpm_fem_surface_heat', clean(mass, mpm_out), clean(frame['temperature'], mpm_out),
                     _joined.mpm_material(sim, mass.shape), mpm_live, np.asarray(knot_temperature, dtype),
                     np.asarray(specific_heat, dtype), np.asarray(reference_temperature, dtype),
                     np.asarray(reference_enthalpy, dtype), _joined.stand_in(solid['position'], bad).astype(dtype),
                     _joined.stand_in(solid['temperature'], bad).astype(dtype),
                     _joined.real(capacity, solid['temperature'].shape, dtype), faces, samples,
                     np.asarray(barycentric, dtype), area_fraction, conductance, dtype.type(sim._model.opt.timestep),
                     env_active=~bad, sample_active=np.asarray(sample_active), node_fixed=np.asarray(node_fixed),
                     particle_fixed=np.asarray(particle_fixed), device=device)
    particle = np.asarray(_joined.output(result, 'particle_temperature'), dtype)
    particle = np.where(mpm_out, frame['temperature'], particle)
    sim.solver('mpm').write(temperature=_joined.keep(particle, frame['temperature'], bad).astype(dtype))
    node_temperature = np.asarray(_joined.output(result, 'node_temperature'), solid['temperature'].dtype)
    sim.solver('fem').write(temperature=_joined.keep(node_temperature, solid['temperature'], bad))
    return result


def diverged(position, temperature, faces, samples):
    """(env,) bool: the rows with a non-finite FEM ``position`` (env, node, 3) or ``temperature`` (env, node) on a
    node of a triangle of ``faces`` (triangle, 3) that ``samples`` (sample, 2) name."""
    nodes = np.unique(np.asarray(faces)[np.asarray(samples)[:, 1]])
    return ~(np.isfinite(np.asarray(position)[:, nodes]).all(axis=(1, 2))
             & np.isfinite(np.asarray(temperature)[:, nodes]).all(axis=1))
