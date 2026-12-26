"""Conservative SPH conduction followed by phase-dependent viscous drag."""

import numpy as np

from neuron_sim.primitives.vector_math.reference import norm
from neuron_sim.mpm.thermal.mpm_phase_enthalpy.reference import _phase
from neuron_sim.sph.core.sph_pair_force_gather import sph_pair_force_gather


def sph_enthalpy_phase(pos, vel, mass, density, enthalpy, specific_heat, solidus, liquidus,
                       latent_heat, conductivity, solid_viscosity, liquid_viscosity,
                       smoothing_length, dt, valid, pair, pair_valid):
    """Advance total H = m(c T + L f) and velocity on supplied undirected slots.

    pos and vel are (E,N,3), particle states (E,N), materials scalar or (E,N),
    dt scalar or (E,). Feed enthalpy (J) and vel back for the next explicit step.
    f is linear across the temperature interval or latent plateau. With L=0
    only sensible heat remains; coincident phase lines count equality as solid.

    pair_heat (E,P,2) is inward energy using old T and harmonic conductivity.
    Zero conductivity insulates without disabling drag. pair_force (E,P,2,3)
    uses old velocity and mean endpoint viscosity interpolated at the new f.
    Each enabled slot counts once. Inactive particles retain H and velocity
    with zero derived fields. Isolated particles still recover their phase.
    """
    pos = np.asarray(pos)
    dtype = pos.dtype
    if pos.ndim != 3 or pos.shape[-1] != 3 or dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 pos (env, particle, 3)')
    vel, mass, density, enthalpy = (np.asarray(value, dtype=dtype) for value in (vel, mass, density, enthalpy))
    valid = np.asarray(valid, dtype=bool)
    if vel.shape != pos.shape or not mass.shape == density.shape == enthalpy.shape == valid.shape == pos.shape[:2]:
        raise ValueError('expected matching velocity and particle fields')
    radius = np.asarray(smoothing_length, dtype=dtype)
    step = np.asarray(dt, dtype=dtype)
    if radius.ndim or not np.isfinite(radius) or radius <= 0:
        raise ValueError('expected positive finite smoothing_length')
    if step.shape not in ((), (len(pos),)) or not np.isfinite(step).all() or np.any(step < 0):
        raise ValueError('expected finite nonnegative dt scalar or (env,)')
    step = np.broadcast_to(step, (len(pos),))

    def material(value):
        field = np.asarray(value, dtype=dtype)
        if field.shape not in ((), mass.shape):
            raise ValueError('expected scalar or (env, particle) material')
        return np.broadcast_to(field, mass.shape)

    capacity, lower, upper, latent, conduct, solid, liquid = map(material, (
        specific_heat, solidus, liquidus, latent_heat, conductivity, solid_viscosity, liquid_viscosity))
    active = valid & np.isfinite(pos).all(axis=-1) & np.isfinite(vel).all(axis=-1)
    active &= (mass > 0) & (density > 0) & (capacity > 0)
    for field in (mass, density, enthalpy, capacity):
        active &= np.isfinite(field)
    if (any(not np.isfinite(field[active]).all() for field in (lower, upper, latent, conduct, solid, liquid))
            or np.any(active & ((upper < lower) | (latent < 0) | (conduct < 0) | (solid < 0) | (liquid < 0)))):
        raise ValueError('expected ordered phase lines and finite nonnegative transport and latent coefficients')

    pair = np.asarray(pair)
    flags = np.asarray(pair_valid, dtype=bool)
    if flags.ndim != 2 or len(flags) != len(pos) or pair.shape != (*flags.shape, 2) or pair.dtype.kind not in 'iu':
        raise ValueError('expected integer pair (env, slot, 2) and pair_valid (env, slot)')
    env, slot = np.nonzero(flags)
    ends = pair[env, slot]
    if np.any(ends < 0) or np.any(ends >= mass.shape[1]) or np.any(ends[:, 0] == ends[:, 1]):
        raise ValueError('enabled pairs require distinct in-range particle IDs')
    keep = active[env[:, None], ends].all(axis=1)
    env, slot, ends = env[keep], slot[keep], ends[keep]
    distance = norm(pos[env, ends[:, 0]] - pos[env, ends[:, 1]])
    inside = distance < radius
    env, slot, ends = env[inside], slot[inside], ends[inside]
    left, right = (env, ends[:, 0]), (env, ends[:, 1])
    kernel = dtype.type(45 / np.pi) / radius**6 * (radius - distance[inside])
    weight = kernel * ((mass[left] / density[left]) * (mass[right] / density[right]))

    phase = (mass[active] * capacity[active], lower[active], upper[active], mass[active] * latent[active])
    temperature = np.zeros_like(mass)
    temperature[active], _ = _phase(enthalpy[active], *phase)
    total = conduct[left] + conduct[right]
    mean = np.divide(2 * conduct[left] * conduct[right], total, out=np.zeros_like(total), where=total > 0)
    transfer = step[env] * mean * weight * (temperature[right] - temperature[left])
    pair_heat = np.zeros(pair.shape, dtype=dtype)
    pair_heat[env, slot, 0] = transfer
    pair_heat[env, slot, 1] = -transfer
    heat = np.zeros_like(mass)
    np.add.at(heat, (env[:, None], ends), pair_heat[env, slot])
    updated = enthalpy.copy()
    np.add(updated, heat, out=updated, where=heat != 0)

    fraction = np.zeros_like(mass)
    temperature[active], fraction[active] = _phase(updated[active], *phase)
    viscosity = np.zeros_like(mass)
    viscosity[active] = solid[active] * (1 - fraction[active]) + liquid[active] * fraction[active]
    drag = (viscosity[left] + viscosity[right]) * 0.5 * weight
    pair_force = np.zeros((*pair.shape, 3), dtype=dtype)
    pair_force[env, slot, 0] = drag[:, None] * (vel[right] - vel[left])
    pair_force[env, slot, 1] = -pair_force[env, slot, 0]
    force, _ = sph_pair_force_gather(pair, pair_force[:, :, 0], flags, mass.shape[1])
    velocity = vel.copy()
    moving = np.nonzero(active & (step[:, None] > 0) & np.any(force != 0, axis=-1))
    velocity[moving] += (step[moving[0]] / mass[moving])[:, None] * force[moving]
    return dict(pair_heat=pair_heat, heat=heat, enthalpy=updated, temperature=temperature,
                liquid_fraction=fraction, viscosity=viscosity, pair_force=pair_force, force=force, vel=velocity)
