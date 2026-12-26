"""Conservative interface heat exchange on a moving triangle mesh."""

import numpy as np

from neuron_sim.coupling.deformable.sph_cloth_heat.static import BINDING as BINDING


def sph_cloth_heat(pos, temperature, heat_capacity, valid, node_pos, node_temperature,
                   node_heat_capacity, fixed, triangles, sample_face, barycentric,
                   resistance, smoothing_length, dt, *, iterations=None, particle_fixed=False):
    """Advance one frame in pos precision (float32 or float64).

    Particle and node fields are (E,N) and (E,V), positions append xyz.
    Capacities are J/K. Shared triangles (F,3), sample_face (S,) and
    barycentric (S,3) define material points splitting current face area
    equally. Resistance (m² K/W), support radius and dt are scalar or (E,).
    Invalid active data freezes that environment; disabled particles and
    fixed capacities are ignored. Fixed temperatures are prescribed.

    weight (E,N,S) = sample area times max(1-r²/h²,0)². Each corner
    conducts in parallel with G = weight * barycentric / resistance.
    Without iterations (legacy kernel), assign each incident edge the fraction G/sum(G) of each endpoint's
    capacity, then integrate that two-capacity system exactly. Thus the
    decay rate is sum(Gp)/Cp + sum(Gv)/Cv (fixed term zero), and each
    free endpoint spends at most its capacity across all edges combined.
    corner_heat (E,N,S,3) is J into particles, opposite into nodes.
    heat_rate (E,N,S) is mean power into particles (W; zero for dt=0).
    heat and node_heat include all transfers; fixed_heat is the portion
    absorbed by reservoirs, external_heat (E,) their net supply to free DOFs.

    With nonnegative integer iterations, solve backward Euler from zero
    corner heat by synchronous relaxation. Each sweep uses the previous
    temperatures, then settles the new total heat against frame-start T.
    Relaxation is 1/(1 + 2 dt max_free(sum(G)/C)) per environment, or 1
    on fixed-fixed edges. Boolean particle_fixed broadcasts to (E,N);
    particle_fixed_heat follows fixed_heat's uptake sign. Neither fixed
    side needs capacity. Zero area or no support gives zero exchange.
    """
    if iterations is not None and (not isinstance(iterations, (int, np.integer))
                                   or isinstance(iterations, bool) or iterations < 0):
        raise ValueError('expected nonnegative integer iterations')
    pos = np.asarray(pos)
    dtype = pos.dtype
    if pos.ndim != 3 or pos.shape[-1] != 3 or dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 pos (E,N,3)')
    environments = len(pos)
    node_pos = np.asarray(node_pos, dtype=dtype)
    if node_pos.ndim != 3 or node_pos.shape[::2] != (environments, 3):
        raise ValueError('expected node_pos (E,V,3)')
    temperature, heat_capacity, node_temperature, node_heat_capacity = (
        np.asarray(field, dtype=dtype) for field in (temperature, heat_capacity, node_temperature, node_heat_capacity))
    valid, fixed = np.asarray(valid, bool), np.asarray(fixed, bool)
    particle_fixed = np.broadcast_to(particle_fixed, pos.shape[:2])
    if particle_fixed.dtype != np.bool_ or (iterations is None and particle_fixed.any()):
        raise ValueError('particle_fixed requires a boolean mask and explicit iterations')
    if (any(field.shape != pos.shape[:2] for field in (temperature, heat_capacity, valid))
            or any(field.shape != node_pos.shape[:2] for field in (node_temperature, node_heat_capacity, fixed))):
        raise ValueError('expected particle (E,N) and node (E,V) fields')
    triangles, sample_face = np.asarray(triangles), np.asarray(sample_face)
    if (triangles.ndim != 2 or triangles.shape[1] != 3 or triangles.dtype.kind not in 'iu'
            or np.any(triangles < 0) or np.any(triangles >= node_pos.shape[1])):
        raise ValueError('invalid triangles (F,3)')
    if (sample_face.ndim != 1 or sample_face.dtype.kind not in 'iu'
            or np.any(sample_face < 0) or np.any(sample_face >= len(triangles))):
        raise ValueError('invalid sample_face (S,)')
    bary = np.asarray(barycentric, dtype=dtype)
    if (bary.shape != (len(sample_face), 3) or not np.all(bary >= 0)
            or not np.all(np.abs(bary.sum(axis=1) - 1) <= 4 * np.finfo(dtype).eps)):
        raise ValueError('expected nonnegative barycentric triples summing to one')
    resistance, radius, step = (np.broadcast_to(np.asarray(value, dtype=dtype), (environments,))
                                for value in (resistance, smoothing_length, dt))
    good = (np.isfinite(resistance) & (resistance > 0) & np.isfinite(radius) & (radius > 0)
            & np.isfinite(step) & (step >= 0))
    finite_particle = np.isfinite(pos).all(axis=-1) & np.isfinite(temperature)
    capacity_ok = particle_fixed | (np.isfinite(heat_capacity) & (heat_capacity > 0))
    good &= np.all(~valid | (finite_particle & capacity_ok), axis=1)
    good &= np.isfinite(node_pos).all(axis=(1, 2)) & np.isfinite(node_temperature).all(axis=1)
    good &= np.all(fixed | (np.isfinite(node_heat_capacity) & (node_heat_capacity > 0)), axis=1)
    active = valid & good[:, None]
    moving = ~fixed & good[:, None]
    points = np.where(good[:, None, None], node_pos, 0)
    corners = points[:, triangles]
    edges = corners[:, :, 1:] - corners[:, :, :1]
    area = np.linalg.norm(np.cross(edges[:, :, 0], edges[:, :, 1]), axis=-1) / 2
    counts = np.bincount(sample_face.astype(np.intp), minlength=len(triangles))
    sample_area = area[:, sample_face] / counts[sample_face].astype(dtype)
    nodes = triangles[sample_face]
    sample_pos = (points[:, nodes] * bary[..., None]).sum(axis=2)
    offset = np.where(active[..., None], pos, 0)[:, :, None] - sample_pos[:, None]
    distance2 = (offset * offset).sum(axis=-1)
    kernel = np.maximum(1 - distance2 / np.where(good, radius, 1)[:, None, None]**2, 0)**2
    weight = np.where(active[..., None], kernel * sample_area[:, None], 0)
    conductance = (weight / np.where(good, resistance, 1)[:, None, None])[..., None] * bary

    def assemble(values):
        total = np.zeros_like(node_temperature)
        np.add.at(total, (np.arange(environments)[:, None, None], nodes), values.sum(axis=1))
        return total

    free = active & ~particle_fixed
    particle_rate = np.divide(conductance.sum(axis=(2, 3)), heat_capacity,
                              where=free, out=np.zeros_like(temperature))
    node_rate = np.divide(assemble(conductance), node_heat_capacity, where=moving, out=np.zeros_like(node_temperature))

    def settle(initial, gain, capacity, enabled):
        updated = initial.copy()
        change = enabled & (gain != 0)
        updated[change] += gain[change] / capacity[change]
        return updated

    duration = np.where(good, step, 0)
    if iterations is None:
        rate = particle_rate[:, :, None, None] + node_rate[:, None, nodes]
        interval = -np.expm1(-rate * duration[:, None, None, None]) / np.where(rate > 0, rate, 1)
        transfer = conductance * interval
        relax = 1
        sweeps = 1
    else:
        maximum = np.maximum(particle_rate.max(axis=1, initial=0), node_rate.max(axis=1, initial=0))
        alpha = 1 / (1 + 2 * duration * maximum)
        held = particle_fixed[:, :, None, None] & fixed[:, None, nodes]
        relax = np.where(held, 1, alpha[:, None, None, None])
        transfer = conductance * duration[:, None, None, None]
        sweeps = iterations

    corner_heat = np.zeros_like(conductance)
    heat, node_heat = np.zeros_like(temperature), np.zeros_like(node_temperature)
    updated, node_updated = temperature.copy(), node_temperature.copy()
    for _ in range(sweeps):
        difference = (np.where(good[:, None], node_updated, 0)[:, None, nodes]
                      - np.where(active, updated, 0)[:, :, None, None])
        corner_heat += relax * (transfer * difference - corner_heat)
        heat = corner_heat.sum(axis=(2, 3))
        node_heat = -assemble(corner_heat)
        updated = settle(temperature, heat, heat_capacity, free)
        node_updated = settle(node_temperature, node_heat, node_heat_capacity, moving)

    heat_rate = np.divide(corner_heat.sum(axis=3), step[:, None, None], out=np.zeros_like(weight),
                          where=(good & (step > 0))[:, None, None])
    fixed_heat = np.where(fixed, node_heat, 0)
    result = dict(sample_pos=sample_pos, sample_area=sample_area, weight=weight, heat_rate=heat_rate,
                  corner_heat=corner_heat, heat=heat, node_heat=node_heat,
                  fixed_heat=fixed_heat, external_heat=-fixed_heat.sum(axis=1),
                  temperature=updated, node_temperature=node_updated, bad_env=~good)
    if iterations is not None:
        result['particle_fixed_heat'] = np.where(particle_fixed, heat, 0)
        result['external_heat'] -= result['particle_fixed_heat'].sum(axis=1)
    return result
