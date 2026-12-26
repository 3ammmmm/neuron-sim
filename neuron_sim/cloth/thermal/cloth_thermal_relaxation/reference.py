"""Temperature-shifted generalized Maxwell membrane on material triangles."""

from typing import NamedTuple

import numpy as np

from neuron_sim.cloth.core.surface_green_strain import surface_green_strain


class ClothThermalRelaxation(NamedTuple):
    face_temperature: np.ndarray
    strain: np.ndarray
    relaxation_time: np.ndarray
    history: np.ndarray
    branch_stress: np.ndarray
    stress: np.ndarray
    branch_energy: np.ndarray
    dissipation: np.ndarray
    face_force: np.ndarray
    node_force: np.ndarray
    valid: np.ndarray


def cloth_thermal_relaxation(
    reference: np.ndarray, position: np.ndarray, faces: np.ndarray, temperature: np.ndarray,
    reference_temperature, stiffness, branch_stiffness, reference_time, shift_rate, dt,
    history=0, active=True,
) -> ClothThermalRelaxation:
    """Advance once at fixed strain and centroid temperature.

    UVs (V,2) or (T,3,2), positions (E,V,3), faces (T,3), temperatures (E,V).
    Reference temperature, dt and boolean activity broadcast to (E,T).
    Equilibrium stiffness, strain and second Piola stress use (E,T,3),
    ordered as (warp, weft, shear), with engineering shear strain 2Euv.
    Branch stiffness ends in (B,3); time, shift rate and viscous strain
    history broadcast to (E,T,B,3). Pass returned history to the next step.

    tau = reference_time * exp(-shift_rate * (Tmean - Tref)). Temperature
    changes only the clock. Each branch's elastic strain decays by exp(-dt/tau).
    Branch energy and step dissipation are area-integrated per branch and
    mode, after the instantaneous strain change. Inactive or degenerate UV
    faces retain history and have zero response, including reported times.
    """
    if position.ndim != 3 or position.shape[-1] != 3 or temperature.shape != position.shape[:2]:
        raise ValueError('expected positions (env, vertex, 3) and temperatures (env, vertex)')
    dtype = position.dtype
    if dtype not in (np.float32, np.float64) or reference.dtype != dtype or temperature.dtype != dtype:
        raise TypeError('expected matching float32 or float64 coordinates and temperatures')
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in 'iu':
        raise ValueError('expected integer faces (face, 3)')
    if np.any(faces < 0) or np.any(faces >= position.shape[1]):
        raise IndexError('face vertex out of bounds')
    if reference.shape == (position.shape[1], 2):
        reference = reference[faces]
    if reference.shape != (len(faces), 3, 2):
        raise ValueError('expected material coordinates per vertex or face corner')
    shape = (len(position), len(faces))
    active = np.broadcast_to(active, shape)
    if active.dtype != np.bool_:
        raise TypeError('expected boolean activity')

    first, second = np.moveaxis(reference[:, 1:] - reference[:, :1], 1, 0)
    det = first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0]
    scale = np.hypot.reduce(first, axis=-1) * np.hypot.reduce(second, axis=-1)
    usable = np.abs(det) > np.finfo(dtype).eps * scale
    valid = active & usable
    adj = np.stack((second[:, 1], -second[:, 0], -first[:, 1], first[:, 0]), axis=-1)
    inverse = (adj / np.where(usable, det, 1)[:, None]).reshape(-1, 2, 2)
    inverse[~usable] = 0
    mask = valid[..., None, None]
    corners = np.where(mask, position[:, faces], 0)
    gradient = (corners[:, :, 1:] - corners[:, :, :1]).swapaxes(-1, -2) @ inverse
    green = surface_green_strain(gradient, valid)
    strain = np.stack((green[..., 0, 0], green[..., 1, 1], 2 * green[..., 0, 1]), axis=-1)

    branch_stiffness = np.asarray(branch_stiffness, dtype=dtype)
    if branch_stiffness.ndim < 2 or branch_stiffness.shape[-1] != 3:
        raise ValueError('expected branch stiffness ending in (branch, 3)')
    branches = (*shape, *branch_stiffness.shape[-2:])

    def field(value, target, enabled, default=0):
        values = np.where(enabled, np.broadcast_to(np.asarray(value, dtype=dtype), target), default)
        if not np.isfinite(values).all():
            raise ValueError('expected finite parameters on valid faces')
        return values

    base = field(stiffness, strain.shape, valid[..., None])
    modulus = field(branch_stiffness, branches, mask)
    step = field(dt, shape, valid)
    if np.any(base < 0) or np.any(modulus < 0) or np.any(step < 0):
        raise ValueError('expected nonnegative stiffness and time step')
    mean = np.where(valid[..., None], temperature[:, faces], 0).mean(axis=-1)
    delta = mean - field(reference_temperature, shape, valid)
    rate = field(shift_rate, branches, mask)
    tau = field(reference_time, branches, mask, 1) * np.exp(-rate * delta[..., None, None])
    if not np.all(np.isfinite(tau) & (tau > 0)):
        raise ValueError('expected finite positive relaxation times')

    old = np.broadcast_to(np.asarray(history, dtype=dtype), branches)
    gap = strain[..., None, :] - np.where(mask, old, 0)
    elapsed = step[..., None, None] / tau
    updated = np.where(mask, old - gap * np.expm1(-elapsed), old)
    elastic = gap * np.exp(-elapsed)
    branch_stress = modulus * elastic
    stress = base * strain + branch_stress.sum(axis=2)
    area = np.where(valid, np.abs(det) * 0.5, 0)[..., None, None]
    energy = 0.5 * area * branch_stress * elastic
    dissipation = 0.5 * area * modulus * gap**2 * (-np.expm1(-2 * elapsed))

    tensor = stress[..., [0, 2, 2, 1]].reshape(*shape, 2, 2)
    ends = -area * (inverse @ (gradient @ tensor).swapaxes(-1, -2))
    face_force = np.concatenate((-ends.sum(axis=2, keepdims=True), ends), axis=2)
    node_force = np.zeros_like(position)
    np.add.at(node_force, (slice(None), faces), face_force)
    return ClothThermalRelaxation(mean, strain, np.where(mask, tau, 0), updated, branch_stress, stress,
                                  energy, dissipation, face_force, node_force, valid)
