"""Directional thermal reference followed by a temperature-shifted Maxwell step."""

from typing import NamedTuple

import numpy as np

from neuron_sim.mpm.thermal.mpm_thermo_visco.static import BINDING as BINDING
from neuron_sim.mpm.thermal.mpm_thermo_relaxation import reference as mpm_thermo_relaxation
from neuron_sim.mpm.thermal.mpm_thermoelastic.reference import _det


class ThermoVisco(NamedTuple):
    thermal_gradient: np.ndarray
    elastic_gradient: np.ndarray
    shift_factor: np.ndarray
    reduced_dt: np.ndarray
    reduced_time: np.ndarray
    strain: np.ndarray
    internal_strain: np.ndarray
    second_piola: np.ndarray
    kirchhoff: np.ndarray
    dissipation: np.ndarray
    slot_force: np.ndarray
    grid_force: np.ndarray
    valid: np.ndarray
    nonpositive_stretch: np.ndarray
    invalid_frame: np.ndarray


def run(deformation_gradient, internal_strain, reference_volume, material, lame_lambda, shear_modulus,
        branch_modulus, relaxation_time, temperature, temperature_knots, shift_factors, dt, node_index,
        weight_gradient, particle_valid, neighbor_valid, reference_temperature, expansion_coefficient,
        reference_axes, reduced_time=0, reset=False, *, nnode) -> ThermoVisco:
    """Advance one step using F = Fe Ft, with axes stored as orthonormal rows.

    T0, alpha and axes broadcast over (env, particle) with tails (), (3,),
    (3,3). Other inputs follow mpm_thermo_relaxation.run. Pass back both
    internal_strain and reduced_time. Set reset on material replacement
    (scalar, per environment or per particle) to start this step from zero
    history and clock. Invalid particles never commit, even on reset.

    Free expansion F=Ft gives zero mechanical strain, not zero memory.
    Constraining F=I instead loads the branches. Second Piola is conjugate
    to mechanical Green strain; tau=Fe S Fe.T. Dissipation excludes reset
    and loading work. Spatial slots scatter -V0 tau grad(N).
    """
    dtype = deformation_gradient.dtype
    shape = material.shape
    identity = np.eye(3, dtype=dtype)

    def field(value, *tail):
        return np.broadcast_to(np.asarray(value, dtype=dtype), (*shape, *tail))

    axes = field(reference_axes, 3, 3)
    thermal = np.zeros_like(deformation_gradient)
    elastic = np.zeros_like(deformation_gradient)
    with np.errstate(invalid='ignore', over='ignore', divide='ignore'):
        metric = axes @ axes.swapaxes(-1, -2)
        orthogonal = (np.abs(metric - identity) <= 16 * np.finfo(dtype).eps).all(axis=(-2, -1))
        invalid_frame = particle_valid & ~orthogonal
        delta = field(temperature) - field(reference_temperature)
        stretch = 1 + field(expansion_coefficient, 3) * delta[..., None]
        nonpositive = particle_valid & (stretch <= 0).any(axis=-1)
        jacobian = _det(deformation_gradient)
        enabled = (particle_valid & orthogonal & ~nonpositive & np.isfinite(stretch).all(axis=-1)
                   & np.isfinite(jacobian) & (jacobian > 0))
        basis = axes[enabled]

        def spectral(values):
            base = values.min(axis=-1, keepdims=True)
            return base[..., None] * identity + basis.transpose(0, 2, 1) @ ((values - base)[..., None] * basis)

        thermal[enabled] = spectral(stretch[enabled])
        inverse = spectral(1 / stretch[enabled])
        elastic[enabled] = identity + (deformation_gradient[enabled] - thermal[enabled]) @ inverse

    restart = np.asarray(reset, dtype=bool)
    if restart.ndim == 1:
        restart = restart[:, None]
    restart = np.broadcast_to(restart, shape)
    clock = field(reduced_time)
    old = np.asarray(internal_strain, dtype=dtype)
    if old.ndim != 5 or old.shape[:2] != shape or old.shape[-2:] != (3, 3):
        raise ValueError('expected (env, particle, branch, 3, 3) history')
    step = mpm_thermo_relaxation.run(
        elastic, np.where(restart[..., None, None, None], 0, old), reference_volume, material,
        lame_lambda, shear_modulus, branch_modulus, relaxation_time, temperature, temperature_knots,
        shift_factors, dt, node_index, weight_gradient, enabled, neighbor_valid, nnode,
        reduced_time=np.where(restart, 0, clock))
    rejected = ~step.valid
    thermal[rejected] = elastic[rejected] = 0
    step.internal_strain[rejected] = old[rejected]
    step.reduced_time[rejected] = clock[rejected]
    return ThermoVisco(thermal, elastic, *step, nonpositive, invalid_frame)
