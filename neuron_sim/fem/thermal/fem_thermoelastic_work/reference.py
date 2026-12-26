"""Reversible heat exchange and small-strain feedback on linear tetrahedra."""

from typing import NamedTuple

import numpy as np

from neuron_sim.fem.material.fem_element_force.reference import fem_element_force
from neuron_sim.fem.material.fem_stvk_stress.reference import fem_stvk_stress
from neuron_sim.fem.core.fem_tet_deformation import run as tet_gradients


class FemThermoelasticWork(NamedTuple):
    volumetric_rate: np.ndarray
    reversible_power: np.ndarray
    element_heat: np.ndarray
    nodal_heat: np.ndarray
    nodal_capacity: np.ndarray
    temperature: np.ndarray
    thermal_stress: np.ndarray
    stress: np.ndarray
    element_force: np.ndarray
    nodal_force: np.ndarray


def fem_thermoelastic_work(
    reference, tets, current, velocity, temperature, reference_temperature, alpha, lame_lambda, lame_mu,
    heat_capacity, dt,
) -> FemThermoelasticWork:
    """Advance absolute temperature (env, node) at prescribed positions and velocities (env, node, 3).

    Material fields including volumetric heat capacity broadcast to (tet,);
    dt broadcasts to (env,). Signed power into heat is -3 K alpha V0 T_old div_X(v)
    at the centroid. Neither damping nor plastic dissipation enters this balance.
    Each corner receives a quarter of the energy and capacity before assembly.
    Stress uses the updated centroid temperature and the given displacement,
    without advancing positions. Isolated nodes keep their old temperatures.
    """
    velocity_gradient, volume, _ = tet_gradients(reference, tets, velocity)
    if current.shape != velocity.shape or temperature.shape != current.shape[:2]:
        raise ValueError('expected matching current, velocity and temperature axes')
    dtype = reference.dtype
    if current.dtype != dtype or temperature.dtype != dtype:
        raise TypeError('current and temperature must match reference dtype')

    def material(value):
        return np.broadcast_to(np.asarray(value, dtype=dtype), volume.shape)

    reference_temperature = material(reference_temperature)
    alpha = material(alpha)
    lame_lambda = material(lame_lambda)
    lame_mu = material(lame_mu)
    heat_capacity = material(heat_capacity)
    step = np.broadcast_to(np.asarray(dt, dtype=dtype), (len(current),))[:, None]
    if not all(np.isfinite(field).all() for field in (
        current, velocity, temperature, reference_temperature, alpha, lame_lambda, lame_mu, heat_capacity, step,
    )):
        raise ValueError('expected finite mechanical and thermal inputs')
    if np.any(heat_capacity <= 0) or np.any(step < 0):
        raise ValueError('expected positive heat capacity and nonnegative dt')

    rate = np.trace(velocity_gradient, axis1=-2, axis2=-1)
    beta = (3 * lame_lambda + 2 * lame_mu) * alpha
    power = -beta * temperature[:, tets].mean(axis=-1) * rate * volume
    heat = power * step
    nodal_heat = np.zeros_like(temperature)
    capacity = np.zeros_like(temperature)
    np.add.at(nodal_heat, (slice(None), tets), heat[..., None] / 4)
    np.add.at(capacity, (slice(None), tets), (volume * heat_capacity / 4)[:, None])
    updated = temperature.copy()
    active = nodal_heat != 0
    updated[active] += nodal_heat[active] / capacity[active]

    gradient, _, _ = tet_gradients(reference, tets, current - reference)
    strain = (gradient + gradient.swapaxes(-1, -2)) / 2
    delta = updated[:, tets].mean(axis=-1) - reference_temperature
    thermal = (-beta * delta)[..., None, None] * np.eye(3, dtype=dtype)
    stress = fem_stvk_stress(strain, lame_lambda, lame_mu, True) + thermal
    local = fem_element_force(reference, tets, stress, True)
    nodal = np.zeros_like(current)
    np.add.at(nodal, (slice(None), tets), local)
    return FemThermoelasticWork(rate, power, heat, nodal_heat, capacity, updated, thermal, stress, local, nodal)
