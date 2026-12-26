"""Free particle prediction before PBD constraint projection."""

from typing import NamedTuple

import numpy as np


class Prediction(NamedTuple):
    original_position: np.ndarray
    predicted_velocity: np.ndarray
    predicted_position: np.ndarray
    dynamic: np.ndarray
    fixed: np.ndarray


def pbd_predict(timestep, position, velocity, inv_mass, force, gravity, valid) -> Prediction:
    """Predict one step with a scalar timestep and shared xyz gravity.

    Position, velocity and force are (nenv, nparticle, 3); inverse mass
    and boolean validity are (nenv, nparticle). Valid zero-inverse-mass
    particles stay at rest. Padding has neither mask set and predicts
    zero vectors. The independent original snapshot includes padding.
    """
    if (position.ndim != 3 or position.shape[-1] != 3
            or velocity.shape != position.shape or force.shape != position.shape):
        raise ValueError('expected matching (nenv, nparticle, 3) particle vectors')
    if inv_mass.shape != position.shape[:2] or valid.shape != inv_mass.shape or valid.dtype != np.bool_:
        raise ValueError('expected per-particle inverse mass and boolean validity')
    dtype = position.dtype
    if dtype not in (np.float32, np.float64) or any(array.dtype != dtype for array in (velocity, force, inv_mass)):
        raise TypeError('expected matching float32 or float64 particle arrays')
    dt = np.asarray(timestep, dtype=dtype)
    gravity = np.asarray(gravity, dtype=dtype)
    if dt.ndim or gravity.shape != (3,):
        raise ValueError('expected scalar timestep and xyz gravity')

    dynamic = valid & (inv_mass > 0)
    fixed = valid & (inv_mass == 0)
    if np.any(valid & ~(dynamic | fixed)):
        raise ValueError('valid particles require nonnegative inverse mass')
    predicted_velocity = np.zeros_like(velocity)
    predicted_position = np.zeros_like(position)
    predicted_position[fixed] = position[fixed]
    acceleration = gravity + force[dynamic] * inv_mass[dynamic, None]
    predicted_velocity[dynamic] = velocity[dynamic] + dt * acceleration
    predicted_position[dynamic] = position[dynamic] + dt * predicted_velocity[dynamic]
    return Prediction(position.copy(), predicted_velocity, predicted_position, dynamic, fixed)
