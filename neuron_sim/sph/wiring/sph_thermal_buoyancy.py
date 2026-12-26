"""Glue of ``sph_thermal_buoyancy``: Boussinesq buoyancy from temperature, before each SPH step.

Calls the NumPy reference of ``sph_thermal_buoyancy`` on the SPH state with the reference
density of each particle's material (``material_params[..., 0]``) and no further acceleration.
Only the velocity it returns is written; the step advances positions with it.
"""

import numpy as np

from neuron_sim import ops

__all__ = ['entry']


def entry(pos, vel, mass, valid, temperature, material_params, dt, reference_temperature, thermal_expansion,
          gravity):
    """Return ``vel`` after the buoyancy kick over ``dt``.

    reference_temperature  T0 (K), scalar or (E, N).
    thermal_expansion      beta (1/K), scalar or (E, N).
    gravity                (3,) or (E, 3), m/s².
    """
    result = ops.reference('sph_thermal_buoyancy')(
        pos, vel, mass, valid, temperature, reference_temperature, material_params[..., 0], thermal_expansion,
        gravity, np.zeros_like(pos), dt)
    return {'vel': result['vel']}
