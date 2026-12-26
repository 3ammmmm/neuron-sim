"""Binds the carried nodal enthalpy to fem_phase_enthalpy after a step; its temperature replaces the FEM temperature.

initial gives the enthalpy of the initial temperature (the operator's temperature mode, zero step) for the term
field enthalpy; plateau_fraction is used only there.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.fem.wiring import _rows


def initial(reference, tets, temperature, solid_capacity, liquid_capacity, latent_heat, solidus, liquidus,
            solid_conductivity, liquid_conductivity, heat_flux, convection, ambient, plateau_fraction):
    return ops.reference('fem_phase_enthalpy')(
        reference, tets, solid_capacity, liquid_capacity, latent_heat, solidus, liquidus, solid_conductivity,
        liquid_conductivity, np.zeros(len(temperature), temperature.dtype), temperature=temperature,
        plateau_fraction=plateau_fraction, heat_flux=heat_flux, convection=convection,
        ambient=ambient).initial_enthalpy


@_rows.held('enthalpy', writes=('enthalpy', 'temperature'), fill={'temperature': ('enthalpy', np.nan)})
def run(reference, tets, enthalpy, dt, fixed, solid_capacity, liquid_capacity, latent_heat, solidus, liquidus,
        solid_conductivity, liquid_conductivity, heat_flux, convection, ambient, plateau_fraction, device):
    del plateau_fraction
    result = ops.run('fem_phase_enthalpy', reference, tets, solid_capacity, liquid_capacity, latent_heat, solidus,
                     liquidus, solid_conductivity, liquid_conductivity, dt[:, 0], enthalpy=enthalpy,
                     heat_flux=heat_flux, convection=convection, ambient=ambient, fixed=fixed, device=device)
    return {'enthalpy': result.enthalpy, 'temperature': result.temperature}
