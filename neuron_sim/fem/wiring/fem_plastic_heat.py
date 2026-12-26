"""Binds the plastic strain histories before and after a history advance to fem_plastic_heat.

Yield stress and hardening are the J2 columns of each element's material row; elements of
materials that are not plastic are left out. The current history becomes the next previous one.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.fem.wiring import _rows


def _strains(arguments):
    """(env,) bool: the rows with a non-finite plastic strain, before or after, in an element the heat reads."""
    material_index = arguments['material_index']
    active = np.asarray(arguments['valid'], bool) & np.asarray(arguments['plastic'], bool)[material_index]
    histories = (arguments['previous_equivalent_plastic_strain'], arguments['equivalent_plastic_strain'])
    finite = np.logical_and(*(np.isfinite(history) for history in histories)) | ~active
    return ~finite.all(axis=tuple(range(1, finite.ndim)))


@_rows.held('temperature', writes=('temperature', 'previous_equivalent_plastic_strain'), rows=_strains)
def run(reference, tets, parameters, material_index, plastic, previous_equivalent_plastic_strain,
        equivalent_plastic_strain, temperature, valid, fixed, heat_fraction, heat_capacity, device):
    dtype = temperature.dtype
    material = np.asarray(parameters, dtype)[material_index]
    heat = ops.run('fem_plastic_heat', np.asarray(reference, dtype), tets, previous_equivalent_plastic_strain,
                   equivalent_plastic_strain, material[:, 2], material[:, 3], heat_fraction, heat_capacity,
                   temperature, valid=valid & plastic[material_index], fixed=fixed, device=device)
    return {'temperature': heat.temperature, 'previous_equivalent_plastic_strain': equivalent_plastic_strain.copy()}
