"""Binds the FEM state after a step to both entries of fem_volume_heat and returns the new temperature.

First the volume source (fem_volume_heat) heats the nodes; then Fourier conduction through the
elements and convection of the exterior ``faces`` with an ambient fluid (fem_volume_conduction) act on
that temperature, with the lumped nodal capacity of the source step. Elements that are not valid in
an environment take no source and do not conduct there. Nodes outside every element have no capacity
and are held by the conduction step.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.fem.wiring import _rows


@_rows.held('position', 'temperature', writes=('temperature',))
def run(reference, tets, position, temperature, dt, fixed, valid, heat_capacity, source, corner_source,
        conductivity, faces, ambient, coefficient, insulated, device):
    dtype = temperature.dtype
    source = np.where(valid, np.asarray(source, dtype), 0)
    corner_source = np.where(valid[..., None], np.asarray(corner_source, dtype), 0)
    heated = ops.run('fem_volume_heat', reference, tets, position, heat_capacity, temperature, dt[:, 0],
                     source=source, corner_source=corner_source, fixed=fixed, device=device)
    conduction = ops.entry('fem_volume_heat', 'fem_volume_conduction', 'fem_volume_conduction')
    result = conduction(reference, tets, np.asarray(faces), position, heated.temperature, heated.nodal_capacity,
                        conductivity, dt[:, 0], active=valid, fixed=fixed | (heated.nodal_capacity <= 0),
                        ambient=ambient, coefficient=coefficient, insulated=insulated, device=device)
    return {'temperature': result.temperature}
