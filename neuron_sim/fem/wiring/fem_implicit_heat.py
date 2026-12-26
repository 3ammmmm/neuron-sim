"""Binds the FEM temperature after a step to fem_implicit_heat and returns the swept temperature.

Elements that are not valid in an environment neither conduct, store nor take the source there.
"""

from neuron_sim import ops
from neuron_sim.fem.wiring import _rows


@_rows.held('temperature', writes=('temperature',))
def run(reference, tets, temperature, dt, fixed, valid, conductivity, heat_capacity, iterations, source, device):
    result = ops.run('fem_implicit_heat', reference, tets, conductivity, heat_capacity, temperature, dt[:, 0],
                     iterations, source=source, fixed=fixed, active=valid, device=device)
    return {'temperature': result.temperature}
