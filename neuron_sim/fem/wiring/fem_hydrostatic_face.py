"""Binds still-liquid pressure to the current FEM boundary and adds its nodal force to the external load."""

from neuron_sim import ops
from neuron_sim.fem.wiring import _rows


@_rows.held('position', writes=('external_force',))
def run(external_force, position, faces, plane_point, plane_normal, density, gravity, device):
    liquid = ops.run('fem_hydrostatic_face', faces, position, plane_point, plane_normal, density, gravity,
                     device=device)
    return {'external_force': external_force + liquid.external_force}
